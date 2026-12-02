/**
 * A Linux or Windows keystore that never answers: with a locked login
 * keyring, `robutler login --code` accepted the code and then hung forever,
 * because the token save went to a locked Secret Service over D-Bus and nothing
 * came back. `src/skills/secrets/keychain-ux.ts` now stops waiting after the
 * stall time, the store writes its owner-only file instead, a marker beside it
 * keeps later runs from waiting again, and a later write that the keystore
 * accepts clears the marker.
 *
 * The fakes behave like the real `@napi-rs/keyring` does when measured: a stuck
 * call ignores its abort signal (it is already running on a worker), and a
 * stuck synchronous write blocks its thread, so writes on the real module run in
 * a child process this SDK can kill. That child is exercised here against a
 * fake module file.
 */

import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { pathToFileURL } from 'node:url';

import * as kx from '../../../src/skills/secrets/keychain-ux';
import { SecretStore } from '../../../src/skills/secrets/store';
import { tempDirs } from '../../helpers/cli';

const tempDir = tempDirs();
const DUMMY = 'dummy-value-not-a-real-secret';
const NEWER = 'newer-dummy-value-not-a-real-secret';
const STALL_MS = 100;

/** A Linux keystore, as `@napi-rs/keyring` meets the Secret Service. `stuck` = locked, prompting nobody. */
class LinuxWorld {
  items = new Map<string, string>();
  stuck = true;
  calls: string[] = [];

  keyring(withAsync = true): kx.KeyringModuleLike {
    const world = this;
    const key = (s: string, a: string) => `${s}\u0000${a}`;
    class Entry {
      constructor(
        private service: string,
        private account: string,
      ) {}
      getPassword() {
        world.calls.push('get');
        return world.items.get(key(this.service, this.account)) ?? null;
      }
      setPassword(value: string) {
        world.calls.push('set');
        world.items.set(key(this.service, this.account), value);
      }
      deletePassword() {
        world.calls.push('delete');
        return world.items.delete(key(this.service, this.account));
      }
    }
    class AsyncEntry {
      private entry: Entry;
      constructor(service: string, account: string) {
        this.entry = new Entry(service, account);
      }
      // Like the real module once its call is running: the signal is ignored, nothing ever settles.
      private call<T>(run: () => T): Promise<T> {
        if (world.stuck) {
          world.calls.push('stuck');
          return new Promise<T>(() => {});
        }
        return Promise.resolve().then(run);
      }
      getPassword() {
        return this.call(() => this.entry.getPassword());
      }
      setPassword(value: string) {
        return this.call(() => this.entry.setPassword(value));
      }
      deletePassword() {
        return this.call(() => this.entry.deletePassword());
      }
    }
    return withAsync ? { Entry, AsyncEntry } : { Entry };
  }
}

function linuxStore(dir: string, world: LinuxWorld, options: { withAsync?: boolean; keyringUrl?: string } = {}): SecretStore {
  const secrets = path.join(dir, 'secrets');
  const keyring = world.keyring(options.withAsync ?? true);
  const keychain = new kx.KeychainAccess(keyring, 'cli', secrets, {
    mac: null,
    stallMs: STALL_MS,
    ...(options.keyringUrl ? { isolateWrites: true, keyringUrl: options.keyringUrl } : {}),
  });
  return new SecretStore({
    namespace: 'cli',
    keyring: keyring as never,
    unavailableReason: 'fake Linux',
    filePath: path.join(secrets, 'cli.json'),
    quiet: true,
    keychain,
  });
}

const marker = (dir: string) => path.join(dir, 'secrets', `cli.${kx.STALL_MARKER_FILE}`);

/** A module file shaped like `@napi-rs/keyring`, whose `Entry` does what `behaviour` says. */
function fakeModule(dir: string, behaviour: 'block' | 'ok' | 'throw'): { url: string; seen: string } {
  const seen = path.join(dir, 'seen.txt');
  const body = {
    // A synchronous call that never returns, as the real one did on a locked Secret Service.
    block: 'Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0);',
    ok: `fs.writeFileSync(${JSON.stringify(seen)}, JSON.stringify([this.s, this.a, v]));`,
    throw: "throw new Error('Platform secure storage failure: the collection is locked');",
  }[behaviour];
  const file = path.join(dir, 'fake-keyring.mjs');
  fs.writeFileSync(
    file,
    [
      "import * as fs from 'node:fs';",
      'export class Entry {',
      '  constructor(s, a) { this.s = s; this.a = a; }',
      `  setPassword(v) { ${body} }`,
      // Read back from the same file the 'ok' write keeps, so a separate process finds what was saved.
      `  getPassword() { try { return JSON.parse(fs.readFileSync(${JSON.stringify(seen)}, 'utf8'))[2]; } catch { return null; } }`,
      '  deletePassword() { return true; }',
      '}',
    ].join('\n'),
  );
  return { url: pathToFileURL(file).href, seen };
}

beforeEach(() => kx.resetKeystoreStall());
afterEach(() => kx.resetKeystoreStall());

describe('a keystore that does not answer', () => {
  it('a write falls back to the owner-only file within the stall time, and says why', async () => {
    const dir = tempDir('stall-');
    const world = new LinuxWorld();
    const store = linuxStore(dir, world);
    const started = Date.now();
    expect(await store.set('platform_token', DUMMY)).toBe('file');
    expect(Date.now() - started).toBeLessThan(STALL_MS * 20);
    expect(store.lastWriteFallback()?.reason).toBe('it did not answer within 0.1 s');
    const file = path.join(dir, 'secrets', 'cli.json');
    expect(JSON.parse(fs.readFileSync(file, 'utf8')).platform_token).toBe(DUMMY);
    expect(fs.statSync(file).mode & 0o777).toBe(0o600);
    expect(kx.keystoreStalled()).toBe(true);
    expect(fs.existsSync(marker(dir))).toBe(true);
  });

  it('later calls in the same run do not wait again', async () => {
    const dir = tempDir('stall-');
    const world = new LinuxWorld();
    const store = linuxStore(dir, world);
    await store.set('platform_token', DUMMY);
    const stuckBefore = world.calls.filter((c) => c === 'stuck').length;
    expect(await store.get('platform_token')).toBe(DUMMY);
    expect(await store.set('other', DUMMY)).toBe('file');
    // Not asked again at all (a time bound here would only measure how busy the machine is).
    expect(world.calls.filter((c) => c === 'stuck').length).toBe(stuckBefore);
  });

  it('a later run reads the file without asking the keystore at all', async () => {
    const dir = tempDir('stall-');
    const world = new LinuxWorld();
    await linuxStore(dir, world).set('platform_token', DUMMY);
    kx.resetKeystoreStall(); // a new process
    world.calls = [];
    expect(await linuxStore(dir, world).get('platform_token')).toBe(DUMMY);
    expect(world.calls).toEqual([]);
  });

  it('a read that stalls answers from the file copy, never hangs', async () => {
    const dir = tempDir('stall-');
    const world = new LinuxWorld();
    world.stuck = false;
    await linuxStore(dir, world).set('platform_token', DUMMY);
    // The fallback file also holds a copy (written before this machine had a keystore).
    fs.writeFileSync(path.join(dir, 'secrets', 'cli.json'), JSON.stringify({ platform_token: DUMMY }), { mode: 0o600 });
    world.stuck = true;
    expect(await linuxStore(dir, world).get('platform_token')).toBe(DUMMY);
    expect(kx.keystoreStalled()).toBe(true);
  });

  it('once the keystore answers again, a write clears the marker and reads go back to it', async () => {
    const dir = tempDir('stall-');
    const world = new LinuxWorld();
    await linuxStore(dir, world).set('platform_token', DUMMY);
    kx.resetKeystoreStall();
    world.stuck = false;
    expect(await linuxStore(dir, world).set('platform_token', NEWER)).toBe('keystore');
    expect(fs.existsSync(marker(dir))).toBe(false);
    world.calls = [];
    expect(await linuxStore(dir, world).get('platform_token')).toBe(NEWER);
    expect(world.calls).toContain('get');
  });

  it('a module without AsyncEntry is called as before', async () => {
    const dir = tempDir('stall-');
    const world = new LinuxWorld();
    expect(await linuxStore(dir, world, { withAsync: false }).set('platform_token', DUMMY)).toBe('keystore');
    // The write, then the read-back that lets it count as saved in the keystore.
    expect(world.calls).toEqual(['set', 'get']);
  });
});

describe('saved means read back, and the value written last is the value read', () => {
  it('a keystore that takes a write and then cannot find it is not called the keystore', async () => {
    const dir = tempDir('stall-');
    const world = new LinuxWorld();
    world.stuck = false;
    const store = linuxStore(dir, world);
    const realGet = world.items.get.bind(world.items);
    world.items.get = () => undefined; // takes it, loses it (a different store answers the read)
    expect(await store.set('platform_token', DUMMY)).toBe('file');
    expect(store.lastWriteFallback()?.reason).toBe('it did not give the value back after saving it');
    world.items.get = realGet;
    expect(await linuxStore(dir, world).get('platform_token')).toBe(DUMMY);
  });

  it('after a write went to the file, an older keystore copy cannot answer', async () => {
    const dir = tempDir('stall-');
    const world = new LinuxWorld();
    world.stuck = false;
    expect(await linuxStore(dir, world).set('platform_token', DUMMY)).toBe('keystore');
    world.stuck = true; // the next write stalls and goes to the file
    expect(await linuxStore(dir, world).set('platform_token', NEWER)).toBe('file');
    kx.resetKeystoreStall();
    world.stuck = false; // the keystore answers again, with the older value
    expect(await linuxStore(dir, world).get('platform_token')).toBe(NEWER);
  });

  it('a write the keystore takes removes an older copy from the file', async () => {
    const dir = tempDir('stall-');
    const world = new LinuxWorld();
    await linuxStore(dir, world).set('platform_token', DUMMY); // stalls: file
    kx.resetKeystoreStall();
    world.stuck = false;
    expect(await linuxStore(dir, world).set('platform_token', NEWER)).toBe('keystore');
    const file = JSON.parse(fs.readFileSync(path.join(dir, 'secrets', 'cli.json'), 'utf8'));
    expect(file.platform_token).toBeUndefined();
  });

  it('the real-module path: the write and the read-back each run in their own process', async () => {
    const dir = tempDir('stall-child-');
    const { url } = fakeModule(dir, 'ok');
    const secrets = path.join(dir, 'secrets');
    const world = new LinuxWorld();
    const keychain = new kx.KeychainAccess(world.keyring(), 'cli', secrets, { mac: null, stallMs: 10_000, isolateWrites: true, keyringUrl: url });
    const store = new SecretStore({ namespace: 'cli', keyring: world.keyring() as never, unavailableReason: 'fake', filePath: path.join(secrets, 'cli.json'), quiet: true, keychain });
    expect(await store.set('platform_token', DUMMY)).toBe('keystore');
    expect(world.calls).toEqual([]); // nothing ran in this process
  }, 20_000);
});

describe('writes in a child process (the real module, off macOS)', () => {
  it('a write that blocks is killed at the stall time and lands in the file', async () => {
    const dir = tempDir('stall-child-');
    const { url } = fakeModule(dir, 'block');
    const store = linuxStore(dir, new LinuxWorld(), { keyringUrl: url });
    const started = Date.now();
    expect(await store.set('platform_token', DUMMY)).toBe('file');
    // The child is killed at the stall time; the margin covers starting node on a busy machine.
    expect(Date.now() - started).toBeLessThan(5_000);
    expect(store.lastWriteFallback()?.reason).toBe('it did not answer within 0.1 s');
  }, 15_000);

  it('a write that works gets the value on stdin, never in its arguments', async () => {
    const dir = tempDir('stall-child-');
    const { url, seen } = fakeModule(dir, 'ok');
    const keychain = new kx.KeychainAccess(new LinuxWorld().keyring(), 'cli', path.join(dir, 'secrets'), {
      mac: null,
      stallMs: 10_000,
      isolateWrites: true,
      keyringUrl: url,
    });
    await keychain.set('platform_token', DUMMY);
    expect(JSON.parse(fs.readFileSync(seen, 'utf8'))).toEqual(['webagents (TypeScript) cli', 'platform_token', DUMMY]);
    expect(kx.keystoreStalled()).toBe(false);
  }, 15_000);

  it("a write the keystore refuses carries the keystore's own words", async () => {
    const dir = tempDir('stall-child-');
    const { url } = fakeModule(dir, 'throw');
    const keychain = new kx.KeychainAccess(new LinuxWorld().keyring(), 'cli', path.join(dir, 'secrets'), {
      mac: null,
      stallMs: 10_000,
      isolateWrites: true,
      keyringUrl: url,
    });
    await expect(keychain.set('platform_token', DUMMY)).rejects.toThrow(/^Platform secure storage failure: the collection is locked$/);
    expect(kx.keystoreStalled()).toBe(false);
  }, 15_000);
});
