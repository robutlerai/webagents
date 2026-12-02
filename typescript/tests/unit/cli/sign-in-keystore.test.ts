/**
 * The sign-in against a keystore that hangs, or that changes with the
 * environment: `login`, `whoami` and `robutler app create`, all through
 * `src/cli/credentials.ts`.
 *
 * On Linux, which store `@napi-rs/keyring` reaches depends on the environment
 * (the Secret Service when a D-Bus session answers, the kernel keyring when
 * none does), and a locked Secret Service never answers. So on Linux the
 * sign-in is the owner-only file, whatever keystore is there, and a keystore is
 * touched only to move a sign-in an earlier version saved there, bounded. These
 * tests swap the keyring module between commands, as a change of environment
 * does, and make it hang, as a locked Secret Service does.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import * as fs from 'node:fs';
import * as path from 'node:path';

import * as kx from '../../../src/skills/secrets/keychain-ux';
import { setKeyringForTests } from '../../../src/skills/secrets/store';
import { getToken, setToken, signInOnFile, tokenFileNote, clearToken } from '../../../src/cli/credentials';
import { whoAmI } from '../../../src/cli/account';
import { runApp } from '../../../src/cli/app-command';
import { tempDirs } from '../../helpers/cli';

const tempDir = tempDirs();
// Obvious dummies. Nothing here is or resembles a real credential.
const TOKEN = 'dummy-sign-in-not-a-real-token';
const OLD_TOKEN = 'dummy-earlier-sign-in-not-a-real-token';
const SERVICE = kx.serviceName('cli');

/** A keyring module. `hang`: every call waits forever, as on a locked Secret Service. */
function keyring(opts: { hang?: boolean; items?: Map<string, string> } = {}) {
  const items = opts.items ?? new Map<string, string>();
  const calls: string[] = [];
  const key = (s: string, a: string) => `${s}\u0000${a}`;
  class Entry {
    constructor(
      private s: string,
      private a: string,
    ) {}
    getPassword() {
      calls.push('get');
      return items.get(key(this.s, this.a)) ?? null;
    }
    setPassword(v: string) {
      calls.push('set');
      items.set(key(this.s, this.a), v);
    }
    deletePassword() {
      calls.push('delete');
      return items.delete(key(this.s, this.a));
    }
  }
  class AsyncEntry {
    private e: Entry;
    constructor(s: string, a: string) {
      this.e = new Entry(s, a);
    }
    private run<T>(f: () => T): Promise<T> {
      if (opts.hang) {
        calls.push('hung');
        return new Promise<T>(() => {});
      }
      return Promise.resolve().then(f);
    }
    getPassword() {
      return this.run(() => this.e.getPassword());
    }
    setPassword(v: string) {
      return this.run(() => this.e.setPassword(v));
    }
    deletePassword() {
      return this.run(() => this.e.deletePassword());
    }
  }
  return { module: { Entry, AsyncEntry } as kx.KeyringModuleLike, calls, items, put: (v: string) => items.set(key(SERVICE, 'platform_token'), v) };
}

let home: string;
const saved = { HOME: process.env.HOME, WEBAGENTS_TOKEN: process.env.WEBAGENTS_TOKEN, ROBUTLER_API_URL: process.env.ROBUTLER_API_URL };

beforeEach(() => {
  home = tempDir('sign-in-');
  process.env.HOME = home;
  delete process.env.WEBAGENTS_TOKEN;
  process.env.ROBUTLER_API_URL = 'http://portal.test';
  kx.setKeystoreStallForTests(100);
  kx.resetKeystoreStall();
});

afterEach(() => {
  for (const [k, v] of Object.entries(saved)) {
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
  setKeyringForTests(undefined);
  kx.setKeystoreStallForTests(null);
  kx.resetKeystoreStall();
  vi.unstubAllGlobals();
});

const linux = signInOnFile();

describe.runIf(linux)('Linux: one store in every environment', () => {
  it('login with a keystore that hangs saves at once, in the owner-only file, and says so', async () => {
    const hanging = keyring({ hang: true });
    setKeyringForTests(hanging.module);
    const started = Date.now();
    expect(await setToken(TOKEN)).toBe('file');
    expect(Date.now() - started).toBeLessThan(1000);
    expect(hanging.calls).toEqual([]);
    const note = tokenFileNote();
    expect(note?.why).toBe('linux');
    expect(note?.path).toBe(path.join(home, '.webagents', 'secrets', 'cli.json'));
    expect(fs.statSync(note!.path).mode & 0o777).toBe(0o600);
  });

  it('saved with one keystore, found with another or with a hanging one (D-Bus off at login, on afterwards)', async () => {
    setKeyringForTests(keyring().module); // the kernel keyring, say
    await setToken(TOKEN);
    setKeyringForTests(keyring({ hang: true }).module); // a locked Secret Service
    kx.resetKeystoreStall(); // a new process
    const started = Date.now();
    expect(await getToken()).toBe(TOKEN);
    expect(Date.now() - started).toBeLessThan(1000);
    setKeyringForTests(null, 'no keystore here'); // a container
    expect(await getToken()).toBe(TOKEN);
  });

  it('a sign-in an earlier version saved in a keystore is moved into the file once', async () => {
    const earlier = keyring();
    earlier.put(OLD_TOKEN);
    setKeyringForTests(earlier.module);
    expect(await getToken()).toBe(OLD_TOKEN);
    const file = JSON.parse(fs.readFileSync(path.join(home, '.webagents', 'secrets', 'cli.json'), 'utf8'));
    expect(file.platform_token).toBe(OLD_TOKEN);
    earlier.calls.length = 0;
    expect(await getToken()).toBe(OLD_TOKEN);
    expect(earlier.calls).toEqual([]);
  });

  it('no sign-in anywhere and a hanging keystore: "not signed in" within the stall time, never a hang', async () => {
    setKeyringForTests(keyring({ hang: true }).module);
    const started = Date.now();
    expect(await getToken()).toBeNull();
    expect(Date.now() - started).toBeLessThan(2000);
  });

  it('whoami finds the sign-in with a hanging keystore', async () => {
    setKeyringForTests(keyring().module);
    await setToken(TOKEN);
    setKeyringForTests(keyring({ hang: true }).module);
    kx.resetKeystoreStall();
    const seen: string[] = [];
    vi.stubGlobal('fetch', async (_url: string, init: RequestInit) => {
      seen.push(String((init.headers as Record<string, string>).Authorization));
      return new Response(JSON.stringify({ user: { username: 'me' } }), { status: 200 });
    });
    const result = await whoAmI();
    expect(result.ok).toBe(true);
    expect(result.message).toBe('Signed in as @me on portal.test.');
    expect(seen).toEqual([`Bearer ${TOKEN}`]);
  });

  it('robutler app create sends the sign-in with a hanging keystore, never "not signed in"', async () => {
    setKeyringForTests(keyring().module);
    await setToken(TOKEN);
    setKeyringForTests(keyring({ hang: true }).module);
    kx.resetKeystoreStall();
    const bearers: string[] = [];
    const out: string[] = [];
    const token = await getToken();
    const code = await runApp(['create', 'littlejs-platformer'], {
      cwd: tempDir('app-'),
      env: {},
      baseUrl: 'http://portal.test',
      token,
      out: (l: string) => out.push(l),
      err: (l: string) => out.push(l),
      fetch: (async (_url: string, init: RequestInit) => {
        bearers.push(new Headers(init.headers).get('authorization') ?? '');
        return new Response(JSON.stringify({ error: { code: 'unavailable', message: 'test portal' } }), { status: 503 });
      }) as typeof fetch,
    } as never);
    expect(out.join('\n')).not.toMatch(/not signed in/i);
    expect(bearers.length).toBeGreaterThan(0);
    expect(bearers[0]).toBe(`Bearer ${TOKEN}`);
    expect(code).not.toBe(0); // the test portal answers 503; the point is the sign-in was sent
  });

  it('logout removes the file and an earlier keystore copy, and a hanging keystore cannot stop it', async () => {
    const earlier = keyring();
    earlier.put(OLD_TOKEN);
    setKeyringForTests(earlier.module);
    await setToken(TOKEN);
    expect(await clearToken()).toBe(true);
    expect(earlier.items.size).toBe(0);
    expect(await getToken()).toBeNull();
    setKeyringForTests(keyring({ hang: true }).module);
    await setToken(TOKEN);
    const started = Date.now();
    await clearToken();
    expect(Date.now() - started).toBeLessThan(2000);
    expect(await getToken()).toBeNull();
  });
});

describe('a folder bound to an app on another portal than the one signed in to', () => {
  const APP_ID = '00000000-0000-4000-8000-0000000000a1';

  async function status(bound: Record<string, { id: string }>) {
    const cwd = tempDir('bound-');
    fs.mkdirSync(path.join(cwd, '.robutler'));
    fs.writeFileSync(path.join(cwd, '.robutler', 'app.json'), JSON.stringify({ v: 1, apps: bound }));
    const out: string[] = [];
    const code = await runApp(['status'], {
      cwd,
      env: {},
      baseUrl: 'http://portal.test',
      token: TOKEN,
      out: (l: string) => out.push(l),
      err: (l: string) => out.push(l),
      fetch: (async () => new Response('{}', { status: 503 })) as unknown as typeof fetch,
    } as never);
    return { code, text: out.join('\n') };
  }

  it('names the bound portal and the line that reaches it, never a bare "not bound"', async () => {
    const { code, text } = await status({ 'https://robutler.ai': { id: APP_ID } });
    expect(code).not.toBe(0);
    expect(text).toContain('This folder is bound to an app on robutler.ai, and you are signed in to portal.test.');
    expect(text).toContain('robutler login --url https://robutler.ai');
    expect(text).not.toMatch(/not bound/);
  });

  it('a folder bound nowhere still says it is not bound', async () => {
    const { text } = await status({});
    expect(text).toContain('This folder is not bound to an app on portal.test.');
  });
});
