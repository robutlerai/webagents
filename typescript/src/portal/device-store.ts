/**
 * Where a device sign-in is kept on the device.
 *
 * TWO PLACES, one secret and one not:
 *
 *  - THE PRIVATE KEY goes in the secret store the CLI's own sign-in uses:
 *    the operating system's keystore first, else an owner-only file (0600)
 *    in an owner-only directory (0700). Its name is
 *    `agent-device:<portal host>:<agent id>`. The store accepts names made of
 *    letters, digits, `.`, `_` and `-`, so every other character of that name
 *    is written as `_` and its two hex digits (`:` is `_3a`); the mapping is
 *    one to one. The value is a small JSON document: the private JWK and the
 *    binding it belongs to.
 *  - `~/.robutler/agents.json` lists the sign-ins, with nothing secret in it:
 *    the agent's id and name, the binding id, the portal, the key's
 *    thumbprint. It is what `connect` and `serve` read to find out whether
 *    this device is signed in as an agent.
 *
 * ONE KEY PER AGENT PER DEVICE. Signing in again replaces the entry; the key
 * it replaces can no longer be used once it is signed out, and a key is never
 * bound twice.
 *
 * AN ACCESS TOKEN, when cached at all, is a 0600 file that is never read
 * past its expiry and is removed with the sign-in.
 */

import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

import { DeviceIdentity, type DevicePrivateJwk } from '../crypto/device-identity';
import type { DeviceToken } from './device-login';

export const AGENTS_FILE = 'agents.json';

/** One sign-in, as `agents.json` lists it. Nothing here is secret. */
export interface DeviceSignIn {
  agentId: string;
  username: string;
  bindingId: string;
  /** The platform's origin, `https://robutler.ai`. */
  portal: string;
  /** The platform's host, lower case, with a non-default port. */
  host: string;
  /** The RFC 7638 thumbprint of the device key. */
  thumbprint: string;
  deviceName?: string;
  signedInAt?: string;
}

interface AgentsFile {
  v: 1;
  agents: Record<string, DeviceSignIn>;
}

interface StoredKey {
  v: 1;
  jwk: DevicePrivateJwk;
  agent_id: string;
  binding_id: string;
}

export interface DeviceStoreOptions {
  /** The directory that holds `agents.json`. Default `~/.robutler`. */
  dir?: string;
  /** The secret store. Default: the CLI's own (keystore first, else a 0600 file). */
  secrets?: { get(name: string): Promise<string | null>; set(name: string, value: string): Promise<unknown>; delete(name: string): Promise<boolean> };
}

/** `~/.robutler`. */
export function robutlerDir(): string {
  return path.join(os.homedir(), '.robutler');
}

/** The host of a URL as the key is named by it: lower case, with a non-default port. */
export function portalHost(url: string): string {
  return new URL(url).host.toLowerCase();
}

/** The name of a device key: `agent-device:<portal host>:<agent id>`. */
export function deviceKeyName(host: string, agentId: string): string {
  return `agent-device:${host.toLowerCase()}:${agentId}`;
}

/** `deviceKeyName` as the secret store files it: every character outside `A-Z a-z 0-9 . -` is `_` and two hex digits. */
export function storedKeyName(host: string, agentId: string): string {
  const name = deviceKeyName(host, agentId);
  let out = '';
  for (const char of name) {
    if (/^[A-Za-z0-9.-]$/.test(char)) out += char;
    else for (const byte of new TextEncoder().encode(char)) out += `_${byte.toString(16).padStart(2, '0')}`;
  }
  if (out.length > 128) throw new Error('the portal host and agent id make too long a key name');
  return out;
}

async function cliSecretStore(): Promise<NonNullable<DeviceStoreOptions['secrets']>> {
  const { openSecretStore } = await import('../skills/secrets/store.js');
  const { globalDir, profileName, scopedNamespace } = await import('../cli/config-store.js');
  const profile = profileName();
  return openSecretStore({
    namespace: scopedNamespace('cli', profile),
    secretsDir: path.join(globalDir(profile), 'secrets'),
    quiet: true,
  });
}

function entryKey(host: string, agentId: string): string {
  return `${host.toLowerCase()}:${agentId}`;
}

function isSignIn(value: unknown): value is DeviceSignIn {
  const v = value as Partial<DeviceSignIn> | null;
  return Boolean(
    v &&
      typeof v === 'object' &&
      typeof v.agentId === 'string' &&
      typeof v.username === 'string' &&
      typeof v.bindingId === 'string' &&
      typeof v.portal === 'string' &&
      typeof v.host === 'string' &&
      typeof v.thumbprint === 'string',
  );
}

export class DeviceStore {
  readonly dir: string;
  private readonly secretsOption: DeviceStoreOptions['secrets'];

  constructor(options: DeviceStoreOptions = {}) {
    this.dir = options.dir ?? robutlerDir();
    this.secretsOption = options.secrets;
  }

  get file(): string {
    return path.join(this.dir, AGENTS_FILE);
  }

  private async secrets(): Promise<NonNullable<DeviceStoreOptions['secrets']>> {
    return this.secretsOption ?? cliSecretStore();
  }

  private read(): AgentsFile {
    let raw: string;
    try {
      raw = fs.readFileSync(this.file, 'utf8');
    } catch {
      return { v: 1, agents: {} };
    }
    try {
      const parsed = JSON.parse(raw) as Partial<AgentsFile>;
      const agents: Record<string, DeviceSignIn> = {};
      if (parsed && typeof parsed === 'object' && parsed.agents && typeof parsed.agents === 'object') {
        for (const [key, value] of Object.entries(parsed.agents)) if (isSignIn(value)) agents[key] = value;
      }
      return { v: 1, agents };
    } catch {
      throw new Error(`${this.file} is not valid JSON. Fix it or move it aside; nothing was changed.`);
    }
  }

  private write(state: AgentsFile): void {
    fs.mkdirSync(this.dir, { recursive: true, mode: 0o700 });
    const tmp = `${this.file}.${process.pid}.${Date.now()}.tmp`;
    fs.writeFileSync(tmp, `${JSON.stringify(state, null, 2)}\n`, { mode: 0o600 });
    fs.renameSync(tmp, this.file);
  }

  /** Every sign-in listed on this device. */
  list(): DeviceSignIn[] {
    return Object.values(this.read().agents);
  }

  /**
   * The sign-in for an agent on a portal: by id, by `@name` or `name`, or by
   * the last part of an `owner.name` username. `null` when there is none, or
   * when more than one agent on that portal answers to the name.
   */
  find(agent: string, portalUrl: string): DeviceSignIn | null {
    const host = portalHost(portalUrl);
    const wanted = agent.replace(/^@/, '').toLowerCase();
    if (!wanted) return null;
    const onPortal = this.list().filter((entry) => entry.host === host);
    const exact = onPortal.filter((entry) => entry.agentId.toLowerCase() === wanted || entry.username.toLowerCase() === wanted);
    if (exact.length === 1) return exact[0];
    if (exact.length > 1) return null;
    const bySuffix = onPortal.filter((entry) => entry.username.toLowerCase().endsWith(`.${wanted}`));
    return bySuffix.length === 1 ? bySuffix[0] : null;
  }

  /** Keep a sign-in: the key in the secret store, then the entry in `agents.json`. Returns where the key landed. */
  async save(identity: DeviceIdentity, signIn: Omit<DeviceSignIn, 'thumbprint'>): Promise<unknown> {
    const stored: StoredKey = { v: 1, jwk: identity.exportPrivateJwk(), agent_id: signIn.agentId, binding_id: signIn.bindingId };
    const backend = await (await this.secrets()).set(storedKeyName(signIn.host, signIn.agentId), JSON.stringify(stored));
    const state = this.read();
    state.agents[entryKey(signIn.host, signIn.agentId)] = { ...signIn, host: signIn.host.toLowerCase(), thumbprint: identity.kid };
    this.write(state);
    return backend;
  }

  /**
   * The key of a sign-in, with the binding the KEY belongs to (the secret
   * store's own record, which wins over `agents.json`). `null` when this
   * store holds no key for it.
   */
  async load(signIn: Pick<DeviceSignIn, 'host' | 'agentId'>): Promise<{ identity: DeviceIdentity; bindingId: string } | null> {
    const raw = await (await this.secrets()).get(storedKeyName(signIn.host, signIn.agentId));
    if (!raw) return null;
    let stored: Partial<StoredKey>;
    try {
      stored = JSON.parse(raw) as Partial<StoredKey>;
    } catch {
      throw new Error(`the stored key ${deviceKeyName(signIn.host, signIn.agentId)} cannot be read. Sign in again with \`robutler agent login\`.`);
    }
    const identity = await DeviceIdentity.fromPrivateJwk(stored.jwk);
    return { identity, bindingId: typeof stored.binding_id === 'string' ? stored.binding_id : '' };
  }

  /** Remove a sign-in: the key, the cached token and the `agents.json` entry. */
  async remove(signIn: Pick<DeviceSignIn, 'host' | 'agentId'>): Promise<void> {
    await (await this.secrets()).delete(storedKeyName(signIn.host, signIn.agentId));
    this.clearToken(signIn);
    const state = this.read();
    if (entryKey(signIn.host, signIn.agentId) in state.agents) {
      delete state.agents[entryKey(signIn.host, signIn.agentId)];
      this.write(state);
    }
  }

  // -------------------------------------------------------------------------
  // The optional access-token cache, for short-lived processes
  // -------------------------------------------------------------------------

  private tokenFile(signIn: Pick<DeviceSignIn, 'host' | 'agentId'>): string {
    return path.join(this.dir, 'cache', `${storedKeyName(signIn.host, signIn.agentId)}.token.json`);
  }

  /** Cache an access token in an owner-only file. It is never read past its expiry. */
  cacheToken(signIn: Pick<DeviceSignIn, 'host' | 'agentId'>, token: DeviceToken): void {
    const file = this.tokenFile(signIn);
    fs.mkdirSync(path.dirname(file), { recursive: true, mode: 0o700 });
    const tmp = `${file}.${process.pid}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(token), { mode: 0o600 });
    fs.chmodSync(tmp, 0o600);
    fs.renameSync(tmp, file);
  }

  /** The cached token, or `null`: absent, unreadable, or within a minute of its expiry (it is then deleted). */
  cachedToken(signIn: Pick<DeviceSignIn, 'host' | 'agentId'>, nowSeconds: number = Math.floor(Date.now() / 1000)): DeviceToken | null {
    const file = this.tokenFile(signIn);
    try {
      const token = JSON.parse(fs.readFileSync(file, 'utf8')) as DeviceToken;
      if (typeof token.accessToken === 'string' && typeof token.expiresAt === 'number' && token.expiresAt - nowSeconds > 60) return token;
    } catch {
      return null;
    }
    this.clearToken(signIn);
    return null;
  }

  clearToken(signIn: Pick<DeviceSignIn, 'host' | 'agentId'>): void {
    try {
      fs.unlinkSync(this.tokenFile(signIn));
    } catch {
      // Not cached.
    }
  }
}

/**
 * The stored sign-in for an agent on a portal, ready to sign with, or `null`.
 * What `connect` and `serve` call when no other credential is configured. A
 * store that cannot be read is the same as no sign-in here.
 */
export async function loadDeviceSignIn(
  agentName: string,
  portalUrl: string,
  options: DeviceStoreOptions = {},
): Promise<{ signIn: DeviceSignIn; identity: DeviceIdentity } | null> {
  try {
    const store = new DeviceStore(options);
    const signIn = store.find(agentName, portalUrl);
    if (!signIn) return null;
    const loaded = await store.load(signIn);
    if (!loaded) return null;
    return { signIn: { ...signIn, bindingId: loaded.bindingId || signIn.bindingId, thumbprint: loaded.identity.kid }, identity: loaded.identity };
  } catch {
    return null;
  }
}
