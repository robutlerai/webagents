/**
 * `robutler agent login | logout | devices`, the device sign-in client and
 * the store, against a stand-in portal that VERIFIES every signature the way
 * the platform does: it rebuilds the signature base from the request it
 * received and checks the Ed25519 signature with the key the device sent.
 * No network, no keystore: `runAgent` takes each as a dependency.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

import { AGENT_USAGE, parseAgentArgs, runAgent, type AgentDeps } from '../../../src/cli/agent-command';
import { validateToken } from '../../../src/cli/auth-check';
import { DeviceIdentity, deviceFingerprint, deviceThumbprint } from '../../../src/crypto/device-identity';
import { DeviceApiError, DeviceClient, DeviceTokenSource } from '../../../src/portal/device-login';
import { DeviceStore, deviceKeyName, loadDeviceSignIn, storedKeyName } from '../../../src/portal/device-store';
import { checkPortalCredential, findDeviceCredential, signPortalUpgradeAsDevice } from '../../../src/portal/connect';

const PORTAL = 'https://portal.test';
const AGENT_ID = '22222222-2222-4222-8222-222222222222';
const BINDING = '33333333-3333-4333-8333-333333333333';
const DEVICE_CODE = 'AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8';
const ACCESS_TOKEN = 'eyJhbGciOiJSUzI1NiJ9.eyJ0eXAiOiJhZ2VudF9kZXZpY2UifQ.c2ln';

interface Seen {
  method: string;
  path: string;
  headers: Record<string, string>;
  body: string;
  redirect: string | undefined;
  /** Whether the signature verified, or why not. `unsigned` for a request with none. */
  signature: 'ok' | 'unsigned' | string;
  keyid: string;
  created: number;
}

type Answer = { status: number; body?: unknown; headers?: Record<string, string> };

/** The stand-in portal: a `fetch` that records, verifies and answers by route. */
class Portal {
  seen: Seen[] = [];
  routes: Record<string, (req: Seen) => Answer | Promise<Answer>> = {};
  /** thumbprint -> public JWK x, learned from D1 bodies. */
  keys = new Map<string, string>();
  nonces = new Set<string>();
  date: string | null = null;
  down = false;

  fetch: typeof fetch = (async (input: string | URL | Request, init: RequestInit = {}) => {
    if (this.down) throw new TypeError('fetch failed');
    const url = new URL(String(input));
    const headers: Record<string, string> = {};
    for (const [k, v] of Object.entries((init.headers ?? {}) as Record<string, string>)) headers[k.toLowerCase()] = v;
    const body = init.body ? new TextDecoder().decode(init.body as Uint8Array) : '';
    const seen: Seen = {
      method: init.method ?? 'GET',
      path: `${url.pathname}${url.search}`,
      headers,
      body,
      redirect: init.redirect,
      signature: 'unsigned',
      keyid: '',
      created: 0,
    };
    if (headers['signature-input']) await this.verify(url, seen);
    this.seen.push(seen);
    const route = this.routes[`${seen.method} ${url.pathname}`];
    const answer = route ? await route(seen) : { status: 404, body: { error: 'not_found' } };
    return new Response(answer.body === undefined ? null : JSON.stringify(answer.body), {
      status: answer.status,
      headers: { 'content-type': 'application/json', ...(this.date ? { date: this.date } : {}), ...(answer.headers ?? {}) },
    });
  }) as typeof fetch;

  private async verify(url: URL, seen: Seen): Promise<void> {
    const input = seen.headers['signature-input'];
    const m = /^sig1=\(([^)]*)\);created=(\d+);expires=(\d+);keyid="([A-Za-z0-9_-]{43})";alg="ed25519";nonce="([^"]+)";tag="web-bot-auth"$/.exec(input);
    if (!m) return void (seen.signature = 'signature_malformed');
    const [, coveredRaw, created, expires, keyid, nonce] = m;
    seen.keyid = keyid;
    seen.created = Number(created);
    if (Number(expires) - Number(created) > 3600) return void (seen.signature = 'signature_params_invalid');
    if (seen.headers['signature-agent'] !== undefined) return void (seen.signature = 'signature_agent_sent');
    const covered = coveredRaw.split(' ').map((c) => c.replace(/"/g, ''));
    if (seen.body && !covered.includes('content-digest')) return void (seen.signature = 'signature_coverage_insufficient');
    if (seen.headers.authorization && !covered.includes('authorization')) return void (seen.signature = 'signature_coverage_insufficient');
    if (seen.body) {
      const digest = Buffer.from(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(seen.body))).toString('base64');
      if (seen.headers['content-digest'] !== `sha-256=:${digest}:`) return void (seen.signature = 'content_digest_mismatch');
      // D1 teaches the portal the key.
      if (url.pathname === '/api/agents/device/authorize') {
        const x = (JSON.parse(seen.body) as { public_key: { x: string } }).public_key.x;
        if ((await deviceThumbprint({ x })) !== keyid) return void (seen.signature = 'signature_key_unknown');
        this.keys.set(keyid, x);
      }
    }
    const x = this.keys.get(keyid);
    if (!x) return void (seen.signature = 'signature_agent_invalid');
    if (this.nonces.has(nonce)) return void (seen.signature = 'signature_replayed');
    this.nonces.add(nonce);
    const values: Record<string, string> = {
      '@method': seen.method,
      '@authority': url.host,
      '@path': url.pathname,
      '@query': url.search || '?',
      'content-digest': seen.headers['content-digest'] ?? '',
      authorization: seen.headers.authorization ?? '',
    };
    const base = [...covered.map((c) => `"${c}": ${values[c]}`), `"@signature-params": ${input.slice('sig1='.length)}`].join('\n');
    const key = await crypto.subtle.importKey('jwk', { kty: 'OKP', crv: 'Ed25519', x }, { name: 'Ed25519' }, false, ['verify']);
    const sig = Buffer.from(/^sig1=:(.+):$/.exec(seen.headers.signature)?.[1] ?? '', 'base64');
    seen.signature = (await crypto.subtle.verify('Ed25519', key, sig, new TextEncoder().encode(base))) ? 'ok' : 'signature_invalid';
  }
}

/** A secret store in memory, with the store's own name rule. */
function memorySecrets() {
  const values = new Map<string, string>();
  return {
    values,
    async get(name: string) {
      return values.get(name) ?? null;
    },
    async set(name: string, value: string) {
      if (!/^[A-Za-z0-9._-]{1,128}$/.test(name)) throw new Error(`invalid secret name ${name}`);
      values.set(name, value);
      return 'file';
    },
    async delete(name: string) {
      return values.delete(name);
    },
  };
}

let portal: Portal;
let dir: string;
let secrets: ReturnType<typeof memorySecrets>;
let store: DeviceStore;
let out: string[];
let err: string[];
let sleeps: number[];

function deps(extra: Partial<AgentDeps> = {}): AgentDeps {
  return {
    env: {},
    baseUrl: PORTAL,
    token: null,
    out: (line) => out.push(line),
    err: (line) => err.push(line),
    isTTY: false,
    fetch: portal.fetch,
    store,
    sleep: async (ms) => void sleeps.push(ms),
    hostname: () => 'pi5',
    sdk: 'webagents-ts/test',
    ...extra,
  };
}

/** The happy routes: D1 answers a code, D4 answers `polls` in order, then the token. */
function signInRoutes(polls: Answer[] = []): void {
  portal.routes['GET /.well-known/jwks.json'] = () => ({ status: 200, body: { keys: [] } });
  portal.routes['POST /api/agents/device/authorize'] = (req) => {
    if (req.signature !== 'ok') return { status: 401, body: { error: 'Unauthorized', error_code: req.signature, error_description: 'The signature was refused.' } };
    return {
      status: 200,
      body: {
        device_code: DEVICE_CODE,
        user_code: 'BCDF-GHJK',
        verification_uri: `${PORTAL}/device`,
        verification_uri_complete: `${PORTAL}/device?code=BCDF-GHJK`,
        expires_in: 600,
        interval: 5,
        fingerprint: deviceFingerprint(req.keyid),
        agent: { id: AGENT_ID, username: 'weather-station' },
      },
    };
  };
  const queue = [...polls];
  portal.routes['POST /api/agents/device/token'] = (req) => {
    if (req.signature !== 'ok') return { status: 401, body: { error: 'Unauthorized', error_code: req.signature } };
    return (
      queue.shift() ?? {
        status: 200,
        body: { access_token: ACCESS_TOKEN, token_type: 'Bearer', expires_in: 3600, agent: { id: AGENT_ID, username: 'weather-station' }, binding_id: BINDING },
      }
    );
  };
}

const pending: Answer = { status: 400, body: { error: 'authorization_pending', error_description: 'Not allowed yet.', interval: 5 } };

beforeEach(() => {
  portal = new Portal();
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'robutler-agent-'));
  secrets = memorySecrets();
  store = new DeviceStore({ dir, secrets });
  out = [];
  err = [];
  sleeps = [];
});

afterEach(() => {
  fs.rmSync(dir, { recursive: true, force: true });
  vi.unstubAllEnvs();
});

describe('robutler agent: arguments', () => {
  it('prints its help, and exits 2 with no command', async () => {
    expect(await runAgent(['--help'], deps())).toBe(0);
    expect(out.join('\n')).toBe(AGENT_USAGE);
    out = [];
    expect(await runAgent([], deps())).toBe(2);
    expect(out.join('\n')).toBe(AGENT_USAGE);
  });

  it('refuses what it does not know with exit 2 and no request', async () => {
    expect(await runAgent(['login'], deps())).toBe(2);
    expect(await runAgent(['frobnicate', '@a'], deps())).toBe(2);
    expect(await runAgent(['login', '@a', '--nope'], deps())).toBe(2);
    expect(await runAgent(['login', '@a', 'extra'], deps())).toBe(2);
    expect(await runAgent(['login', '@a', '--portal', 'not a url'], deps())).toBe(2);
    expect(await runAgent(['login', '@a', '--name'], deps())).toBe(2);
    expect(portal.seen).toHaveLength(0);
    expect(parseAgentArgs(['login', '@a', '--name', 'Pi 5', '--no-qr']).flags.get('--name')).toBe('Pi 5');
  });
});

describe('robutler agent login', () => {
  it('signs in: shows the address, the code and the fingerprint, polls, stores, and says so', async () => {
    signInRoutes([pending]);
    const code = await runAgent(['login', '@weather-station', '--name', 'Raspberry Pi 5'], deps());
    expect(err).toEqual([]);
    expect(code).toBe(0);

    const d1 = portal.seen.find((s) => s.path === '/api/agents/device/authorize')!;
    expect(d1.signature).toBe('ok');
    expect(d1.redirect).toBe('error');
    expect(d1.headers['signature-agent']).toBeUndefined();
    expect(d1.headers['signature-input']).toContain('("@method" "@authority" "@path" "@query" "content-digest")');
    const sent = JSON.parse(d1.body);
    expect(sent.agent).toBe('@weather-station');
    expect(sent.device_name).toBe('Raspberry Pi 5');
    expect(sent.public_key).toEqual({ kty: 'OKP', crv: 'Ed25519', x: expect.stringMatching(/^[A-Za-z0-9_-]{43}$/) });
    expect(sent.public_key.d).toBeUndefined();
    expect(sent.device_info.sdk).toBe('webagents-ts/test');

    const polls = portal.seen.filter((s) => s.path === '/api/agents/device/token');
    expect(polls).toHaveLength(2);
    expect(polls.every((p) => p.signature === 'ok' && p.keyid === d1.keyid && p.redirect === 'error')).toBe(true);
    expect(JSON.parse(polls[0].body)).toEqual({ device_code: DEVICE_CODE, grant_type: 'urn:ietf:params:oauth:grant-type:device_code' });
    // The first poll at once, then one interval.
    expect(sleeps).toEqual([5000]);

    const text = out.join('\n');
    expect(text).toContain(`  ${PORTAL}/device`);
    expect(text).toContain('BCDF-GHJK');
    expect(text).toContain(deviceFingerprint(d1.keyid));
    expect(out.at(-2)).toBe('Signed in as @weather-station on portal.test.');
    // Not a terminal: no QR and no prefilled address.
    expect(text).not.toContain('?code=');
    // Neither the token nor the private key is printed.
    expect(text).not.toContain(ACCESS_TOKEN);

    // The key is in the secret store under the encoded name; agents.json holds nothing secret.
    const name = storedKeyName('portal.test', AGENT_ID);
    expect(name).toBe(`agent-device_3aportal.test_3a${AGENT_ID}`);
    const stored = JSON.parse(secrets.values.get(name)!);
    expect(stored.binding_id).toBe(BINDING);
    expect(stored.jwk.d).toMatch(/^[A-Za-z0-9_-]{43}$/);
    expect(text).not.toContain(stored.jwk.d);
    const file = fs.readFileSync(path.join(dir, 'agents.json'), 'utf8');
    expect(file).not.toContain(stored.jwk.d);
    expect(file).not.toContain(ACCESS_TOKEN);
    expect(JSON.parse(file).agents[`portal.test:${AGENT_ID}`]).toMatchObject({
      agentId: AGENT_ID,
      username: 'weather-station',
      bindingId: BINDING,
      portal: PORTAL,
      host: 'portal.test',
      thumbprint: d1.keyid,
      deviceName: 'Raspberry Pi 5',
    });
    expect(fs.statSync(path.join(dir, 'agents.json')).mode & 0o777).toBe(0o600);
    expect(fs.statSync(dir).mode & 0o077).toBe(0);
  });

  it('slow_down replaces the interval, and a 429 waits out Retry-After', async () => {
    signInRoutes([
      pending,
      { status: 400, body: { error: 'slow_down', interval: 10 } },
      { status: 429, body: { error: 'rate_limited' }, headers: { 'retry-after': '30' } },
      pending,
    ]);
    expect(await runAgent(['login', '@weather-station'], deps())).toBe(0);
    expect(sleeps).toEqual([5000, 10000, 30000, 10000]);
    expect(JSON.parse(portal.seen[1].body).device_name).toBe('pi5');
  });

  it('stops on access_denied and on expired_token, exit 1, and stores nothing', async () => {
    for (const error of ['access_denied', 'expired_token']) {
      signInRoutes([{ status: 400, body: { error, error_description: 'No.' } }]);
      err = [];
      expect(await runAgent(['login', '@weather-station'], deps())).toBe(1);
      expect(err.join('\n')).toMatch(/robutler agent login/);
      expect(secrets.values.size).toBe(0);
      expect(fs.existsSync(path.join(dir, 'agents.json'))).toBe(false);
    }
    expect(portal.seen.filter((s) => s.path === '/api/agents/device/token')).toHaveLength(2);
  });

  it('gives up when the code lapses before it is allowed', async () => {
    let clock = 1_800_000_000_000;
    signInRoutes(Array.from({ length: 200 }, () => pending));
    const code = await runAgent(['login', '@weather-station'], deps({ now: () => clock, sleep: async (ms) => void (clock += ms) }));
    expect(code).toBe(1);
    expect(err[0]).toMatch(/expired/);
    expect(portal.seen.filter((s) => s.path === '/api/agents/device/token').length).toBeLessThanOrEqual(120);
  });

  it('on 409 key_already_bound makes a new key and retries once, and only once', async () => {
    signInRoutes();
    const happy = portal.routes['POST /api/agents/device/authorize'];
    let refusals = 1;
    portal.routes['POST /api/agents/device/authorize'] = (req) =>
      refusals-- > 0 ? { status: 409, body: { error: 'key_already_bound', error_description: 'This key was bound before.' } } : happy(req);
    expect(await runAgent(['login', '@weather-station'], deps())).toBe(0);
    const d1 = portal.seen.filter((s) => s.path === '/api/agents/device/authorize');
    expect(d1).toHaveLength(2);
    expect(d1[0].keyid).not.toBe(d1[1].keyid);

    portal.seen = [];
    refusals = 2;
    err = [];
    expect(await runAgent(['login', '@weather-station'], deps())).toBe(1);
    expect(portal.seen.filter((s) => s.path === '/api/agents/device/authorize')).toHaveLength(2);
    expect(err[0]).toBe('This key was bound before.');
  });

  it('shows the portal error and a next step for an unknown agent', async () => {
    signInRoutes();
    portal.routes['POST /api/agents/device/authorize'] = () => ({ status: 404, body: { error: 'agent_not_found', error_description: 'No such agent.\u001b[31m' } });
    expect(await runAgent(['login', '@nobody', '--json'], deps())).toBe(1);
    const doc = JSON.parse(out.join('\n'));
    expect(doc).toEqual({ ok: false, error: { code: 'agent_not_found', message: 'No such agent.', fix: expect.any(String) } });
  });

  it('uses the platform clock: an unsigned GET for Date, then an offset', async () => {
    signInRoutes();
    // The device thinks it is 1970; the platform says otherwise.
    portal.date = new Date(1_795_651_200_000).toUTCString();
    expect(await runAgent(['login', '@weather-station'], deps({ now: () => 5_000 }))).toBe(0);
    expect(portal.seen[0]).toMatchObject({ method: 'GET', path: '/.well-known/jwks.json', signature: 'unsigned' });
    expect(portal.seen[0].headers.authorization).toBeUndefined();
    const d1 = portal.seen[1];
    expect(Math.abs(d1.created - 1_795_651_200)).toBeLessThanOrEqual(1);
  });

  it('draws a QR of the prefilled address in a terminal only, and never with --no-qr', async () => {
    signInRoutes();
    const drawn: string[] = [];
    const qr = async (text: string) => {
      drawn.push(text);
      return '▄▄▄\n█ █';
    };
    expect(await runAgent(['login', '@weather-station'], deps({ isTTY: true, qr }))).toBe(0);
    expect(drawn).toEqual([`${PORTAL}/device?code=BCDF-GHJK`]);
    expect(out).toContain('▄▄▄');

    drawn.length = 0;
    expect(await runAgent(['login', '@weather-station', '--no-qr'], deps({ isTTY: true, qr }))).toBe(0);
    expect(await runAgent(['login', '@weather-station'], deps({ isTTY: false, qr }))).toBe(0);
    expect(drawn).toEqual([]);

    // No QR package: the address is printed instead.
    out = [];
    expect(await runAgent(['login', '@weather-station'], deps({ isTTY: true, qr: async () => null }))).toBe(0);
    expect(out).toContain(`Or open: ${PORTAL}/device?code=BCDF-GHJK`);
  });

  it('refuses an address on another host, a code that is not a code, and a fingerprint that is not the key', async () => {
    for (const patch of [{ verification_uri: 'https://evil.example/device' }, { user_code: 'ABCD-EFGH' }, { fingerprint: 'BBBB-BBBB-BBBB-BBBB' }]) {
      signInRoutes();
      const happy = portal.routes['POST /api/agents/device/authorize'];
      portal.routes['POST /api/agents/device/authorize'] = async (req) => {
        const answer = await happy(req);
        return { ...answer, body: { ...(answer.body as object), ...patch } };
      };
      out = [];
      expect(await runAgent(['login', '@weather-station'], deps())).toBe(1);
      expect(out.join('\n')).not.toContain('evil.example');
      expect(portal.seen.some((s) => s.path === '/api/agents/device/token')).toBe(false);
      portal.seen = [];
    }
    expect(secrets.values.size).toBe(0);
  });

  it('signing in again replaces the key and signs the old one out', async () => {
    signInRoutes();
    const deleted: Seen[] = [];
    portal.routes[`DELETE /api/agents/${AGENT_ID}/devices/${BINDING}`] = (req) => {
      deleted.push(req);
      return { status: 200, body: { ok: true, signed_out: true } };
    };
    expect(await runAgent(['login', '@weather-station'], deps())).toBe(0);
    const first = portal.seen.find((s) => s.path === '/api/agents/device/authorize')!.keyid;
    portal.seen = [];
    expect(await runAgent(['login', '@weather-station'], deps())).toBe(0);
    const second = portal.seen.find((s) => s.path === '/api/agents/device/authorize')!.keyid;
    expect(second).not.toBe(first);
    expect(deleted).toHaveLength(1);
    expect(deleted[0]).toMatchObject({ keyid: first, signature: 'ok' });
    expect((await store.load({ host: 'portal.test', agentId: AGENT_ID }))!.identity.kid).toBe(second);
  });

  it('undoes the sign-in when the key cannot be stored', async () => {
    signInRoutes();
    let undone = 0;
    portal.routes[`DELETE /api/agents/${AGENT_ID}/devices/${BINDING}`] = () => {
      undone += 1;
      return { status: 200, body: { ok: true, signed_out: true } };
    };
    secrets.set = async () => {
      throw new Error('keystore locked');
    };
    expect(await runAgent(['login', '@weather-station'], deps())).toBe(1);
    expect(undone).toBe(1);
    expect(err[0]).toMatch(/could not be stored/);
  });
});

describe('robutler agent logout', () => {
  async function signedIn(): Promise<string> {
    signInRoutes();
    expect(await runAgent(['login', '@weather-station'], deps())).toBe(0);
    const keyid = portal.seen.find((s) => s.path === '/api/agents/device/authorize')!.keyid;
    portal.seen = [];
    out = [];
    return keyid;
  }

  it('signs itself out with a signed DELETE, then removes the key and the entry', async () => {
    const keyid = await signedIn();
    portal.routes[`DELETE /api/agents/${AGENT_ID}/devices/${BINDING}`] = () => ({ status: 200, body: { ok: true, signed_out: true } });
    expect(await runAgent(['logout', 'weather-station'], deps())).toBe(0);
    expect(portal.seen).toHaveLength(1);
    expect(portal.seen[0]).toMatchObject({ method: 'DELETE', signature: 'ok', keyid, body: '', redirect: 'error' });
    expect(portal.seen[0].headers['content-digest']).toBeUndefined();
    expect(secrets.values.size).toBe(0);
    expect(store.list()).toEqual([]);
    expect(out[0]).toBe('Signed out @weather-station on portal.test. The key was removed from this device.');
  });

  it('counts 401 device_signed_out as done', async () => {
    await signedIn();
    portal.routes[`DELETE /api/agents/${AGENT_ID}/devices/${BINDING}`] = () => ({
      status: 401,
      body: { error: 'Unauthorized', error_code: 'device_signed_out', error_description: 'This device was signed out.' },
    });
    expect(await runAgent(['logout', '@weather-station', '--json'], deps())).toBe(0);
    expect(JSON.parse(out.join('\n')).data.signedOut).toBe(false);
    expect(secrets.values.size).toBe(0);
  });

  it('keeps the key when the portal cannot be reached or refuses, and exits 1', async () => {
    await signedIn();
    portal.down = true;
    expect(await runAgent(['logout', '@weather-station'], deps())).toBe(1);
    expect(err[0]).toBe('Could not reach the portal.');
    portal.down = false;
    portal.routes[`DELETE /api/agents/${AGENT_ID}/devices/${BINDING}`] = () => ({ status: 403, body: { error: 'forbidden', error_description: 'Not your binding.' } });
    expect(await runAgent(['logout', '@weather-station'], deps())).toBe(1);
    expect(secrets.values.size).toBe(1);
    expect(store.list()).toHaveLength(1);
  });

  it('says so when this device is not signed in as the agent', async () => {
    expect(await runAgent(['logout', '@weather-station'], deps())).toBe(1);
    expect(err[0]).toBe('This device is not signed in as @weather-station on portal.test.');
    expect(portal.seen).toHaveLength(0);
  });

  it('a sign-in on one portal is not found on another', async () => {
    await signedIn();
    expect(await runAgent(['logout', '@weather-station', '--portal', 'https://other.test'], deps())).toBe(1);
    expect(portal.seen).toHaveLength(0);
    expect(secrets.values.size).toBe(1);
  });
});

describe('robutler agent devices', () => {
  it('on 401 says where the list is, exit 1', async () => {
    portal.routes['GET /api/agents/weather-station/devices'] = () => ({ status: 401, body: { error: 'login_required' } });
    expect(await runAgent(['devices', '@weather-station'], deps())).toBe(1);
    expect(err[0]).toBe("The list is in the agent's settings, under Devices. It is shown to the agent's owner in the browser.");
    expect(err[1]).toContain(PORTAL);
    // The owner's list is never asked for with a device key.
    expect(portal.seen[0].signature).toBe('unsigned');
  });

  it('prints the list when the portal answers it, as data', async () => {
    portal.routes['GET /api/agents/weather-station/devices'] = () => ({
      status: 200,
      body: {
        agent: { id: AGENT_ID, username: 'weather-station' },
        devices: [
          { id: BINDING, name: 'Pi\u001b[2J 5', fingerprint: 'BCDF-GHJK-LMNP-QRST', created_at: '2026-11-26T12:00:00.000Z', last_used_at: null, last_country: 'DE', signed_out_at: null },
        ],
      },
    });
    expect(await runAgent(['devices', 'weather-station'], deps({ token: 'person-token' }))).toBe(0);
    expect(portal.seen[0].headers.authorization).toBe('Bearer person-token');
    expect(out[0]).toBe('Pi 5  BCDF-GHJK-LMNP-QRST  signed in 2026-11-26T12:00:00.000Z  last used never (DE)');
  });
});

describe('DeviceClient', () => {
  async function bound(): Promise<{ client: DeviceClient; key: DeviceIdentity }> {
    const key = await DeviceIdentity.generate();
    portal.keys.set(key.kid, key.publicJwk.x);
    return { client: new DeviceClient({ portalUrl: PORTAL, fetch: portal.fetch }), key };
  }

  it('refresh and ws-ticket send {} covered by content-digest', async () => {
    const { client, key } = await bound();
    portal.routes['POST /api/agents/device/refresh'] = () => ({
      status: 200,
      body: { access_token: ACCESS_TOKEN, token_type: 'Bearer', expires_in: 3600, agent: { id: AGENT_ID, username: 'w' }, binding_id: BINDING },
    });
    portal.routes['POST /api/agents/device/ws-ticket'] = () => ({ status: 200, body: { ticket: 'wst_abc', expires_in: 60 } });
    const token = await client.refresh(key);
    expect(token).toMatchObject({ accessToken: ACCESS_TOKEN, bindingId: BINDING, expiresIn: 3600 });
    expect(await client.wsTicket(key)).toEqual({ ticket: 'wst_abc', expiresIn: 60 });
    for (const seen of portal.seen) {
      expect(seen).toMatchObject({ body: '{}', signature: 'ok', redirect: 'error' });
      expect(seen.headers['content-digest']).toBe('sha-256=:RBNvo1WzZ4oRRq0W9+hknpT7T8If536DEMBg9hyq/4o=:');
    }
  });

  it('a signed call needs no token; a bearer, when sent, is covered', async () => {
    const { client, key } = await bound();
    portal.routes['GET /api/user'] = () => ({ status: 200, body: { id: AGENT_ID } });
    await client.fetch(key, '/api/user');
    await client.fetch(key, '/api/user?x=1', { bearer: ACCESS_TOKEN, headers: { Authorization: 'Bearer other', 'Signature-Agent': 'x' } });
    expect(portal.seen[0].signature).toBe('ok');
    expect(portal.seen[0].headers.authorization).toBeUndefined();
    expect(portal.seen[1].signature).toBe('ok');
    expect(portal.seen[1].headers.authorization).toBe(`Bearer ${ACCESS_TOKEN}`);
    expect(portal.seen[1].headers['signature-input']).toContain('"@query" "authorization")');
    expect(portal.seen[1].headers['signature-agent']).toBeUndefined();
  });

  it('never leaves the portal: a path only, and no redirect followed', async () => {
    const { client, key } = await bound();
    await expect(client.fetch(key, 'https://evil.example/x')).rejects.toThrow(/path/);
    await expect(client.fetch(key, '//evil.example/x')).rejects.toThrow(/path/);
    expect(portal.seen).toHaveLength(0);
    expect(() => new DeviceClient({ portalUrl: 'ftp://portal.test' })).toThrow();
  });

  it('reads both error shapes and Retry-After', async () => {
    const { client, key } = await bound();
    portal.routes['POST /api/agents/device/refresh'] = () => ({
      status: 401,
      body: { error: 'Unauthorized', error_code: 'device_signed_out', error_description: 'Signed out.' },
    });
    await expect(client.refresh(key)).rejects.toMatchObject({ status: 401, code: 'device_signed_out', message: 'Signed out.' });
    portal.routes['POST /api/agents/device/refresh'] = () => ({ status: 429, body: { error: 'rate_limited' }, headers: { 'retry-after': '12' } });
    const error = await client.refresh(key).catch((e) => e);
    expect(error).toBeInstanceOf(DeviceApiError);
    expect(error).toMatchObject({ code: 'rate_limited', retryAfter: 12 });
  });

  it('keeps polling across a dropped link', async () => {
    signInRoutes();
    const client = new DeviceClient({ portalUrl: PORTAL, fetch: portal.fetch, sleep: async () => void (portal.down = false) });
    const key = await DeviceIdentity.generate();
    const authorization = await client.authorize(key, { agent: '@weather-station', deviceName: 'pi' });
    portal.down = true;
    const token = await client.pollToken(key, authorization);
    expect(token.bindingId).toBe(BINDING);
  });

  it('DeviceTokenSource keeps a token in memory and renews it near its expiry', async () => {
    let clock = 1_800_000_000_000;
    const key = await DeviceIdentity.generate();
    portal.keys.set(key.kid, key.publicJwk.x);
    const client = new DeviceClient({ portalUrl: PORTAL, fetch: portal.fetch, now: () => clock });
    let minted = 0;
    portal.routes['POST /api/agents/device/refresh'] = () => ({
      status: 200,
      body: { access_token: `t${++minted}`, expires_in: 3600, agent: { id: AGENT_ID, username: 'w' }, binding_id: BINDING },
    });
    const source = new DeviceTokenSource(client, key);
    expect((await source.get()).accessToken).toBe('t1');
    expect((await source.get()).accessToken).toBe('t1');
    clock += 3550 * 1000;
    expect((await source.get()).accessToken).toBe('t2');
  });
});

describe('DeviceStore', () => {
  it('names the key agent-device:<host>:<agent id>, encoded for the secret store, one to one', () => {
    expect(deviceKeyName('Portal.Test:8443', AGENT_ID)).toBe(`agent-device:portal.test:8443:${AGENT_ID}`);
    expect(storedKeyName('portal.test:8443', AGENT_ID)).toBe(`agent-device_3aportal.test_3a8443_3a${AGENT_ID}`);
    expect(storedKeyName('a_b', 'x')).not.toBe(storedKeyName('a:b', 'x'));
    expect(storedKeyName('portal.test', AGENT_ID)).toMatch(/^[A-Za-z0-9._-]{1,128}$/);
  });

  it('finds a sign-in by id, by name and by the last part of owner.name, per portal', async () => {
    const key = await DeviceIdentity.generate();
    await store.save(key, { agentId: AGENT_ID, username: 'alice.helper', bindingId: BINDING, portal: PORTAL, host: 'portal.test' });
    expect(store.find('@alice.helper', PORTAL)?.agentId).toBe(AGENT_ID);
    expect(store.find('helper', PORTAL)?.agentId).toBe(AGENT_ID);
    expect(store.find(AGENT_ID, PORTAL)?.username).toBe('alice.helper');
    expect(store.find('helper', 'https://other.test')).toBeNull();
    expect(store.find('elper', PORTAL)).toBeNull();
    const other = await DeviceIdentity.generate();
    await store.save(other, { agentId: '44444444-4444-4444-8444-444444444444', username: 'bob.helper', bindingId: 'b2', portal: PORTAL, host: 'portal.test' });
    // Two agents answer to the short name: neither is chosen.
    expect(store.find('helper', PORTAL)).toBeNull();
    expect((await store.load({ host: 'portal.test', agentId: AGENT_ID }))!.identity.kid).toBe(key.kid);
  });

  it('refuses to rewrite an agents.json it cannot read', async () => {
    fs.writeFileSync(path.join(dir, 'agents.json'), '{ not json');
    const key = await DeviceIdentity.generate();
    await expect(store.save(key, { agentId: AGENT_ID, username: 'w', bindingId: BINDING, portal: PORTAL, host: 'portal.test' })).rejects.toThrow(/not valid JSON/);
    expect(fs.readFileSync(path.join(dir, 'agents.json'), 'utf8')).toBe('{ not json');
  });

  it('caches an access token in a 0600 file and never reads it past its expiry', () => {
    const signIn = { host: 'portal.test', agentId: AGENT_ID };
    const token = { accessToken: ACCESS_TOKEN, expiresIn: 3600, expiresAt: 2_000_000_000, agent: { id: AGENT_ID, username: 'w' }, bindingId: BINDING };
    store.cacheToken(signIn, token);
    const file = path.join(dir, 'cache', `${storedKeyName('portal.test', AGENT_ID)}.token.json`);
    expect(fs.statSync(file).mode & 0o777).toBe(0o600);
    expect(store.cachedToken(signIn, 1_999_990_000)?.accessToken).toBe(ACCESS_TOKEN);
    expect(store.cachedToken(signIn, 1_999_999_990)).toBeNull();
    expect(fs.existsSync(file)).toBe(false);
  });
});

describe('connect and serve pick the sign-in up', () => {
  it('a device credential opens the socket when there is no token and no public identity', async () => {
    const key = await DeviceIdentity.generate();
    const loopback = { issuer: 'http://localhost:3000', getHeldKeys: () => [] };
    expect(() => checkPortalCredential({ identity: loopback })).toThrow(/loopback/);
    expect(() => checkPortalCredential({})).toThrow(/robutler agent login/);
    expect(() => checkPortalCredential({ identity: loopback, device: { key } })).not.toThrow();
    expect(() => checkPortalCredential({ device: { key } })).not.toThrow();
    // A configured token is still judged first, exactly as before.
    const ownerToken = `${Buffer.from('{}').toString('base64url')}.${Buffer.from('{"sub":"u1"}').toString('base64url')}.x`;
    expect(() => checkPortalCredential({ token: ownerToken, device: { key } })).toThrow(/not bound to an agent/);
  });

  it('signs the handshake in the device form', async () => {
    const key = await DeviceIdentity.generate();
    const headers = await signPortalUpgradeAsDevice(key, 'wss://portal.test/ws?conn=data');
    expect(Object.keys(headers).sort()).toEqual(['signature', 'signature-input']);
    expect(headers['signature-input']).toContain(`("@method" "@authority" "@path" "@query");`);
    expect(headers['signature-input']).toContain(`keyid="${key.kid}"`);
    portal.keys.set(key.kid, key.publicJwk.x);
    portal.routes['GET /ws'] = () => ({ status: 200 });
    await portal.fetch('https://portal.test/ws?conn=data', { method: 'GET', headers });
    expect(portal.seen[0].signature).toBe('ok');
  });

  it('finds the stored sign-in by the agent name and the portal the socket names', async () => {
    const home = fs.mkdtempSync(path.join(os.tmpdir(), 'robutler-home-'));
    try {
      vi.stubEnv('HOME', home);
      vi.stubEnv('WEBAGENTS_SECRETS_BACKEND', 'file');
      vi.stubEnv('WEBAGENTS_PROFILE', '');
      const key = await DeviceIdentity.generate();
      const real = new DeviceStore();
      expect(real.dir).toBe(path.join(home, '.robutler'));
      await real.save(key, { agentId: AGENT_ID, username: 'alice.helper', bindingId: BINDING, portal: PORTAL, host: 'portal.test' });
      const found = await findDeviceCredential('helper', 'wss://portal.test/ws');
      expect(found?.key.kid).toBe(key.kid);
      expect(found?.username).toBe('alice.helper');
      expect(await findDeviceCredential('helper', 'wss://other.test/ws')).toBeUndefined();
      expect(await findDeviceCredential('stranger', 'wss://portal.test/ws')).toBeUndefined();
      expect((await loadDeviceSignIn(AGENT_ID, PORTAL))?.signIn.bindingId).toBe(BINDING);
      // The fallback file is owner-only, in an owner-only directory.
      const secretsDir = path.join(home, '.webagents', 'secrets');
      for (const name of fs.readdirSync(secretsDir)) {
        if (fs.statSync(path.join(secretsDir, name)).isFile()) expect(fs.statSync(path.join(secretsDir, name)).mode & 0o077).toBe(0);
      }
      expect(fs.statSync(secretsDir).mode & 0o077).toBe(0);
    } finally {
      fs.rmSync(home, { recursive: true, force: true });
    }
  });
});

describe('the retired key exchange', () => {
  const respond = (status: number, body: unknown): typeof fetch =>
    (async () => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })) as unknown as typeof fetch;

  it('shows the portal sentence for 403 key_exchange_retired', async () => {
    const result = await validateToken(
      PORTAL,
      'rok_key',
      respond(403, { error: 'key_exchange_retired', error_description: 'API keys are no longer exchanged here. Run `robutler login`,\u001b[31m or `robutler agent login <agent>`.' }),
    );
    expect(result).toEqual({ ok: false, retired: true, reason: 'API keys are no longer exchanged here. Run `robutler login`, or `robutler agent login <agent>`.' });
  });

  it('leaves every other refusal as it was', async () => {
    expect(await validateToken(PORTAL, 'rok_key', respond(403, { error: 'forbidden' }))).toEqual({ ok: false, reason: 'the portal rejected that key' });
    expect(await validateToken(PORTAL, 'rok_key', respond(401, {}))).toEqual({ ok: false, reason: 'the portal rejected that key' });
  });
});
