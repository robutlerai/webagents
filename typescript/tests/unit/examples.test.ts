/**
 * The examples cannot rot: the three minimal examples are EXECUTED here
 * against a stub portal (loopback only, no model call, no key), and the doc
 * snippets are asserted to be generated from these exact files.
 *
 * These now run the examples' OWN top-level code — `await serve(agent, ...)`
 * really binds a socket on port 0 — rather than reaching for a test-only
 * builder. There is no wrapper left to reach for: what the example does is
 * what the test drives.
 *
 * The examples import from 'webagents' (the documented specifier); vi.mock
 * aliases it onto src/ so the example modules load identically under the
 * SDK's own vitest config and the monorepo's.
 */

import { describe, it, expect, vi, afterAll } from 'vitest';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { createServer } from 'node:http';
import { createPublicKey, verify as cryptoVerify } from 'node:crypto';
import { WebSocketServer, type WebSocket as WsSocket } from 'ws';
import { tempDirs } from '../helpers/cli';

// Every folder a test here makes is removed after the file (tests/helpers/cli.ts).
const tempDir = tempDirs();

vi.mock('webagents', async () => await import('../../src/index'));

const HERE = path.dirname(fileURLToPath(import.meta.url));
const EXAMPLES = path.resolve(HERE, '../../examples');
const DOCS = path.resolve(HERE, '../../../docs');
const REPO = path.resolve(HERE, '../../..');

// Examples bind a real socket; port 0 keeps that to an ephemeral port. The
// key must not land in the developer's home directory either.
process.env.PORT = '0';
process.env.WEBAGENTS_KEYS_DIR = tempDir('webagents-example-keys-');
process.env.OPENAI_API_KEY ??= 'test-key-not-used';
// The agent card's `url` is the address the agent publishes for itself, and an
// agent behind a proxy/tunnel is NOT reachable at the host a request happened
// to arrive on. Set before the import: the example reads the environment at
// module scope.
const PUBLIC_URL = 'https://agent.example.com';
process.env.WEBAGENTS_PUBLIC_URL = PUBLIC_URL;

function fakeAgentToken(withBinding = true): string {
  const seg = (obj: Record<string, unknown>) =>
    Buffer.from(JSON.stringify(obj)).toString('base64url');
  const payload: Record<string, unknown> = { sub: 'owner-1' };
  if (withBinding) payload.agent_id = 'agent-1';
  return `${seg({ alg: 'none' })}.${seg(payload)}.x`;
}

interface StubPortal {
  port: number;
  frames: Array<Record<string, unknown>>;
  waitFor(type: string, timeoutMs?: number): Promise<Record<string, unknown>>;
  /** Push a turn on demand, so a test can stub the agent's run first. */
  pushTurn(): void;
  close(): Promise<void>;
}

/**
 * A loopback `/ws` speaking the platform's REAL frames. Note what it does
 * with ids: the session it ACKs is `sess_1`, but the turn it later pushes
 * carries a PER-REQUEST `req_...` id the SDK has never seen, plus the frame's
 * own `agent` field — the fallback the bridge must not lose.
 */
async function startStubPortal(): Promise<StubPortal> {
  const wss = new WebSocketServer({ port: 0 });
  await new Promise<void>((resolve) => wss.on('listening', () => resolve()));

  const frames: Array<Record<string, unknown>> = [];
  const waiters: Array<{ type: string; resolve: (f: Record<string, unknown>) => void }> = [];
  let live: WsSocket | null = null;
  let agentName = 'mini';

  wss.on('connection', (socket: WsSocket) => {
    live = socket;
    socket.on('message', (raw) => {
      const frame = JSON.parse(String(raw)) as Record<string, unknown>;
      frames.push(frame);
      for (let i = waiters.length - 1; i >= 0; i -= 1) {
        if (waiters[i].type === frame.type) waiters.splice(i, 1)[0].resolve(frame);
      }
      if (frame.type === 'session.create') {
        agentName = (frame.session as { agent: string }).agent;
        socket.send(
          JSON.stringify({
            type: 'session.created',
            session_id: 'sess_1',
            session: { agent: agentName },
          }),
        );
      }
    });
  });

  return {
    port: (wss.address() as { port: number }).port,
    frames,
    pushTurn() {
      live?.send(
        JSON.stringify({
          type: 'input.text',
          session_id: 'req_stub_1',
          agent: agentName,
          text: 'Hi',
          messages: [
            { role: 'user', content: 'earlier turn' },
            { role: 'assistant', content: 'earlier answer' },
            { role: 'user', content: 'Hi' },
          ],
          payment_token: 'pt_test',
        }),
      );
    },
    waitFor(type, timeoutMs = 8000) {
      const existing = frames.find((f) => f.type === type);
      if (existing) return Promise.resolve(existing);
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error(`timeout waiting for ${type}`)), timeoutMs);
        waiters.push({
          type,
          resolve: (f) => {
            clearTimeout(timer);
            resolve(f);
          },
        });
      });
    },
    close: () =>
      new Promise<void>((resolve) => {
        for (const client of wss.clients) client.terminate();
        wss.close(() => resolve());
      }),
  };
}

const closers: Array<() => Promise<void>> = [];
afterAll(async () => {
  for (const close of closers) await close().catch(() => {});
});

describe('own-url-minimal example', () => {
  it('really listens, and serves completions plus a registration-complete card', async () => {
    const example = await import('../../examples/own-url-minimal.ts');
    closers.push(() => example.server.close());

    (example.agent as unknown as { runStreaming: unknown }).runStreaming = async function* () {
      yield { type: 'delta', delta: 'ok' };
    };

    const base = `http://127.0.0.1:${example.server.port}`;
    expect(example.server.port).toBeGreaterThan(0);

    // The card lives under the agent prefix ONLY and names itself there
    // (`client_id`, `url`, `jwks_uri`: W2 design section 3.3, 2026-09-17).
    // The origin copy went with the origin-level fallback the platform
    // deleted (S-015); it could not self-name for a prefixed agent. `serve()`
    // alone must satisfy this: there is no wrapper left to add it.
    const agentUrl = `${PUBLIC_URL}/agents/mini`;
    const res = await fetch(`${base}/agents/mini/.well-known/agent.json`);
    expect(res.status).toBe(200);
    const card = (await res.json()) as Record<string, unknown>;
    expect(card.name).toBe('mini');
    // The card must publish the CONFIGURED public URL plus the mount, not
    // the host the request came in on. This assertion used to be absent, and
    // the card really did say `http://127.0.0.1:<ephemeral>/agents/mini`
    // while WEBAGENTS_PUBLIC_URL was set: registration would have pinned an
    // address nothing outside this process could dial.
    expect(card.url).toBe(agentUrl);
    expect(card.url).not.toContain('127.0.0.1');
    expect(card.client_id).toBe(`${agentUrl}/.well-known/agent.json`);
    expect(card.jwks_uri).toBe(`${agentUrl}/.well-known/jwks.json`);
    expect(example.server.identity.issuer).toBe(agentUrl);
    // The bearer-era PEM is gone from the card; the key set is the key source.
    expect('publicKey' in card).toBe(false);
    expect('metadata' in card).toBe(false);
    expect((await fetch(`${base}/.well-known/agent.json`)).status).toBe(404);

    for (const p of ['/agents/mini/.well-known/jwks.json', '/.well-known/jwks.json']) {
      const jwks = await fetch(`${base}${p}`);
      expect(jwks.status, p).toBe(200);
      const { keys } = (await jwks.json()) as { keys: Array<{ kid: string; alg?: string }> };
      expect(keys.length, p).toBeGreaterThan(0);
      expect(keys[0].kid, p).toBe(example.server.identity.kid);
      expect(keys[0].alg, p).toBeUndefined();
    }

    // The endpoint the platform dials. It runs the model on the owner's
    // credit, so an unauthenticated call is refused — this assertion used to
    // pin the opposite (200 with no Authorization at all), which made every
    // served port an open billable endpoint.
    const anonymous = await fetch(`${base}/agents/mini/chat/completions`, {
      method: 'POST',
      body: JSON.stringify({ messages: [{ role: 'user', content: 'Hi' }], stream: true }),
      headers: { 'content-type': 'application/json' },
    });
    expect(anonymous.status).toBe(401);

    const completions = await fetch(`${base}/agents/mini/chat/completions`, {
      method: 'POST',
      body: JSON.stringify({ messages: [{ role: 'user', content: 'Hi' }], stream: true }),
      headers: { 'content-type': 'application/json', authorization: 'Bearer test-token' },
    });
    expect(completions.status).toBe(200);
    expect(await completions.text()).toContain('ok');
  }, 20000);
});

describe('the agent card publishes the configured public URL', () => {
  /**
   * Separate from the example above on purpose: that one proves the ENV
   * fallback, this one proves `serve({ publicUrl })` actually reaches the
   * card builder. `serve()` used `publicUrl` only as the identity issuer and
   * never threaded it into `createFetchHandler`, so the card was built from
   * the REQUEST HOST — the one address an agent behind a proxy or in a
   * container is guaranteed NOT to be reachable at.
   */
  it('prefers serve({ publicUrl }) over the environment and over the request host', async () => {
    const { BaseAgent, serve } = await import('../../src/index');
    const previous = process.env.WEBAGENTS_PUBLIC_URL;
    process.env.WEBAGENTS_PUBLIC_URL = 'https://from-the-environment.example';
    try {
      const agent = new BaseAgent({ name: 'card', instructions: 'You are helpful.' });
      const server = await serve(agent, {
        port: 0,
        basePath: '/agents/card',
        publicUrl: 'https://configured.example.com/',
      });
      closers.push(() => server.close());

      const res = await fetch(`http://127.0.0.1:${server.port}/agents/card/.well-known/agent.json`);
      const card = (await res.json()) as { url?: string; client_id?: string };
      // Explicit config wins, with the trailing slash normalised away, and
      // the mount appended: the card names the agent URL, which is also the
      // identity's issuer (one URL, W2 design section 3.1, 2026-09-17).
      expect(card.url).toBe('https://configured.example.com/agents/card');
      expect(card.client_id).toBe('https://configured.example.com/agents/card/.well-known/agent.json');
      expect(server.identity.issuer).toBe('https://configured.example.com/agents/card');
    } finally {
      process.env.WEBAGENTS_PUBLIC_URL = previous;
    }
  }, 20000);

  /**
   * The last tier, and the one the two SDKs used to disagree about: TS
   * answered the REQUEST ORIGIN (`http://10.0.0.9:7777/agents/card`) where
   * Python answered a relative `/{agent_name}`. They now agree on relative.
   *
   * The request origin comes from the Host header, so behind a proxy, a
   * tunnel or a container it is a wrong address published as fact, exactly
   * the failure `publicUrl` exists to prevent, reintroduced by the fallback.
   * A relative reference resolves against whatever origin the consumer
   * actually fetched the card from, which is by construction reachable.
   *
   * Since 2026-09-17 the platform DOES read `card.url`: it must equal the
   * principal a signed request names, or registration refuses the card as
   * `card_not_self_naming`. That only ever applies to an agent that signs,
   * which needs an absolute https URL anyway; this tier is for an agent that
   * has not been given one, and a relative reference is the honest answer.
   */
  it('falls back to a RELATIVE basePath when nothing is configured, like Python', async () => {
    const { BaseAgent } = await import('../../src/index');
    const { createFetchHandler } = await import('../../src/server/handler');
    const previous = process.env.WEBAGENTS_PUBLIC_URL;
    delete process.env.WEBAGENTS_PUBLIC_URL;
    try {
      const agent = new BaseAgent({ name: 'card', instructions: 'You are helpful.' });
      const handler = createFetchHandler(agent, { basePath: '/agents/card' });
      const res = await handler(new Request('http://10.0.0.9:7777/agents/card/.well-known/agent.json'));
      const card = (await res.json()) as { url?: string };
      expect(card.url).toBe('/agents/card');
      // The Host header must not leak into the published address at all.
      expect(card.url).not.toContain('10.0.0.9');

      // Resolving it the way any consumer would gets the right absolute URL,
      // from the origin it really reached the agent at.
      expect(new URL(card.url as string, 'https://proxy.example.com/.well-known/agent.json').toString())
        .toBe('https://proxy.example.com/agents/card');
    } finally {
      if (previous === undefined) delete process.env.WEBAGENTS_PUBLIC_URL;
      else process.env.WEBAGENTS_PUBLIC_URL = previous;
    }
  });

  /**
   * The whole precedence table, asserted as one thing so the two SDKs can be
   * compared line by line. The Python twin is
   * python/tests/server/test_card_url_resolution.py, which drives
   * `resolve_public_base_url` with the same cases and expects the same
   * answers for the BASE; Python's server then appends the agent's mount,
   * as `resolvePrincipal` appends `basePath` here, which is why every
   * absolute row below ends in `/card`.
   *
   * The whitespace rows are the ones that used to differ: TS trimmed a
   * whitespace-only configured value, Python published it verbatim. Note that
   * a whitespace-only `publicUrl` SUPPRESSES the environment variable rather
   * than falling through to it: an explicit (if useless) argument still beats
   * the environment, and both SDKs now agree on that too.
   */
  it('resolves the card url on the same precedence table as Python', async () => {
    const { BaseAgent } = await import('../../src/index');
    const { createFetchHandler } = await import('../../src/server/handler');
    const previous = process.env.WEBAGENTS_PUBLIC_URL;

    const cardUrl = async (publicUrl: string | undefined, env: string | undefined) => {
      if (env === undefined) delete process.env.WEBAGENTS_PUBLIC_URL;
      else process.env.WEBAGENTS_PUBLIC_URL = env;
      const agent = new BaseAgent({ name: 'card', instructions: 'You are helpful.' });
      const handler = createFetchHandler(agent, { basePath: '/card', ...(publicUrl === undefined ? {} : { publicUrl }) });
      const res = await handler(new Request('http://10.0.0.9:7777/card/.well-known/agent.json'));
      return ((await res.json()) as { url?: string }).url;
    };

    try {
      // configured, env, expected
      const table: Array<[string | undefined, string | undefined, string]> = [
        ['https://configured.example', 'https://env.example', 'https://configured.example/card'],
        ['https://configured.example/', undefined, 'https://configured.example/card'],
        ['https://configured.example///', undefined, 'https://configured.example/card'],
        [undefined, 'https://env.example/', 'https://env.example/card'],
        [undefined, undefined, '/card'],
        ['', 'https://env.example', 'https://env.example/card'],
        // Whitespace-only: trimmed to nothing, and it does NOT fall through
        // to the environment.
        ['   ', 'https://env.example', '/card'],
        ['   ', undefined, '/card'],
        [undefined, '   ', '/card'],
      ];
      for (const [configured, env, expected] of table) {
        expect(await cardUrl(configured, env), JSON.stringify([configured, env])).toBe(expected);
      }
    } finally {
      if (previous === undefined) delete process.env.WEBAGENTS_PUBLIC_URL;
      else process.env.WEBAGENTS_PUBLIC_URL = previous;
    }
  });
});

describe('portal-connect-minimal example', () => {
  it('serves a full turn over the bridge that serve() opened', async () => {
    const portal = await startStubPortal();
    closers.push(() => portal.close());

    // Set BEFORE the import: the example's skill reads the environment at
    // construction, which is the whole point of it having no wrapper.
    process.env.WEBAGENTS_PORTAL_URL = `ws://127.0.0.1:${portal.port}/ws`;
    process.env.WEBAGENTS_AGENT_TOKEN = fakeAgentToken();

    const seen: unknown[][] = [];
    const example = await import('../../examples/portal-connect-minimal.ts');
    closers.push(() => example.server.close());
    (example.agent as unknown as { runStreaming: unknown }).runStreaming = async function* (
      messages: unknown[],
    ) {
      seen.push(messages);
      yield { choices: [{ delta: { content: 'hello from mini' } }] };
    };

    const created = await portal.waitFor('session.create');
    expect((created.session as { agent: string }).agent).toBe('mini');
    expect((created.session as { token: string }).token).toBe(process.env.WEBAGENTS_AGENT_TOKEN);

    portal.pushTurn();
    const delta = await portal.waitFor('response.delta');
    expect((delta.delta as { text: string }).text).toBe('hello from mini');
    const done = await portal.waitFor('response.done');
    // The PER-REQUEST id, resolved through the frame's `agent` field.
    expect(done.session_id).toBe('req_stub_1');

    // Full history reaches the run — not a synthesized single turn.
    expect(seen[0]).toHaveLength(3);
  }, 20000);
});

describe('portal-connect-socket-only example', () => {
  it('opens the bridge with no HTTP server at all', async () => {
    const portal = await startStubPortal();
    closers.push(() => portal.close());

    process.env.WEBAGENTS_PORTAL_URL = `ws://127.0.0.1:${portal.port}/ws`;
    process.env.WEBAGENTS_AGENT_TOKEN = fakeAgentToken();

    const seen: unknown[][] = [];
    const example = await import('../../examples/portal-connect-socket-only.ts');
    closers.push(() => example.portal.stop());
    (example.agent as unknown as { runStreaming: unknown }).runStreaming = async function* (
      messages: unknown[],
    ) {
      seen.push(messages);
      yield { choices: [{ delta: { content: 'hello from mini' } }] };
    };

    // `main()` never resolves by design; start it and let it run.
    void example.main();

    await portal.waitFor('session.create');
    portal.pushTurn();
    const delta = await portal.waitFor('response.delta');
    expect((delta.delta as { text: string }).text).toBe('hello from mini');
    await portal.waitFor('response.done');
    expect(seen[0]).toHaveLength(3);
  }, 20000);
});

describe('the credential guard lives on the skill, not on a wrapper', () => {
  it('refuses an owner key with no agent binding, at start', async () => {
    const { checkAgentToken, PortalCredentialError } = await import('../../src/portal/connect');
    expect(() => checkAgentToken(fakeAgentToken(false))).toThrow(PortalCredentialError);
    expect(() => checkAgentToken(fakeAgentToken(false))).toThrow(/api-key/);
    expect(() => checkAgentToken(undefined)).toThrow(PortalCredentialError);
    expect(() => checkAgentToken(fakeAgentToken(true))).not.toThrow();
  });

  it('PortalConnectSkill.start() refuses before opening a socket', async () => {
    const { PortalConnectSkill } = await import(
      '../../src/skills/transport/portal-connect/skill'
    );
    const { PortalCredentialError } = await import('../../src/portal/connect');
    const skill = new PortalConnectSkill({
      portalUrl: 'ws://127.0.0.1:1/ws',
      token: fakeAgentToken(false),
    });
    skill.setAgent({ name: 'mini' } as never);
    await expect(skill.start()).rejects.toBeInstanceOf(PortalCredentialError);
    expect(skill.isStarted).toBe(false);
  });
});

/**
 * The registering example, driven against a stub platform.
 *
 * The assertion that earns its keep is the SIGNATURE. Since 2026-09-17 (ADR
 * 0038 step 5) the platform verifies the registering request by the four
 * headers it carries (W2 design section 2.1): `Signature-Agent` must name
 * the key set under the agent URL the card names, `Signature-Input` must
 * cover the method, the PLATFORM's authority, the path, the query, the body
 * digest and that member, and `Signature` must verify under the key the
 * served key set lists by `keyid`. The stub platform here checks every one
 * of them the way the real verifier does, so a regression in what the SDK
 * sends (a card naming a different URL, a key set that does not list the
 * signing key, a bearer creeping back) cannot pass.
 */
describe('own-url-register example', () => {
  it('signs a request the platform can verify, and reports the identity it minted', async () => {
    const seen: Array<{ url: string; headers: Record<string, string | undefined> }> = [];
    const stub = createServer((req, res) => {
      const h = (name: string) => {
        const v = req.headers[name];
        return Array.isArray(v) ? v.join(', ') : v;
      };
      seen.push({
        url: req.url ?? '',
        headers: {
          authorization: h('authorization'),
          host: h('host'),
          'signature-agent': h('signature-agent'),
          'signature-input': h('signature-input'),
          signature: h('signature'),
          'content-digest': h('content-digest'),
        },
      });
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(
        JSON.stringify({
          access_token: 'platform-token',
          user_id: 'user-42',
          username: 'com.example.agent',
        }),
      );
    });
    await new Promise<void>((resolve) => stub.listen(0, '127.0.0.1', () => resolve()));
    const stubPort = (stub.address() as { port: number }).port;
    const platformUrl = `http://127.0.0.1:${stubPort}`;
    process.env.ROBUTLER_API_URL = platformUrl;

    try {
      const example = await import('../../examples/own-url-register.ts');
      closers.push(() => example.server.close());

      expect(example.registration.ok, example.registration.error).toBe(true);
      expect(example.registration.username).toBe('com.example.agent');
      expect(example.registration.userId).toBe('user-42');
      // The platform bearer comes back on the same response. It is what
      // WEBAGENTS_AGENT_TOKEN wants, so an agent that registers has already
      // been handed the credential its heartbeat was missing.
      expect(example.registration.accessToken).toBe('platform-token');

      // Registration is implicit in verification, so it rides an ordinary
      // authenticated call. There is no register endpoint: the real one
      // answers 410.
      // (The 60s presence heartbeat also lands on this stub, so select the
      // registering call rather than assuming it is the only one.)
      const registering = seen.filter((r) => r.url === '/api/auth/cli/token');
      expect(registering).toHaveLength(1);
      const { headers } = registering[0];

      // No bearer: the signature IS the credential.
      expect(headers.authorization).toBeUndefined();

      // The agent URL is `publicUrl + basePath`, one URL, and every header
      // derives from it. (The bearer era split it into `iss` and an
      // `agent_path` claim the platform recomposed; that is gone.)
      const agentUrl = `${PUBLIC_URL}/agents/selfreg`;
      expect(example.server.identity.issuer).toBe(agentUrl);
      expect(headers['signature-agent']).toBe(`sig1="${agentUrl}/.well-known/jwks.json";type=jwks_uri`);
      expect(headers['content-digest']).toBe('sha-256=:RBNvo1WzZ4oRRq0W9+hknpT7T8If536DEMBg9hyq/4o=:');
      expect(headers['signature-input']).toMatch(
        /^sig1=\("@method" "@authority" "@path" "@query" "content-digest" "signature-agent";key="sig1"\);created=\d+;expires=\d+;keyid="[A-Za-z0-9_-]{43}";alg="ed25519";nonce="[A-Za-z0-9+/]{86}==";tag="web-bot-auth"$/,
      );
      const input = headers['signature-input']!;
      const keyid = /keyid="([^"]+)"/.exec(input)![1];
      expect(keyid).toBe(example.server.identity.kid);
      const created = Number(/created=(\d+)/.exec(input)![1]);
      const expires = Number(/expires=(\d+)/.exec(input)![1]);
      expect(expires - created).toBe(60);

      // The stub "verifies": rebuild the RFC 9421 base from ITS view of the
      // request, the way the platform does, and check the signature under the
      // key the SERVED key set lists for `keyid`.
      const base = `http://127.0.0.1:${example.server.port}`;
      const jwks = await fetch(`${base}/agents/selfreg/.well-known/jwks.json`);
      expect(jwks.status).toBe(200);
      const { keys } = (await jwks.json()) as { keys: Array<{ kid: string; x: string; alg?: string }> };
      const key = keys.find((k) => k.kid === keyid);
      expect(key).toBeDefined();
      expect(key!.alg).toBeUndefined();
      expect(headers.host).toBe(`127.0.0.1:${stubPort}`);
      const signatureBase = [
        '"@method": POST',
        `"@authority": ${headers.host}`,
        '"@path": /api/auth/cli/token',
        '"@query": ?',
        `"content-digest": ${headers['content-digest']}`,
        `"signature-agent";key="sig1": "${agentUrl}/.well-known/jwks.json";type=jwks_uri`,
        `"@signature-params": ${input.slice('sig1='.length)}`,
      ].join('\n');
      const signature = /^sig1=:([A-Za-z0-9+/=]+):$/.exec(headers.signature!)![1];
      const publicKey = createPublicKey({ key: { kty: 'OKP', crv: 'Ed25519', x: key!.x }, format: 'jwk' });
      expect(
        cryptoVerify(null, Buffer.from(signatureBase, 'ascii'), publicKey, Buffer.from(signature, 'base64')),
      ).toBe(true);

      // And the card the platform would read names itself at exactly the URL
      // the signature points to, and carries no PEM.
      const card = await fetch(`${base}/agents/selfreg/.well-known/agent.json`);
      expect(card.status).toBe(200);
      const body = (await card.json()) as Record<string, unknown>;
      expect(body.client_id).toBe(`${agentUrl}/.well-known/agent.json`);
      expect(body.url).toBe(agentUrl);
      expect(body.jwks_uri).toBe(`${agentUrl}/.well-known/jwks.json`);
      expect('publicKey' in body).toBe(false);
      expect('metadata' in body).toBe(false);
      // The origin-level copy went with the fallback it served (S-015).
      expect((await fetch(`${base}/.well-known/agent.json`)).status).toBe(404);
    } finally {
      delete process.env.ROBUTLER_API_URL;
      await new Promise<void>((resolve) => stub.close(() => resolve()));
    }
  }, 20000);

  it('says what is missing rather than dialling nothing', async () => {
    const { registerWithPlatform } = await import('../../src/server/registration');
    const identity = { issuer: PUBLIC_URL, getHeldKeys: () => [] };

    const noPlatform = await registerWithPlatform(identity, {});
    expect(noPlatform.ok).toBe(false);
    expect(noPlatform.error).toContain('ROBUTLER_API_URL');

    // `serve()` falls back to http://localhost:<port> when
    // WEBAGENTS_PUBLIC_URL is unset, and the platform refuses `localhost` by
    // name before it resolves anything. Refusing here names the cause; the
    // platform's answer would be a bare 401.
    const loopback = await registerWithPlatform(
      { issuer: 'http://localhost:8000', getHeldKeys: () => [] },
      { platformUrl: 'https://platform.example.com' },
    );
    expect(loopback.ok).toBe(false);
    expect(loopback.error).toContain('WEBAGENTS_PUBLIC_URL');

    // A plaintext agent URL is refused too (operator decision 2), and the
    // sentence names the switch the platform's local overlay sets.
    const plaintext = await registerWithPlatform(
      { issuer: 'http://agent.example.com/agents/x', getHeldKeys: () => [] },
      { platformUrl: 'https://platform.example.com' },
    );
    expect(plaintext.ok).toBe(false);
    expect(plaintext.error).toContain('ROBUTLER_AGENT_URL_ALLOW_PRIVATE');
  });
});

describe('doc snippets are generated from these files', () => {
  function codeAfterHeader(file: string): string {
    const text = readFileSync(path.join(EXAMPLES, file), 'utf8');
    const m = text.match(/^\s*\/\*\*[\s\S]*?\*\/\s*\n/);
    return (m ? text.slice(m[0].length) : text).trim();
  }

  it('portal-connect.md carries the example files verbatim', () => {
    const doc = readFileSync(path.join(DOCS, 'skills/platform/portal-connect.md'), 'utf8');
    expect(doc).toContain(codeAfterHeader('portal-connect-minimal.ts'));
  });

  it('quickstart.md carries the own-url example verbatim', () => {
    const doc = readFileSync(path.join(DOCS, 'quickstart.md'), 'utf8');
    expect(doc).toContain(codeAfterHeader('own-url-minimal.ts'));
  });

  it('self-registration.md carries the registering example verbatim', () => {
    const doc = readFileSync(path.join(DOCS, 'guides/self-registration.md'), 'utf8');
    expect(doc).toContain(codeAfterHeader('own-url-register.ts'));
  });

  /**
   * The predecessor of this check read two files and looked for two exact
   * import strings. That is not a guard: it missed `.mdx`, every call shape,
   * every `webagents.portal` reference, and — because it never looked at
   * shipped source — a runtime `console.warn` in src/portal/connect.ts and a
   * stale comment in src/index.ts that both named the deleted API.
   *
   * The scan now covers docs (`.md` AND `.mdx`), `python/webagents/**`,
   * `typescript/src/**` and both examples trees. Patterns and the
   * exact-line allowlist for deliberate narrative live in
   * `scripts/removed-api-guard.json`, shared with the Python half
   * (python/tests/docs/test_doc_examples.py).
   */
  it('nothing shipped still names the deleted connect()/host() wrappers', () => {
    const config = JSON.parse(readFileSync(path.join(REPO, 'scripts/removed-api-guard.json'), 'utf8')) as {
      patterns: string[];
      roots: Array<{ dir: string; ext: string[] }>;
      files?: string[];
      allowlist: Record<string, string[]>;
    };
    const patterns = config.patterns.map((p) => new RegExp(p));

    const walk = (dir: string, exts: string[], out: string[]): string[] => {
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) walk(full, exts, out);
        else if (exts.includes(path.extname(entry.name))) out.push(full);
      }
      return out;
    };

    const scanned: string[] = [];
    for (const root of config.roots) {
      scanned.push(...walk(path.join(REPO, root.dir), root.ext, []).sort());
    }
    // Individually named files: the package READMEs and the other top-level
    // markdown cannot be expressed as roots (walking `python/` would descend
    // into .venv, walking the repo root into node_modules).
    for (const name of config.files ?? []) {
      scanned.push(path.join(REPO, name));
    }

    const offenders: string[] = [];
    for (const file of scanned) {
      const rel = path.relative(REPO, file).split(path.sep).join('/');
      const exempt = config.allowlist[rel] ?? [];
      readFileSync(file, 'utf8')
        .split('\n')
        .forEach((line, i) => {
          const stripped = line.trim();
          if (exempt.includes(stripped)) return;
          if (patterns.some((p) => p.test(line))) offenders.push(`${rel}:${i + 1}: ${stripped}`);
        });
    }
    expect(offenders, 'stale references to the deleted connect()/host() API').toEqual([]);
  });

  it('the guard actually fires — a planted call shape is caught', () => {
    const config = JSON.parse(readFileSync(path.join(REPO, 'scripts/removed-api-guard.json'), 'utf8')) as {
      patterns: string[];
    };
    const patterns = config.patterns.map((p) => new RegExp(p));
    for (const planted of [
      'const s = await connect(agent);',
      'await host(agent, { port: 3000 });',
      'import webagents.portal',
      "import { BaseAgent, connect } from 'webagents';",
      '`webagents.host()` serves the card',
    ]) {
      expect(patterns.some((p) => p.test(planted)), planted).toBe(true);
    }
    // ...and does not fire on the shapes that merely look like it.
    for (const benign of [
      '  async connect(): Promise<void> {',
      '  def connect(',
      '    await ws.connect(url);',
      '    const h = req.headers.host();',
      // A path-qualified call is not the wrapper either: the Rust docs call std's TcpStream::connect.
      '    let mut link = std::net::TcpStream::connect("127.0.0.1:7100")?;',
    ]) {
      expect(patterns.some((p) => p.test(benign)), benign).toBe(false);
    }
  });

  /**
   * The guard's blind spots are the interesting part of it. Its roots
   * originally covered docs and shipped source only, leaving out the three
   * package READMEs — the most-read documents here, and the ones that ship
   * inside the npm and PyPI packages — CONTRIBUTING, RELEASE, CHANGELOG, and
   * BOTH test trees. A stale reference to the deleted wrapper, in a test
   * docstring, survived precisely because of that gap. Pin the coverage
   * rather than trusting the scan to have been pointed at the right places.
   */
  it('the guard looks where readers look', () => {
    const config = JSON.parse(readFileSync(path.join(REPO, 'scripts/removed-api-guard.json'), 'utf8')) as {
      roots: Array<{ dir: string; ext: string[] }>;
      files?: string[];
    };
    const covered = new Set([...config.roots.map((r) => r.dir), ...(config.files ?? [])]);
    for (const required of [
      'README.md',
      'python/README.md',
      'typescript/README.md',
      'CONTRIBUTING.md',
      'RELEASE.md',
      'CHANGELOG.md',
      'python/tests',
      'typescript/tests',
      'docs',
      'python/webagents',
      'typescript/src',
    ]) {
      expect(covered.has(required), `removed-api guard no longer covers ${required}`).toBe(true);
    }
    // A path that does not exist is a spelling that scans nothing.
    for (const root of config.roots) {
      expect(statSync(path.join(REPO, root.dir)).isDirectory(), root.dir).toBe(true);
    }
    for (const name of config.files ?? []) {
      expect(statSync(path.join(REPO, name)).isFile(), name).toBe(true);
    }
  });
});
