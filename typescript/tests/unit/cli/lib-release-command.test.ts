/**
 * `robutler lib push` and `robutler lib release` (src/cli/lib-release-command.ts), against a stand-in portal on a
 * local port. Pinned:
 *   - only a person's own sign-in; an API key, an agent's key and a release token are refused before any request;
 *   - `push` is one dry-run request and writes nothing;
 *   - `release` previews first, then sends exactly the commit it printed; a different `--expect-commit` stops it;
 *   - a refusal prints the portal's code and message (cleaned) and the peers it names, with the exit codes of `app`;
 *   - a portal without the route is told apart from a library the portal does not have.
 */
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest';
import { createServer, type IncomingMessage, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';

import { runLibRelease, type LibReleaseInput } from '../../../src/cli/lib-release-command';

const SHA = 'a'.repeat(40);
const ROOT = 'c'.repeat(64);

function jwt(payload: Record<string, unknown>): string {
  const part = (v: unknown) => Buffer.from(JSON.stringify(v)).toString('base64url');
  return `${part({ alg: 'RS256' })}.${part(payload)}.c2ln`;
}
const PERSON = jwt({ sub: 'u1', scopes: ['agents:own'] });

interface Seen {
  method: string;
  url: string;
  body: unknown;
}

let server: Server;
let baseUrl = '';
const seen: Seen[] = [];
let routes: Record<string, (req: Seen) => { status: number; body?: unknown; raw?: string }> = {};

beforeAll(async () => {
  server = createServer((req: IncomingMessage, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8');
      const record: Seen = { method: req.method ?? '', url: req.url ?? '', body: raw ? JSON.parse(raw) : undefined };
      seen.push(record);
      const handler = routes[`${record.method} ${record.url}`];
      const answer = handler ? handler(record) : { status: 404, raw: '<html>not found</html>' };
      res.writeHead(answer.status, { 'content-type': answer.raw ? 'text/html' : 'application/json' });
      res.end(answer.raw ?? JSON.stringify(answer.body ?? {}));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  baseUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});
afterAll(async () => {
  await new Promise((resolve) => server.close(resolve));
});
afterEach(() => {
  seen.length = 0;
  routes = {};
});

const ROUTE = 'POST /api/libraries/shared/release';
const me = () => ({ status: 200, body: { user: { username: 'ada', accountType: 'human' } } });
const preview = (over: Record<string, unknown> = {}) => ({
  status: 200,
  body: { ok: true, outcome: 'preview', library: 'shared', repo: 'robutlerai/app-shared', ref: 'v1.2.0', sha: SHA, root: ROOT, files: 186, bytes: 6815744, peers: [{ pin: 'npm:yjs@13.6.30', served: true }], action: 'would-release', previous: 'e'.repeat(64), ...over },
});

async function run(input: Partial<LibReleaseInput> & Pick<LibReleaseInput, 'command'>, token: string | null = PERSON) {
  const out: string[] = [];
  const err: string[] = [];
  const code = await runLibRelease({ name: 'shared', ref: 'v1.2.0', ...input }, { baseUrl, token, out: (l) => out.push(l), err: (l) => err.push(l) });
  return { code, out, err, all: [...out, ...err].join('\n') };
}

describe('who', () => {
  it.each([
    ['an API key', 'rok_0123456789abcdef'],
    ["an agent's key", jwt({ sub: 'u1', agent_id: 'x', scopes: ['read'] })],
    ['a release token', jwt({ sub: 'u1', scopes: ['apps:release'] })],
  ])('refuses %s before any request', async (_what, token) => {
    const r = await run({ command: 'release' }, token);
    expect(r.code).toBe(1);
    expect(r.err[0]).toContain('Only a person');
    expect(seen).toHaveLength(0);
  });

  it('refuses with no sign-in at all', async () => {
    const r = await run({ command: 'push' }, null);
    expect(r.code).toBe(1);
    expect(r.err.join('\n')).toContain('robutler login');
    expect(seen).toHaveLength(0);
  });
});

describe('lib push', () => {
  it('is one dry-run request and prints what the tag holds', async () => {
    routes['GET /api/users/me'] = me;
    routes[ROUTE] = () => preview();
    const r = await run({ command: 'push' });
    expect(r.code).toBe(0);
    expect(seen.map((s) => s.body)).toEqual([undefined, { ref: 'v1.2.0', dryRun: true }]);
    expect(r.out.join('\n')).toContain(`commit:   ${SHA}`);
    expect(r.out.join('\n')).toContain('peer:     npm:yjs@13.6.30  served');
    expect(r.out.at(-1)).toBe('Nothing was written. `robutler lib release` releases it.');
  });

  it('--json gives one document', async () => {
    routes['GET /api/users/me'] = me;
    routes[ROUTE] = () => preview({ action: 'unchanged' });
    const r = await run({ command: 'push', json: true });
    expect(JSON.parse(r.out.join('\n'))).toMatchObject({ ok: true, data: { outcome: 'preview', wouldWrite: false, sha: SHA, root: ROOT } });
  });
});

describe('lib release', () => {
  it('previews, then sends exactly the commit it printed', async () => {
    routes['GET /api/users/me'] = me;
    routes[ROUTE] = (req) => ((req.body as { dryRun?: boolean }).dryRun ? preview() : { status: 200, body: { ok: true, outcome: 'released', release: 'release/4', sha: SHA } });
    const r = await run({ command: 'release', expectCommit: SHA });
    expect(r.code).toBe(0);
    expect(seen.map((s) => s.body)).toEqual([undefined, { ref: 'v1.2.0', sha: SHA, dryRun: true }, { ref: 'v1.2.0', sha: SHA }]);
    expect(r.out.at(-1)).toBe('Released as release/4.');
  });

  it('stops when the tag is at another commit than --expect-commit, and on --dry-run', async () => {
    routes['GET /api/users/me'] = me;
    routes[ROUTE] = () => preview({ sha: 'b'.repeat(40) });
    const r = await run({ command: 'release', expectCommit: SHA });
    expect(r.code).toBe(1);
    expect(r.err[0]).toContain('Nothing was released');
    routes[ROUTE] = () => preview();
    const dry = await run({ command: 'release', dryRun: true });
    expect(dry.code).toBe(0);
    expect(seen.filter((s) => s.url.startsWith('/api/libraries/') && !(s.body as { dryRun?: boolean }).dryRun)).toHaveLength(0);
  });

  it('a refusal prints the portal\'s code and message, cleaned, and the peers it names', async () => {
    routes['GET /api/users/me'] = me;
    routes[ROUTE] = () => ({ status: 409, body: { ok: false, error: { code: 'peer_not_served', message: 'Peers not served\u001b[2J' }, missing: ['npm:yjs@13.6.31'] } });
    const r = await run({ command: 'release' });
    expect(r.code).toBe(1);
    expect(r.err).toEqual(['Peers not served', '  not served: npm:yjs@13.6.31']);
    const j = await run({ command: 'release', json: true });
    expect(JSON.parse(j.out.join('\n'))).toMatchObject({ ok: false, error: { code: 'peer_not_served', missing: ['npm:yjs@13.6.31'] } });
  });

  it('a portal without the route is told apart from a library it does not have', async () => {
    routes['GET /api/users/me'] = me;
    const none = await run({ command: 'push' });
    expect(none.code).toBe(1);
    expect(none.err[0]).toContain('does not offer releasing a library');
    routes[ROUTE] = () => ({ status: 404, body: { ok: false, error: { code: 'library_not_found', message: 'No such library.' } } });
    const missing = await run({ command: 'push', json: true });
    expect(JSON.parse(missing.out.join('\n')).error.code).toBe('library_not_found');
  });
});

describe('arguments', () => {
  it('a bad name, a missing or malformed tag and a short commit are usage errors (exit 2) with no request', async () => {
    expect((await run({ command: 'push', name: 'Shared' })).code).toBe(2);
    expect((await run({ command: 'push', ref: undefined })).code).toBe(2);
    expect((await run({ command: 'push', ref: 'main' })).code).toBe(2);
    expect((await run({ command: 'release', expectCommit: 'abc' })).code).toBe(2);
    expect((await run({ command: 'push', expectCommit: SHA })).code).toBe(2);
    expect(seen).toHaveLength(0);
  });
});
