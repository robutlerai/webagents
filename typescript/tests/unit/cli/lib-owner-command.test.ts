/**
 * `robutler lib create|link|transfer` (src/cli/lib-owner-command.ts) and `robutler package release|link|transfer`
 * (src/cli/package-command.ts), against a stand-in portal on a local port. Pinned:
 *   - only a person's own sign-in; an API key, an agent's key and a release token are refused before any request;
 *   - `lib create` is one request with the name; `lib link` checks the repository and folder locally, asks the portal,
 *     and opens the address the portal answers (nothing else); `lib transfer` sends the username without its `@`;
 *   - a refusal prints the portal's code and message; a portal without the route is told apart;
 *   - `package` asks the portal what a name is, then runs the kind's own command: a library's through the library
 *     routes, an app's through `/api/apps/<id>/...` exactly as `robutler app` does; an app is never transferred here.
 */
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest';
import { createServer, type IncomingMessage, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';

import { runLibOwner, type LibOwnerInput } from '../../../src/cli/lib-owner-command';
import { runPackage } from '../../../src/cli/package-command';
import type { AppDeps } from '../../../src/cli/app-command';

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

const me = () => ({ status: 200, body: { user: { username: 'ada', accountType: 'human' } } });

async function lib(input: LibOwnerInput, token: string | null = PERSON) {
  const out: string[] = [];
  const err: string[] = [];
  const opened: string[] = [];
  const code = await runLibOwner(input, { baseUrl, token, out: (l) => out.push(l), err: (l) => err.push(l), openBrowser: (u) => opened.push(u) });
  return { code, out, err, opened, all: [...out, ...err].join('\n') };
}

function appDeps(out: string[], err: string[], opened: string[], token: string | null = PERSON): AppDeps {
  return {
    cwd: '/nonexistent-folder-for-tests', env: {}, baseUrl, token, out: (l) => out.push(l), err: (l) => err.push(l), openBrowser: (u) => opened.push(u),
    readSecret: async () => '', openDraft: async () => { throw new Error('no draft in this test'); },
  };
}
async function pkg(argv: string[], token: string | null = PERSON) {
  const out: string[] = [];
  const err: string[] = [];
  const opened: string[] = [];
  const code = await runPackage(argv, appDeps(out, err, opened, token));
  return { code, out, err, opened, all: [...out, ...err].join('\n') };
}

describe('lib create, link, transfer: who', () => {
  it.each([
    ['an API key', 'rok_0123456789abcdef'],
    ["an agent's key", jwt({ sub: 'u1', agent_id: 'x', scopes: ['read'] })],
    ['a release token', jwt({ sub: 'u1', scopes: ['apps:release'] })],
  ])('refuses %s before any request', async (_what, token) => {
    for (const input of [{ command: 'create', name: 'my-lib' }, { command: 'link', name: 'my-lib', repo: 'a/b' }, { command: 'transfer', name: 'my-lib', to: '@bob' }] as LibOwnerInput[]) {
      const r = await lib(input, token);
      expect(r.code).toBe(1);
      expect(r.err[0]).toContain('Only a person');
    }
    expect(seen).toHaveLength(0);
  });

  it('refuses wrong arguments before any request, with exit code 2', async () => {
    for (const input of [
      { command: 'create', name: 'My Lib' },
      { command: 'link', name: 'my-lib', repo: 'https://github.com/a/b' },
      { command: 'link', name: 'my-lib', repo: 'a/b', path: '../up' },
      { command: 'transfer', name: 'my-lib', to: 'not a user' },
    ] as LibOwnerInput[]) expect((await lib(input)).code).toBe(2);
    expect(seen).toHaveLength(0);
  });
});

describe('lib create, link, transfer', () => {
  it('create sends the name and says what comes next', async () => {
    routes['GET /api/users/me'] = me;
    routes['POST /api/libraries'] = () => ({ status: 201, body: { ok: true, library: 'my-lib', owner: 'ada', released: false } });
    const r = await lib({ command: 'create', name: 'my-lib' });
    expect(r.code).toBe(0);
    expect(seen.at(-1)).toMatchObject({ url: '/api/libraries', body: { name: 'my-lib' } });
    expect(r.out[0]).toBe('Created the library my-lib, owned by @ada. It has no release yet.');
  });

  it('link asks the portal and opens only the address it answers', async () => {
    routes['GET /api/users/me'] = me;
    routes['POST /api/libraries/my-lib/link'] = () => ({ status: 200, body: { ok: true, library: 'my-lib', repo: 'ada/my-lib', path: 'lib', url: `${baseUrl}/api/libraries/my-lib/link?repo=ada%2Fmy-lib&path=lib` } });
    const r = await lib({ command: 'link', name: 'my-lib', repo: 'ada/my-lib', path: './lib/' });
    expect(r.code).toBe(0);
    expect(seen.at(-1)?.body).toEqual({ repo: 'ada/my-lib', path: 'lib' });
    expect(r.opened).toEqual([`${baseUrl}/api/libraries/my-lib/link?repo=ada%2Fmy-lib&path=lib`]);
    routes['POST /api/libraries/my-lib/link'] = () => ({ status: 200, body: { ok: true, url: 'javascript:alert(1)' } });
    const bad = await lib({ command: 'link', name: 'my-lib', repo: 'ada/my-lib' });
    expect(bad.code).toBe(1);
    expect(bad.opened).toEqual([]);
  });

  it('transfer sends the username without its @ and says the link is to be redone', async () => {
    routes['GET /api/users/me'] = me;
    routes['POST /api/libraries/my-lib/transfer'] = () => ({ status: 200, body: { ok: true, library: 'my-lib', from: 'u1', to: 'bob', relinkRequired: true } });
    const r = await lib({ command: 'transfer', name: 'my-lib', to: '@bob', json: true });
    expect(seen.at(-1)?.body).toEqual({ to: 'bob' });
    expect(JSON.parse(r.out.join('\n'))).toEqual({ ok: true, data: { library: 'my-lib', to: 'bob', relinkRequired: true } });
  });

  it('a refusal prints the portal\'s code and message; a portal without the route is told apart', async () => {
    routes['GET /api/users/me'] = me;
    routes['POST /api/libraries'] = () => ({ status: 409, body: { ok: false, error: { code: 'name_taken', message: 'The library name "my-lib" is taken.' } } });
    const taken = await lib({ command: 'create', name: 'my-lib', json: true });
    expect(taken.code).toBe(1);
    expect(JSON.parse(taken.out.join('\n'))).toMatchObject({ ok: false, error: { code: 'name_taken' } });
    delete routes['POST /api/libraries'];
    const old = await lib({ command: 'create', name: 'my-lib' });
    expect(old.err[0]).toContain('does not offer creating a library');
  });
});

describe('package: one set of verbs', () => {
  it('a library name runs the library commands', async () => {
    routes['GET /api/users/me'] = me;
    routes['GET /api/packages/geo-kit'] = () => ({ status: 200, body: { ok: true, name: 'geo-kit', kind: 'library' } });
    routes['POST /api/libraries/geo-kit/transfer'] = () => ({ status: 200, body: { ok: true, to: 'bob', relinkRequired: false } });
    routes['POST /api/libraries/geo-kit/release'] = (req) => ((req.body as { dryRun?: boolean }).dryRun
      ? { status: 200, body: { ok: true, outcome: 'preview', library: 'geo-kit', repo: 'ada/geo', ref: 'v1.0.0', sha: 'a'.repeat(40), root: 'c'.repeat(64), action: 'would-release' } }
      : { status: 200, body: { ok: true, outcome: 'released', release: 'release/1' } });
    expect((await pkg(['transfer', 'geo-kit', '@bob'])).code).toBe(0);
    const rel = await pkg(['release', 'geo-kit', '--ref', 'v1.0.0']);
    expect(rel.code).toBe(0);
    expect(seen.filter((s) => s.method === 'POST').map((s) => s.url)).toEqual(['/api/libraries/geo-kit/transfer', '/api/libraries/geo-kit/release', '/api/libraries/geo-kit/release']);
  });

  it('an app name runs the app\'s own command with its id; an app is never transferred here', async () => {
    const APP = '00000000-0000-4000-8000-0000000000aa';
    routes['GET /api/users/me'] = me;
    routes['GET /api/packages/snake'] = () => ({ status: 200, body: { ok: true, name: 'snake', kind: 'app', app: APP } });
    const linked = await pkg(['link', 'snake', 'ada/snake', '--path', 'app']);
    expect(linked.code).toBe(0);
    expect(linked.opened[0]).toContain(`/api/casfs/projects/${APP}/git/github?direction=source&repo=ada%2Fsnake`);
    const t = await pkg(['transfer', 'snake', '@bob']);
    expect(t.code).toBe(1);
    expect(t.err[0]).toContain('is an app');
    expect(seen.some((s) => s.url.includes('/transfer'))).toBe(false);
  });

  it('an unknown name, a portal without packages, and bad arguments', async () => {
    routes['GET /api/packages/ghost'] = () => ({ status: 404, body: { ok: false, error: { code: 'package_not_found', message: 'No such package.' } } });
    expect((await pkg(['release', 'ghost'])).err[0]).toContain('has no app or library named ghost');
    expect((await pkg(['release', 'other'])).err[0]).toContain('does not offer packages');
    expect((await pkg(['publish', 'x'])).code).toBe(2);
    expect((await pkg(['release', 'Bad'])).code).toBe(2);
    expect((await pkg([])).code).toBe(2);
  });
});
