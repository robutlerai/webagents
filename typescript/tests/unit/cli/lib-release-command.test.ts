/**
 * `robutler lib push` and `robutler lib release` (src/cli/lib-release-command.ts), against a stand-in portal on a
 * local port. Pinned:
 *   - only a person's own sign-in; an API key, an agent's key and a release token are refused before any request;
 *   - `push` is one dry-run request and writes nothing;
 *   - `release` previews first, then sends exactly the commit it printed; a different `--expect-commit` stops it;
 *   - a refusal prints the portal's code and message (cleaned) and the peers it names, with the exit codes of `app`;
 *   - a portal without the route is told apart from a library the portal does not have;
 *   - from files: `push --from-dir` writes only what changed into the draft the portal names, removes what the folder
 *     no longer holds, and previews; `release --version` previews, then sends exactly the draft it printed.
 */
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest';
import { createHash } from 'node:crypto';
import * as fs from 'node:fs';
import { createServer, type IncomingMessage, type Server } from 'node:http';
import * as os from 'node:os';
import * as path from 'node:path';
import type { AddressInfo } from 'node:net';

import type { DraftHandle } from '../../../src/cli/app-command';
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

describe('from files (no repository)', () => {
  const DRAFT = 'd'.repeat(64);
  const DRAFT_ROUTE = 'POST /api/libraries/shared/draft';
  const draftPreview = (over: Record<string, unknown> = {}) => ({
    status: 200,
    body: { ok: true, outcome: 'preview', from: 'draft', library: 'shared', draft: DRAFT, root: ROOT, files: 2, bytes: 20, peers: [], action: 'would-release', previous: 'e'.repeat(64), ...over },
  });

  /** A draft in memory, recording what the CLI did to it. */
  function memoryDraft(files: Record<string, string> = {}) {
    const held = new Map(Object.entries(files).map(([k, v]) => [k, Buffer.from(v)]));
    const ops: string[] = [];
    const handle: DraftHandle = {
      head: null,
      async list(at = '') {
        const out = new Map<string, { name: string; type: string; size?: number; sha256?: string }>();
        for (const [rel, b] of held) {
          if (at && !rel.startsWith(`${at}/`)) continue;
          const rest = at ? rel.slice(at.length + 1) : rel;
          const [first, ...more] = rest.split('/');
          out.set(first, more.length ? { name: first, type: 'dir' } : { name: first, type: 'file', size: b.length, sha256: createHash('sha256').update(b).digest('hex') });
        }
        return [...out.values()];
      },
      async write(rel, data) {
        ops.push(`write ${rel}`);
        held.set(rel, Buffer.from(data));
      },
      async delete(rel) {
        ops.push(`delete ${rel}`);
        held.delete(rel);
      },
      async commit() {
        ops.push('commit');
        return DRAFT;
      },
    };
    return { handle, ops, opened: [] as string[] };
  }

  function folder(files: Record<string, string>): string {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'lib-from-dir-'));
    for (const [rel, v] of Object.entries(files)) {
      fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true });
      fs.writeFileSync(path.join(dir, rel), v);
    }
    return dir;
  }

  async function runFiles(input: Partial<LibReleaseInput> & Pick<LibReleaseInput, 'command'>, draft = memoryDraft()) {
    const out: string[] = [];
    const err: string[] = [];
    const code = await runLibRelease({ name: 'shared', ...input }, {
      baseUrl, token: PERSON, out: (l) => out.push(l), err: (l) => err.push(l),
      openDraft: async (id) => (draft.opened.push(id), draft.handle),
    });
    return { code, out, err, draft };
  }

  it('push --from-dir writes only what changed into the draft the portal names, removes what is gone, then previews', async () => {
    routes['GET /api/users/me'] = me;
    routes[DRAFT_ROUTE] = () => ({ status: 200, body: { ok: true, library: 'shared', project: 'p-draft', head: null } });
    routes[ROUTE] = () => draftPreview();
    const dir = folder({ 'library.json': '{"name":"shared"}', 'src/a.js': 'export const a = 2;' });
    const draft = memoryDraft({ 'library.json': '{"name":"shared"}', 'src/a.js': 'export const a = 1;', 'old.js': 'x' });
    const r = await runFiles({ command: 'push', fromDir: dir }, draft);
    expect(r.code).toBe(0);
    expect(draft.opened).toEqual(['p-draft']);
    expect(draft.ops).toEqual(['write src/a.js', 'delete old.js', 'commit']);
    expect(seen.filter((x) => x.url.startsWith('/api/libraries/')).map((x) => [x.url, x.body])).toEqual([
      ['/api/libraries/shared/draft', {}],
      ['/api/libraries/shared/release', { from: 'draft', dryRun: true }],
    ]);
    const text = r.out.join('\n');
    expect(text).toContain('1 written, 1 removed, 1 unchanged');
    expect(text).toContain(`root:     ${ROOT}`);
    expect(r.out.at(-1)).toBe('Nothing was released. `robutler lib release shared --version <tag>` releases it.');
  });

  it('push of an unchanged folder sends no file and makes no commit', async () => {
    routes['GET /api/users/me'] = me;
    routes[DRAFT_ROUTE] = () => ({ status: 200, body: { ok: true, project: 'p-draft', head: DRAFT } });
    routes[ROUTE] = () => draftPreview({ action: 'unchanged' });
    const dir = folder({ 'library.json': '{}' });
    const r = await runFiles({ command: 'push', fromDir: dir, json: true }, memoryDraft({ 'library.json': '{}' }));
    expect(r.draft.ops).toEqual([]);
    expect(JSON.parse(r.out.join('\n'))).toMatchObject({ ok: true, data: { outcome: 'preview', from: 'draft', draft: DRAFT, wouldWrite: false, pushed: { written: 0, removed: 0, unchanged: 1 } } });
  });

  it('release --version previews, then sends exactly the draft it printed', async () => {
    routes['GET /api/users/me'] = me;
    routes[ROUTE] = (req) => ((req.body as { dryRun?: boolean }).dryRun ? draftPreview() : { status: 200, body: { ok: true, outcome: 'released', release: 'release/5' } });
    const r = await runFiles({ command: 'release', version: 'v1.3.0', expectRoot: ROOT });
    expect(r.code).toBe(0);
    expect(seen.filter((x) => x.url.startsWith('/api/libraries/')).map((x) => x.body)).toEqual([
      { from: 'draft', dryRun: true, version: 'v1.3.0' },
      { from: 'draft', version: 'v1.3.0', commit: DRAFT },
    ]);
    expect(r.out.at(-1)).toBe('Released as v1.3.0 (release/5).');
  });

  it('stops when the draft gives another root than --expect-root, and on --dry-run', async () => {
    routes['GET /api/users/me'] = me;
    routes[ROUTE] = () => draftPreview({ root: 'f'.repeat(64) });
    const r = await runFiles({ command: 'release', version: 'v1.3.0', expectRoot: ROOT });
    expect(r.code).toBe(1);
    expect(r.err[0]).toContain('Nothing was released');
    routes[ROUTE] = () => draftPreview();
    expect((await runFiles({ command: 'release', dryRun: true })).code).toBe(0);
    expect(seen.filter((x) => x.url.startsWith('/api/libraries/') && !(x.body as { dryRun?: boolean }).dryRun)).toHaveLength(0);
  });

  it('a refusal of the draft prints the portal\'s message', async () => {
    routes['GET /api/users/me'] = me;
    routes[ROUTE] = () => ({ status: 409, body: { ok: false, error: { code: 'no_draft', message: 'Nothing has been pushed for shared.' } } });
    const r = await runFiles({ command: 'release', version: 'v1.3.0' });
    expect([r.code, r.err[0]]).toEqual([1, 'Nothing has been pushed for shared.']);
  });

  it('mixing the two sources, a missing version, a malformed root, and --from-dir on release are usage errors with no request', async () => {
    expect((await runFiles({ command: 'push', fromDir: '.', ref: 'v1.2.0' })).code).toBe(2);
    expect((await runFiles({ command: 'release', version: 'v1.3.0', expectCommit: SHA })).code).toBe(2);
    expect((await runFiles({ command: 'release', expectRoot: ROOT })).code).toBe(2);
    expect((await runFiles({ command: 'release', version: 'main' })).code).toBe(2);
    expect((await runFiles({ command: 'release', version: 'v1.3.0', expectRoot: 'abc' })).code).toBe(2);
    expect((await runFiles({ command: 'release', version: 'v1.3.0', fromDir: '.' })).code).toBe(2);
    expect((await runFiles({ command: 'push', fromDir: '.', version: 'v1.3.0' })).code).toBe(2);
    expect(seen).toHaveLength(0);
  });
});
