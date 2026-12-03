/**
 * `robutler project`, every command, against a local HTTP server that stands in for the portal. No network, no
 * keystore, no terminal: `runProject` takes each of those as a dependency.
 *
 * The rules each have a test: publishing (release, visibility, handle) is a person's act and an API key or an agent's
 * key is refused before any request that changes something; public and unlisted print the name and the file count and
 * need a yes (`--yes` without a terminal); a push sends only what changed and refuses a symbolic link; `@me/<handle>`
 * finds your own project with ONE question (the owner lookup, not a paged listing); `show @owner/slug` reads the public
 * resolver; `fork` resolves, makes a new project and forks the release into it, and is a person's act too; `release`
 * prints the portal's warnings (the cover).
 */

import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest';
import { createServer, type IncomingMessage, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { createHash } from 'node:crypto';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

import { type ProjectDeps, type ProjectHandle, type ProjectOptions, runProject } from '../../../src/cli/project-command';

const P = '11111111-1111-4111-8111-111111111111';
const HEAD = 'a'.repeat(64);

function jwt(payload: Record<string, unknown>): string {
  const part = (v: unknown) => Buffer.from(JSON.stringify(v)).toString('base64url');
  return `${part({ alg: 'RS256' })}.${part(payload)}.c2ln`;
}
const PERSON = jwt({ sub: 'u1', scopes: ['agents:own'] });
const AGENT_KEY = jwt({ sub: 'u1', agent_id: '22222222-2222-4222-8222-222222222222', scopes: ['read', 'write'] });
const API_KEY = 'rok_0123456789abcdef';

interface Seen {
  method: string;
  url: string;
  body: unknown;
}
let server: Server;
let baseUrl = '';
const seen: Seen[] = [];
let routes: Record<string, (req: Seen) => { status: number; body?: unknown }> = {};

beforeAll(async () => {
  server = createServer((req: IncomingMessage, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8');
      const record: Seen = { method: req.method ?? '', url: req.url ?? '', body: raw ? JSON.parse(raw) : undefined };
      seen.push(record);
      const handler = routes[`${record.method} ${record.url.split('?')[0]}`];
      const answer = handler ? handler(record) : { status: 404, body: { error: { code: 'not_found', message: 'Not found' } } };
      res.writeHead(answer.status, { 'content-type': 'application/json' });
      res.end(JSON.stringify(answer.body ?? {}));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  baseUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});
afterAll(async () => {
  await new Promise((resolve) => server.close(resolve));
});

const dirs: string[] = [];
afterEach(() => {
  seen.length = 0;
  routes = {};
  for (const dir of dirs.splice(0)) fs.rmSync(dir, { recursive: true, force: true });
});

function localFolder(files: Record<string, string>): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'robutler-project-'));
  dirs.push(dir);
  for (const [rel, body] of Object.entries(files)) {
    fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true });
    fs.writeFileSync(path.join(dir, rel), body);
  }
  return dir;
}

function fakeDraft(files: Record<string, string> = {}): ProjectHandle & { files: Map<string, Buffer>; messages: Array<string | null | undefined> } {
  const store = new Map(Object.entries(files).map(([k, v]) => [k, Buffer.from(v)]));
  return {
    files: store,
    messages: [],
    head: HEAD as string | null,
    async list(at = '') {
      const prefix = at ? `${at}/` : '';
      const names = new Map<string, { name: string; type: string; size?: number; sha256?: string }>();
      for (const [file, bytes] of store) {
        if (!file.startsWith(prefix)) continue;
        const rest = file.slice(prefix.length);
        const name = rest.split('/')[0];
        if (rest.includes('/')) names.set(name, { name, type: 'dir' });
        else names.set(name, { name, type: 'file', size: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex') });
      }
      return [...names.values()];
    },
    async write(p, data) {
      store.set(p, Buffer.from(data));
    },
    async delete(p) {
      store.delete(p);
    },
    async commit(message) {
      this.messages.push(message);
      return 'b'.repeat(64);
    },
  };
}

interface Run {
  code: number;
  out: string[];
  err: string[];
  all: string;
}

async function run(command: string, args: string[] = [], options: ProjectOptions = {}, over: Partial<ProjectDeps> = {}, json = false): Promise<Run> {
  const out: string[] = [];
  const err: string[] = [];
  const code = await runProject(
    { command, args, options, json },
    {
      cwd: os.tmpdir(),
      env: {},
      baseUrl,
      token: PERSON,
      out: (line) => out.push(line),
      err: (line) => err.push(line),
      isTTY: false,
      openDraft: async () => {
        throw new Error('the project was opened');
      },
      ...over,
    },
  );
  return { code, out, err, all: [...out, ...err].join('\n') };
}

const me = (accountType = 'human') => () => ({ status: 200, body: { user: { username: 'ada', accountType } } });
const ownRow = (slug: string | null = 'demo') => () => ({ status: 200, body: { items: [{ id: P, displayName: 'Aid drone', createdAt: '2026-12-01T00:00:00Z', metadata: slug ? { projectSlug: slug } : {} }] } });
const writes = () => seen.filter((s) => s.method !== 'GET');

describe('project create', () => {
  it('makes the folder and the project, and names it with --handle', async () => {
    routes = {
      'POST /api/content/folder': () => ({ status: 201, body: { id: P } }),
      [`POST /api/casfs/projects/${P}`]: () => ({ status: 201, body: { ok: true } }),
      'GET /api/users/me': me(),
      [`PUT /api/casfs/projects/${P}/handle`]: () => ({ status: 200, body: { ok: true, owner: 'ada', handle: 'demo', changed: true } }),
    };
    const r = await run('create', ['Aid drone'], { handle: 'demo' });
    expect(r.code).toBe(0);
    expect(r.all).toContain(P);
    expect(r.all).toContain('@ada/demo');
    expect(seen.find((s) => s.url === '/api/content/folder')?.body).toEqual({ displayName: 'Aid drone' });
  });
  it('refuses a malformed handle before any request', async () => {
    const r = await run('create', ['x'], { handle: 'Bad_Handle' });
    expect(r.code).toBe(2);
    expect(seen).toEqual([]);
  });
});

describe('project push', () => {
  it('writes what changed, removes what is gone, commits with the message', async () => {
    routes = { 'GET /api/content': ownRow() };
    const draft = fakeDraft({ 'same.txt': 'same', 'old.txt': 'gone' });
    const dir = localFolder({ 'same.txt': 'same', 'cells/a.json': '{"a":1}', '.git/HEAD': 'x' });
    const r = await run('push', [dir], { project: P, message: 'first' }, { openDraft: async () => draft });
    expect(r.code).toBe(0);
    expect([...draft.files.keys()].sort()).toEqual(['cells/a.json', 'same.txt']);
    expect(draft.messages).toEqual(['first']);
    expect(r.all).toContain('1 written, 1 removed, 1 unchanged');
  });
  it('a dry run sends nothing; @me/<handle> finds your project with one owner lookup, never a paged listing', async () => {
    routes = { 'GET /api/content': ownRow('demo'), 'GET /api/casfs/projects/by-handle/demo': () => ({ status: 200, body: { ok: true, projectId: P, handle: 'demo', owner: 'ada' } }) };
    const draft = fakeDraft({});
    const r = await run('push', [localFolder({ 'a.txt': 'a' })], { project: '@me/demo', dryRun: true }, { openDraft: async () => draft });
    expect(r.code).toBe(0);
    expect(draft.files.size).toBe(0);
    expect(draft.messages).toEqual([]);
    expect(r.all).toContain('Nothing was sent');
    expect(seen.filter((x) => x.url.startsWith('/api/content?') && !x.url.includes(`id=${P}`))).toEqual([]);
    expect(seen.map((x) => x.url)).toContain('/api/casfs/projects/by-handle/demo');
  });
  it('refuses a symbolic link by name, and an unknown handle', async () => {
    routes = { 'GET /api/content': ownRow('demo'), 'GET /api/casfs/projects/by-handle/other': () => ({ status: 404, body: { ok: false, error: { code: 'not_found' } } }) };
    const dir = localFolder({ 'a.txt': 'a' });
    fs.symlinkSync('/etc/hostname', path.join(dir, 'link'));
    const r = await run('push', [dir], { project: P }, { openDraft: async () => fakeDraft() });
    expect(r.code).not.toBe(0);
    expect(r.all).toContain('link is a symbolic link');
    const missing = await run('push', [localFolder({ 'a.txt': 'a' })], { project: '@me/other' }, { openDraft: async () => fakeDraft() });
    expect(missing.code).not.toBe(0);
    expect(missing.all).toContain('None of your projects is named other');
  });
});

describe('project release', () => {
  it('releases the head the caller saw, with the note', async () => {
    routes = {
      'GET /api/content': ownRow(),
      'GET /api/users/me': me(),
      [`GET /api/casfs/projects/${P}`]: () => ({ status: 200, body: { head: HEAD } }),
      [`POST /api/casfs/projects/${P}/release`]: () => ({ status: 201, body: { ok: true, root: HEAD, tag: 'release/1', number: 1, changed: true, releaseCommit: 'c'.repeat(64) } }),
    };
    const r = await run('release', [], { project: P, note: 'v1' });
    expect(r.code).toBe(0);
    expect(seen.find((s) => s.method === 'POST')?.body).toEqual({ expectHead: HEAD, note: 'v1' });
    expect(r.all).toContain('release/1');
  });
  it("refuses an API key and an agent's key before any write, and an agent account", async () => {
    routes = { 'GET /api/content': ownRow(), 'GET /api/users/me': me('agent') };
    for (const token of [API_KEY, AGENT_KEY]) {
      const r = await run('release', [], { project: P }, { token });
      expect(r.code).not.toBe(0);
      expect(writes()).toEqual([]);
    }
    const agent = await run('release', [], { project: P });
    expect(agent.code).not.toBe(0);
    expect(agent.all).toContain("not a person's account");
    expect(writes()).toEqual([]);
  });
});

describe('project visibility', () => {
  const ok = () => {
    routes = {
      'GET /api/content': ownRow(),
      'GET /api/users/me': me(),
      [`PUT /api/casfs/projects/${P}/visibility`]: (s) => ({ status: 200, body: { ok: true, visibility: (s.body as { visibility: string }).visibility, anonymousReadable: false } }),
    };
  };
  it('public without a terminal needs --yes, and prints the name and the file count first', async () => {
    ok();
    const r = await run('visibility', ['public'], { project: P }, { openDraft: async () => fakeDraft({ 'a.txt': 'a', 'b/c.txt': 'c' }) });
    expect(r.code).not.toBe(0);
    expect(r.err.join('\n')).toContain('Aid drone');
    expect(r.err.join('\n')).toContain('2 files');
    expect(r.all).toContain('--yes');
    expect(writes()).toEqual([]);
    const yes = await run('visibility', ['unlisted'], { project: P, yes: true }, { openDraft: async () => fakeDraft({ 'a.txt': 'a' }) });
    expect(yes.code).toBe(0);
    expect(writes().map((s) => s.body)).toEqual([{ visibility: 'unlisted' }]);
  });
  it('asks at a terminal; a no changes nothing; private needs no yes', async () => {
    ok();
    const no = await run('visibility', ['public'], { project: P }, { isTTY: true, confirm: async () => false, openDraft: async () => fakeDraft({ 'a.txt': 'a' }) });
    expect(no.code).not.toBe(0);
    expect(writes()).toEqual([]);
    const yes = await run('visibility', ['public'], { project: P }, { isTTY: true, confirm: async () => true, openDraft: async () => fakeDraft({ 'a.txt': 'a' }) });
    expect(yes.code).toBe(0);
    const priv = await run('visibility', ['private'], { project: P });
    expect(priv.code).toBe(0);
    expect(writes().map((s) => s.body)).toEqual([{ visibility: 'public' }, { visibility: 'private' }]);
  });
  it('passes the portal refusal code through (shared parent)', async () => {
    routes = {
      'GET /api/content': ownRow(),
      'GET /api/users/me': me(),
      [`PUT /api/casfs/projects/${P}/visibility`]: () => ({ status: 409, body: { ok: false, error: { code: 'shared_parent', message: 'This project is inside a folder other people can see.' } } }),
    };
    const r = await run('visibility', ['public'], { project: P, yes: true }, { openDraft: async () => fakeDraft({ 'a.txt': 'a' }) }, true);
    expect(r.code).not.toBe(0);
    expect(JSON.parse(r.out.join('\n'))).toMatchObject({ ok: false, error: { code: 'shared_parent' } });
  });
});

describe('project handle and show', () => {
  it('handle names it @you/<slug>; a taken handle answers handle_taken', async () => {
    routes = {
      'GET /api/content': ownRow(null),
      'GET /api/users/me': me(),
      [`PUT /api/casfs/projects/${P}/handle`]: () => ({ status: 200, body: { ok: true, owner: 'ada', handle: 'demo', changed: true } }),
    };
    expect((await run('handle', ['demo'], { project: P })).all).toContain('@ada/demo');
    routes[`PUT /api/casfs/projects/${P}/handle`] = () => ({ status: 409, body: { ok: false, error: { code: 'handle_taken', message: 'You already use the handle demo.' } } });
    const taken = await run('handle', ['demo'], { project: P }, {}, true);
    expect(JSON.parse(taken.out.join('\n'))).toMatchObject({ ok: false, error: { code: 'handle_taken' } });
  });
  it('show @owner/slug reads the public resolver, then the publish state', async () => {
    routes = {
      'GET /api/casfs/published/ada/demo': () => ({ status: 200, body: { projectId: P, root: HEAD, releaseCommit: 'c'.repeat(64) } }),
      [`GET /api/casfs/projects/${P}/release`]: () => ({ status: 200, body: { ok: true, projectId: P, published: true, owner: 'ada', handle: 'demo', release: { root: HEAD, commit: 'c'.repeat(64), number: 2 } } }),
    };
    const r = await run('show', ['@ada/demo'], {}, { token: null });
    expect(r.code).toBe(0);
    expect(r.all).toContain('@ada/demo');
    expect(r.all).toContain(`release      2 (${HEAD})`);
    routes['GET /api/casfs/published/ada/nothing'] = () => ({ status: 404, body: { ok: false, error: { code: 'not_found' } } });
    const miss = await run('show', ['@ada/nothing'], {}, { token: null });
    expect(miss.code).not.toBe(0);
    expect(miss.all).toContain('Nothing is published');
  });
});

describe('project release warnings', () => {
  it('prints what the portal says did not stop the release (the cover), on stderr, and returns it in JSON', async () => {
    routes = {
      'GET /api/content': ownRow(),
      'GET /api/users/me': me(),
      [`GET /api/casfs/projects/${P}`]: () => ({ status: 200, body: { head: HEAD } }),
      [`POST /api/casfs/projects/${P}/release`]: () => ({ status: 201, body: { ok: true, root: HEAD, tag: 'release/1', number: 1, changed: true, releaseCommit: 'c'.repeat(64), warnings: [{ code: 'cover_missing', message: 'project.json names the cover cover.png, which is not a file in this release.' }] } }),
    };
    const r = await run('release', [], { project: P });
    expect(r.code).toBe(0);
    expect(r.err.join('\n')).toContain('cover.png');
    const j = await run('release', [], { project: P }, {}, true);
    expect(JSON.parse(j.out.join('\n')).data.warnings).toEqual([{ code: 'cover_missing', message: 'project.json names the cover cover.png, which is not a file in this release.' }]);
  });
});

describe('project fork', () => {
  const NEW = '33333333-3333-4333-8333-333333333333';
  const SRC = '44444444-4444-4444-8444-444444444444';
  const ROOT = 'd'.repeat(64);
  const ok = () => {
    routes = {
      'GET /api/users/me': me(),
      'GET /api/casfs/published/@robutlerai/demo-aid-drone': () => ({ status: 200, body: { projectId: SRC, root: ROOT, releaseCommit: 'c'.repeat(64) } }),
      'POST /api/content/folder': () => ({ status: 201, body: { id: NEW } }),
      [`POST /api/casfs/projects/${NEW}`]: () => ({ status: 201, body: { ok: true } }),
      [`POST /api/casfs/projects/${NEW}/fork-published`]: () => ({ status: 201, body: { ok: true, head: ROOT, commit: 'e'.repeat(64), releaseCommit: 'c'.repeat(64), sourceProjectId: SRC, platformBytes: 0 } }),
    };
  };
  it('resolves the handle, makes a new project with --name, and forks the RELEASE root into it', async () => {
    ok();
    const r = await run('fork', ['@robutlerai/demo-aid-drone'], { name: 'My drone' }, {}, true);
    expect(r.code).toBe(0);
    expect(seen.find((x) => x.url === '/api/content/folder')?.body).toEqual({ displayName: 'My drone' });
    expect(seen.find((x) => x.url === `/api/casfs/projects/${NEW}/fork-published`)?.body).toEqual({ sourceProjectId: SRC, root: ROOT });
    expect(JSON.parse(r.out.join('\n')).data).toMatchObject({ id: NEW, name: 'My drone', source: { owner: 'robutlerai', handle: 'demo-aid-drone', projectId: SRC, root: ROOT }, head: ROOT });
  });
  it('the handle is the name when --name is absent', async () => {
    ok();
    const r = await run('fork', ['robutlerai/demo-aid-drone']);
    expect(r.code).toBe(0);
    expect(seen.find((x) => x.url === '/api/content/folder')?.body).toEqual({ displayName: 'demo-aid-drone' });
  });
  it("is a person's act: an API key, an agent's key and an agent account are refused before anything is made", async () => {
    ok();
    for (const token of [API_KEY, AGENT_KEY]) {
      const r = await run('fork', ['@robutlerai/demo-aid-drone'], {}, { token });
      expect(r.code).not.toBe(0);
    }
    routes['GET /api/users/me'] = me('agent');
    const agent = await run('fork', ['@robutlerai/demo-aid-drone']);
    expect(agent.code).not.toBe(0);
    expect(writes()).toEqual([]);
  });
  it('nothing published under the name: nothing is made', async () => {
    ok();
    routes['GET /api/casfs/published/@robutlerai/demo-aid-drone'] = () => ({ status: 404, body: { ok: false, error: { code: 'not_found' } } });
    const r = await run('fork', ['@robutlerai/demo-aid-drone']);
    expect(r.code).not.toBe(0);
    expect(r.all).toContain('Nothing is published');
    expect(writes()).toEqual([]);
  });
  it('a refused fork names the empty project it made, and passes the code through', async () => {
    ok();
    routes[`POST /api/casfs/projects/${NEW}/fork-published`] = () => ({ status: 404, body: { code: 'Cas:NotFound', message: 'no such published release' } });
    const r = await run('fork', ['@robutlerai/demo-aid-drone'], {}, {}, true);
    expect(r.code).not.toBe(0);
    expect(r.err.join('\n')).toContain(NEW);
  });
  it('refuses a malformed reference or name before any request', async () => {
    for (const [args, opts] of [[['nope'], {}], [['@a/B_C'], {}], [[], {}], [['@a/b', 'extra'], {}], [['@a/b'], { name: 'a/b' }]] as Array<[string[], ProjectOptions]>) {
      const r = await run('fork', args, opts);
      expect(r.code, JSON.stringify(args)).toBe(2);
    }
    expect(seen).toEqual([]);
  });
});
