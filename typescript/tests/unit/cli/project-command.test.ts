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
 *
 * A folder and its project stay in step by a base (`.robutler/project.json`): a push onto a project that moved is refused
 * and names both versions; a folder with no base cannot replace files it never saw; `pull` records the base, merges by
 * file, reports a conflict by path and changes nothing until `--take` says which side; pull then push succeeds and
 * removes nothing the folder never held.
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

function fakeDraft(files: Record<string, string> = {}, head: string | null = HEAD): ProjectHandle & { files: Map<string, Buffer>; messages: Array<string | null | undefined> } {
  const store = new Map(Object.entries(files).map(([k, v]) => [k, Buffer.from(v)]));
  return {
    files: store,
    messages: [],
    head,
    async read(p) {
      const bytes = store.get(p);
      if (!bytes) throw new Error(`no ${p}`);
      return new Uint8Array(bytes);
    },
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
      this.head = 'b'.repeat(64);
      return this.head;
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

const sha = (body: string): string => createHash('sha256').update(body).digest('hex');
function writeSync(dir: string, rec: { project: string; base: string | null; files: Record<string, string> }): void {
  fs.mkdirSync(path.join(dir, '.robutler'), { recursive: true });
  fs.writeFileSync(path.join(dir, '.robutler', 'project.json'), JSON.stringify({ kind: 'robutler.project-sync/1', ...rec }));
}
function syncOf(dir: string): { kind: string; project: string; base: string | null; files: Record<string, string> } {
  return JSON.parse(fs.readFileSync(path.join(dir, '.robutler', 'project.json'), 'utf8'));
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
    // --force: this folder was never in step with the project, and the push is meant to make the project match it.
    const r = await run('push', [dir], { project: P, message: 'first', force: true }, { openDraft: async () => draft });
    expect(r.code).toBe(0);
    expect([...draft.files.keys()].sort()).toEqual(['cells/a.json', 'same.txt']);
    expect(draft.messages).toEqual(['first']);
    expect(r.all).toContain('1 written, 1 removed, 1 unchanged');
    // The folder now records the version it sent, and the record is never a project file.
    expect(syncOf(dir)).toMatchObject({ kind: 'robutler.project-sync/1', project: P, base: 'b'.repeat(64) });
    expect(Object.keys(syncOf(dir).files).sort()).toEqual(['cells/a.json', 'same.txt']);
    expect([...draft.files.keys()].some((k) => k.startsWith('.robutler'))).toBe(false);
  });
  it('a folder with no base fills an empty project, and is refused onto files it never saw (no_base)', async () => {
    routes = { 'GET /api/content': ownRow() };
    const empty = fakeDraft({}, null);
    const first = await run('push', [localFolder({ 'a.txt': 'a' })], { project: P }, { openDraft: async () => empty });
    expect(first.code).toBe(0);
    expect([...empty.files.keys()]).toEqual(['a.txt']);
    const held = fakeDraft({ 'theirs.txt': 'kept' });
    const dir = localFolder({ 'a.txt': 'a' });
    const r = await run('push', [dir], { project: P }, { openDraft: async () => held }, true);
    expect(r.code).not.toBe(0);
    expect(JSON.parse(r.out.join('\n')).error.code).toBe('no_base');
    expect(r.all).toContain('project pull');
    expect([...held.files.keys()]).toEqual(['theirs.txt']);
    expect(held.messages).toEqual([]);
    expect(fs.existsSync(path.join(dir, '.robutler'))).toBe(false);
  });
  it('REFUSES a push when the project moved since the folder was last in step: both versions named, nothing sent', async () => {
    routes = { 'GET /api/content': ownRow() };
    const dir = localFolder({ 'a.txt': 'mine' });
    const BASE = 'c'.repeat(64);
    writeSync(dir, { project: P, base: BASE, files: { 'a.txt': sha('old') } });
    const moved = fakeDraft({ 'a.txt': 'old', 'colleague.txt': 'their work' }, HEAD);
    const r = await run('push', [dir], {}, { openDraft: async () => moved }, true);
    expect(r.code).not.toBe(0);
    const e = JSON.parse(r.out.join('\n')).error;
    expect(e.code).toBe('moved_head');
    expect(e.message).toContain(HEAD);
    expect(e.message).toContain(BASE);
    expect(e.fix).toContain('robutler project pull');
    expect(moved.files.get('a.txt')?.toString()).toBe('old');
    expect(moved.files.has('colleague.txt')).toBe(true);
    expect(moved.messages).toEqual([]);
    expect(syncOf(dir).base).toBe(BASE);
    // A dry run is refused the same way: it would not have been sent.
    expect((await run('push', [dir], { dryRun: true }, { openDraft: async () => moved })).code).not.toBe(0);
  });
  it('with a base, sends only what the folder changed and removes only what the folder once held', async () => {
    routes = { 'GET /api/content': ownRow() };
    const dir = localFolder({ 'a.txt': 'edited', 'new.txt': 'n' });
    writeSync(dir, { project: P, base: HEAD, files: { 'a.txt': sha('a'), 'gone.txt': sha('g') } });
    // never.txt is in the project and was never in the folder's base (a merge the server made): it is not removed.
    const draft = fakeDraft({ 'a.txt': 'a', 'gone.txt': 'g', 'never.txt': 'x' }, HEAD);
    const r = await run('push', [dir], {}, { openDraft: async () => draft });
    expect(r.code).toBe(0);
    expect([...draft.files.keys()].sort()).toEqual(['a.txt', 'never.txt', 'new.txt']);
    expect(draft.files.get('a.txt')?.toString()).toBe('edited');
    expect(r.all).toContain('2 written, 1 removed');
    expect(syncOf(dir).base).toBe('b'.repeat(64));
  });
  it('refuses a folder whose record names another project, and a record that does not read', async () => {
    routes = { 'GET /api/content': ownRow() };
    const dir = localFolder({ 'a.txt': 'a' });
    writeSync(dir, { project: '33333333-3333-4333-8333-333333333333', base: HEAD, files: {} });
    const other = await run('push', [dir], { project: P }, { openDraft: async () => fakeDraft() }, true);
    expect(JSON.parse(other.out.join('\n')).error.code).toBe('other_project');
    fs.writeFileSync(path.join(dir, '.robutler', 'project.json'), '{"kind":"something else"}');
    const bad = await run('push', [dir], { project: P }, { openDraft: async () => fakeDraft() }, true);
    expect(JSON.parse(bad.out.join('\n')).error.code).toBe('bad_sync_record');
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

describe('project pull', () => {
  it('downloads the head into the folder and records the base, with the project found from the record afterwards', async () => {
    routes = { 'GET /api/content': ownRow() };
    const draft = fakeDraft({ 'project.json': '{}', 'cells/a/sch.json': '[1]' });
    const dir = path.join(localFolder({}), 'fresh');
    const r = await run('pull', [dir], { project: P }, { openDraft: async () => draft });
    expect(r.code).toBe(0);
    expect(fs.readFileSync(path.join(dir, 'cells/a/sch.json'), 'utf8')).toBe('[1]');
    expect(syncOf(dir)).toEqual({ kind: 'robutler.project-sync/1', project: P, base: HEAD, files: { 'cells/a/sch.json': sha('[1]'), 'project.json': sha('{}') } });
    expect(draft.messages).toEqual([]);
    // No --project: the record names it.
    const again = await run('pull', [dir], {}, { openDraft: async () => draft });
    expect(again.code).toBe(0);
    expect(again.all).toContain('in step');
  });
  it('merges by file: theirs taken where only they changed, yours kept where only you did; then the push succeeds', async () => {
    routes = { 'GET /api/content': ownRow() };
    const BASE = 'c'.repeat(64);
    const dir = localFolder({ 'a.txt': 'a', 'b.txt': 'b-mine', 'mine-new.txt': 'm', 'theirs-removed.txt': 'r' });
    writeSync(dir, { project: P, base: BASE, files: { 'a.txt': sha('a-old'), 'b.txt': sha('b'), 'theirs-removed.txt': sha('r'), 'mine-removed.txt': sha('x') } });
    fs.writeFileSync(path.join(dir, 'a.txt'), 'a-old');
    const draft = fakeDraft({ 'a.txt': 'a-theirs', 'b.txt': 'b', 'mine-removed.txt': 'x', 'theirs-new.txt': 't' }, HEAD);
    const refused = await run('push', [dir], {}, { openDraft: async () => draft });
    expect(refused.code).not.toBe(0);
    const r = await run('pull', [dir], {}, { openDraft: async () => draft });
    expect(r.code).toBe(0);
    expect(fs.readFileSync(path.join(dir, 'a.txt'), 'utf8')).toBe('a-theirs');
    expect(fs.readFileSync(path.join(dir, 'b.txt'), 'utf8')).toBe('b-mine');
    expect(fs.readFileSync(path.join(dir, 'theirs-new.txt'), 'utf8')).toBe('t');
    expect(fs.existsSync(path.join(dir, 'theirs-removed.txt'))).toBe(false);
    expect(fs.existsSync(path.join(dir, 'mine-removed.txt'))).toBe(false);
    expect(syncOf(dir).base).toBe(HEAD);
    const pushed = await run('push', [dir], { message: 'merged' }, { openDraft: async () => draft });
    expect(pushed.code).toBe(0);
    expect(Object.fromEntries([...draft.files].map(([k, v]) => [k, v.toString()]))).toEqual({ 'a.txt': 'a-theirs', 'b.txt': 'b-mine', 'mine-new.txt': 'm', 'theirs-new.txt': 't' });
    expect(draft.messages).toEqual(['merged']);
  });
  it('REPORTS a conflict by path and changes nothing; --take settles it by name, never silently', async () => {
    routes = { 'GET /api/content': ownRow() };
    const dir = localFolder({ 'both.txt': 'mine', 'calm.txt': 'c' });
    writeSync(dir, { project: P, base: 'c'.repeat(64), files: { 'both.txt': sha('base'), 'calm.txt': sha('c') } });
    const draft = fakeDraft({ 'both.txt': 'theirs', 'calm.txt': 'c', 'extra.txt': 'e' }, HEAD);
    const r = await run('pull', [dir], {}, { openDraft: async () => draft }, true);
    expect(r.code).not.toBe(0);
    const e = JSON.parse(r.out.join('\n')).error;
    expect(e.code).toBe('conflict');
    expect(e.message).toContain('both.txt');
    expect(e.fix).toContain('--take');
    expect(fs.readFileSync(path.join(dir, 'both.txt'), 'utf8')).toBe('mine');
    expect(fs.existsSync(path.join(dir, 'extra.txt'))).toBe(false);
    expect(syncOf(dir).base).toBe('c'.repeat(64));
    const mine = await run('pull', [dir], { take: 'mine' }, { openDraft: async () => draft });
    expect(mine.code).toBe(0);
    expect(mine.all).toContain('both.txt');
    expect(fs.readFileSync(path.join(dir, 'both.txt'), 'utf8')).toBe('mine');
    expect(fs.readFileSync(path.join(dir, 'extra.txt'), 'utf8')).toBe('e');
    // Yours was kept, so the next push sends it over theirs: by your word, with the project at the base.
    expect((await run('push', [dir], {}, { openDraft: async () => draft })).code).toBe(0);
    expect(draft.files.get('both.txt')?.toString()).toBe('mine');
    const dir2 = localFolder({ 'both.txt': 'mine' });
    writeSync(dir2, { project: P, base: 'c'.repeat(64), files: { 'both.txt': sha('base') } });
    const theirs = await run('pull', [dir2], { take: 'theirs' }, { openDraft: async () => fakeDraft({ 'both.txt': 'theirs' }) });
    expect(theirs.code).toBe(0);
    expect(fs.readFileSync(path.join(dir2, 'both.txt'), 'utf8')).toBe('theirs');
    expect((await run('pull', [dir2], { take: 'both' }, { openDraft: async () => fakeDraft() })).code).toBe(2);
  });
  it('a first pull into a folder with files of its own conflicts where they differ, and a dry run changes nothing', async () => {
    routes = { 'GET /api/content': ownRow() };
    const dir = localFolder({ 'a.txt': 'mine', 'own.txt': 'o' });
    const draft = fakeDraft({ 'a.txt': 'theirs' });
    expect((await run('pull', [dir], { project: P }, { openDraft: async () => draft })).all).toContain('a.txt');
    const dry = await run('pull', [dir], { project: P, take: 'theirs', dryRun: true }, { openDraft: async () => draft });
    expect(dry.code).toBe(0);
    expect(dry.all).toContain('Nothing was changed');
    expect(fs.readFileSync(path.join(dir, 'a.txt'), 'utf8')).toBe('mine');
    expect(fs.existsSync(path.join(dir, '.robutler'))).toBe(false);
  });
  it('never writes a path a folder cannot safely hold, and refuses bytes that are not the listed file', async () => {
    routes = { 'GET /api/content': ownRow() };
    const outside = localFolder({});
    const dir = path.join(outside, 'in');
    const draft = fakeDraft({ 'ok.txt': 'ok', '.git/config': 'x', '.robutler/project.json': '{}', 'a/../../escape.txt': 'x' });
    const r = await run('pull', [dir], { project: P }, { openDraft: async () => draft });
    expect(r.code).toBe(0);
    expect(fs.readdirSync(dir).sort()).toEqual(['.robutler', 'ok.txt']);
    expect(fs.existsSync(path.join(outside, 'escape.txt'))).toBe(false);
    expect(Object.keys(syncOf(dir).files)).toEqual(['ok.txt']);
    expect(r.err.join('\n')).toContain('.git/config');
    const lying = fakeDraft({ 'x.txt': 'listed' });
    lying.read = async () => new Uint8Array(Buffer.from('other bytes'));
    const dir3 = path.join(outside, 'lied');
    const bad = await run('pull', [dir3], { project: P }, { openDraft: async () => lying }, true);
    expect(JSON.parse(bad.out.join('\n')).error.code).toBe('hash_mismatch');
    expect(fs.existsSync(path.join(dir3, 'x.txt'))).toBe(false);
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
