/**
 * `robutler files`: every subcommand against a fake portal (the CASFS project routes and the content routes, in
 * memory), so what is tested is the requests the CLI makes and what it prints, through the real `CasFs`.
 */

import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';

import { CasError, CasFs, MemoryChunkCache, PlatformApi, sha256Hex } from '../../../src/casfs/index.js';
import { ContentApi, runFiles, type FilesIo, type FilesOptions } from '../../../src/cli/files-command.js';
import { lineDiff } from '../../../src/cli/files-diff.js';

const P = '11111111-1111-4111-8111-111111111111';
const F = '33333333-3333-4333-8333-333333333333';
const BOB = '44444444-4444-4444-8444-444444444444';

interface Call {
  method: string;
  path: string;
  body?: unknown;
  auth?: string;
}

function fakePortal() {
  const blobs = new Map<string, Uint8Array>();
  const state = { head: null as string | null, counter: 0, versions: [] as Array<{ root: string; counter: number; message: string | null; createdAt: string; author: null }> };
  const calls: Call[] = [];
  const json = (b: unknown, status = 200) => new Response(JSON.stringify(b), { status, headers: { 'content-type': 'application/json' } });
  const fetchStub = (async (url: string, init: RequestInit = {}) => {
    const u = new URL(url);
    const method = init.method ?? 'GET';
    const headers = (init.headers ?? {}) as Record<string, string>;
    const raw = init.body;
    const body = typeof raw === 'string' ? JSON.parse(raw) : undefined;
    calls.push({ method, path: `${u.pathname}${u.search}`, body, auth: headers.authorization });
    const cas = u.pathname.match(/^\/api\/casfs\/projects\/([^/]+)(\/.*)?$/);
    if (cas) {
      const rest = cas[2] ?? '';
      if (cas[1] !== P && cas[1] !== F) return json({ ok: false, error: { code: 'Cas:NotFound', message: 'not found' } }, 404);
      if (rest === '' && method === 'GET') return json({ ok: true, projectId: cas[1], head: state.head, counter: state.counter });
      if (rest === '' && method === 'POST') return json({ ok: true, projectId: cas[1], head: null, counter: 0 }, 201);
      const blob = rest.match(/^\/blobs\/([0-9a-f]{64})$/);
      if (blob) {
        const sha = blob[1];
        if (method === 'HEAD') return new Response(null, { status: blobs.has(sha) ? 200 : 404 });
        if (method === 'PUT') {
          const bytes = Uint8Array.from(raw as Uint8Array);
          if (sha256Hex(bytes) !== sha) return json({ ok: false, error: { code: 'Cas:HashMismatch', message: 'bad' } }, 400);
          blobs.set(sha, bytes);
          return json({ ok: true });
        }
        const b = blobs.get(sha);
        if (!b) return json({ ok: false, error: { code: 'Cas:NotFound', message: 'no blob' } }, 404);
        const range = headers.range?.match(/bytes=(\d+)-(\d+)/);
        if (range) return new Response(b.slice(Number(range[1]), Number(range[2]) + 1), { status: 206 });
        return new Response(b, { status: 200 });
      }
      if (rest === '/commit') {
        if (body.base !== state.head) return json({ ok: false, error: { code: 'Cas:HeadMoved', message: 'moved', args: { head: state.head } } }, 409);
        state.head = body.root;
        state.counter++;
        state.versions.unshift({ root: body.root, counter: state.counter, message: body.message, createdAt: '2026-11-30T10:00:00.000Z', author: null });
        return json({ ok: true, head: state.head, counter: state.counter });
      }
      if (rest.startsWith('/versions')) return json({ ok: true, versions: state.versions });
    }
    if (u.pathname === '/api/content' && method === 'GET') return json({ items: [{ id: F, displayName: 'Board', contentType: 'folder' }], total: 1 });
    if (u.pathname === '/api/content/folder') return json({ id: F, displayName: body.displayName }, 201);
    if (u.pathname === '/api/users/bob') return json({ user: { id: BOB, username: 'bob' } });
    if (u.pathname === '/api/users/nobody') return json({ error: 'User not found' }, 404);
    if (u.pathname === `/api/content/${F}/grants` && method === 'GET') return json({ visibility: 'unlisted', grants: [{ userId: BOB, username: 'bob', role: 'viewer' }], canManage: true });
    if (u.pathname === `/api/content/${F}/grants`) return json({ ok: true });
    if (u.pathname === `/api/content/${F}/share-link`) return json({ url: 'https://portal.example/s/abc' });
    if (u.pathname === `/api/content/${F}/trash` && method === 'POST') return json({ ok: true, count: 1 });
    if (u.pathname === `/api/content/${F}/trash` && method === 'DELETE') return json({ ok: true, restoredTo: null, parentGone: true });
    if (u.pathname === '/api/workspaces/add-content') return json({ workspaceId: 'w', itemId: 'i' });
    if (u.pathname.startsWith('/api/content/')) return json({ error: 'Not found' }, 404);
    return json({ error: 'Unauthorized' }, 401);
  }) as unknown as typeof fetch;
  return { blobs, state, calls, fetchStub };
}

const dirs: string[] = [];
afterEach(async () => {
  for (const d of dirs.splice(0)) await rm(d, { recursive: true, force: true });
});

function setup() {
  const portal = fakePortal();
  const fs = new CasFs({ api: new PlatformApi({ baseUrl: 'https://portal.example', token: 'tok', fetch: portal.fetchStub }), cache: new MemoryChunkCache() });
  const api = new ContentApi({ baseUrl: 'https://portal.example', token: 'tok', fetch: portal.fetchStub });
  const lines: string[] = [];
  const bytes: Uint8Array[] = [];
  const io: FilesIo = {
    out: (l) => lines.push(l),
    write: (b) => bytes.push(Uint8Array.from(b)),
    readFile: async (p) => new Uint8Array(await readFile(p)),
    writeFile: async (p, parts) => {
      const all: Uint8Array[] = [];
      for await (const x of parts) all.push(Uint8Array.from(x));
      await writeFile(p, Buffer.concat(all));
    },
  };
  const run = (sub: string, args: string[], opts: FilesOptions = {}) => runFiles(fs, api, sub, args, opts, io);
  return { portal, run, lines, bytes };
}

async function tmp(): Promise<string> {
  const d = await mkdtemp(join(tmpdir(), 'files-cli-'));
  dirs.push(d);
  return d;
}

const code = (p: Promise<unknown>) => p.then(() => 'ok', (e: CasError) => e.code);

describe('robutler files, inside a project', () => {
  it('put uploads binary bytes and one commit names it; get returns them exactly, to stdout and to a file', async () => {
    const t = setup();
    const d = await tmp();
    const bin = Uint8Array.from({ length: 3000 }, (_, i) => (i * 37) % 256);
    await writeFile(join(d, 'pic.bin'), bin);
    const put = (await t.run('put', [join(d, 'pic.bin'), `${P}:assets/`], { message: 'add a picture' })) as { path: string; size: number };
    expect(put).toMatchObject({ path: 'assets/pic.bin', size: 3000 });
    expect(t.portal.state.versions[0].message).toBe('add a picture');
    expect(t.portal.calls.every((c) => c.auth === 'Bearer tok')).toBe(true);

    await t.run('get', [`${P}:assets/pic.bin`]);
    expect(Buffer.concat(t.bytes)).toEqual(Buffer.from(bin));
    await t.run('get', [`${P}:assets/pic.bin`], { output: join(d, 'out.bin') });
    expect(new Uint8Array(await readFile(join(d, 'out.bin')))).toEqual(bin);

    const st = (await t.run('stat', [`${P}:assets/pic.bin`])) as { type: string; size: number; sha256: string };
    expect(st).toMatchObject({ type: 'file', size: 3000, sha256: sha256Hex(bin) });
    expect(await code(t.run('get', [`${P}:assets`]))).toBe('Cas:IsADirectory');
  });

  it('put streams a local file through openFile when the host offers it', async () => {
    const t = setup();
    const d = await tmp();
    const bin = Uint8Array.from({ length: 5000 }, (_, i) => (i * 11) % 256);
    await writeFile(join(d, 'big.bin'), bin);
    let opened = 0;
    let closed = 0;
    const io: FilesIo = {
      out: () => {},
      write: () => {},
      readFile: async () => {
        throw new Error('put read the file whole');
      },
      writeFile: async () => {},
      openFile: async (p) => {
        opened++;
        const all = new Uint8Array(await readFile(p));
        return { size: all.length, slice: async (s, e) => all.slice(s, e), close: async () => void closed++ };
      },
    };
    const fs = new CasFs({ api: new PlatformApi({ baseUrl: 'https://portal.example', token: 'tok', fetch: t.portal.fetchStub }), cache: new MemoryChunkCache() });
    const api = new ContentApi({ baseUrl: 'https://portal.example', token: 'tok', fetch: t.portal.fetchStub });
    const put = (await runFiles(fs, api, 'put', [join(d, 'big.bin'), `${P}:big.bin`], {}, io)) as { size: number; sha256: string };
    expect(put).toMatchObject({ size: 5000, sha256: sha256Hex(bin) });
    expect([opened, closed]).toEqual([1, 1]);
    await t.run('get', [`${P}:big.bin`]);
    expect(Buffer.concat(t.bytes)).toEqual(Buffer.from(bin));
  });

  it('mkdir, mv, cp and rm are each one commit, and ls shows the result', async () => {
    const t = setup();
    const d = await tmp();
    await writeFile(join(d, 'a.txt'), 'alpha\n');
    await t.run('put', [join(d, 'a.txt'), `${P}:a.txt`]);
    await t.run('mkdir', [`${P}:docs`]);
    await t.run('mv', [`${P}:a.txt`, 'docs/a.txt']);
    await t.run('cp', [`${P}:docs/a.txt`, `${P}:docs/b.txt`]);
    expect(t.portal.state.counter).toBe(4);
    const rows = (await t.run('ls', [`${P}:docs`])) as Array<{ name: string }>;
    expect(rows.map((r) => r.name)).toEqual(['a.txt', 'b.txt']);
    await t.run('rm', [`${P}:docs/b.txt`]);
    expect(((await t.run('ls', [`${P}:docs`])) as Array<{ name: string }>).map((r) => r.name)).toEqual(['a.txt']);
    expect(t.portal.state.versions.map((v) => v.message)).toEqual(['Remove docs/b.txt', 'Copy docs/a.txt to docs/b.txt', 'Move a.txt to docs/a.txt', 'New folder docs', 'Upload a.txt']);
    // Refusals: no path, a move across projects, a target that exists, into itself.
    expect(await code(t.run('rm', [P]))).toBe('Cas:PathInvalid');
    expect(await code(t.run('mv', [`${P}:docs/a.txt`, `${F}:x`]))).toBe('Cas:PathInvalid');
    expect(await code(t.run('cp', [`${P}:docs/a.txt`, 'docs/a.txt']))).toBe('Cas:Exists');
    expect(await code(t.run('mv', [`${P}:docs`, 'docs/inner']))).toBe('Cas:PathInvalid');
  });

  it('log, diff (tree and lines) and restore', async () => {
    const t = setup();
    const d = await tmp();
    await writeFile(join(d, 'n.txt'), 'one\ntwo\nthree\n');
    await t.run('put', [join(d, 'n.txt'), `${P}:n.txt`]);
    const v1 = t.portal.state.head!;
    await writeFile(join(d, 'n.txt'), 'one\n2\nthree\n');
    await t.run('put', [join(d, 'n.txt'), `${P}:n.txt`]);
    await writeFile(join(d, 'm.txt'), 'new');
    await t.run('put', [join(d, 'm.txt'), `${P}:m.txt`]);

    t.lines.length = 0;
    const log = (await t.run('log', [P], { count: '10' })) as Array<{ counter: number }>;
    expect(log.map((v) => v.counter)).toEqual([3, 2, 1]);
    expect(t.lines[2]).toContain(v1.slice(0, 12));

    const tree = (await t.run('diff', [P, v1.slice(0, 8)])) as { added: string[]; changed: string[]; removed: string[] };
    expect(tree).toMatchObject({ added: ['m.txt'], changed: ['n.txt'], removed: [] });
    const lines = (await t.run('diff', [`${P}:n.txt`, '1', '2'])) as { diff: string[] };
    expect(lines.diff).toContain('-two');
    expect(lines.diff).toContain('+2');

    await t.run('restore', [P, '1']);
    expect(t.portal.state.head).toBe(v1);
    expect(t.portal.state.counter).toBe(4);
    expect(((await t.run('ls', [P])) as Array<{ name: string }>).map((r) => r.name)).toEqual(['n.txt']);
    expect(await code(t.run('restore', [P, 'abcdef']))).toBe('Cas:NotFound');
  });
});

describe('robutler files, any file or project by id', () => {
  it('projects, project create and search go to the content routes with the bearer', async () => {
    const t = setup();
    await t.run('projects', []);
    await t.run('project', ['create', 'Board'], { parent: F });
    await t.run('search', ['quarterly', 'report']);
    const paths = t.portal.calls.map((c) => `${c.method} ${c.path}`);
    expect(paths).toEqual([
      'GET /api/content?projects=1&owner=me&limit=100&sort=newest',
      'POST /api/content/folder',
      `POST /api/casfs/projects/${F}`,
      'GET /api/content?q=quarterly%20report&owner=any&limit=50',
    ]);
    expect(t.portal.calls[1].body).toEqual({ displayName: 'Board', parentId: F });
    expect(t.portal.calls.every((c) => c.auth === 'Bearer tok')).toBe(true);
  });

  it('share with a person by name, share by link, unshare, and list who has access', async () => {
    const t = setup();
    await t.run('share', [F], { with: '@bob', role: 'editor' });
    await t.run('share', [F], { public: true });
    await t.run('unshare', [F], { with: BOB });
    await t.run('unshare', [F], { public: true });
    const r = (await t.run('shares', [F])) as { grants: unknown[] };
    expect(r.grants).toHaveLength(1);
    const posts = t.portal.calls.filter((c) => c.method === 'POST').map((c) => [c.path, c.body]);
    expect(posts).toEqual([
      [`/api/content/${F}/grants`, { grants: { add: [{ userId: BOB, role: 'editor' }] } }],
      [`/api/content/${F}/grants`, { visibility: 'unlisted' }],
      [`/api/content/${F}/share-link`, {}],
      [`/api/content/${F}/grants`, { grants: { remove: [{ userId: BOB }] } }],
      [`/api/content/${F}/grants`, { visibility: 'private' }],
    ]);
    expect(t.lines).toContain('Anyone with the link can view: https://portal.example/s/abc');
    expect(await code(t.run('share', [F], { with: '@bob', role: 'owner' }))).toBe('Cas:PathInvalid');
    expect(await code(t.run('share', [F], { public: true, role: 'editor' }))).toBe('Cas:PathInvalid');
    expect(await code(t.run('share', [F], { with: '@nobody' }))).toBe('Cas:NotFound');
    expect(await code(t.run('share', ['not-an-id'], { with: '@bob' }))).toBe('Cas:PathInvalid');
  });

  it('trash, trash ls, untrash and open', async () => {
    const t = setup();
    await t.run('trash', [F]);
    await t.run('trash', ['ls']);
    await t.run('untrash', [F]);
    await t.run('open', [F]);
    expect(t.portal.calls.map((c) => `${c.method} ${c.path}`)).toEqual([
      `POST /api/content/${F}/trash`,
      'GET /api/content?trash=1&limit=100',
      `DELETE /api/content/${F}/trash`,
      'POST /api/workspaces/add-content',
    ]);
    expect(t.lines).toContain('Restored (its folder is gone, so it is back at the top level)');
  });

  it('a refusal from the portal is a named error; an unknown command lists the commands', async () => {
    const t = setup();
    expect(await code(t.run('trash', ['55555555-5555-4555-8555-555555555555']))).toBe('Cas:NotFound');
    expect(await code(t.run('frobnicate', []))).toBe('Cas:PathInvalid');
  });
});

describe('the line diff', () => {
  it('shows a change with context and nothing for equal text', () => {
    expect(lineDiff('a\nb\n', 'a\nb\n', { from: 'x', to: 'y' })).toEqual([]);
    const d = lineDiff('1\n2\n3\n4\n5\n6\n7\n8\n9\n', '1\n2\n3\n4\nfive\n6\n7\n8\n9\n', { from: 'x', to: 'y' });
    expect(d).toEqual(['--- x', '+++ y', '@@ -2,7 +2,7 @@', ' 2', ' 3', ' 4', '-5', '+five', ' 6', ' 7', ' 8']);
  });
});
