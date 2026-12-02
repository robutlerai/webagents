/**
 * `robutler files` (also `robutler cas`): your files on Robutler from the command line.
 *
 * Inside a project (a target is `<project id>[:<path>]`):
 *   files ls <project>[:<path>]                   list a folder
 *   files stat <project>:<path>                   one entry
 *   files cat|get <project>:<path> [-o <file>]    the bytes, to stdout or a file (binary safe)
 *   files put <local file> <project>:<path>       upload a file (large files go up in resumable chunks)
 *   files rm <project>:<path>                     remove a file or folder (one commit; the history keeps it)
 *   files mv <project>:<from> <to>                move or rename inside the project
 *   files cp <project>:<from> <to>                copy inside the project (no bytes uploaded again)
 *   files mkdir <project>:<path>                  make a folder
 *   files log <project> [-n <count>]              the versions, newest first
 *   files diff <project>[:<path>] <version> [<version>]
 *                                                 what changed between two versions (default: the current one);
 *                                                 with a path, the line changes of that text file
 *   files restore <project> <version>             make an earlier version current (one new version)
 *   files mounts|mount|unmount|update ...         mounted projects and kits, as before
 *
 * Any file, folder or project (by its id):
 *   files projects [--shared]                     your projects
 *   files project create <name> [--parent <folder id>]
 *   files search <query>                          find files by name
 *   files share <id> --with <@name|id> --role viewer|editor   answered by the server: the owner widens access in
 *   files share <id> --public [--listed]                       Robutler, from the Share dialog; nothing changes here
 *   files unshare <id> --with <@name|id>  |  files unshare <id> --public
 *   files shares <id>                             who has access
 *   files trash <id>  |  files trash ls  |  files untrash <id>
 *   files open <id>                               put it on your workspace (a private one nobody else can open)
 *
 * A version is its root hash, a unique prefix of one (at least 6 characters), or its number from `files log`.
 * Every write in a project is one commit; `-m <message>` names it. Everything runs under the CLI's login
 * (`robutler login`) with that person's access; nothing here reaches what they could not open in the browser.
 */

import { CasError, CasFs, CasProject, type CasHandle } from '../casfs/index.js';
import { parseTarget, runCas, type CasIo } from './cas-command.js';
import { lineDiff } from './files-diff.js';

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const NAME = /^@?[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

export interface FilesOptions {
  root?: string;
  pdk?: string;
  output?: string;
  message?: string;
  count?: string;
  with?: string;
  role?: string;
  public?: boolean;
  listed?: boolean;
  shared?: boolean;
  parent?: string;
}

export interface FilesIo extends CasIo {
  /** Read a local file (`put`). */
  readFile(path: string): Promise<Uint8Array>;
  /** Open a local file for slice reads (`put` of a large file). Optional: without it `put` reads the file whole. */
  openFile?(path: string): Promise<{ size: number; slice(start: number, end: number): Promise<Uint8Array>; close(): Promise<void> }>;
  /** Write a local file from parts (`get -o`). */
  writeFile(path: string, parts: AsyncIterable<Uint8Array>): Promise<void>;
}

/** The portal's content API (files, folders, sharing, Trash) under the same bearer as `CasFs`. */
export class ContentApi {
  private readonly base: string;
  private readonly f: typeof fetch;
  constructor(o: { baseUrl: string; token?: string | null; fetch?: typeof fetch }, private readonly token = o.token ?? null) {
    this.base = o.baseUrl.replace(/\/+$/, '');
    this.f = o.fetch ?? fetch.bind(globalThis);
  }

  async call<T = Record<string, unknown>>(method: string, path: string, body?: unknown): Promise<T> {
    const headers: Record<string, string> = {};
    if (this.token) headers.authorization = `Bearer ${this.token}`;
    if (body !== undefined) headers['content-type'] = 'application/json';
    const res = await this.f(`${this.base}${path}`, { method, headers, ...(body !== undefined ? { body: JSON.stringify(body) } : {}) });
    const out = (await res.json().catch(() => null)) as (T & { error?: unknown; code?: unknown }) | null;
    if (!res.ok) {
      const e = out?.error;
      const message = typeof e === 'string' ? e : typeof (e as { message?: unknown })?.message === 'string' ? (e as { message: string }).message : `HTTP ${res.status}`;
      const code = res.status === 401 ? 'Cas:Forbidden' : res.status === 404 ? 'Cas:NotFound' : res.status === 403 ? 'Cas:Forbidden' : 'Cas:SourceOffline';
      throw new CasError(code, res.status === 401 ? 'Sign in first: robutler login' : message, { status: res.status, ...(typeof out?.code === 'string' ? { reason: out.code } : {}) });
    }
    return (out ?? {}) as T;
  }
}

function contentId(arg: string | undefined, usage: string): string {
  const id = (arg ?? '').toLowerCase();
  if (!UUID.test(id)) throw new CasError('Cas:PathInvalid', usage);
  return id;
}

function message(opts: FilesOptions): string | null {
  return typeof opts.message === 'string' && opts.message.trim() ? opts.message.trim().slice(0, 2000) : null;
}

/** `<to>` of mv and cp: a bare path in the same project, or `<project>:<path>` naming the same project. */
function samePath(project: string, arg: string | undefined, verb: string): string {
  if (!arg) throw new CasError('Cas:PathInvalid', `${verb} <project>:<from> <to>`);
  if (arg.includes(':')) {
    const t = parseTarget(arg);
    if (t.project !== project) throw new CasError('Cas:PathInvalid', `${verb} works inside one project; use get and put across projects`);
    return t.path;
  }
  return arg;
}

/** A version argument: a full root, a unique prefix (6+ hex) of one in the history, or a version number. */
export async function resolveVersion(h: CasHandle, arg: string | undefined): Promise<string> {
  const v = (arg ?? '').trim().toLowerCase().replace(/^@/, '');
  if (/^[0-9a-f]{64}$/.test(v)) return v;
  const versions = ((await h.history(500)).versions ?? []) as Array<{ root: string; counter: number }>;
  if (/^\d+$/.test(v) && v.length < 6) {
    const hit = versions.find((x) => x.counter === Number(v));
    if (hit) return hit.root;
  }
  if (/^[0-9a-f]{6,63}$/.test(v)) {
    const hits = versions.filter((x) => x.root.startsWith(v));
    if (hits.length === 1) return hits[0].root;
    if (hits.length > 1) throw new CasError('Cas:PathInvalid', `${arg} matches ${hits.length} versions; give more characters`);
  }
  throw new CasError('Cas:NotFound', `no version ${arg ?? ''} in this project's history (see files log)`);
}

type FlatEntry = { type: string; sha256?: string; size?: number; root?: string; policy?: string; mediaType?: string };

/** What changed between two trees, by path: files, mounts and empty folders. */
export async function treeDiff(a: CasProject | null, b: CasProject, under = ''): Promise<{ added: string[]; removed: string[]; changed: string[] }> {
  const fa = a ? await a.flatten() : new Map<string, unknown>();
  const fb = await b.flatten();
  const pre = under ? `${under.replace(/\/+$/, '')}/` : '';
  const keep = (p: string) => !pre || p.startsWith(pre) || p === under;
  const sig = (e: unknown) => {
    const x = e as FlatEntry;
    return x.type === 'dir' ? `dir:${x.policy ?? ''}` : JSON.stringify([x.type, x.sha256 ?? x.root ?? '', x.size ?? 0, x.policy ?? '', x.mediaType ?? '']);
  };
  const isDir = (e: unknown) => (e as FlatEntry).type === 'dir';
  const out = { added: [] as string[], removed: [] as string[], changed: [] as string[] };
  for (const [p, e] of fb) {
    if (!keep(p)) continue;
    const o = fa.get(p);
    if (o === undefined) {
      if (!isDir(e) || ![...fb.keys()].some((k) => k.startsWith(`${p}/`))) out.added.push(isDir(e) ? `${p}/` : p);
    } else if (sig(o) !== sig(e)) out.changed.push(p);
  }
  for (const [p, e] of fa) {
    if (!keep(p) || fb.has(p)) continue;
    if (!isDir(e) || ![...fa.keys()].some((k) => k.startsWith(`${p}/`))) out.removed.push(isDir(e) ? `${p}/` : p);
  }
  for (const k of ['added', 'removed', 'changed'] as const) out[k].sort();
  return out;
}

const decoder = new TextDecoder('utf-8', { fatal: true });
function asText(bytes: Uint8Array): string | null {
  if (bytes.includes(0)) return null;
  try {
    return decoder.decode(bytes);
  } catch {
    return null;
  }
}

async function resolvePerson(api: ContentApi, who: string | undefined): Promise<{ id: string; name: string }> {
  const w = (who ?? '').trim();
  if (UUID.test(w)) return { id: w.toLowerCase(), name: w.toLowerCase() };
  if (!NAME.test(w)) throw new CasError('Cas:PathInvalid', '--with takes @name or an account id');
  const name = w.replace(/^@/, '');
  const r = await api.call<{ user?: { id?: string; username?: string } }>('GET', `/api/users/${encodeURIComponent(name)}`);
  if (!r.user?.id) throw new CasError('Cas:NotFound', `no account @${name}`);
  return { id: r.user.id, name: `@${r.user.username ?? name}` };
}

type Row = { id: string; displayName?: string; contentType?: string; size?: number | string | null; updatedAt?: string; parentName?: string | null; trashedAt?: string | null };
const rowLine = (r: Row) => `${r.id}  ${(r.contentType ?? '').padEnd(8)}  ${r.displayName ?? ''}${r.parentName ? `  (in ${r.parentName})` : ''}`;

const CAS_SUBS = new Set(['ls', 'cat', 'mounts', 'mount', 'unmount', 'update']);

/** Run one `files` subcommand. Returns the JSON document `--json` prints. */
export async function runFiles(fs: CasFs, api: ContentApi, sub: string, args: string[], opts: FilesOptions, io: FilesIo): Promise<unknown> {
  const open = (p: string): Promise<CasHandle> => fs.open(p);
  if (sub === 'get' || (sub === 'cat' && opts.output)) {
    const t = parseTarget(args[0] ?? '');
    if (!t.path) throw new CasError('Cas:PathInvalid', `${sub} <project>:<path> [-o <file>]`);
    const h = await open(t.project);
    const st = await h.stat(t.path);
    if (st.type !== 'file') throw new CasError('Cas:IsADirectory', `${t.path} is not a file`, { path: t.path });
    if (opts.output) {
      await io.writeFile(opts.output, h.readStream(t.path));
      io.out(`Saved ${t.path} (${st.size ?? 0} bytes) to ${opts.output}`);
    } else for await (const part of h.readStream(t.path)) io.write(part);
    return { path: t.path, size: st.size ?? 0, sha256: st.sha256, ...(opts.output ? { output: opts.output } : {}) };
  }
  if (CAS_SUBS.has(sub)) return runCas(fs, sub, args, opts, io);
  switch (sub) {
    case 'stat': {
      const t = parseTarget(args[0] ?? '');
      const st = await (await open(t.project)).stat(t.path);
      io.out(`${st.path || '/'}  ${st.type}${st.size !== undefined ? `  ${st.size} bytes` : ''}${st.sha256 ? `  ${st.sha256}` : ''}${st.mediaType ? `  ${st.mediaType}` : ''}`);
      return st;
    }
    case 'put': {
      const local = args[0];
      if (!local || !args[1]) throw new CasError('Cas:PathInvalid', 'put <local file> <project>:<path>');
      const t = parseTarget(args[1]);
      const base = local.split(/[\\/]/).pop() ?? local;
      const path = !t.path || t.path.endsWith('/') ? `${t.path}${base}` : t.path;
      const h = await open(t.project);
      let e: { sha256?: string; size: number };
      if (io.openFile) {
        // Read in slices: a file of any size is hashed and uploaded without being held whole in memory.
        const f = await io.openFile(local);
        try {
          e = await h.writeSource(path, f);
        } finally {
          await f.close();
        }
      } else e = await h.write(path, await io.readFile(local));
      const head = await h.commit(message(opts) ?? `Upload ${path}`);
      io.out(`Uploaded ${path} (${e.size} bytes)`);
      return { path, size: e.size, sha256: e.sha256, head };
    }
    case 'rm': {
      const t = parseTarget(args[0] ?? '');
      if (!t.path) throw new CasError('Cas:PathInvalid', 'rm <project>:<path> (a whole project goes to Trash with: files trash <id>)');
      const h = await open(t.project);
      await h.delete(t.path);
      const head = await h.commit(message(opts) ?? `Remove ${t.path}`);
      io.out(`Removed ${t.path} (still in the history: files log ${t.project})`);
      return { path: t.path, head };
    }
    case 'mv':
    case 'cp': {
      const t = parseTarget(args[0] ?? '');
      if (!t.path) throw new CasError('Cas:PathInvalid', `${sub} <project>:<from> <to>`);
      const to = samePath(t.project, args[1], sub);
      const h = await open(t.project);
      if (sub === 'mv') await h.move(t.path, to);
      else await h.copy(t.path, to);
      const head = await h.commit(message(opts) ?? `${sub === 'mv' ? 'Move' : 'Copy'} ${t.path} to ${to}`);
      io.out(`${sub === 'mv' ? 'Moved' : 'Copied'} ${t.path} to ${to}`);
      return { from: t.path, to, head };
    }
    case 'mkdir': {
      const t = parseTarget(args[0] ?? '');
      if (!t.path) throw new CasError('Cas:PathInvalid', 'mkdir <project>:<path>');
      const h = await open(t.project);
      await h.mkdir(t.path);
      const head = await h.commit(message(opts) ?? `New folder ${t.path}`);
      io.out(`Made ${t.path}/`);
      return { path: t.path, head };
    }
    case 'log': {
      const t = parseTarget(args[0] ?? '');
      const n = Math.min(500, Math.max(1, Number(opts.count) || 20));
      const { versions } = (await (await open(t.project)).history(n)) as { versions: Array<{ root: string; counter: number; message?: string | null; label?: string | null; createdAt?: string; author?: { username?: string } | null }> };
      for (const v of versions) {
        io.out(`${String(v.counter).padStart(5)}  ${v.root.slice(0, 12)}  ${(v.createdAt ?? '').slice(0, 19).replace('T', ' ')}  ${v.author?.username ? `@${v.author.username}` : ''}  ${v.label ? `[${v.label}] ` : ''}${v.message ?? ''}`.trimEnd());
      }
      return versions;
    }
    case 'diff': {
      const t = parseTarget(args[0] ?? '');
      if (!args[1]) throw new CasError('Cas:PathInvalid', 'diff <project>[:<path>] <version> [<version>]');
      const h = await open(t.project);
      const ra = await resolveVersion(h, args[1]);
      const rb = args[2] ? await resolveVersion(h, args[2]) : h.head;
      if (!rb) throw new CasError('Cas:NotFound', 'the project has no current version');
      const [a, b] = await Promise.all([h.at(ra), h.at(rb)]);
      if (t.path) {
        const stA = await a.stat(t.path).catch(() => null);
        const stB = await b.stat(t.path).catch(() => null);
        if ((stA && stA.type !== 'file') || (stB && stB.type !== 'file')) {
          const d = await treeDiff(a, b, t.path);
          printTree(io, d);
          return { from: ra, to: rb, path: t.path, ...d };
        }
        const ta = stA ? asText(await a.read(t.path)) : '';
        const tb = stB ? asText(await b.read(t.path)) : '';
        if (ta === null || tb === null) {
          const same = stA?.sha256 === stB?.sha256;
          io.out(same ? `${t.path}: no change` : `${t.path}: binary file changed (${stA?.size ?? 0} -> ${stB?.size ?? 0} bytes)`);
          return { from: ra, to: rb, path: t.path, binary: true, changed: !same };
        }
        const lines = lineDiff(ta, tb, { from: `${t.path}@${ra.slice(0, 12)}`, to: `${t.path}@${rb.slice(0, 12)}` });
        for (const l of lines) io.out(l);
        return { from: ra, to: rb, path: t.path, diff: lines };
      }
      const d = await treeDiff(a, b);
      printTree(io, d);
      return { from: ra, to: rb, ...d };
    }
    case 'restore': {
      const t = parseTarget(args[0] ?? '');
      if (!args[1]) throw new CasError('Cas:PathInvalid', 'restore <project> <version>');
      const h = await open(t.project);
      const root = await resolveVersion(h, args[1]);
      await h.restore(root, message(opts));
      io.out(`Restored ${root.slice(0, 12)} as the current version`);
      return { head: root };
    }
    case 'projects': {
      const r = await api.call<{ items: Row[] }>('GET', `/api/content?projects=1&owner=${opts.shared ? 'any' : 'me'}&limit=100&sort=newest`);
      for (const x of r.items ?? []) io.out(rowLine(x));
      return r.items ?? [];
    }
    case 'project': {
      if (args[0] !== 'create' || !args[1]?.trim()) throw new CasError('Cas:PathInvalid', 'project create <name> [--parent <folder id>]');
      const parentId = opts.parent ? contentId(opts.parent, '--parent takes a folder id') : undefined;
      const folder = await api.call<{ id: string }>('POST', '/api/content/folder', { displayName: args[1].trim(), ...(parentId ? { parentId } : {}) });
      await api.call('POST', `/api/casfs/projects/${folder.id}`);
      io.out(`Made project ${args[1].trim()}: ${folder.id}`);
      return { id: folder.id, name: args[1].trim() };
    }
    case 'search': {
      const q = args.join(' ').trim();
      if (!q) throw new CasError('Cas:PathInvalid', 'search <query>');
      const r = await api.call<{ items: Row[] }>('GET', `/api/content?q=${encodeURIComponent(q.slice(0, 200))}&owner=any&limit=50`);
      for (const x of r.items ?? []) io.out(rowLine(x));
      return r.items ?? [];
    }
    case 'share': {
      const id = contentId(args[0], 'share <id> --with <@name|id> --role viewer|editor, or share <id> --public');
      if (opts.public) {
        if (opts.role && opts.role !== 'viewer') throw new CasError('Cas:PathInvalid', 'a link opens read-only: --public takes no --role but viewer');
        await api.call('POST', `/api/content/${id}/grants`, { visibility: opts.listed ? 'public' : 'unlisted' });
        const link = await api.call<{ url?: string; shareUrl?: string }>('POST', `/api/content/${id}/share-link`, {});
        const url = link.url ?? link.shareUrl ?? null;
        io.out(`${opts.listed ? 'Public' : 'Anyone with the link can view'}${url ? `: ${url}` : ''}`);
        return { id, visibility: opts.listed ? 'public' : 'unlisted', url };
      }
      const role = opts.role ?? 'viewer';
      if (role !== 'viewer' && role !== 'editor') throw new CasError('Cas:PathInvalid', '--role viewer or editor');
      const who = await resolvePerson(api, opts.with);
      await api.call('POST', `/api/content/${id}/grants`, { grants: { add: [{ userId: who.id, role }] } });
      io.out(`Shared with ${who.name} as ${role}`);
      return { id, with: who.id, role };
    }
    case 'unshare': {
      const id = contentId(args[0], 'unshare <id> --with <@name|id>, or unshare <id> --public');
      if (opts.public) {
        await api.call('POST', `/api/content/${id}/grants`, { visibility: 'private' });
        io.out('The link no longer opens it');
        return { id, visibility: 'private' };
      }
      const who = await resolvePerson(api, opts.with);
      await api.call('POST', `/api/content/${id}/grants`, { grants: { remove: [{ userId: who.id }] } });
      io.out(`${who.name} no longer has access`);
      return { id, removed: who.id };
    }
    case 'shares': {
      const id = contentId(args[0], 'shares <id>');
      const r = await api.call<{ visibility?: string; grants?: Array<{ userId: string; username?: string; role: string; accountType?: string | null }>; canManage?: boolean }>('GET', `/api/content/${id}/grants`);
      io.out(`visibility: ${r.visibility ?? 'private'}`);
      for (const g of r.grants ?? []) io.out(`  @${g.username ?? g.userId}  ${g.role}${g.accountType === 'agent' ? '  (agent)' : ''}`);
      if (r.canManage === false) io.out('  (only the owner sees who else has access)');
      return r;
    }
    case 'trash': {
      if (args[0] === 'ls') {
        const r = await api.call<{ items: Row[] }>('GET', '/api/content?trash=1&limit=100');
        for (const x of r.items ?? []) io.out(`${rowLine(x)}${x.trashedAt ? `  trashed ${x.trashedAt.slice(0, 10)}` : ''}`);
        return r.items ?? [];
      }
      const id = contentId(args[0], 'trash <id>, or trash ls');
      const r = await api.call('POST', `/api/content/${id}/trash`);
      io.out(`Moved to Trash (files untrash ${id} brings it back)`);
      return r;
    }
    case 'untrash':
    case 'restore-trash': {
      const id = contentId(args[0], 'untrash <id>');
      const r = await api.call<{ restoredTo?: string | null; parentGone?: boolean }>('DELETE', `/api/content/${id}/trash`);
      io.out(r.parentGone ? 'Restored (its folder is gone, so it is back at the top level)' : 'Restored');
      return r;
    }
    case 'open': {
      const id = contentId(args[0], 'open <id>');
      const r = await api.call<{ workspaceId?: string; itemId?: string }>('POST', '/api/workspaces/add-content', { contentId: id });
      io.out('Opened on your workspace');
      return r;
    }
    default:
      throw new CasError(
        'Cas:PathInvalid',
        `unknown files command ${sub}: ls, stat, cat, get, put, rm, mv, cp, mkdir, log, diff, restore, mounts, mount, unmount, update, projects, project, search, share, unshare, shares, trash, untrash, open`,
      );
  }
}

function printTree(io: CasIo, d: { added: string[]; removed: string[]; changed: string[] }) {
  for (const p of d.added) io.out(`A  ${p}`);
  for (const p of d.removed) io.out(`D  ${p}`);
  for (const p of d.changed) io.out(`M  ${p}`);
  if (!d.added.length && !d.removed.length && !d.changed.length) io.out('no changes');
}
