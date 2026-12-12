/**
 * A portal small enough to run inside a test, for `robutler project clone | link | sync | undo`.
 *
 * It is a real HTTP server and a real WebSocket server on one local port:
 *  - HTTP: who you are, your project rows (one by id, or the listing), your project by handle, a published project by
 *    `@owner/handle`, and a project's current version (`GET /api/casfs/projects/<id>`, which the polling fallback asks);
 *  - WebSocket on `/ws`: `casfs.watch` answered with `casfs.watching` (or `casfs.watch_error`), then one
 *    `casfs.ref_moved` for every version made, whoever made it.
 *
 * The files themselves are held in memory, in one of two ways:
 *  - by default, `open(id)` is the project handle a test hands to the command (`ProjectDeps.openDraft`), with the
 *    platform's rules that matter here: a commit is refused when the project moved since the handle was opened, every
 *    commit is one entry in the history, and a restore is one more entry with the old version's files;
 *  - a project added with `store: true` is served over HTTP the way the platform serves one: blobs by hash
 *    (`HEAD`, ranged `GET`, `PUT` on `/blobs/<sha256>`), `POST /commit` as a compare-and-swap of the root, and
 *    `GET /versions`. The installed command, run as its own process, works against it with no test hook at all.
 */

import { createHash } from 'node:crypto';
import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { WebSocketServer, type WebSocket } from 'ws';

import type { ProjectHandle } from '../../../src/cli/project-command';

export interface FakeVersion {
  root: string;
  counter: number;
  message: string | null;
  files: Map<string, Buffer>;
}

export interface FakeProject {
  id: string;
  name: string;
  handle: string | null;
  /** Null: yours. A name: someone else's, published under it. */
  owner: string | null;
  versions: FakeVersion[];
  /** Present for a project served over HTTP: its blobs, and its versions by root. */
  store?: { blobs: Map<string, Buffer>; versions: Array<{ root: string; counter: number; message: string | null }> };
}

const sha = (bytes: Uint8Array): string => createHash('sha256').update(bytes).digest('hex');

function rootOf(files: Map<string, Buffer>): string {
  const h = createHash('sha256');
  for (const rel of [...files.keys()].sort()) h.update(`${rel}\u0000${sha(files.get(rel) as Buffer)}\n`);
  return h.digest('hex');
}

export class FakePortal {
  readonly projects = new Map<string, FakeProject>();
  readonly username = 'ada';
  /** `on`: the watch works. `off`: the portal answers that it does not offer it. `down`: the socket will not open. */
  watchMode: 'on' | 'off' | 'down' = 'on';
  /** Every request path the HTTP half served, in order. */
  readonly seen: string[] = [];
  baseUrl = '';
  /** How long `POST /commit` waits before it answers, for a test that needs a round to be under way. */
  commitDelayMs = 0;
  private server: Server | null = null;
  private wss: WebSocketServer | null = null;
  private readonly watchers = new Map<WebSocket, Set<string>>();

  add(id: string, name: string, files: Record<string, string> = {}, more: { handle?: string; owner?: string; store?: boolean } = {}): FakeProject {
    const project: FakeProject = { id, name, handle: more.handle ?? null, owner: more.owner ?? null, versions: [] };
    if (more.store) project.store = { blobs: new Map(), versions: [] };
    this.projects.set(id, project);
    if (Object.keys(files).length) this.commit(id, files, 'first version');
    return project;
  }

  head(id: string): string | null {
    const p = this.projects.get(id);
    if (p?.store) return p.store.versions.length ? p.store.versions[p.store.versions.length - 1].root : null;
    return p && p.versions.length ? p.versions[p.versions.length - 1].root : null;
  }

  files(id: string): Record<string, string> {
    const p = this.projects.get(id);
    const out: Record<string, string> = {};
    if (p && p.versions.length) for (const [rel, bytes] of p.versions[p.versions.length - 1].files) out[rel] = bytes.toString('utf8');
    return out;
  }

  messages(id: string): Array<string | null> {
    const p = this.projects.get(id);
    return (p?.store ? p.store.versions : (p?.versions ?? [])).map((v) => v.message);
  }

  /** A version made by someone else: `changes` maps a path to its new content, or to null to remove it. */
  commit(id: string, changes: Record<string, string | null>, message: string | null = null): string {
    const p = this.projects.get(id);
    if (!p) throw new Error(`no project ${id}`);
    const files = new Map(p.versions.length ? p.versions[p.versions.length - 1].files : []);
    for (const [rel, body] of Object.entries(changes)) {
      if (body === null) files.delete(rel);
      else files.set(rel, Buffer.from(body));
    }
    return this.addVersion(p, files, message);
  }

  private addVersion(p: FakeProject, files: Map<string, Buffer>, message: string | null): string {
    const root = rootOf(files);
    p.versions.push({ root, counter: p.versions.length + 1, message, files });
    this.announce(p.id, root);
    return root;
  }

  private announce(id: string, root: string): void {
    for (const [ws, ids] of this.watchers) {
      if (ids.has(id)) ws.send(JSON.stringify({ type: 'casfs.ref_moved', projectId: id, ref: 'main', from: null, to: null, root, actor: null }));
    }
  }

  /** The project handle the CLI works through. */
  open(id: string): ProjectHandle {
    const p = this.projects.get(id);
    if (!p) throw Object.assign(new Error('project not found'), { code: 'Cas:NotFound' });
    const at = p.versions.length;
    const work = new Map(at ? p.versions[at - 1].files : []);
    const portal = this;
    const moved = (): Error => Object.assign(new Error('the project changed'), { code: 'Cas:HeadMoved' });
    return {
      head: at ? p.versions[at - 1].root : null,
      async list(dir = '') {
        const prefix = dir ? `${dir}/` : '';
        const names = new Map<string, { name: string; type: string; size?: number; sha256?: string }>();
        for (const [file, bytes] of work) {
          if (!file.startsWith(prefix)) continue;
          const rest = file.slice(prefix.length);
          const name = rest.split('/')[0];
          if (rest.includes('/')) names.set(name, { name, type: 'dir' });
          else names.set(name, { name, type: 'file', size: bytes.length, sha256: sha(bytes) });
        }
        return [...names.values()];
      },
      async read(rel) {
        const bytes = work.get(rel);
        if (!bytes) throw new Error(`no ${rel}`);
        return new Uint8Array(bytes);
      },
      async write(rel, data) {
        work.set(rel, Buffer.from(data));
      },
      async delete(rel) {
        work.delete(rel);
      },
      async commit(message) {
        if (p.versions.length !== at) throw moved();
        this.head = portal.addVersion(p, new Map(work), message ?? null);
        return this.head;
      },
      async history(limit = 50) {
        return { versions: [...p.versions].reverse().slice(0, limit).map((v) => ({ root: v.root, counter: v.counter, message: v.message })) };
      },
      async restore(root, message) {
        if (p.versions.length !== at) throw moved();
        const old = p.versions.find((v) => v.root === root);
        if (!old) throw new Error(`no version ${root}`);
        this.head = portal.addVersion(p, new Map(old.files), message ?? null);
        return root;
      },
    };
  }

  async start(): Promise<void> {
    const row = (p: FakeProject) => ({ id: p.id, displayName: p.name, metadata: p.handle ? { projectSlug: p.handle } : {} });
    const mine = (): FakeProject[] => [...this.projects.values()].filter((p) => p.owner === null);
    this.server = createServer(async (req, res) => {
      const url = new URL(req.url ?? '/', 'http://local');
      this.seen.push(`${req.method} ${url.pathname}${url.search}`);
      const send = (status: number, body: unknown): void => void res.writeHead(status, { 'content-type': 'application/json' }).end(JSON.stringify(body));
      if (!req.headers.authorization) return send(401, { error: { code: 'unauthorized', message: 'Sign in.' } });
      let m: RegExpExecArray | null;
      // A project served the way the platform serves one: blobs by hash, a compare-and-swap commit, the versions.
      if ((m = /^\/api\/casfs\/projects\/([0-9a-f-]{36})\/(blobs\/[0-9a-f]{64}|commit|versions)$/.exec(url.pathname))) {
        const store = this.projects.get(m[1])?.store;
        if (!store) return send(404, { ok: false, error: { code: 'Cas:NotFound', message: 'not found' } });
        const chunks: Buffer[] = [];
        for await (const c of req) chunks.push(c as Buffer);
        const body = Buffer.concat(chunks);
        if (m[2].startsWith('blobs/')) {
          const sha256 = m[2].slice('blobs/'.length);
          if (req.method === 'PUT') {
            if (sha(body) !== sha256) return send(400, { ok: false, error: { code: 'Cas:HashMismatch', message: 'the bytes are not that hash' } });
            store.blobs.set(sha256, body);
            return send(200, { ok: true });
          }
          const blob = store.blobs.get(sha256);
          if (!blob) return send(404, { ok: false, error: { code: 'Cas:NotFound', message: 'no such blob' } });
          if (req.method === 'HEAD') return void res.writeHead(200, { 'content-length': String(blob.length) }).end();
          const range = /^bytes=(\d+)-(\d+)$/.exec(String(req.headers.range ?? ''));
          if (!range) return void res.writeHead(200, { 'content-type': 'application/octet-stream' }).end(blob);
          return void res.writeHead(206, { 'content-type': 'application/octet-stream' }).end(blob.subarray(Number(range[1]), Number(range[2]) + 1));
        }
        const head = store.versions.length ? store.versions[store.versions.length - 1].root : null;
        if (m[2] === 'versions') {
          const limit = Number(url.searchParams.get('limit') ?? '50');
          return send(200, { ok: true, versions: [...store.versions].reverse().slice(0, limit) });
        }
        const asked = JSON.parse(body.toString('utf8')) as { base: string | null; root: string; message?: string | null };
        if (this.commitDelayMs) await new Promise((resolve) => setTimeout(resolve, this.commitDelayMs));
        const now = store.versions.length ? store.versions[store.versions.length - 1].root : null;
        if ((asked.base ?? null) !== now || now !== head) return send(409, { ok: false, error: { code: 'Cas:HeadMoved', message: 'the project changed', args: { head: now } } });
        store.versions.push({ root: asked.root, counter: store.versions.length + 1, message: asked.message ?? null });
        this.announce(m[1], asked.root);
        return send(200, { ok: true, head: asked.root, counter: store.versions.length });
      }
      if (url.pathname === '/api/users/me') return send(200, { user: { username: this.username, accountType: 'human' } });
      if (url.pathname === '/api/content') {
        const id = url.searchParams.get('id');
        return send(200, { items: mine().filter((p) => !id || p.id === id).map(row) });
      }
      if ((m = /^\/api\/casfs\/projects\/by-handle\/([^/]+)$/.exec(url.pathname))) {
        const hit = mine().find((p) => p.handle === m?.[1]);
        return hit ? send(200, { projectId: hit.id }) : send(404, { error: { code: 'not_found', message: 'Not found' } });
      }
      if ((m = /^\/api\/casfs\/published\/@([^/]+)\/([^/]+)$/.exec(url.pathname))) {
        const hit = [...this.projects.values()].find((p) => p.owner === decodeURIComponent(m?.[1] ?? '') && p.handle === m?.[2]);
        return hit ? send(200, { projectId: hit.id, root: this.head(hit.id) }) : send(404, { error: { code: 'not_found', message: 'Not found' } });
      }
      if ((m = /^\/api\/casfs\/projects\/([0-9a-f-]{36})$/.exec(url.pathname))) {
        const p = this.projects.get(m[1]);
        return p ? send(200, { ok: true, projectId: p.id, head: this.head(p.id), counter: p.versions.length }) : send(404, { error: { code: 'not_found', message: 'Not found' } });
      }
      return send(404, { error: { code: 'not_found', message: 'Not found' } });
    });
    this.wss = new WebSocketServer({ noServer: true });
    this.server.on('upgrade', (req, socket, head) => {
      const url = new URL(req.url ?? '/', 'http://local');
      if (this.watchMode === 'down' || url.pathname !== '/ws' || !url.searchParams.get('token')) return void socket.destroy();
      this.wss?.handleUpgrade(req, socket, head, (ws) => {
        this.watchers.set(ws, new Set());
        ws.on('close', () => this.watchers.delete(ws));
        ws.on('message', (data) => {
          const frame = JSON.parse(data.toString()) as { type?: string; projectId?: string };
          if (frame.type !== 'casfs.watch' || typeof frame.projectId !== 'string') return;
          if (this.watchMode === 'off') return void ws.send(JSON.stringify({ type: 'casfs.watch_error', projectId: frame.projectId, code: 'casfs_watch_off', message: 'off' }));
          if (!this.projects.has(frame.projectId)) return void ws.send(JSON.stringify({ type: 'casfs.watch_error', projectId: frame.projectId, code: 'not_found', message: 'not found' }));
          this.watchers.get(ws)?.add(frame.projectId);
          ws.send(JSON.stringify({ type: 'casfs.watching', projectId: frame.projectId, refs: ['main'] }));
        });
      });
    });
    await new Promise<void>((resolve) => this.server?.listen(0, '127.0.0.1', resolve));
    this.baseUrl = `http://127.0.0.1:${(this.server.address() as AddressInfo).port}`;
  }

  /** How many sockets are watching `id` right now. */
  watching(id: string): number {
    return [...this.watchers.values()].filter((ids) => ids.has(id)).length;
  }

  /** Close every watch socket, as a restart of the portal would. */
  dropSockets(): void {
    for (const ws of this.watchers.keys()) ws.terminate();
  }

  async stop(): Promise<void> {
    for (const ws of this.watchers.keys()) ws.terminate();
    this.wss?.close();
    await new Promise<void>((resolve) => (this.server ? this.server.close(() => resolve()) : resolve()));
  }
}
