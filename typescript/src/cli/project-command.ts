/**
 * `robutler project`: publish one of your own projects so that anyone (or anyone with the link) can read a fixed
 * version of it by a stable name.
 *
 *   project create <name> [--handle <slug>]            a new project you own; prints its id
 *   project push [<dir>] --project <id|@me/slug> [--dry-run] [-m <message>] [--force]
 *                                                      copy a folder into the project as its next version
 *   project pull [<dir>] --project <id|@me/slug> [--dry-run] [--take <mine|theirs>]
 *                                                      bring the project's current version into a folder, merged with your edits
 *   project release --project <id|@me/slug> [--note <text>]
 *                                                      the current version becomes the next release
 *   project visibility <public|unlisted|private> --project <id|@me/slug> [--yes]
 *   project handle <slug> --project <id|@me/slug>      name it @you/<slug>
 *   project show <id|@owner/slug>                      id, owner, handle, visibility, release
 *   project fork <@owner/slug> [--name <name>]         a new project of yours holding that project's newest release
 *
 * WHAT A PUBLISHED PROJECT IS. A project you created, released at least once, and readable by anyone (public) or by
 * anyone with its id or name (unlisted). Readers get its RELEASES, which stay put while you keep pushing new versions;
 * `@owner/slug` always names the newest release. An app can open it by that name.
 *
 * WHAT THESE COMMANDS WILL NOT DO, by design:
 *  - PUBLISHING IS A PERSON'S ACT. `release`, `visibility` and `handle` refuse an API key, an agent's key and an account
 *    that is not a person's before any request that changes something (`assertPerson`), and the portal applies the same
 *    rule itself: only the person who created the project publishes it.
 *  - MAKING SOMETHING PUBLIC IS NEVER SILENT. `visibility public` and `visibility unlisted` print the project's name and
 *    how many files it holds, then ask. Without a terminal to ask at, they need `--yes`, so a script cannot publish a
 *    project by accident.
 *  - A PUSH IS FILES ONLY. The same upload as `robutler app push`, without anything app-specific: no manifest, no
 *    libraries, no draft name. Symbolic links are refused; at most 5000 files and 256 MB per push.
 *
 * A FOLDER AND ITS PROJECT STAY IN STEP BY A BASE, AND A PUSH NEVER OVERWRITES WHAT IT HAS NOT SEEN. `pull` and `push` both
 * leave `.robutler/project.json` in the folder: the project's id, the version the folder was last in step with (the base)
 * and that version's files by hash. `.robutler` is never sent as a project file. Without the check, a push after someone
 * else's edit would replace their work without a word.
 *  - `push` sends only what the folder changed against the base. When the project is no longer at the base it refuses
 *    (`moved_head`), names both versions and says the fix: pull, then push. A folder with no base may fill an empty project
 *    or one that already holds the same files; onto anything else it refuses (`no_base`). `--force` skips the check,
 *    by name: the project is made to match the folder.
 *  - `pull` is a three-way merge by file, the base against the folder and the project: a file only the project changed is
 *    taken, a file only you changed is kept, and a file both changed differently is a conflict. A conflict is reported by
 *    path and nothing in the folder changes; `--take mine` or `--take theirs` settles every conflicting file one way, by
 *    your word. Nothing is merged inside a file.
 *  - What `pull` writes is checked first: a path the project names that a folder cannot safely hold (a `..`, a backslash,
 *    a `.git` or `.robutler` segment) is never written and is said by name, and every file is checked against its hash.
 *
 * A FORK COPIES NOTHING. `fork` makes a new, empty project of yours, then asks the portal to start it from the published
 * release (the same files, stored once for everyone); the source is never changed, and your copy is private until you
 * publish it yourself. Only a person signed in as themselves makes one, as for publishing.
 *
 * `--project @me/<slug>` is found by one question to the portal (your own projects carrying that handle), not by paging
 * through every project you have.
 *
 * `runProject` takes everything it touches as `ProjectDeps`, so the tests drive every command against a local server
 * with no network, no keystore and no terminal.
 */

import { createHash } from 'node:crypto';
import * as fs from 'node:fs';
import * as path from 'node:path';

import { AppApi, AppCliError, assertPerson, clean, cleanWithout } from './app-api';
import { jsonFailureLine } from './output';

/** What these commands need of a project's files. The SDK's project handle is one. */
export interface ProjectHandle {
  head: string | null;
  list(path?: string): Promise<Array<{ name: string; type: string; size?: number; sha256?: string }>>;
  read(path: string): Promise<Uint8Array>;
  write(path: string, data: Uint8Array): Promise<unknown>;
  delete(path: string): Promise<void>;
  commit(message?: string | null): Promise<string>;
}

export const PROJECT_USAGE = `robutler project - publish your own projects

Usage:
  robutler project <command> [args] [options]

Commands:
  create <name>                 Make a new project you own and print its id
  push [dir]                    Copy a folder into the project as its next version
  pull [dir]                    Bring the project's current version into a folder, merged with your edits
  release                       Make the project's current version its next release
  visibility <level>            public, unlisted (anyone with the link) or private
  handle <slug>                 Name the project @you/<slug>
  show <id|@owner/slug>         Show a project's owner, handle, visibility and release
  fork <@owner/slug>            Make a new project of yours from a published project's newest release

Options:
      --project <id|@me/slug>   The project to act on (or ROBUTLER_PROJECT_ID)
      --handle <slug>           create: also name it @you/<slug>
      --dry-run                 push, pull: say what would change and change nothing
      --force                   push: make the project match the folder, whatever changed in it since
      --take <mine|theirs>      pull: for files changed both here and in the project, keep yours or take the project's
  -m, --message <text>          push: the version's message
      --note <text>             release: the release's note
      --yes                     visibility: do not ask (needed without a terminal for public and unlisted)
      --name <name>             fork: the name of your new project (the handle when absent)
`;

export interface ProjectOptions {
  project?: string;
  handle?: string;
  dryRun?: boolean;
  force?: boolean;
  take?: string;
  message?: string;
  note?: string;
  yes?: boolean;
  name?: string;
}

export interface ProjectDeps {
  cwd: string;
  env: Record<string, string | undefined>;
  baseUrl: string;
  token: string | null;
  out(line: string): void;
  err(line: string): void;
  fetch?: typeof fetch;
  /** The project's files, as a project handle (the SDK's `CasFs.platform(...).open(id)`). */
  openDraft(projectId: string): Promise<ProjectHandle>;
  /** True when a person is at a terminal to answer a question. */
  isTTY: boolean;
  /** Ask a yes/no question at the terminal. */
  confirm?(question: string): Promise<boolean>;
}

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const SLUG = /^[a-z0-9][a-z0-9-]{0,63}$/;
const OWNER = /^@?[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
const NAME = /^[^\u0000-\u001f/\\]{1,120}$/;
const VISIBILITIES = ['public', 'unlisted', 'private'] as const;
const PUSH_SKIP = new Set(['.git', '.robutler', 'node_modules', '.DS_Store']);
const PUSH_MAX_FILES = 5000;
const PUSH_MAX_BYTES = 256 * 1024 * 1024;

interface Ctx {
  deps: ProjectDeps;
  api: AppApi;
  opts: ProjectOptions;
  json: boolean;
  say(line: string): void;
}

const usage = (message: string) => new AppCliError('usage', message, 'Run `robutler project --help`.', 2);
const record = (v: unknown): Record<string, unknown> => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {});
const text = (v: unknown, max = 200): string => (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean' ? clean(v, max) : '');

/** Run `robutler project <command> <args...>`. Returns the process exit code. */
export async function runProject(input: { command?: string; args?: string[]; options?: ProjectOptions; json?: boolean }, deps: ProjectDeps): Promise<number> {
  const json = input.json === true;
  try {
    if (!input.command || input.command === 'help') {
      deps.out(PROJECT_USAGE);
      return input.command ? 0 : 2;
    }
    const ctx: Ctx = {
      deps,
      api: new AppApi({ baseUrl: deps.baseUrl, token: deps.token, fetch: deps.fetch }),
      opts: input.options ?? {},
      json,
      say: (line) => {
        if (!json) deps.out(line);
      },
    };
    const data = await dispatch(ctx, input.command, input.args ?? []);
    if (json) deps.out(JSON.stringify({ ok: true, data }, null, 2));
    return 0;
  } catch (error) {
    const e =
      error instanceof AppCliError
        ? error
        : new AppCliError(clean((error as { code?: unknown })?.code, 80) || 'failed', cleanWithout((error as Error)?.message, deps.token ? [deps.token] : []) || 'The command failed.');
    if (json) {
      deps.out(JSON.stringify({ ok: false, error: { code: e.code, message: e.message, ...(e.fix ? { fix: e.fix } : {}) } }, null, 2));
      deps.err(jsonFailureLine(e.message, e.fix));
    } else {
      deps.err(e.message);
      if (e.fix) deps.err(e.fix);
    }
    return e.exitCode;
  }
}

async function dispatch(ctx: Ctx, command: string, args: string[]): Promise<unknown> {
  switch (command) {
    case 'create':
      return create(ctx, args);
    case 'push':
      return push(ctx, args);
    case 'pull':
      return pull(ctx, args);
    case 'release':
      return release(ctx, args);
    case 'visibility':
      return visibility(ctx, args);
    case 'handle':
      return handle(ctx, args);
    case 'show':
      return show(ctx, args);
    case 'fork':
      return fork(ctx, args);
    default:
      throw usage(`Unknown command: project ${clean(command, 60)}`);
  }
}

function requireSignIn(ctx: Ctx): void {
  if (!ctx.api.token) throw new AppCliError('not_signed_in', `You are not signed in to ${ctx.api.portalHost}.`, 'Run `robutler login`.');
}

// ---------------------------------------------------------------------------
// Which project
// ---------------------------------------------------------------------------

interface OwnRow {
  id: string;
  name: string;
  handle: string | null;
}

/** One of your own projects' rows (name and handle), by id. */
async function ownRow(ctx: Ctx, id: string): Promise<OwnRow> {
  const { body } = await ctx.api.request('GET', `/api/content?id=${id}&projects=1&owner=me&limit=1`);
  const row = record((Array.isArray(body.items) ? body.items : [])[0]);
  if (!row.id) throw new AppCliError('not_found', `No project ${id} of yours on ${ctx.api.portalHost}.`, 'Check the id with `robutler files projects`.');
  const meta = record(row.metadata);
  return { id, name: text(row.displayName, 120) || id, handle: typeof meta.projectSlug === 'string' && SLUG.test(meta.projectSlug) ? meta.projectSlug : null };
}

/**
 * `--project` (or ROBUTLER_PROJECT_ID) as one of YOUR projects: an id, or `@me/<slug>` / `@<your name>/<slug>`, found
 * among your own projects (the newest few hundred) by the handle stored on each.
 */
async function ownProject(ctx: Ctx, synced?: string | null): Promise<OwnRow> {
  // `synced`: the project a folder's own record names, for a push or a pull in a folder that was pulled before.
  const raw = (ctx.opts.project ?? ctx.deps.env.ROBUTLER_PROJECT_ID ?? synced ?? '').trim();
  if (!raw) throw usage('Name the project: --project <id> or --project @me/<handle>.');
  requireSignIn(ctx);
  if (UUID.test(raw)) return ownRow(ctx, raw.toLowerCase());
  const m = /^@([^/]+)\/([^/]+)$/.exec(raw);
  if (!m || !OWNER.test(m[1]) || !SLUG.test(m[2])) throw usage('A project is an id, or @me/<handle>.');
  const slug = m[2];
  let me: string | null = null;
  if (m[1].toLowerCase() !== 'me') {
    const body = (await ctx.api.request('GET', '/api/users/me')).body;
    const who = record(body.user ?? body);
    me = text(who.username, 80).toLowerCase();
    if (m[1].replace(/^@/, '').toLowerCase() !== me) throw usage(`@${clean(m[1], 64)}/${slug} is not one of your projects; use @me/<handle> or an id.`);
  }
  // One question: the portal answers which of YOUR projects carries the handle (the oldest, when two do).
  const { status, body } = await ctx.api.request('GET', `/api/casfs/projects/by-handle/${slug}`, { accept: [404] });
  const id = status === 404 ? '' : text(body.projectId, 64).toLowerCase();
  if (!UUID.test(id)) throw new AppCliError('not_found', `None of your projects is named ${slug}.`, 'Set it with `robutler project handle <slug> --project <id>`.');
  return ownRow(ctx, id);
}

// ---------------------------------------------------------------------------
// create
// ---------------------------------------------------------------------------

async function create(ctx: Ctx, args: string[]): Promise<unknown> {
  const name = (args[0] ?? '').trim();
  if (args.length !== 1 || !NAME.test(name)) throw usage('Usage: robutler project create <name> [--handle <slug>]');
  const slug = ctx.opts.handle;
  if (slug !== undefined && !SLUG.test(slug)) throw usage('A handle is 1 to 64 lower case letters, digits and "-", starting with a letter or digit.');
  requireSignIn(ctx);
  const folder = record((await ctx.api.request('POST', '/api/content/folder', { body: { displayName: name } })).body);
  const id = text(folder.id, 64).toLowerCase();
  if (!UUID.test(id)) throw new AppCliError('bad_answer', `${ctx.api.portalHost} answered without a folder id.`);
  await ctx.api.request('POST', `/api/casfs/projects/${id}`);
  ctx.say(`Made project ${clean(name, 120)}: ${id}. It is private.`);
  let handleSet: string | null = null;
  if (slug) {
    await assertPerson(ctx.api, 'name a project');
    const h = record((await ctx.api.request('PUT', `/api/casfs/projects/${id}/handle`, { body: { slug } })).body);
    handleSet = `@${text(h.owner, 80)}/${slug}`;
    ctx.say(`Named it ${handleSet}.`);
  }
  ctx.say(`Next: \`robutler project push <dir> --project ${id}\`.`);
  return { id, name, ...(handleSet ? { handle: handleSet } : {}) };
}

// ---------------------------------------------------------------------------
// push
// ---------------------------------------------------------------------------

/** Every file under `dir`, as forward-slash paths. A symbolic link is refused by name. */
export function walkProjectFolder(dir: string): Map<string, string> {
  const files = new Map<string, string>();
  const visit = (abs: string, rel: string): void => {
    for (const entry of fs.readdirSync(abs, { withFileTypes: true }).sort((a, b) => (a.name < b.name ? -1 : 1))) {
      if (PUSH_SKIP.has(entry.name)) continue;
      const childAbs = path.join(abs, entry.name);
      const childRel = rel ? `${rel}/${entry.name}` : entry.name;
      if (entry.isSymbolicLink()) throw new AppCliError('symlink', `${childRel} is a symbolic link. A project's files are plain files.`);
      if (entry.isDirectory()) visit(childAbs, childRel);
      else if (entry.isFile()) {
        files.set(childRel, childAbs);
        if (files.size > PUSH_MAX_FILES) throw new AppCliError('too_many_files', `More than ${PUSH_MAX_FILES} files in one push.`);
      }
    }
  };
  visit(dir, '');
  return files;
}

async function walkRemote(draft: ProjectHandle, at = '', found = new Map<string, { size?: number; sha256?: string }>()): Promise<Map<string, { size?: number; sha256?: string }>> {
  for (const entry of await draft.list(at)) {
    const rel = at ? `${at}/${entry.name}` : entry.name;
    if (entry.type === 'dir') await walkRemote(draft, rel, found);
    // A mount is another project's files, placed here; a push neither rewrites nor removes it.
    else if (entry.type === 'file') found.set(rel, { size: entry.size, sha256: entry.sha256 });
  }
  return found;
}

// The folder's own record of the project it is in step with. Never a project file (PUSH_SKIP holds `.robutler`).
const SYNC_DIR = '.robutler';
const SYNC_FILE = 'project.json';
const SYNC_KIND = 'robutler.project-sync/1';
const SHA = /^[0-9a-f]{64}$/;

export interface SyncRecord {
  project: string;
  /** The version (root) the folder was last in step with; null for a project that had none. */
  base: string | null;
  /** That version's files, path to sha256. */
  files: Record<string, string>;
}

/** A path a folder can safely hold: plain segments, none of them `.`, `..` or a name a push skips. */
export function safeProjectPath(rel: string): boolean {
  if (typeof rel !== 'string' || !rel || rel.length > 1024 || /[\\\u0000-\u001f]/.test(rel) || rel.startsWith('/')) return false;
  return rel.split('/').every((seg) => seg !== '' && seg !== '.' && seg !== '..' && !PUSH_SKIP.has(seg));
}

/** `.robutler/project.json` of `dir`, or null when the folder has none. A record that does not read is an error, never a quiet "no base". */
export function readSyncRecord(dir: string): SyncRecord | null {
  const file = path.join(dir, SYNC_DIR, SYNC_FILE);
  let raw: string;
  try {
    if (fs.lstatSync(path.join(dir, SYNC_DIR)).isSymbolicLink() || fs.lstatSync(file).isSymbolicLink()) throw new AppCliError('bad_sync_record', `${SYNC_DIR}/${SYNC_FILE} is a symbolic link.`, `Remove ${SYNC_DIR} and pull again.`);
    raw = fs.readFileSync(file, 'utf8');
  } catch (error) {
    if (error instanceof AppCliError) throw error;
    if ((error as NodeJS.ErrnoException).code === 'ENOENT' || (error as NodeJS.ErrnoException).code === 'ENOTDIR') return null;
    throw error;
  }
  const bad = () => new AppCliError('bad_sync_record', `${SYNC_DIR}/${SYNC_FILE} does not read as this folder's record of its project.`, `Remove ${SYNC_DIR} and run \`robutler project pull\` again.`);
  let v: Record<string, unknown>;
  try {
    v = record(JSON.parse(raw));
  } catch {
    throw bad();
  }
  const files = record(v.files);
  if (v.kind !== SYNC_KIND || typeof v.project !== 'string' || !UUID.test(v.project) || !(v.base === null || (typeof v.base === 'string' && SHA.test(v.base)))) throw bad();
  const out: Record<string, string> = {};
  for (const [rel, sha] of Object.entries(files)) {
    if (!safeProjectPath(rel) || typeof sha !== 'string' || !SHA.test(sha)) throw bad();
    out[rel] = sha;
  }
  return { project: v.project.toLowerCase(), base: v.base as string | null, files: out };
}

function writeSyncRecord(dir: string, rec: SyncRecord): void {
  const at = path.join(dir, SYNC_DIR);
  fs.mkdirSync(at, { recursive: true });
  if (fs.lstatSync(at).isSymbolicLink()) throw new AppCliError('bad_sync_record', `${SYNC_DIR} is a symbolic link.`);
  const sorted: Record<string, string> = {};
  for (const rel of Object.keys(rec.files).sort()) sorted[rel] = rec.files[rel];
  const tmp = path.join(at, `${SYNC_FILE}.tmp`);
  fs.writeFileSync(tmp, `${JSON.stringify({ kind: SYNC_KIND, project: rec.project, base: rec.base, files: sorted }, null, 2)}\n`);
  fs.renameSync(tmp, path.join(at, SYNC_FILE));
}

const sha256Hex = (bytes: Uint8Array): string => createHash('sha256').update(bytes).digest('hex');
const short = (root: string | null): string => (root ? root.slice(0, 12) : 'no version');

async function push(ctx: Ctx, args: string[]): Promise<unknown> {
  if (args.length > 1) throw usage('Usage: robutler project push [dir] --project <id|@me/slug>');
  const dir = path.resolve(ctx.deps.cwd, args[0] ?? '.');
  if (!fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) throw new AppCliError('no_folder', `${dir} is not a folder.`);
  const force = ctx.opts.force === true;
  const dryRun = ctx.opts.dryRun === true;
  let rec = readSyncRecord(dir);
  const project = await ownProject(ctx, rec?.project);
  if (rec && rec.project !== project.id) {
    if (!force) throw new AppCliError('other_project', `This folder was last in step with another project (${rec.project}), not ${clean(project.name, 120)}.`, 'Push it from a folder of its own, or add --force to make this project match the folder.');
    rec = null;
  }
  const local = walkProjectFolder(dir);
  let total = 0;
  for (const abs of local.values()) total += fs.statSync(abs).size;
  if (total > PUSH_MAX_BYTES) throw new AppCliError('too_large', `The folder holds ${Math.round(total / 1048576)} MB; a push takes at most ${PUSH_MAX_BYTES / 1048576} MB.`);
  const draft = await ctx.deps.openDraft(project.id);
  const head = draft.head ?? null;
  // THE BASE CHECK. The folder knows one version of the project; anything the project gained since is not in the folder,
  // and a push must not remove it. Asked before a single byte is read for sending.
  if (!force && rec && head !== rec.base) {
    throw new AppCliError(
      'moved_head',
      `${clean(project.name, 120)} changed since this folder was last in step with it: the project is at ${short(head)} (${head ?? 'no version'}), the folder is based on ${short(rec.base)} (${rec.base ?? 'no version'}). Nothing was sent.`,
      'Run `robutler project pull` to merge what changed into the folder, then push again.',
    );
  }
  const remote = await walkRemote(draft);
  const based = !force && rec ? rec.files : null;
  const written: string[] = [];
  const hashes: Record<string, string> = {};
  const staged: Array<{ rel: string; bytes: Buffer }> = [];
  let unchanged = 0;
  for (const [rel, abs] of local) {
    const bytes = fs.readFileSync(abs);
    const sha = sha256Hex(bytes);
    hashes[rel] = sha;
    const there = remote.get(rel);
    // With a base, a file is sent when the FOLDER changed it; without one (an empty project, or --force), when it differs.
    const same = based ? based[rel] === sha || (there !== undefined && there.sha256 === sha) : there !== undefined && there.size === bytes.length && there.sha256 === sha;
    if (same) {
      unchanged += 1;
      continue;
    }
    written.push(rel);
    if (!dryRun) staged.push({ rel, bytes });
  }
  // With a base, only what the folder once held and no longer does is removed; without one, the project matches the folder.
  const removed = (based ? Object.keys(based) : [...remote.keys()]).filter((rel) => !local.has(rel) && remote.has(rel));
  const changed = written.length + removed.length > 0;
  if (!force && !rec && changed && remote.size > 0) {
    throw new AppCliError(
      'no_base',
      `${clean(project.name, 120)} already holds ${remote.size} file${remote.size === 1 ? '' : 's'}, and this folder has never been in step with it, so a push could replace work that is not in the folder. Nothing was sent.`,
      'Run `robutler project pull` here first, or add --force to make the project match this folder.',
    );
  }
  if (!dryRun) {
    for (const { rel, bytes } of staged) await draft.write(rel, new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
    for (const rel of removed) await draft.delete(rel);
  }
  const message = typeof ctx.opts.message === 'string' && ctx.opts.message.trim() ? ctx.opts.message.trim().slice(0, 2000) : null;
  const next = dryRun || !changed ? head : await draft.commit(message);
  if (!dryRun) {
    // The folder is now in step with what it sent. A record that cannot be written does not undo the push: it is said.
    try {
      writeSyncRecord(dir, { project: project.id, base: next, files: hashes });
    } catch (error) {
      ctx.deps.err(`Note: the push is done, but ${SYNC_DIR}/${SYNC_FILE} could not be written (${clean((error as Error)?.message, 160)}). Run \`robutler project pull\` before the next push.`);
    }
  }
  if (dryRun) {
    for (const rel of written) ctx.say(`  write   ${clean(rel, 300)}`);
    for (const rel of removed) ctx.say(`  remove  ${clean(rel, 300)}`);
    ctx.say(`Would write ${written.length} and remove ${removed.length} (${unchanged} unchanged) in ${clean(project.name, 120)}. Nothing was sent.`);
  } else if (!changed) {
    ctx.say(`${clean(project.name, 120)} already holds these ${unchanged} files. Nothing was sent.`);
  } else {
    ctx.say(`Pushed to ${clean(project.name, 120)}: ${written.length} written, ${removed.length} removed, ${unchanged} unchanged.`);
    ctx.say(`Version: ${text(next, 64)}. Nothing is released; \`robutler project release\` does that.`);
  }
  return { project: project.id, dryRun, written, removed, unchanged, head: text(next, 64) || null, base: rec ? rec.base : null, forced: force };
}

// ---------------------------------------------------------------------------
// pull
// ---------------------------------------------------------------------------

const TAKES = ['mine', 'theirs'] as const;

async function pull(ctx: Ctx, args: string[]): Promise<unknown> {
  if (args.length > 1) throw usage('Usage: robutler project pull [dir] --project <id|@me/slug> [--take <mine|theirs>]');
  const take = ctx.opts.take;
  if (take !== undefined && !(TAKES as readonly string[]).includes(take)) throw usage('--take is mine (keep your files) or theirs (take the project\'s).');
  const dir = path.resolve(ctx.deps.cwd, args[0] ?? '.');
  const exists = fs.existsSync(dir);
  if (exists && !fs.statSync(dir).isDirectory()) throw new AppCliError('no_folder', `${dir} is not a folder.`);
  const dryRun = ctx.opts.dryRun === true;
  const rec = exists ? readSyncRecord(dir) : null;
  const project = await ownProject(ctx, rec?.project);
  if (rec && rec.project !== project.id) throw new AppCliError('other_project', `This folder was last in step with another project (${rec.project}), not ${clean(project.name, 120)}.`, 'Pull it into a folder of its own.');
  // The folder is read whole first: a symbolic link anywhere in it is refused here, so nothing below writes through one.
  const local = exists ? walkProjectFolder(dir) : new Map<string, string>();
  const mine = new Map<string, string>();
  for (const [rel, abs] of local) mine.set(rel, sha256Hex(fs.readFileSync(abs)));
  const draft = await ctx.deps.openDraft(project.id);
  const head = draft.head ?? null;
  const listed = await walkRemote(draft);
  const theirs = new Map<string, string>();
  const unsafe: string[] = [];
  for (const [rel, entry] of listed) {
    if (!safeProjectPath(rel)) unsafe.push(rel);
    else theirs.set(rel, typeof entry.sha256 === 'string' && SHA.test(entry.sha256) ? entry.sha256 : `unlisted:${rel}`);
  }
  const base = rec ? rec.files : {};
  // THREE WAYS, BY FILE: the base, the folder, the project. undefined is "no such file" on that side.
  const write: string[] = [];
  const remove: string[] = [];
  const kept: string[] = [];
  const conflicts: string[] = [];
  for (const rel of [...new Set([...Object.keys(base), ...mine.keys(), ...theirs.keys()])].sort()) {
    const b = base[rel];
    const l = mine.get(rel);
    const r = theirs.get(rel);
    if (l === r) continue;
    let theirsWins: boolean;
    if (l === b) theirsWins = true;
    else if (r === b) theirsWins = false;
    else {
      conflicts.push(rel);
      if (!take) continue;
      theirsWins = take === 'theirs';
    }
    if (!theirsWins) kept.push(rel);
    else if (r === undefined) remove.push(rel);
    else write.push(rel);
  }
  if (conflicts.length && !take) {
    const names = conflicts.slice(0, 20).map((rel) => clean(rel, 200)).join(', ');
    throw new AppCliError(
      'conflict',
      `${conflicts.length} file${conflicts.length === 1 ? '' : 's'} changed both in this folder and in ${clean(project.name, 120)}: ${names}${conflicts.length > 20 ? `, and ${conflicts.length - 20} more` : ''}. Nothing in the folder was changed.`,
      'Keep your files with `robutler project pull --take mine`, or take the project\'s with `--take theirs`.',
    );
  }
  // A file where the other side needs a folder (or the reverse) cannot be merged by file: said by both names, nothing changed.
  const after = new Set([...mine.keys()].filter((rel) => !remove.includes(rel)));
  for (const rel of write) after.add(rel);
  for (const rel of after) {
    const segs = rel.split('/');
    for (let i = 1; i < segs.length; i++) {
      const up = segs.slice(0, i).join('/');
      if (after.has(up)) throw new AppCliError('path_clash', `${clean(up, 200)} is a file on one side and a folder on the other (${clean(rel, 200)}). Nothing in the folder was changed.`, 'Rename or remove one of them, then pull again.');
    }
  }
  const files: Record<string, string> = {};
  for (const [rel, sha] of theirs) if (SHA.test(sha)) files[rel] = sha;
  if (!dryRun) {
    fs.mkdirSync(dir, { recursive: true });
    for (const rel of remove) {
      fs.rmSync(path.join(dir, rel), { force: true });
      // An emptied folder goes with its last file; the first one that still holds something stops the walk.
      for (let up = path.dirname(rel); up && up !== '.'; up = path.dirname(up)) {
        try {
          fs.rmdirSync(path.join(dir, up));
        } catch {
          break;
        }
      }
    }
    for (const rel of write) {
      const bytes = await draft.read(rel);
      const sha = sha256Hex(bytes);
      const want = theirs.get(rel);
      if (want && SHA.test(want) && want !== sha) throw new AppCliError('hash_mismatch', `${clean(rel, 200)} did not arrive as the file the project lists. The folder is partly updated; its record is unchanged.`, 'Run `robutler project pull` again.');
      files[rel] = sha;
      const abs = path.join(dir, rel);
      fs.mkdirSync(path.dirname(abs), { recursive: true });
      fs.writeFileSync(abs, bytes);
    }
    writeSyncRecord(dir, { project: project.id, base: head, files });
  }
  for (const rel of unsafe) ctx.deps.err(`Note: not written, because a folder cannot safely hold this path: ${clean(rel, 300)}`);
  if (dryRun) {
    for (const rel of write) ctx.say(`  write   ${clean(rel, 300)}`);
    for (const rel of remove) ctx.say(`  remove  ${clean(rel, 300)}`);
    for (const rel of kept) ctx.say(`  keep    ${clean(rel, 300)} (yours)`);
    ctx.say(`Would write ${write.length} and remove ${remove.length}, keeping ${kept.length} of yours. Nothing was changed.`);
  } else if (!write.length && !remove.length) {
    ctx.say(`${dir} is in step with ${clean(project.name, 120)} at ${short(head)}${kept.length ? `, with ${kept.length} change${kept.length === 1 ? '' : 's'} of yours to push` : ''}.`);
  } else {
    ctx.say(`Pulled ${clean(project.name, 120)} into ${dir}: ${write.length} written, ${remove.length} removed, ${kept.length} of yours kept.`);
    ctx.say(`Version: ${text(head, 64) || 'none'}.${kept.length ? ' `robutler project push` sends yours.' : ''}`);
  }
  if (conflicts.length) ctx.say(`${conflicts.length} file${conflicts.length === 1 ? '' : 's'} changed on both sides; ${take === 'theirs' ? "the project's were taken" : 'yours were kept'}: ${conflicts.slice(0, 20).map((rel) => clean(rel, 200)).join(', ')}`);
  return { project: project.id, dir, dryRun, written: write, removed: remove, kept, conflicts, take: take ?? null, unsafe, head: text(head, 64) || null, base: rec ? rec.base : null };
}

// ---------------------------------------------------------------------------
// release, visibility, handle
// ---------------------------------------------------------------------------

async function release(ctx: Ctx, args: string[]): Promise<unknown> {
  if (args.length) throw usage('Usage: robutler project release --project <id|@me/slug> [--note <text>]');
  const project = await ownProject(ctx);
  await assertPerson(ctx.api, 'release a project');
  const head = text(record((await ctx.api.request('GET', `/api/casfs/projects/${project.id}`)).body).head, 64);
  if (!head) throw new AppCliError('empty_project', `${clean(project.name, 120)} has no files yet.`, `Push some first: robutler project push <dir> --project ${project.id}`);
  const note = typeof ctx.opts.note === 'string' && ctx.opts.note.trim() ? ctx.opts.note.trim().slice(0, 200) : undefined;
  const r = record((await ctx.api.request('POST', `/api/casfs/projects/${project.id}/release`, { body: { expectHead: head, ...(note ? { note } : {}) } })).body);
  if (r.changed === false) ctx.say(`${clean(project.name, 120)} is already released at this version (${text(r.tag, 40)}).`);
  else ctx.say(`Released ${clean(project.name, 120)} as ${text(r.tag, 40)} (${text(r.root, 64)}).`);
  ctx.say(project.handle ? `Readers open it as the newest release of its handle once it is public or unlisted.` : 'Name it with `robutler project handle <slug>` to give readers a stable name.');
  // What did not stop the release but should be said (today: the cover named in project.json). On stderr, even under
  // --json, so a person always sees it; the JSON answer carries the same list.
  const warnings = (Array.isArray(r.warnings) ? r.warnings : []).slice(0, 20).map((w) => ({ code: text(record(w).code, 60), message: text(record(w).message, 300) })).filter((w) => w.message);
  for (const w of warnings) ctx.deps.err(`Note: ${w.message}`);
  return { project: project.id, root: text(r.root, 64), releaseCommit: text(r.releaseCommit, 64), number: Number(r.number) || null, tag: text(r.tag, 40), changed: r.changed !== false, warnings };
}

async function countFiles(ctx: Ctx, id: string): Promise<number> {
  return (await walkRemote(await ctx.deps.openDraft(id))).size;
}

async function visibility(ctx: Ctx, args: string[]): Promise<unknown> {
  const level = args[0];
  if (args.length !== 1 || !(VISIBILITIES as readonly string[]).includes(level)) throw usage('Usage: robutler project visibility <public|unlisted|private> --project <id|@me/slug> [--yes]');
  const project = await ownProject(ctx);
  await assertPerson(ctx.api, "change who can read a project");
  if (level !== 'private') {
    const files = await countFiles(ctx, project.id);
    const who = level === 'public' ? 'anyone' : 'anyone with its id or name';
    // Printed even under --json (on stderr), so a person always sees what they open.
    ctx.deps.err(`${clean(project.name, 120)} (${project.id}, ${files} file${files === 1 ? '' : 's'}) becomes readable by ${who}: its releases, and its current version.`);
    if (ctx.opts.yes !== true) {
      if (!ctx.deps.isTTY || !ctx.deps.confirm) {
        throw new AppCliError('confirm_required', `Making a project ${level} needs a yes.`, `Run it at a terminal, or add --yes: robutler project visibility ${level} --project ${project.id} --yes`);
      }
      if (!(await ctx.deps.confirm(`Make it ${level}?`))) throw new AppCliError('cancelled', 'Nothing was changed.');
    }
  }
  const r = record((await ctx.api.request('PUT', `/api/casfs/projects/${project.id}/visibility`, { body: { visibility: level } })).body);
  ctx.say(`${clean(project.name, 120)} is now ${level}.`);
  if (level === 'private' && r.anonymousReadable === true) ctx.say('A folder it sits in is public or unlisted, so it can still be read through that folder.');
  return { project: project.id, visibility: level, anonymousReadable: r.anonymousReadable === true };
}

async function handle(ctx: Ctx, args: string[]): Promise<unknown> {
  const slug = args[0];
  if (args.length !== 1 || !SLUG.test(slug)) throw usage('Usage: robutler project handle <slug> --project <id>; a handle is 1 to 64 lower case letters, digits and "-".');
  const project = await ownProject(ctx);
  await assertPerson(ctx.api, 'name a project');
  const r = record((await ctx.api.request('PUT', `/api/casfs/projects/${project.id}/handle`, { body: { slug } })).body);
  const name = `@${text(r.owner, 80)}/${slug}`;
  ctx.say(r.changed === false ? `${clean(project.name, 120)} is already ${name}.` : `${clean(project.name, 120)} is now ${name}.`);
  return { project: project.id, handle: name, changed: r.changed !== false };
}

// ---------------------------------------------------------------------------
// show
// ---------------------------------------------------------------------------

async function show(ctx: Ctx, args: string[]): Promise<unknown> {
  const ref = (args[0] ?? '').trim();
  if (args.length !== 1 || !ref) throw usage('Usage: robutler project show <id|@owner/slug>');
  let id: string;
  if (UUID.test(ref)) id = ref.toLowerCase();
  else {
    const m = /^@?([^/]+)\/([^/]+)$/.exec(ref);
    if (!m || !OWNER.test(m[1]) || !SLUG.test(m[2])) throw usage('A project is an id, or @owner/<handle>.');
    if (m[1].toLowerCase() === 'me') id = (await ownProject({ ...ctx, opts: { ...ctx.opts, project: ref } })).id;
    else {
      const { status, body } = await ctx.api.request('GET', `/api/casfs/published/${encodeURIComponent(m[1])}/${m[2]}`, { accept: [404] });
      if (status === 404) throw new AppCliError('not_found', `Nothing is published as @${clean(m[1], 64)}/${m[2]}.`, 'A handle names a project only once it is released and public or unlisted.');
      id = text(body.projectId, 64).toLowerCase();
      if (!UUID.test(id)) throw new AppCliError('bad_answer', `${ctx.api.portalHost} answered without a project id.`);
    }
  }
  const s = record((await ctx.api.request('GET', `/api/casfs/projects/${id}/release`)).body);
  const rel = record(s.release);
  ctx.say(`project      ${id}`);
  if (text(s.owner)) ctx.say(`owner        @${text(s.owner, 80)}`);
  if (text(s.handle)) ctx.say(`handle       @${text(s.owner, 80)}/${text(s.handle, 64)}`);
  if (text(s.visibility)) ctx.say(`visibility   ${text(s.visibility, 20)}${s.anonymousReadable === true && s.visibility === 'private' ? ' (readable through a folder it sits in)' : ''}`);
  ctx.say(`published    ${s.published === true ? 'yes' : 'no'}`);
  ctx.say(rel.root ? `release      ${text(rel.number, 10)} (${text(rel.root, 64)})` : 'release      none');
  return {
    projectId: id,
    published: s.published === true,
    ...(text(s.owner) ? { owner: text(s.owner, 80) } : {}),
    ...(text(s.handle) ? { handle: text(s.handle, 64) } : {}),
    ...(text(s.visibility) ? { visibility: text(s.visibility, 20) } : {}),
    release: rel.root ? { root: text(rel.root, 64), commit: text(rel.commit, 64), number: Number(rel.number) || null } : null,
  };
}

// ---------------------------------------------------------------------------
// fork
// ---------------------------------------------------------------------------

/** `@owner/slug` (or `owner/slug`, or `@me/slug` for your own) as the published release it names now. */
async function resolvePublished(ctx: Ctx, ref: string): Promise<{ owner: string; slug: string; projectId: string; root: string }> {
  const m = /^@?([^/]+)\/([^/]+)$/.exec(ref);
  if (!m || !OWNER.test(m[1]) || !SLUG.test(m[2])) throw usage('Usage: robutler project fork <@owner/slug> [--name <name>]');
  let owner = m[1].replace(/^@/, '');
  if (owner.toLowerCase() === 'me') {
    const body = (await ctx.api.request('GET', '/api/users/me')).body;
    owner = text(record(body.user ?? body).username, 80);
    if (!OWNER.test(owner)) throw new AppCliError('bad_answer', `${ctx.api.portalHost} answered without your user name.`);
  }
  const { status, body } = await ctx.api.request('GET', `/api/casfs/published/@${encodeURIComponent(owner)}/${m[2]}`, { accept: [404] });
  if (status === 404) throw new AppCliError('not_found', `Nothing is published as @${clean(owner, 64)}/${m[2]}.`, 'A handle names a project only once it is released and public or unlisted.');
  const projectId = text(body.projectId, 64).toLowerCase();
  const root = text(body.root, 64);
  if (!UUID.test(projectId) || !/^[0-9a-f]{64}$/.test(root)) throw new AppCliError('bad_answer', `${ctx.api.portalHost} answered without a release.`);
  return { owner, slug: m[2], projectId, root };
}

async function fork(ctx: Ctx, args: string[]): Promise<unknown> {
  const ref = (args[0] ?? '').trim();
  if (args.length !== 1 || !ref) throw usage('Usage: robutler project fork <@owner/slug> [--name <name>]');
  const name = typeof ctx.opts.name === 'string' && ctx.opts.name.trim() ? ctx.opts.name.trim() : null;
  if (name !== null && !NAME.test(name)) throw usage('A project name is 1 to 120 characters, without "/" or "\\".');
  const shape = /^@?([^/]+)\/([^/]+)$/.exec(ref);
  if (!shape || !OWNER.test(shape[1]) || !SLUG.test(shape[2])) throw usage('Usage: robutler project fork <@owner/slug> [--name <name>]');
  requireSignIn(ctx);
  // The portal refuses anyone else too; asked first so nothing is made for a key that could not finish.
  await assertPerson(ctx.api, 'remix a project');
  const src = await resolvePublished(ctx, ref);
  const title = name ?? src.slug;
  const folder = record((await ctx.api.request('POST', '/api/content/folder', { body: { displayName: title } })).body);
  const id = text(folder.id, 64).toLowerCase();
  if (!UUID.test(id)) throw new AppCliError('bad_answer', `${ctx.api.portalHost} answered without a folder id.`);
  await ctx.api.request('POST', `/api/casfs/projects/${id}`);
  let r: Record<string, unknown>;
  try {
    r = record((await ctx.api.request('POST', `/api/casfs/projects/${id}/fork-published`, { body: { sourceProjectId: src.projectId, root: src.root } })).body);
  } catch (error) {
    // The empty project stays (nothing is deleted on someone's behalf); say which one it is.
    ctx.deps.err(`Made the empty project ${clean(title, 120)} (${id}), but it could not be started from @${clean(src.owner, 64)}/${src.slug}.`);
    throw error;
  }
  ctx.say(`Made ${clean(title, 120)} (${id}) from @${clean(src.owner, 64)}/${src.slug}, release ${text(r.head, 64) || src.root}. It is yours and private.`);
  ctx.say(`Next: \`robutler project push <dir> --project ${id}\` to change it.`);
  return { id, name: title, source: { owner: src.owner, handle: src.slug, projectId: src.projectId, root: src.root }, head: text(r.head, 64) || null, commit: text(r.commit, 64) || null };
}
