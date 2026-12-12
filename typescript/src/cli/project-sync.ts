/**
 * `robutler project clone | link | sync | undo`: a folder on this machine that stays in step with a project.
 *
 *   project clone <project> [dir]              a new (or empty) folder holding the project's current version
 *   project link [dir] --project <project>     tie a folder that already has files to a project that already exists
 *   project sync [dir] [--take mine|theirs]    one round: pull (merge by file), then push (what the folder changed)
 *   project sync [dir] --watch                 rounds, for as long as it runs: after your saves, and when the project moves
 *   project undo [N]                           take back the last N versions sync made, then bring the folder along
 *
 * NOTHING HERE MOVES FILES BY A RULE OF ITS OWN. A round is the `pull` and the `push` of project-command.ts, with
 * their checks: a pull merges three ways by file against the base the folder records, and a push refuses a project
 * that moved since that base. What this file adds is when they run, and what happens to a conflict.
 *
 * LINK NEVER MERGES AND NEVER OVERWRITES. An empty project takes the folder as its first version. A project holding
 * exactly the folder's files only gets the base recorded. Anything else is refused, and the refusal names the two
 * commands that decide it: `pull` (merge) or `push --force` (the folder wins).
 *
 * ONE QUIET MOMENT, ONE VERSION. With `--watch` the folder is watched recursively. Saves are collected until nothing
 * has changed for 1.5 seconds, and the whole batch becomes one version with the message `sync: N files`. A tool that
 * writes forty files in a burst makes one version, not forty.
 *
 * HOW A CHANGE IN THE PROJECT ARRIVES. Over the portal's socket: `casfs.watch` for the project, then one
 * `casfs.ref_moved` per settled change. The portal never replays what was missed, so every time the watch is confirmed
 * the project's version is asked for once. A portal that does not offer the watch (or a socket that will not open)
 * is not an error: the version is then asked for every 15 seconds until the watch is confirmed.
 *
 * A CONFLICT WAITS FOR A PERSON. A file changed both here and in the project keeps your content. The project's is
 * written beside it as `<name>.portal-<8 hex of its hash>` (`<name>.portal-deleted`, empty, when the project removed
 * the file), and the path is HELD: no push sends it or removes it. It is released when you delete the side file (your
 * content is then sent), or by `sync --take mine` or `sync --take theirs`. Side files are never sent.
 *
 * UNDO IS ONE MORE VERSION. `undo` restores the version before the last N sync versions as the new current version,
 * the way `files restore` does, so nothing leaves the history and an undo can itself be taken back with
 * `files restore`. It only walks back over versions that sync made: when the newest version is something else (a
 * push with a message, an edit made in an app), it refuses and says what that version is.
 *
 * A STOP IS CLEAN. On the stop signal (Ctrl-C at a terminal) the loop takes no new round. A round that is under way
 * finishes: what it was sending is sent and the record is written whole (a temporary file, renamed). Saves still
 * waiting for their quiet moment are not sent; the last line names them, path by path. The lock is removed, so the
 * next `sync --watch` starts at once.
 *
 * ONE WATCHER PER FOLDER. `sync --watch` writes `.robutler/sync.lock` with its process id. While that process lives,
 * a second watcher is refused, `sync --take` settles the held files and leaves the sending to the watcher, and `undo`
 * leaves the pulling to it.
 */

import * as fs from 'node:fs';
import * as path from 'node:path';

import { AppCliError, clean } from './app-api';
import {
  ANSWERED,
  type Ctx,
  type ProjectOptions,
  type PullResult,
  type PushResult,
  type RoundOptions,
  type WatchSocket,
  folderRules,
  hashFile,
  liveHolds,
  ownProject,
  pull,
  push,
  readSyncRecord,
  safeProjectPath,
  settleHolds,
  usage,
  walkProjectFolder,
  walkRemote,
  writeSyncRecord,
} from './project-command';
import { IGNORE_FILE, IGNORE_SEED } from './project-ignore';

type Project = NonNullable<RoundOptions['project']>;

const QUIET_MS = 1500;
const POLL_MS = 15_000;
const LOCK_FILE = 'sync.lock';
const SYNC_MESSAGE = /^sync: \d+ files?$/;
const UNDO_MESSAGE = /^undo: /;

const plural = (n: number, word = 'file'): string => `${n} ${word}${n === 1 ? '' : 's'}`;
const short = (root: string | null): string => (root ? root.slice(0, 8) : 'no version');
const names = (list: string[], max = 5): string => `${list.slice(0, max).map((rel) => clean(rel, 200)).join(', ')}${list.length > max ? `, and ${list.length - max} more` : ''}`;
const localClock = (): string => new Date().toTimeString().slice(0, 8);

/** The same command context, silent, with only the options a round takes. `push` and `pull` return what they did. */
function quiet(ctx: Ctx, opts: ProjectOptions = {}): Ctx {
  return { ...ctx, opts: { gitignore: ctx.opts.gitignore, ...opts }, json: false, say: () => undefined };
}

function folder(ctx: Ctx, arg: string | undefined): string {
  const dir = path.resolve(ctx.deps.cwd, arg ?? '.');
  if (!fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) throw new AppCliError('no_folder', `${dir} is not a folder.`);
  return dir;
}

// ---------------------------------------------------------------------------
// git alongside
// ---------------------------------------------------------------------------

/**
 * When `dir` is inside a git work tree, make git leave `.robutler/` alone by a line in the repository's own
 * `info/exclude`, which is never committed. `.gitignore` is the project's to write, so it is not touched. Returns the
 * file that now carries the line, or null when the folder is not in a work tree.
 */
export function excludeFromGit(dir: string): string | null {
  let at = dir;
  for (;;) {
    const dotGit = path.join(at, '.git');
    let stat: fs.Stats | null = null;
    try {
      stat = fs.lstatSync(dotGit);
    } catch {
      stat = null;
    }
    if (stat) {
      let gitDir = dotGit;
      if (stat.isFile()) {
        // A linked work tree or a submodule: `.git` is a file naming the real directory, whose `commondir` names the shared one.
        const m = /^gitdir: (.+)$/m.exec(fs.readFileSync(dotGit, 'utf8'));
        if (!m) return null;
        gitDir = path.resolve(at, m[1].trim());
        try {
          gitDir = path.resolve(gitDir, fs.readFileSync(path.join(gitDir, 'commondir'), 'utf8').trim());
        } catch {
          // No commondir: this directory is the repository's own.
        }
      } else if (!stat.isDirectory()) return null;
      const file = path.join(gitDir, 'info', 'exclude');
      let body = '';
      try {
        body = fs.readFileSync(file, 'utf8');
      } catch {
        body = '';
      }
      if (!body.split(/\r?\n/).some((line) => line.trim() === '.robutler/')) {
        fs.mkdirSync(path.dirname(file), { recursive: true });
        fs.writeFileSync(file, `${body}${body && !body.endsWith('\n') ? '\n' : ''}.robutler/\n`);
      }
      return file;
    }
    const up = path.dirname(at);
    if (up === at) return null;
    at = up;
  }
}

function tryExcludeFromGit(ctx: Ctx, dir: string): string | null {
  try {
    return excludeFromGit(dir);
  } catch (error) {
    ctx.deps.err(`Note: could not add .robutler/ to git's info/exclude (${clean((error as Error)?.message, 160)}). Keep .robutler out of your commits by hand.`);
    return null;
  }
}

// ---------------------------------------------------------------------------
// clone
// ---------------------------------------------------------------------------

export async function clone(ctx: Ctx, args: string[]): Promise<unknown> {
  // `clone <project> [dir]`; with `--project`, the one argument left is the folder.
  const flagged = (ctx.opts.project ?? '').trim();
  const ref = flagged || (args[0] ?? '').trim();
  if (flagged) args = ['', ...args];
  if (!ref || args.length > 2) throw usage('Usage: robutler project clone <project> [dir]');
  if (ctx.opts.dryRun || ctx.opts.force) throw usage('clone takes a project, a folder and --gitignore.');
  const project = await ownProject({ ...ctx, opts: { ...ctx.opts, project: ref } }, null, { others: true });
  const fallback = project.handle ?? (project.name === project.id ? project.id : project.name.replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^[-.]+|-+$/g, '') || project.id);
  const dir = path.resolve(ctx.deps.cwd, args[1] ?? fallback);
  if (fs.existsSync(dir)) {
    if (!fs.statSync(dir).isDirectory()) throw new AppCliError('no_folder', `${dir} is not a folder.`);
    if (fs.readdirSync(dir).length) throw new AppCliError('not_empty', `${dir} already holds files. A clone goes into a new or empty folder.`, `To tie this folder to the project, run \`robutler project link --project ${project.id}\` in it.`);
  }
  const pulled = await pull(quiet(ctx), [dir], { project });
  let seeded = false;
  if (!fs.existsSync(path.join(dir, IGNORE_FILE))) {
    fs.writeFileSync(path.join(dir, IGNORE_FILE), IGNORE_SEED);
    seeded = true;
  }
  // The record names the rules now in use.
  const rec = readSyncRecord(dir);
  if (rec) {
    const { rules, gitignore } = folderRules(ctx, dir, rec);
    writeSyncRecord(dir, { ...rec, gitignore, ignore: rules.hash });
  }
  tryExcludeFromGit(ctx, dir);
  ctx.say(`Cloned ${clean(project.name, 120)} into ${dir}: ${plural(pulled.written.length)}, version ${short(pulled.head)}.`);
  if (seeded) ctx.say(`Wrote ${IGNORE_FILE} (.git/ and node_modules/). It is a project file: the next push or sync sends it.`);
  ctx.say('Next: `robutler project sync --watch` in that folder keeps the two in step.');
  return { project: project.id, dir, files: pulled.written, head: pulled.head, ignoreFile: seeded };
}

// ---------------------------------------------------------------------------
// link
// ---------------------------------------------------------------------------

export async function link(ctx: Ctx, args: string[]): Promise<unknown> {
  if (args.length > 1) throw usage('Usage: robutler project link [dir] --project <project>');
  if (ctx.opts.force) throw usage('link never overwrites. Use `robutler project push --force` to make the project match the folder.');
  if (!(ctx.opts.project ?? ctx.deps.env.ROBUTLER_PROJECT_ID ?? '').trim()) throw usage('Name the project: robutler project link [dir] --project <project>');
  const dir = folder(ctx, args[0]);
  const dryRun = ctx.opts.dryRun === true;
  const rec = readSyncRecord(dir);
  const project = await ownProject(ctx, null, { others: true });
  if (rec && rec.project !== project.id) throw new AppCliError('other_project', `This folder is already tied to another project (${rec.project}), not ${clean(project.name, 120)}.`, 'Remove its .robutler folder to tie it anew.');
  const excluded = dryRun ? null : tryExcludeFromGit(ctx, dir);
  const done = (state: string, head: string | null, more: Record<string, unknown> = {}) => ({ project: project.id, dir, state, head, dryRun, gitExclude: excluded, ...more });
  if (rec) {
    ctx.say(`${dir} is already tied to ${clean(project.name, 120)}, at ${short(rec.base)}.`);
    return done('already', rec.base);
  }
  const { rules, gitignore } = folderRules(ctx, dir, null);
  const local = walkProjectFolder(dir, rules);
  const draft = await ctx.deps.openDraft(project.id);
  const head = draft.head ?? null;
  const remote = new Map<string, { size?: number; sha256?: string }>();
  for (const [rel, entry] of await walkRemote(draft)) if (safeProjectPath(rel) && !rules.ignored(rel)) remote.set(rel, entry);

  // An empty project: the folder becomes its first version, the way a push with no base fills one.
  if (remote.size === 0) {
    if (dryRun) {
      ctx.say(`${clean(project.name, 120)} is empty: the ${plural(local.size)} of ${dir} would become its first version. Nothing was sent.`);
      return done('first_version', head, { files: [...local.keys()] });
    }
    if (local.size === 0) {
      writeSyncRecord(dir, { project: project.id, base: head, files: {}, gitignore, ignore: rules.hash, watch: head });
      ctx.say(`Tied ${dir} to ${clean(project.name, 120)}. Both are empty.`);
      return done('empty', head);
    }
    const pushed = await push(quiet(ctx), [dir], { project, autoMessage: (n) => `link: ${plural(n)}` });
    ctx.say(`Tied ${dir} to ${clean(project.name, 120)}: its ${plural(pushed.written.length)} became the first version, ${short(pushed.head)}.`);
    return done('first_version', pushed.head, { files: pushed.written });
  }

  // The same files on both sides: only the base is recorded. Nothing is sent and nothing in the folder changes.
  const hashes: Record<string, string> = {};
  const onlyHere: string[] = [];
  const onlyThere: string[] = [];
  const differ: string[] = [];
  for (const [rel, abs] of local) {
    hashes[rel] = hashFile(ctx, abs).sha;
    const there = remote.get(rel);
    if (!there) onlyHere.push(rel);
    else if (there.sha256 !== hashes[rel]) differ.push(rel);
  }
  for (const rel of remote.keys()) if (!local.has(rel)) onlyThere.push(rel);
  if (onlyHere.length + onlyThere.length + differ.length === 0) {
    if (!dryRun) writeSyncRecord(dir, { project: project.id, base: head, files: hashes, gitignore, ignore: rules.hash, watch: head });
    ctx.say(`${dryRun ? 'Would tie' : 'Tied'} ${dir} to ${clean(project.name, 120)} at ${short(head)}: the same ${plural(local.size)} on both sides, nothing sent.`);
    return done('same', head);
  }
  const parts = [
    onlyHere.length ? `${plural(onlyHere.length)} only here (${names(onlyHere, 3)})` : '',
    onlyThere.length ? `${plural(onlyThere.length)} only in the project (${names(onlyThere, 3)})` : '',
    differ.length ? `${plural(differ.length)} that differ (${names(differ, 3)})` : '',
  ].filter(Boolean);
  throw new AppCliError(
    'differs',
    `${dir} and ${clean(project.name, 120)} do not hold the same files: ${parts.join('; ')}. Nothing was changed.`,
    `Merge the project into the folder with \`robutler project pull --project ${project.id}\`, or make the project match the folder with \`robutler project push --force --project ${project.id}\`.`,
  );
}

// ---------------------------------------------------------------------------
// One watcher per folder
// ---------------------------------------------------------------------------

function lockPath(dir: string): string {
  return path.join(dir, '.robutler', LOCK_FILE);
}

/** True while the process that wrote the folder's lock is still running. */
export function watcherAlive(dir: string): boolean {
  let pid = 0;
  try {
    pid = Number((JSON.parse(fs.readFileSync(lockPath(dir), 'utf8')) as { pid?: unknown }).pid);
  } catch {
    return false;
  }
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    // EPERM: the process exists and belongs to someone else.
    return (error as NodeJS.ErrnoException).code === 'EPERM';
  }
}

function takeLock(dir: string): () => void {
  if (watcherAlive(dir)) throw new AppCliError('already_syncing', `A \`robutler project sync --watch\` is already running in ${dir}.`, 'Stop that one first (Ctrl-C in its terminal).');
  const file = lockPath(dir);
  const mine = JSON.stringify({ pid: process.pid, since: new Date().toISOString() });
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, `${mine}\n`);
  return () => {
    try {
      if (fs.readFileSync(file, 'utf8').trim() === mine) fs.rmSync(file, { force: true });
    } catch {
      // Already gone.
    }
  };
}

// ---------------------------------------------------------------------------
// One round, and what it did
// ---------------------------------------------------------------------------

interface RoundFacts {
  pulls: PullResult[];
  pushed: PushResult | null;
}

const movedHead = (error: unknown): boolean => {
  const code = (error as { code?: unknown })?.code;
  return code === 'moved_head' || code === 'Cas:HeadMoved';
};

/**
 * Pull, then (when `send`) push. A project that moves between the two is not an error: the push refuses, and the
 * round starts over from the pull, a few times at most.
 */
async function round(ctx: Ctx, dir: string, project: Project, options: { take?: string; send: boolean }): Promise<RoundFacts> {
  const pulls: PullResult[] = [];
  for (let attempt = 0; ; attempt++) {
    pulls.push(await pull(quiet(ctx, attempt === 0 && options.take ? { take: options.take } : {}), [dir], { project, sides: true }));
    if (!options.send) return { pulls, pushed: null };
    try {
      return { pulls, pushed: await push(quiet(ctx), [dir], { project, autoMessage: (n) => `sync: ${plural(n)}` }) };
    } catch (error) {
      if (!movedHead(error) || attempt >= 3) throw error;
    }
  }
}

interface Reporter {
  (event: string, fields: Record<string, unknown>, line: string): void;
}

const heldSuffix = (held: string[]): string => (held.length ? ` (${plural(held.length, 'conflict')} held: ${names(held)})` : '');

/** One status line per thing a round did; returns how many it printed. */
function report(facts: RoundFacts, emit: Reporter): number {
  let lines = 0;
  const say: Reporter = (event, fields, line) => {
    lines += 1;
    emit(event, fields, line);
  };
  const last = facts.pulls[facts.pulls.length - 1];
  const heldNow = facts.pushed ? facts.pushed.held : last ? last.held : [];
  for (const p of facts.pulls) {
    for (const s of p.sides) say('conflict', { path: s.path, side: s.side }, `conflict: ${clean(s.path, 200)} changed on both sides; yours is kept, the project's is beside it as ${clean(s.side, 220)}`);
    const n = p.written.length + p.removed.length;
    if (n) say('pulled', { files: n, root: p.head, written: p.written, removed: p.removed, held: p.held }, `pulled ${plural(n)} <- ${short(p.head)}${heldSuffix(p.held)}`);
  }
  const settled = [...new Set(facts.pulls.flatMap((p) => p.settled))].filter((rel) => !heldNow.includes(rel));
  if (settled.length) say('settled', { paths: settled, held: heldNow }, `settled ${plural(settled.length, 'conflict')}: ${names(settled)}`);
  if (facts.pushed) {
    const n = facts.pushed.written.length + facts.pushed.removed.length;
    if (n) say('pushed', { files: n, root: facts.pushed.head, written: facts.pushed.written, removed: facts.pushed.removed, held: facts.pushed.held }, `pushed ${plural(n)} -> ${short(facts.pushed.head)}${heldSuffix(facts.pushed.held)}`);
  }
  return lines;
}

function summary(project: Project, dir: string, facts: RoundFacts): Record<string, unknown> {
  const last = facts.pulls[facts.pulls.length - 1];
  return {
    project: project.id,
    dir,
    pulled: { written: facts.pulls.flatMap((p) => p.written), removed: facts.pulls.flatMap((p) => p.removed), head: last?.head ?? null },
    pushed: facts.pushed ? { written: facts.pushed.written, removed: facts.pushed.removed, head: facts.pushed.head } : null,
    conflicts: facts.pulls.flatMap((p) => p.sides),
    held: facts.pushed ? facts.pushed.held : (last?.held ?? []),
    head: facts.pushed?.head ?? last?.head ?? null,
  };
}

// ---------------------------------------------------------------------------
// sync
// ---------------------------------------------------------------------------

export async function sync(ctx: Ctx, args: string[]): Promise<unknown> {
  if (args.length > 1) throw usage('Usage: robutler project sync [dir] [--watch] [--take <mine|theirs>]');
  const take = ctx.opts.take;
  if (take !== undefined && take !== 'mine' && take !== 'theirs') throw usage("--take is mine (keep your files) or theirs (take the project's).");
  if (ctx.opts.dryRun || ctx.opts.force) throw usage('sync takes --watch, --take and --gitignore. `robutler project pull --dry-run` and `push --dry-run` show what a round would do.');
  const dir = folder(ctx, args[0]);
  const rec = readSyncRecord(dir);
  if (!rec) throw new AppCliError('not_linked', `${dir} is not tied to a project yet.`, 'Run `robutler project link --project <project>` here, or `robutler project clone <project>` for a new folder.');
  const project = await ownProject(ctx, rec.project, { others: true });
  if (project.id !== rec.project) throw new AppCliError('other_project', `This folder is tied to another project (${rec.project}), not ${clean(project.name, 120)}.`, 'Sync it from a folder of its own.');

  if (watcherAlive(dir)) {
    // A second watcher is refused by name (takeLock throws).
    if (ctx.opts.watch) takeLock(dir);
    // The watcher owns the rounds. Settling is file work it will see like any other save.
    const settled = take ? settleHolds(dir, rec, take) : [];
    if (take) ctx.say(settled.length ? `Settled ${plural(settled.length, 'conflict')} (${take}): ${names(settled)}. The sync that is running here sends the result.` : 'Nothing is held here.');
    else ctx.say(`A \`robutler project sync --watch\` is already running in ${dir}; it does this.`);
    return { project: project.id, dir, running: true, settled };
  }

  if (ctx.opts.watch) return watch(ctx, dir, project, take);

  const clock = ctx.deps.sync?.clock ?? localClock;
  const facts = await round(ctx, dir, project, { take, send: true });
  const data = summary(project, dir, facts);
  const lines = report(facts, (_event, _fields, line) => ctx.say(`${clock()} ${line}`));
  if (!lines) ctx.say(`${clock()} in step at ${short(data.head as string | null)}${heldSuffix(data.held as string[])}`);
  return data;
}

/** The paths the folder holds differently from its record: what the next push would write or remove. No network. */
export function unsentPaths(ctx: Ctx, dir: string): string[] {
  const rec = readSyncRecord(dir);
  const { rules } = folderRules(ctx, dir, rec);
  const held = liveHolds(dir, rec);
  const local = walkProjectFolder(dir, rules);
  const files = rec ? rec.files : {};
  const out: string[] = [];
  for (const [rel, abs] of local) if (!held.has(rel) && hashFile(ctx, abs).sha !== files[rel]) out.push(rel);
  for (const rel of Object.keys(files)) if (!local.has(rel) && !held.has(rel) && !rules.ignored(rel)) out.push(rel);
  return out.sort();
}

/** True when the folder no longer matches its record: something to send, changed rules, or a hold the person settled. No network. */
function localChanged(ctx: Ctx, dir: string): boolean {
  const rec = readSyncRecord(dir);
  if (!rec) return true;
  if ((folderRules(ctx, dir, rec).rules.hash ?? null) !== (rec.ignore ?? null)) return true;
  if (liveHolds(dir, rec).size !== Object.keys(rec.held ?? {}).length) return true;
  return unsentPaths(ctx, dir).length > 0;
}

// Errors that will not go away by waiting: the loop stops and says so.
const FATAL = new Set(['not_signed_in', 'unauthorized', 'forbidden', 'not_found', 'bad_sync_record', 'other_project', 'usage']);

async function defaultConnect(url: string): Promise<WatchSocket> {
  const { default: WebSocket } = await import('ws');
  return new WebSocket(url, { handshakeTimeout: 10_000 }) as unknown as WatchSocket;
}

async function watch(ctx: Ctx, dir: string, project: Project, take: string | undefined): Promise<unknown> {
  const hooks = ctx.deps.sync ?? {};
  const quietMs = hooks.quietMs ?? QUIET_MS;
  const pollMs = hooks.pollMs ?? POLL_MS;
  const clock = hooks.clock ?? localClock;
  const emit: Reporter = (event, fields, line) => ctx.deps.out(ctx.json ? JSON.stringify({ time: clock(), event, ...fields }) : `${clock()} ${line}`);
  const unlock = takeLock(dir);
  const wctx: Ctx = { ...ctx, hashes: new Map() };

  let stopped = false;
  // What the next round owes: `send` after a quiet moment in the folder, `fetch` when the project moved (or may have).
  let owesSend = true;
  let owesFetch = true;
  let wake: (() => void) | null = null;
  const kick = (): void => {
    const w = wake;
    wake = null;
    w?.();
  };

  // ── the folder ──
  let quietTimer: ReturnType<typeof setTimeout> | null = null;
  const watcher = fs.watch(dir, { recursive: true }, (_event, filename) => {
    const segs = filename ? String(filename).split(path.sep) : [];
    // The record, git's own files and installed packages are never project files; their churn is not a save.
    if (segs.includes('.robutler') || segs.includes('.git') || segs.includes('node_modules')) return;
    if (quietTimer) clearTimeout(quietTimer);
    quietTimer = setTimeout(() => {
      quietTimer = null;
      owesSend = true;
      kick();
    }, quietMs);
  });
  const failure: { error: Error | null } = { error: null };
  watcher.on('error', (error) => {
    failure.error = error as Error;
    stop();
  });

  // ── the project ──
  let live = false;
  let mode: 'live' | 'poll' | null = null;
  let socket: WatchSocket | null = null;
  let socketOff = false;
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  const setMode = (next: 'live' | 'poll'): void => {
    if (mode === next || stopped) return;
    mode = next;
    emit('watching', { mode: next }, next === 'live' ? 'live updates are on' : `live updates are not available; checking the project every ${Math.round(pollMs / 100) / 10} s`);
  };
  const moved = (root: string | null): void => {
    let base: string | null | undefined;
    try {
      base = readSyncRecord(dir)?.base;
    } catch {
      base = undefined;
    }
    if (base === undefined || root !== base) {
      owesFetch = true;
      kick();
    }
  };
  /** One question: where is the project now? Asked on every tick while not live, and once each time the watch is confirmed. */
  const checkHead = async (): Promise<void> => {
    try {
      const body = (await ctx.api.request('GET', `/api/casfs/projects/${project.id}`)).body;
      if (!stopped) moved(typeof body.head === 'string' ? body.head : null);
    } catch {
      // The next tick asks again; a round that fails says why.
    }
  };
  const pollTimer = setInterval(() => {
    if (!live) void checkHead();
  }, pollMs);
  const wsUrl = `${ctx.api.baseUrl.replace(/^http/, 'ws')}/ws?token=${encodeURIComponent(ctx.api.token ?? '')}`;
  const openSocket = async (): Promise<void> => {
    reconnectTimer = null;
    if (stopped || socketOff) return;
    let ws: WatchSocket;
    try {
      ws = await (hooks.connect ?? defaultConnect)(wsUrl);
    } catch {
      setMode('poll');
      reconnectTimer = setTimeout(() => void openSocket(), pollMs * 2);
      return;
    }
    if (stopped) {
      ws.close();
      return;
    }
    socket = ws;
    const down = (): void => {
      if (socket !== ws) return;
      socket = null;
      live = false;
      if (stopped) return;
      setMode('poll');
      if (!socketOff) reconnectTimer = setTimeout(() => void openSocket(), pollMs * 2);
    };
    ws.on('open', () => {
      try {
        ws.send(JSON.stringify({ type: 'casfs.watch', event_id: `sync-${Date.now().toString(36)}`, projectId: project.id, refs: ['main'] }));
      } catch {
        down();
      }
    });
    ws.on('message', (data) => {
      let frame: Record<string, unknown>;
      try {
        const parsed: unknown = JSON.parse(data.toString());
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return;
        frame = parsed as Record<string, unknown>;
      } catch {
        return;
      }
      if (typeof frame.projectId !== 'string' || frame.projectId.toLowerCase() !== project.id) return;
      if (frame.type === 'casfs.watching') {
        live = true;
        setMode('live');
        // Moves are never replayed: whatever happened before this moment is in one answer.
        void checkHead();
      } else if (frame.type === 'casfs.ref_moved') {
        if (live && frame.ref === 'main') moved(typeof frame.root === 'string' ? frame.root : null);
      } else if (frame.type === 'casfs.resync') {
        void checkHead();
      } else if (frame.type === 'casfs.watch_error' || frame.type === 'casfs.unwatched') {
        // A portal with the watch switched off says so once; there is no point asking it again in this run.
        if (frame.code === 'casfs_watch_off') socketOff = true;
        live = false;
        setMode('poll');
        try {
          ws.close();
        } catch {
          down();
        }
      }
    });
    ws.on('close', down);
    ws.on('error', down);
  };

  // ── stopping ──
  let retryTimer: ReturnType<typeof setTimeout> | null = null;
  function stop(): void {
    if (stopped) return;
    stopped = true;
    if (quietTimer) clearTimeout(quietTimer);
    if (retryTimer) clearTimeout(retryTimer);
    if (reconnectTimer) clearTimeout(reconnectTimer);
    clearInterval(pollTimer);
    watcher.close();
    try {
      socket?.close();
    } catch {
      // Closing a socket that never opened.
    }
    kick();
  }
  hooks.signal?.addEventListener('abort', stop, { once: true });
  if (hooks.signal?.aborted) stop();

  emit('started', { dir, project: project.id }, `watching ${dir} <-> ${clean(project.name, 120)}`);
  void openSocket();

  let firstTake = take;
  let lastProblem = '';
  let started = false;
  try {
    while (!stopped) {
      if (!owesSend && !owesFetch) {
        await new Promise<void>((resolve) => {
          wake = resolve;
        });
        continue;
      }
      const owed = { send: owesSend, fetch: owesFetch };
      owesSend = false;
      owesFetch = false;
      try {
        // Our own pull writes files too; a quiet moment that changed nothing against the record costs no request.
        if (!owed.fetch && !localChanged(wctx, dir)) continue;
        // A round in flight is finished, never cut: the record is written whole or not at all.
        const facts = await round(wctx, dir, project, { take: firstTake, send: owed.send });
        firstTake = undefined;
        lastProblem = '';
        const lines = report(facts, emit);
        // The first round always says where things stand, so a person knows the folder was checked.
        if (!lines && !started) {
          const data = summary(project, dir, facts);
          emit('in_step', { root: data.head, held: data.held }, `in step at ${short(data.head as string | null)}${heldSuffix(data.held as string[])}`);
        }
        started = true;
      } catch (error) {
        const code = clean((error as { code?: unknown })?.code, 80);
        if (FATAL.has(code) || (error instanceof AppCliError && error.exitCode === 2)) throw error;
        // Anything else (the network, a file that is half written, a push that lost a race) is tried again.
        const problem = clean((error as Error)?.message, 300) || 'the round failed';
        if (problem !== lastProblem) emit('problem', { code: code || 'failed', message: problem }, `could not sync: ${problem} Trying again.`);
        lastProblem = problem;
        if (!stopped) {
          if (retryTimer) clearTimeout(retryTimer);
          retryTimer = setTimeout(() => {
            retryTimer = null;
            owesSend = owesSend || owed.send;
            owesFetch = true;
            kick();
          }, pollMs);
        }
      }
    }
  } finally {
    stop();
    unlock();
  }
  if (failure.error) throw new AppCliError('watch_failed', `The folder could no longer be watched (${clean(failure.error.message, 200)}).`, 'Run `robutler project sync --watch` again.');
  // A STOP SAYS WHAT IT LEFT BEHIND. The round that was under way has finished (sent, and recorded whole). Saves that
  // were still waiting for their quiet moment are not sent by a stop: they are named, so nobody has to guess.
  let unsent: string[] = [];
  try {
    unsent = unsentPaths(wctx, dir);
  } catch {
    unsent = [];
  }
  emit('stopped', { unsent }, unsent.length ? `stopped; not sent: ${names(unsent, 20)} (the next sync sends ${unsent.length === 1 ? 'it' : 'them'})` : 'stopped; nothing left to send');
  return ANSWERED;
}

// ---------------------------------------------------------------------------
// undo
// ---------------------------------------------------------------------------

interface Version {
  root: string;
  counter: number | null;
  message: string;
}

export async function undo(ctx: Ctx, args: string[]): Promise<unknown> {
  const count = args.length ? Number(args[0]) : 1;
  if (args.length > 1 || !Number.isInteger(count) || count < 1 || count > 100) throw usage('Usage: robutler project undo [N]   (N: how many sync versions to take back, 1 to 100)');
  const dir = path.resolve(ctx.deps.cwd, '.');
  const rec = fs.existsSync(dir) ? readSyncRecord(dir) : null;
  const project = await ownProject(ctx, rec?.project, { others: true });
  const draft = await ctx.deps.openDraft(project.id);
  if (!draft.history || !draft.restore) throw new AppCliError('no_history', `${ctx.api.portalHost} does not keep this project's versions.`);
  const versions: Version[] = [];
  for (const raw of (await draft.history(500)).versions ?? []) {
    const v = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
    if (typeof v.root !== 'string' || !/^[0-9a-f]{64}$/.test(v.root)) continue;
    versions.push({ root: v.root, counter: Number.isInteger(v.counter) ? (v.counter as number) : null, message: typeof v.message === 'string' ? v.message : '' });
  }
  // Newest first. Walk back over sync versions only; an earlier undo and everything it took back count as already gone.
  let i = 0;
  let found = 0;
  let target: Version | null = null;
  let blocker: Version | null = null;
  while (i < versions.length) {
    const v = versions[i];
    if (UNDO_MESSAGE.test(v.message)) {
      const back = versions.findIndex((x, k) => k > i && x.root === v.root);
      if (back < 0) break;
      i = back;
      continue;
    }
    if (!SYNC_MESSAGE.test(v.message)) {
      blocker = v;
      break;
    }
    found += 1;
    if (found === count) {
      target = versions[i + 1] ?? null;
      break;
    }
    i += 1;
  }
  if (!target) {
    const said = (v: Version): string => `${v.message ? `"${clean(v.message, 80)}"` : 'a version with no message'} (${short(v.root)})`;
    let why: string;
    if (found === count) why = `the first sync version is the project's first version, so there is nothing before it to go back to`;
    else if (found === 0) why = blocker ? `it has no sync versions to undo: its newest version is not one sync made, it is ${said(blocker)}` : 'it has no sync versions to undo';
    else why = `it has only ${plural(found, 'sync version')} to undo, not ${count}${blocker ? `: the version before ${found === 1 ? 'it' : 'them'} is not one sync made, it is ${said(blocker)}` : ''}`;
    throw new AppCliError(
      'nothing_to_undo',
      `Nothing was changed in ${clean(project.name, 120)}: ${why}.`,
      `See the versions with \`robutler files log ${project.id}\`; \`robutler files restore ${project.id} <version>\` makes any of them current.`,
    );
  }
  await draft.restore(target.root, `undo: ${plural(count, 'sync version')}, back to ${target.root.slice(0, 12)}`);
  ctx.say(`Took back ${plural(count, 'sync version')}: ${clean(project.name, 120)} is at ${short(target.root)} again${target.counter !== null ? ` (version ${target.counter})` : ''}. The versions stay in \`robutler files log\`.`);
  // The folder follows: a pull, merged like any other, so an edit not yet sent is kept.
  let followed: 'pulled' | 'watcher' | 'no_folder' = 'no_folder';
  let pulled: PullResult | null = null;
  if (rec && rec.project === project.id) {
    if (watcherAlive(dir)) {
      followed = 'watcher';
      ctx.say('The sync that is running here brings the folder along.');
    } else {
      pulled = await pull(quiet(ctx), [dir], { project, sides: true });
      followed = 'pulled';
      ctx.say(`The folder follows: ${pulled.written.length} written, ${pulled.removed.length} removed${pulled.kept.length ? `, ${pulled.kept.length} of yours kept` : ''}.`);
      for (const s of pulled.sides) ctx.say(`Conflict: ${clean(s.path, 200)} changed on both sides; yours is kept, the project's is beside it as ${clean(s.side, 220)}.`);
    }
  }
  return { project: project.id, undone: count, head: target.root, version: target.counter, folder: followed, ...(pulled ? { written: pulled.written, removed: pulled.removed, held: pulled.held } : {}) };
}
