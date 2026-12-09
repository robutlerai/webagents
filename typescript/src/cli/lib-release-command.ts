/**
 * `robutler lib push` and `robutler lib release`: a library released from a version tag of its repository, or from
 * files you upload to its draft.
 *
 *   lib push <name> --ref <tag>                                       read the tag as a release would; write nothing
 *   lib release <name> --ref <tag> [--expect-commit <sha>] [--dry-run]
 *   lib push <name> --from-dir <folder>                               copy the folder into your draft of the library
 *   lib release <name> --version <tag> [--expect-root <root>] [--dry-run]   release your draft
 *
 * FROM FILES. A repository is a convenience, not a requirement. `push --from-dir` copies the folder's files into your
 * own private draft of the library (only what changed is sent; files no longer in the folder are removed) and then
 * shows what a release of the draft would be: the files, the peers, the root and whether anything would change.
 * Nothing in a draft is served. `release --version` releases the draft as that version: it previews first, then
 * releases exactly the draft it printed, or nothing if the draft moved in between. The platform checks the files as it
 * checks a tag's, so the same files give the same root, and the version must be newer than every version the library
 * was released from.
 *
 * A platform library (for example `shared`) is the code many apps load. Its only source is its repository: the
 * platform reads the tag from there, checks every file and every peer, and releases the commit's own bytes. This
 * command therefore never sends files. `push` asks the platform to do everything a release does except the write, and
 * prints what it found: the commit, the files, the peers (served or not), the root and whether a release would change
 * anything. `release` does the same first, then releases exactly the commit it printed, or nothing.
 *
 * WHO. Only a person signed in as themselves (`robutler login`), and the platform releases only for the library's
 * owner or a platform admin (a platform library: a platform admin). An
 * API key, an agent's key and a release token are refused before any request, as for `robutler app release`.
 *
 * Output and exit codes are those of `robutler app`: 0 done, 1 refused or failed, 2 wrong arguments; `--json` prints
 * one JSON document on standard output.
 */

import { createHash } from 'node:crypto';
import * as fs from 'node:fs';
import * as path from 'node:path';

import { AppApi, AppApiError, AppCliError, assertPerson, clean } from './app-api';
import { walkDraft, walkLocal, type DraftHandle } from './app-command';
import { jsonFailureLine } from './output';

export const LIB_RELEASE_USAGE = `Usage:
  robutler lib push <name> --ref <tag>
  robutler lib release <name> --ref <tag> [--expect-commit <sha>] [--dry-run]
  robutler lib push <name> --from-dir <folder>
  robutler lib release <name> --version <tag> [--expect-root <root>] [--dry-run]

Release a library from a version tag of its repository, or from files pushed to its draft. Its owner, or a platform admin.
`;

export interface LibReleaseDeps {
  baseUrl: string;
  token: string | null;
  out(line: string): void;
  err(line: string): void;
  fetch?: typeof fetch;
  /** The folder relative paths are read from. Defaults to the process's. */
  cwd?: string;
  /** Your draft of a library, a project the CLI writes like an app's draft. Needed by `push --from-dir`. */
  openDraft?(projectId: string): Promise<DraftHandle>;
}

export interface LibReleaseInput {
  command: 'push' | 'release';
  name: string | undefined;
  ref?: string;
  expectCommit?: string;
  /** `push`: the folder whose files become the draft. */
  fromDir?: string;
  /** `release` from the draft: the version it is released as. */
  version?: string;
  /** `release` from the draft: the root `push` showed; the release is refused if the draft's is another. */
  expectRoot?: string;
  dryRun?: boolean;
  json?: boolean;
}

const NAME = /^[a-z][a-z0-9-]{0,39}$/;
const TAG = /^v[0-9][0-9a-z._-]{0,62}$/;
const SHA40 = /^[0-9a-f]{40}$/;
const HASH64 = /^[0-9a-f]{64}$/;
/** What one release may hold; the platform refuses more. */
const DRAFT_MAX_FILES = 2000;
const DRAFT_MAX_BYTES = 64 * 1024 * 1024;

const usage = (message: string) => new AppCliError('usage', message, 'Run `robutler lib --help`.', 2);
const text = (v: unknown, max = 200): string => (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean' ? clean(v, max) : '');

interface Preview {
  library: string;
  repo: string;
  ref: string;
  sha: string;
  root: string;
  files: number | null;
  bytes: number | null;
  peers: Array<{ pin: string; served: boolean }>;
  action: string;
  previous: string;
}

function previewOf(body: Record<string, unknown>): Preview {
  const peers = (Array.isArray(body.peers) ? body.peers : [])
    .slice(0, 50)
    .map((p) => (p && typeof p === 'object' ? (p as Record<string, unknown>) : {}))
    .map((p) => ({ pin: text(p.pin, 160), served: p.served === true }));
  const num = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : null);
  return {
    library: text(body.library, 60), repo: text(body.repo, 160), ref: text(body.ref, 64), sha: text(body.sha, 64).toLowerCase(),
    root: text(body.root, 64), files: num(body.files), bytes: num(body.bytes), peers, action: text(body.action, 40), previous: text(body.previous, 64),
  };
}

/** Run `robutler lib push|release`. Returns the process exit code. */
export async function runLibRelease(input: LibReleaseInput, deps: LibReleaseDeps): Promise<number> {
  const json = input.json === true;
  const say = (line: string) => {
    if (!json) deps.out(line);
  };
  try {
    const name = (input.name ?? '').trim();
    if (!NAME.test(name)) throw usage('Name the library: lower case letters, digits and "-", starting with a letter (for example shared).');
    const fromFiles = input.fromDir !== undefined || input.version !== undefined || input.expectRoot !== undefined;
    if (fromFiles && (input.ref !== undefined || input.expectCommit !== undefined)) throw usage('--ref and --expect-commit release a tag of the repository; --from-dir, --version and --expect-root release your draft. Use one or the other.');
    if (fromFiles || (input.command === 'release' && input.ref === undefined && input.dryRun === true)) return await fromDraft(input, name, deps, say, json);
    if (!input.ref || !TAG.test(input.ref)) {
      throw usage(input.command === 'push'
        ? 'Name the tag: --ref v1.2.0, or push files: --from-dir <folder>.'
        : 'Name the tag: --ref v1.2.0, or release your draft: --version v1.2.0.');
    }
    const expect = input.expectCommit?.toLowerCase();
    if (expect !== undefined && !SHA40.test(expect)) throw usage('--expect-commit takes the full commit id: 40 hexadecimal characters.');
    if (input.command === 'push' && expect !== undefined) throw usage('--expect-commit goes with `lib release`.');

    const api = new AppApi({ baseUrl: deps.baseUrl, token: deps.token, fetch: deps.fetch });
    if (!api.token) throw new AppCliError('not_signed_in', `You are not signed in to ${api.portalHost}.`, 'Run `robutler login`.');
    const who = await assertPerson(api, 'release a library');
    const route = `/api/libraries/${name}/release`;

    // First, what the release would be. Nothing moves.
    let first;
    try {
      first = await api.request('POST', route, { body: { ref: input.ref, ...(expect ? { sha: expect } : {}), dryRun: true }, accept: [405] });
    } catch (error) {
      // A portal without the route answers 404 with no code of its own.
      if (error instanceof AppApiError && error.status === 404 && !(error.body?.error && typeof error.body.error === 'object')) first = { status: 404, body: {} };
      else throw error;
    }
    if (first.status === 404 || first.status === 405) throw new AppCliError('not_available', `${api.portalHost} does not offer releasing a library to the command line.`);
    const p = previewOf(first.body);
    if (!SHA40.test(p.sha)) throw new AppCliError('bad_answer', `${api.portalHost} did not say which commit ${input.ref} is.`);

    say(`Library ${p.library || name} on ${api.portalHost}, by @${who.username}`);
    say(`  tag:      ${input.ref}${p.repo ? ` of ${p.repo}` : ''}`);
    say(`  commit:   ${p.sha}`);
    if (p.files !== null) say(`  files:    ${p.files}${p.bytes !== null ? ` (${(p.bytes / 1048576).toFixed(1)} MB)` : ''}`);
    if (p.root) say(`  root:     ${p.root}`);
    for (const peer of p.peers) say(`  peer:     ${peer.pin}  ${peer.served ? 'served' : 'NOT SERVED'}`);
    say(`  current:  ${p.previous || 'none'}`);
    if (expect && p.sha !== expect) {
      throw new AppCliError('commit_mismatch', `${input.ref} is at ${p.sha}, not the ${expect} you expected. Nothing was released.`);
    }
    const unchanged = p.action === 'unchanged';
    const data = { library: p.library || name, ref: input.ref, sha: p.sha, root: p.root, files: p.files, peers: p.peers };
    if (input.command === 'push' || input.dryRun === true) {
      say(unchanged ? '  It is already the release.' : '  A release would make it the next release.');
      say(input.command === 'push' ? 'Nothing was written. `robutler lib release` releases it.' : 'Dry run: nothing was released.');
      if (json) deps.out(JSON.stringify({ ok: true, data: { ...data, outcome: 'preview', wouldWrite: !unchanged } }, null, 2));
      return 0;
    }

    // The commit that was shown travels with the request, so the platform releases exactly that or refuses.
    const done = await api.request('POST', route, { body: { ref: input.ref, sha: p.sha } });
    const outcome = text(done.body.outcome, 40);
    if (outcome === 'unchanged') say('Unchanged: this is already the release.');
    else if (outcome === 'released') say(`Released${text(done.body.release) ? ` as ${text(done.body.release, 40)}` : ''}.`);
    else throw new AppCliError('bad_answer', `${api.portalHost} did not say whether the library was released.`);
    if (json) deps.out(JSON.stringify({ ok: true, data: { ...data, outcome, ...(text(done.body.release) ? { release: text(done.body.release, 40) } : {}) } }, null, 2));
    return 0;
  } catch (error) {
    const e =
      error instanceof AppCliError
        ? error
        : new AppCliError(clean((error as { code?: unknown })?.code, 80) || 'failed', clean((error as Error)?.message) || 'The command failed.');
    const missing = error instanceof AppApiError && Array.isArray(error.body?.missing) ? error.body!.missing.slice(0, 20).map((m) => text(m, 160)) : [];
    if (json) {
      deps.out(JSON.stringify({ ok: false, error: { code: e.code, message: e.message, ...(e.fix ? { fix: e.fix } : {}), ...(missing.length ? { missing } : {}) } }, null, 2));
      deps.err(jsonFailureLine(e.message, e.fix));
    } else {
      deps.err(e.message);
      for (const m of missing) deps.err(`  not served: ${m}`);
      if (e.fix) deps.err(e.fix);
    }
    return e.exitCode;
  }
}

interface DraftPreview {
  library: string;
  draft: string;
  root: string;
  files: number | null;
  bytes: number | null;
  peers: Array<{ pin: string; served: boolean }>;
  action: string;
  previous: string;
}

function draftPreviewOf(body: Record<string, unknown>): DraftPreview {
  const p = previewOf(body);
  return { library: p.library, draft: text(body.draft, 64).toLowerCase(), root: p.root, files: p.files, bytes: p.bytes, peers: p.peers, action: p.action, previous: p.previous };
}

/** `push --from-dir` and `release --version`: the library's draft, with no repository. Throws; the caller prints. */
async function fromDraft(input: LibReleaseInput, name: string, deps: LibReleaseDeps, say: (line: string) => void, json: boolean): Promise<number> {
  if (input.command === 'push') {
    if (!input.fromDir) throw usage('Name the folder: --from-dir <folder> (the files of the library, with library.json at its top).');
    if (input.version !== undefined || input.expectRoot !== undefined) throw usage('--version and --expect-root go with `lib release`.');
  } else {
    if (input.fromDir !== undefined) throw usage('--from-dir goes with `lib push`; `lib release` releases what was pushed.');
    if (input.version !== undefined && !TAG.test(input.version)) throw usage('Name the version: --version v1.2.0 (v, a digit, then lower case letters, digits, ".", "_" or "-").');
    if (input.version === undefined && input.dryRun !== true) throw usage('Name the version the draft is released as: --version v1.2.0.');
  }
  const expectRoot = input.expectRoot?.toLowerCase();
  if (expectRoot !== undefined && !HASH64.test(expectRoot)) throw usage('--expect-root takes the root `lib push` showed: 64 hexadecimal characters.');

  const api = new AppApi({ baseUrl: deps.baseUrl, token: deps.token, fetch: deps.fetch });
  if (!api.token) throw new AppCliError('not_signed_in', `You are not signed in to ${api.portalHost}.`, 'Run `robutler login`.');

  let pushed: { written: number; removed: number; unchanged: number } | null = null;
  if (input.command === 'push') {
    const dir = path.resolve(deps.cwd ?? process.cwd(), input.fromDir!);
    if (!fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) throw new AppCliError('no_folder', `${dir} is not a folder.`);
    const local = walkLocal(dir);
    if (local.size > DRAFT_MAX_FILES) throw new AppCliError('too_many_files', `${dir} holds ${local.size} files; one release holds at most ${DRAFT_MAX_FILES}.`);
    let total = 0;
    for (const abs of local.values()) total += fs.statSync(abs).size;
    if (total > DRAFT_MAX_BYTES) throw new AppCliError('too_large', `${dir} holds ${Math.round(total / 1048576)} MB; one release holds at most ${DRAFT_MAX_BYTES / 1048576} MB.`);
    if (!deps.openDraft) throw new AppCliError('not_available', 'This build of the CLI cannot write a draft.');
    const who = await assertPerson(api, 'push a library');
    const opened = await requestOrMissing(api, `/api/libraries/${name}/draft`, {});
    const project = text(opened.project, 64);
    if (!project) throw new AppCliError('bad_answer', `${api.portalHost} did not say which project holds your draft of ${name}.`);
    const draft = await deps.openDraft(project);
    const remote = await walkDraft(draft);
    const written: string[] = [];
    let unchanged = 0;
    for (const [rel, abs] of local) {
      const bytes = fs.readFileSync(abs);
      const there = remote.get(rel);
      if (there && there.size === bytes.length && there.sha256 === createHash('sha256').update(bytes).digest('hex')) unchanged++;
      else written.push(rel);
    }
    const removed = [...remote.keys()].filter((rel) => !local.has(rel));
    for (const rel of written) {
      const bytes = fs.readFileSync(local.get(rel)!);
      await draft.write(rel, new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
    }
    for (const rel of removed) await draft.delete(rel);
    if (written.length + removed.length > 0) await draft.commit();
    pushed = { written: written.length, removed: removed.length, unchanged };
    say(`Library ${name} on ${api.portalHost}, by @${who.username}`);
    say(written.length + removed.length > 0
      ? `  pushed:   ${written.length} written, ${removed.length} removed, ${unchanged} unchanged (your draft; nothing is served)`
      : `  pushed:   nothing changed; your draft already holds these ${unchanged} files`);
  } else {
    const who = await assertPerson(api, 'release a library');
    say(`Library ${name} on ${api.portalHost}, by @${who.username}`);
  }

  // What a release of the draft would be. Nothing moves.
  const route = `/api/libraries/${name}/release`;
  const p = draftPreviewOf(await requestOrMissing(api, route, { from: 'draft', dryRun: true, ...(input.version ? { version: input.version } : {}) }));
  if (!HASH64.test(p.draft)) throw new AppCliError('bad_answer', `${api.portalHost} did not say which draft it read.`);
  say(`  draft:    ${p.draft}`);
  if (p.files !== null) say(`  files:    ${p.files}${p.bytes !== null ? ` (${(p.bytes / 1048576).toFixed(1)} MB)` : ''}`);
  if (p.root) say(`  root:     ${p.root}`);
  for (const peer of p.peers) say(`  peer:     ${peer.pin}  ${peer.served ? 'served' : 'NOT SERVED'}`);
  say(`  current:  ${p.previous || 'none'}`);
  if (expectRoot && p.root !== expectRoot) throw new AppCliError('root_mismatch', `Your draft of ${name} gives the root ${p.root}, not the ${expectRoot} you expected. Nothing was released.`);
  const unchangedRelease = p.action === 'unchanged';
  const data = { library: p.library || name, from: 'draft', draft: p.draft, root: p.root, files: p.files, peers: p.peers, ...(input.version ? { version: input.version } : {}), ...(pushed ? { pushed } : {}) };
  if (input.command === 'push' || input.dryRun === true) {
    say(unchangedRelease ? '  It is already the release.' : '  A release would make it the next release.');
    say(input.command === 'push' ? `Nothing was released. \`robutler lib release ${name} --version <tag>\` releases it.` : 'Dry run: nothing was released.');
    if (json) deps.out(JSON.stringify({ ok: true, data: { ...data, outcome: 'preview', wouldWrite: !unchangedRelease } }, null, 2));
    return 0;
  }

  // The draft that was shown travels with the request, so the platform releases exactly that or refuses.
  const done = await api.request('POST', route, { body: { from: 'draft', version: input.version, commit: p.draft } });
  const outcome = text(done.body.outcome, 40);
  if (outcome === 'unchanged') say('Unchanged: this is already the release.');
  else if (outcome === 'released') say(`Released as ${input.version}${text(done.body.release) ? ` (${text(done.body.release, 40)})` : ''}.`);
  else throw new AppCliError('bad_answer', `${api.portalHost} did not say whether the library was released.`);
  if (json) deps.out(JSON.stringify({ ok: true, data: { ...data, outcome, ...(text(done.body.release) ? { release: text(done.body.release, 40) } : {}) } }, null, 2));
  return 0;
}

/** A POST to a library route; a portal without the route is told apart from a refusal of its own. */
async function requestOrMissing(api: AppApi, route: string, body: Record<string, unknown>): Promise<Record<string, unknown>> {
  let answer;
  try {
    answer = await api.request('POST', route, { body, accept: [405] });
  } catch (error) {
    if (error instanceof AppApiError && error.status === 404 && !(error.body?.error && typeof error.body.error === 'object')) answer = { status: 404, body: {} };
    else throw error;
  }
  if (answer.status === 404 || answer.status === 405) throw new AppCliError('not_available', `${api.portalHost} does not offer releasing a library from files.`);
  return answer.body;
}
