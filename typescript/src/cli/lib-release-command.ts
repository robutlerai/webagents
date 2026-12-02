/**
 * `robutler lib push` and `robutler lib release`: a platform library released from a version tag of its repository.
 *
 *   lib push <name> --ref <tag>                                       read the tag as a release would; write nothing
 *   lib release <name> --ref <tag> [--expect-commit <sha>] [--dry-run]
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

import { AppApi, AppApiError, AppCliError, assertPerson, clean } from './app-api';
import { jsonFailureLine } from './output';

export const LIB_RELEASE_USAGE = `Usage:
  robutler lib push <name> --ref <tag>
  robutler lib release <name> --ref <tag> [--expect-commit <sha>] [--dry-run]

Release a library from a version tag of its repository. Its owner, or a platform admin.
`;

export interface LibReleaseDeps {
  baseUrl: string;
  token: string | null;
  out(line: string): void;
  err(line: string): void;
  fetch?: typeof fetch;
}

export interface LibReleaseInput {
  command: 'push' | 'release';
  name: string | undefined;
  ref?: string;
  expectCommit?: string;
  dryRun?: boolean;
  json?: boolean;
}

const NAME = /^[a-z][a-z0-9-]{0,39}$/;
const TAG = /^v[0-9][0-9a-z._-]{0,62}$/;
const SHA40 = /^[0-9a-f]{40}$/;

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
    if (!input.ref || !TAG.test(input.ref)) throw usage('Name the tag: --ref v1.2.0 (v, a digit, then lower case letters, digits, ".", "_" or "-").');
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
