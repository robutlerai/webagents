/**
 * `robutler package ...`: one set of verbs for apps and libraries alike.
 *
 *   package release <name> [--ref <tag>] [--expect-commit <sha>] [--dry-run] [...]
 *   package link <name> <owner/repo> [--path <dir>]
 *   package transfer <name> <@user>
 *
 * An app and a library are both packages: something you own, link to a repository, release from a version tag, and
 * may hand on. A package is named by one name: a library by its name, an app by the name of its listing (the last
 * part of its address in the catalog). The portal says which kind a name is, and this command then runs that kind's
 * own command, unchanged:
 *   - an app: `robutler app release|link --app <id>` (everything `robutler app` does, with the same flags and output);
 *   - a library: `robutler lib release|link|transfer`.
 * So `robutler app ...` and `robutler lib ...` are the same code; this is the one name for both.
 *
 * AN APP IS NOT TRANSFERRED FROM HERE. Handing on an app moves its payments, functions and secrets with it, so the
 * platform's own transfer does it; `package transfer` on an app says so.
 *
 * Exit codes are those of `robutler app`: 0 done, 1 refused or failed, 2 wrong arguments.
 */

import { AppApi, AppApiError, AppCliError, clean } from './app-api';
import { runApp, type AppDeps } from './app-command';
import { runLibOwner } from './lib-owner-command';
import { runLibRelease } from './lib-release-command';
import { jsonFailureLine } from './output';

export const PACKAGE_USAGE = `Usage:
  robutler package release <name> [--ref <tag>] [--expect-commit <sha>] [--dry-run]
  robutler package link <name> <owner/repo> [--path <dir>]
  robutler package transfer <name> <@user>

One set of verbs for apps and libraries. The portal says which a name is; the app's or the library's own command runs.
Options: --json prints one JSON document.
`;

const NAME = /^[a-z][a-z0-9-]{0,39}$/;
const usage = (message: string) => new AppCliError('usage', message, 'Run `robutler package --help`.', 2);

/** What a package name is, by the portal's rows. */
export async function packageKind(api: AppApi, name: string): Promise<{ kind: 'app'; app: string } | { kind: 'library' }> {
  let answer;
  try {
    answer = await api.request('GET', `/api/packages/${name}`);
  } catch (error) {
    if (error instanceof AppApiError && error.status === 404) {
      const code = error.body?.error && typeof error.body.error === 'object' ? (error.body.error as Record<string, unknown>).code : null;
      if (code === 'package_not_found') throw new AppCliError('package_not_found', `${api.portalHost} has no app or library named ${name}.`);
      throw new AppCliError('not_available', `${api.portalHost} does not offer packages to the command line.`, 'Use `robutler app ...` or `robutler lib ...`.');
    }
    throw error;
  }
  const b = answer.body;
  if (b.kind === 'library') return { kind: 'library' };
  if (b.kind === 'app' && typeof b.app === 'string' && /^[0-9a-f-]{36}$/.test(b.app)) return { kind: 'app', app: b.app };
  throw new AppCliError('bad_answer', `${api.portalHost} did not say what ${name} is.`);
}

/** Flags and their values after the words, as typed (the kind's own command reads them). */
function split(argv: string[]): { words: string[]; rest: string[]; json: boolean; help: boolean } {
  const words: string[] = [];
  const rest: string[] = [];
  const valued = new Set(['--ref', '--expect-commit', '--accept-security', '--path', '--branch']);
  let help = false;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') help = true;
    else if (valued.has(a)) {
      if (i + 1 >= argv.length) throw usage(`Missing value for ${a}`);
      rest.push(a, argv[++i]);
    } else if (a.startsWith('-') && a !== '-') rest.push(a);
    else words.push(a);
  }
  return { words, rest, json: rest.includes('--json'), help };
}

const flag = (rest: string[], name: string): string | undefined => {
  const i = rest.indexOf(name);
  return i >= 0 ? rest[i + 1] : undefined;
};

/** Run `robutler package <argv>`. Returns the process exit code. */
export async function runPackage(argv: string[], deps: AppDeps): Promise<number> {
  let json = argv.includes('--json');
  try {
    const p = split(argv);
    json = p.json;
    if (p.help || p.words.length === 0) {
      deps.out(PACKAGE_USAGE);
      return p.help ? 0 : 2;
    }
    const [verb, name, extra, ...more] = p.words;
    if (!['release', 'link', 'transfer'].includes(verb)) throw usage(`Unknown command: ${clean(verb, 40)}`);
    if (!name || !NAME.test(name)) throw usage('Name the package: lower case letters, digits and "-", starting with a letter.');
    if (more.length || (verb === 'release' && extra !== undefined)) throw usage('Too many arguments.');

    const api = new AppApi({ baseUrl: deps.baseUrl, token: deps.token, fetch: deps.fetch });
    if (!api.token) throw new AppCliError('not_signed_in', `You are not signed in to ${api.portalHost}.`, 'Run `robutler login`.');
    const kind = await packageKind(api, name);
    const lib = { baseUrl: deps.baseUrl, token: deps.token, out: deps.out, err: deps.err, fetch: deps.fetch, openBrowser: deps.openBrowser };

    if (kind.kind === 'app') {
      // The app's own command, with the app named: the same requests, flags and output as `robutler app`.
      if (verb === 'release') return runApp(['release', '--app', kind.app, ...p.rest], deps);
      if (verb === 'link') return runApp(['link', ...(extra !== undefined ? [extra] : []), '--app', kind.app, ...p.rest], deps);
      throw new AppCliError('admin_transfer', `${name} is an app. An app is handed on by the platform's own transfer, which moves its payments, functions and secrets with it.`, 'Ask support to transfer it.');
    }
    if (verb === 'release') {
      return runLibRelease({ command: 'release', name, ref: flag(p.rest, '--ref'), expectCommit: flag(p.rest, '--expect-commit'), dryRun: p.rest.includes('--dry-run'), json }, lib);
    }
    if (verb === 'link') return runLibOwner({ command: 'link', name, repo: extra, path: flag(p.rest, '--path'), json }, lib);
    return runLibOwner({ command: 'transfer', name, to: extra, json }, lib);
  } catch (error) {
    const e =
      error instanceof AppCliError
        ? error
        : new AppCliError(clean((error as { code?: unknown })?.code, 80) || 'failed', clean((error as Error)?.message) || 'The command failed.');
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
