/**
 * `robutler lib create`, `lib link` and `lib transfer`: a library a person owns.
 *
 *   lib create <name>                                 make a library you own (no release yet)
 *   lib link <name> <owner/repo> [--path <dir>]       connect its GitHub repository (finished in your browser)
 *   lib transfer <name> <@user>                        hand it to another person
 *
 * Any person signed in as themselves can create a library. Its name is first come, in the one namespace apps and
 * libraries share. It is released from a version tag of its repository with `robutler lib release`, or by the
 * repository's release workflow.
 *
 * LINKING HAPPENS IN THE BROWSER, as for `robutler app link`: GitHub asks you, signed in to GitHub, to install the
 * read-only Robutler App on the repository, and that is what proves the repository is yours. This command checks
 * everything first and then opens the page.
 *
 * A TRANSFER changes who may release, link and transfer the library, and nothing else: its releases and every app
 * that pins them are unchanged. The new owner links their own repository before the next release.
 *
 * WHO. Only a person signed in as themselves (`robutler login`). An API key, an agent's key and a release token are
 * refused before any request. Exit codes are those of `robutler app`: 0 done, 1 refused or failed, 2 wrong arguments.
 */

import { AppApi, AppApiError, AppCliError, assertPerson, clean } from './app-api';
import { jsonFailureLine } from './output';

export const LIB_OWNER_USAGE = `Usage:
  robutler lib create <name>
  robutler lib link <name> <owner/repo> [--path <dir>]
  robutler lib transfer <name> <@user>
`;

export interface LibOwnerDeps {
  baseUrl: string;
  token: string | null;
  out(line: string): void;
  err(line: string): void;
  openBrowser(url: string): void;
  fetch?: typeof fetch;
}

export type LibOwnerInput =
  | { command: 'create'; name: string | undefined; json?: boolean }
  | { command: 'link'; name: string | undefined; repo: string | undefined; path?: string; json?: boolean }
  | { command: 'transfer'; name: string | undefined; to: string | undefined; json?: boolean };

const NAME = /^[a-z][a-z0-9-]{0,39}$/;
const REPO = /^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})\/[A-Za-z0-9._-]{1,100}$/;
const USER = /^@?[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
const FOLDER = /^[A-Za-z0-9._-]+(?:\/[A-Za-z0-9._-]+)*$/;

const usage = (message: string) => new AppCliError('usage', message, 'Run `robutler lib --help`.', 2);
const text = (v: unknown, max = 200): string => (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean' ? clean(v, max) : '');

/** Run one of the three. Returns the process exit code. */
export async function runLibOwner(input: LibOwnerInput, deps: LibOwnerDeps): Promise<number> {
  const json = input.json === true;
  const say = (line: string) => {
    if (!json) deps.out(line);
  };
  try {
    const name = (input.name ?? '').trim();
    if (!NAME.test(name)) throw usage('Name the library: lower case letters, digits and "-", starting with a letter (for example my-lib).');
    let body: Record<string, unknown>;
    let route: string;
    if (input.command === 'create') {
      route = '/api/libraries';
      body = { name };
    } else if (input.command === 'link') {
      const repo = (input.repo ?? '').trim();
      if (!REPO.test(repo) || repo.includes('..')) throw usage('A repository is <owner>/<name>, as on GitHub. Not a URL.');
      const folder = (input.path ?? '').trim().replace(/^\.\/+/, '').replace(/\/+$/, '');
      if (folder && (!FOLDER.test(folder) || folder.split('/').includes('..'))) throw usage('--path is a folder inside the repository, such as lib.');
      route = `/api/libraries/${name}/link`;
      body = { repo, ...(folder ? { path: folder } : {}) };
    } else {
      const to = (input.to ?? '').trim();
      if (!USER.test(to)) throw usage('Name the person: robutler lib transfer <name> @<username>.');
      route = `/api/libraries/${name}/transfer`;
      body = { to: to.replace(/^@/, '') };
    }

    const api = new AppApi({ baseUrl: deps.baseUrl, token: deps.token, fetch: deps.fetch });
    if (!api.token) throw new AppCliError('not_signed_in', `You are not signed in to ${api.portalHost}.`, 'Run `robutler login`.');
    const who = await assertPerson(api, `${input.command} a library`);
    let answer;
    try {
      answer = await api.request('POST', route, { body, accept: [405] });
    } catch (error) {
      // A portal without the route answers 404 with no code of its own.
      if (error instanceof AppApiError && error.status === 404 && !(error.body?.error && typeof error.body.error === 'object')) answer = { status: 404, body: {} as Record<string, unknown> };
      else throw error;
    }
    if (answer.status === 404 || answer.status === 405) throw new AppCliError('not_available', `${api.portalHost} does not offer ${input.command === 'create' ? 'creating' : input.command === 'link' ? 'linking' : 'transferring'} a library to the command line.`);
    const b = answer.body;
    let data: Record<string, unknown>;
    if (input.command === 'create') {
      say(`Created the library ${text(b.library, 60) || name}, owned by @${who.username}. It has no release yet.`);
      say(`Next: robutler lib link ${name} <owner/repo>, then robutler lib release ${name} --ref v1.0.0`);
      data = { library: text(b.library, 60) || name, owner: who.username, released: false };
    } else if (input.command === 'link') {
      const url = text(b.url, 2000);
      if (!/^https:\/\//.test(url) && !/^http:\/\/(127\.0\.0\.1|localhost)[:/]/.test(url)) throw new AppCliError('bad_answer', `${api.portalHost} did not say where to finish the link.`);
      say(`Linking ${text(b.repo, 160)}${text(b.path, 200) ? ` (folder ${text(b.path, 200)})` : ''} to the library ${name} is finished in your browser, signed in as @${who.username}.`);
      say(`If the browser does not open, visit: ${url}`);
      deps.openBrowser(url);
      data = { library: name, repo: text(b.repo, 160), ...(text(b.path, 200) ? { path: text(b.path, 200) } : {}), url };
    } else {
      say(`Transferred ${name} to @${text(b.to, 80)}. Its releases and every app that uses them are unchanged.`);
      if (b.relinkRequired === true) say(`@${text(b.to, 80)} links their repository (robutler lib link ${name} <owner/repo>) before the next release.`);
      data = { library: name, to: text(b.to, 80), relinkRequired: b.relinkRequired === true };
    }
    if (json) deps.out(JSON.stringify({ ok: true, data }, null, 2));
    return 0;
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
