/**
 * Which project a person means. One reading of a project reference for `robutler project` and for the git remote
 * helper, so a name works the same wherever a project is named.
 *
 *   <id>                 a project id
 *   @me/<handle>         one of your own projects, by its handle (`@<your name>/<handle>` is the same)
 *   @owner/<handle>      someone else's published project (only where the caller allows it: `others`)
 *   <name>               ONE of your own projects whose handle or display name is exactly that (only with `names`)
 *
 * A NAME IS NEVER A GUESS. A bare name that fits more than one of your projects is refused, and the refusal lists each
 * candidate as `@owner/handle (id)` so the next command can say which. A name that fits none is `not_found`.
 *
 * The questions asked of the portal are the ones the other project commands already ask: your own projects carrying a
 * handle (`/api/casfs/projects/by-handle/<handle>`), your own project rows (`/api/content?projects=1&owner=me`), and
 * the public resolver of published projects (`/api/casfs/published/@owner/<handle>`).
 */

import { AppApi, AppCliError, clean } from './app-api';

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const SLUG = /^[a-z0-9][a-z0-9-]{0,63}$/;
const OWNER = /^@?[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
const NAME = /^[^\u0000-\u001f/\\@][^\u0000-\u001f/\\]{0,119}$/;
const LIST_PAGE = 100;
const LIST_PAGES = 5;

export interface ResolvedProject {
  id: string;
  /** What to call it in a message: its display name, or the reference when the row is not yours to read. */
  name: string;
  handle: string | null;
  /** True when it is one of the signed-in account's own projects. */
  own: boolean;
}

export interface ResolveOptions {
  /** Accept `@owner/<handle>` of someone else's published project, and an id that is not one of your own. */
  others?: boolean;
  /** Accept a bare name of one of your own projects. */
  names?: boolean;
}

const usage = (message: string) => new AppCliError('usage', message, 'Run `robutler project --help`.', 2);
const record = (v: unknown): Record<string, unknown> => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {});
const text = (v: unknown, max = 200): string => (typeof v === 'string' || typeof v === 'number' ? clean(v, max) : '');

function requireSignIn(api: AppApi): void {
  if (!api.token) throw new AppCliError('not_signed_in', `You are not signed in to ${api.portalHost}.`, 'Run `robutler login`.');
}

interface Row {
  id: string;
  name: string;
  handle: string | null;
}

function asRow(raw: unknown): Row | null {
  const row = record(raw);
  const id = text(row.id, 64).toLowerCase();
  if (!UUID.test(id)) return null;
  const meta = record(row.metadata);
  return { id, name: text(row.displayName, 120) || id, handle: typeof meta.projectSlug === 'string' && SLUG.test(meta.projectSlug) ? meta.projectSlug : null };
}

/** One of your own projects' rows (name and handle), by id; null when it is not one of yours. */
async function ownRowOrNull(api: AppApi, id: string): Promise<Row | null> {
  const { body } = await api.request('GET', `/api/content?id=${id}&projects=1&owner=me&limit=1`);
  const row = asRow((Array.isArray(body.items) ? body.items : [])[0]);
  return row ? { ...row, id } : null;
}

async function ownRow(api: AppApi, id: string): Promise<Row> {
  const row = await ownRowOrNull(api, id);
  if (!row) throw new AppCliError('not_found', `No project ${id} of yours on ${api.portalHost}.`, 'Check the id with `robutler files projects`.');
  return row;
}

async function myName(api: AppApi): Promise<string> {
  const body = (await api.request('GET', '/api/users/me')).body;
  return text(record(body.user ?? body).username, 80).toLowerCase();
}

/** The id of your own project carrying `handle`, or '' when none does. */
async function byHandle(api: AppApi, handle: string): Promise<string> {
  const { status, body } = await api.request('GET', `/api/casfs/projects/by-handle/${handle}`, { accept: [404] });
  const id = status === 404 ? '' : text(body.projectId, 64).toLowerCase();
  return UUID.test(id) ? id : '';
}

async function byName(api: AppApi, name: string): Promise<ResolvedProject> {
  requireSignIn(api);
  const found = new Map<string, Row>();
  if (SLUG.test(name)) {
    const id = await byHandle(api, name);
    if (id) found.set(id, { id, name, handle: name });
  }
  for (let page = 1; page <= LIST_PAGES; page++) {
    const { body } = await api.request('GET', `/api/content?projects=1&owner=me&limit=${LIST_PAGE}&sort=newest&page=${page}`);
    const items = Array.isArray(body.items) ? body.items : [];
    for (const item of items) {
      const row = asRow(item);
      // Exactly the name: no prefix, no case folding. A near miss is `not_found`, never a guess.
      if (row && (row.name === name || row.handle === name)) found.set(row.id, row);
    }
    if (items.length < LIST_PAGE) break;
  }
  const rows = [...found.values()];
  if (rows.length === 0) throw new AppCliError('not_found', `None of your projects is named ${clean(name, 120)}.`, 'List them with `robutler files projects`, or name the project by id or as @me/<handle>.');
  if (rows.length > 1) {
    const me = (await myName(api).catch(() => '')) || 'me';
    const list = rows
      .slice(0, 20)
      .map((r) => `${r.handle ? `@${me}/${r.handle}` : `"${clean(r.name, 120)}"`} (${r.id})`)
      .join(', ');
    throw new AppCliError('ambiguous', `${rows.length} of your projects are named ${clean(name, 120)}: ${list}${rows.length > 20 ? `, and ${rows.length - 20} more` : ''}.`, 'Say which one: by its id, or as @me/<handle>.');
  }
  return { ...rows[0], own: true };
}

/** `raw` as one project. Throws `usage`, `not_signed_in`, `not_found` or `ambiguous`; never picks among several. */
export async function resolveProjectRef(api: AppApi, raw: string, options: ResolveOptions = {}): Promise<ResolvedProject> {
  const ref = raw.trim();
  const forms = options.names ? 'A project is an id, @owner/<handle>, or the name of one of your own projects.' : options.others ? 'A project is an id, or @owner/<handle>.' : 'A project is an id, or @me/<handle>.';
  if (!ref) throw usage(forms);
  if (UUID.test(ref)) {
    const id = ref.toLowerCase();
    if (!options.others) {
      requireSignIn(api);
      return { ...(await ownRow(api, id)), own: true };
    }
    // Someone else's project you were given access to is named by id; the portal decides what you may do with it.
    const row = api.token ? await ownRowOrNull(api, id) : null;
    return row ? { ...row, own: true } : { id, name: id, handle: null, own: false };
  }
  const m = /^@([^/]+)\/([^/]+)$/.exec(ref);
  if (m) {
    if (!OWNER.test(m[1]) || !SLUG.test(m[2])) throw usage(forms);
    const owner = m[1].replace(/^@/, '');
    const slug = m[2];
    let mine = owner.toLowerCase() === 'me';
    if (mine) requireSignIn(api);
    else if (api.token) mine = (await myName(api)) === owner.toLowerCase();
    else if (!options.others) requireSignIn(api);
    if (!mine) {
      if (!options.others) throw usage(`@${clean(owner, 64)}/${slug} is not one of your projects; use @me/<handle> or an id.`);
      const { status, body } = await api.request('GET', `/api/casfs/published/@${encodeURIComponent(owner)}/${slug}`, { accept: [404] });
      if (status === 404) throw new AppCliError('not_found', `Nothing is published as @${clean(owner, 64)}/${slug}.`, 'A handle names a project only once it is released and public or unlisted.');
      const id = text(body.projectId, 64).toLowerCase();
      if (!UUID.test(id)) throw new AppCliError('bad_answer', `${api.portalHost} answered without a project id.`);
      return { id, name: `@${clean(owner, 64)}/${slug}`, handle: slug, own: false };
    }
    // One question: the portal answers which of YOUR projects carries the handle (the oldest, when two do).
    const id = await byHandle(api, slug);
    if (!id) throw new AppCliError('not_found', `None of your projects is named ${slug}.`, 'Set it with `robutler project handle <slug> --project <id>`.');
    return { ...(await ownRow(api, id)), own: true };
  }
  if (options.names && NAME.test(ref)) return byName(api, ref);
  throw usage(forms);
}
