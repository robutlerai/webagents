/**
 * `robutler lib add`: add third-party libraries apps can pin, with no operator step.
 *
 *   lib add <package>@<exact version> [...]              npm packages
 *   lib add pypi:<package>==<exact version>              a Python wheel, as published
 *   lib add gh:<owner>/<repo>@<40-character commit>      files of a git commit
 *   lib add hf:<org>/<repo>@<40-character revision>      files of a Hugging Face model
 *   lib add --from widget.json                           every npm:, gh:, pypi: and hf: pin the app declares in `libs`
 *   lib add <package>@<version> --integrity <sha512-...> a second witness from a lockfile
 *
 * A commit or a model revision has no file set "as published", so the platform takes the one the repository declares
 * at that exact commit in `robutler-lib.json` ({ "files": [...], "suffix"?: [...], "licence"?: "<path>" }). A file
 * set chosen by hand (`--only`, `--suffix`, `--licence-file`), a licence accepted by hand (`--licence-accepted`), a
 * wheel other than the default (`--wheel`) and a PDK name (`--pdk`) are a platform admin's: anyone else is refused
 * by the platform, with the reason. A commit or revision is always a full 40-character id: a branch or a tag names
 * different files tomorrow, so it is refused here before anything is sent.
 *
 * Each spec goes to the platform's `POST /api/libraries/vendor` under the CLI's login (a platform key in CI, set
 * as WEBAGENTS_TOKEN). The platform does every check itself: an exact version only, the upstream's own hashes, the
 * archive read as untrusted bytes, the licence allowlist and the size caps. This command only names the libraries
 * and reports what came back. A version already added answers at once and is not fetched again.
 *
 * In CI, run it before pushing the app: it exits non-zero when any package was refused, so the push does not ship an
 * app whose pins cannot resolve.
 */

export interface LibAddResult {
  spec: string;
  ok: boolean;
  status?: 'released' | 'existing' | 'unchanged';
  /** The full release root (64 hex): part of the address, never shortened. */
  root?: string;
  pin?: string;
  library?: string;
  /** Where the release is served: `/lib/<library>/<root>/`. */
  served?: string;
  /** The file set is the one the repository declares in robutler-lib.json. */
  declared?: boolean;
  license?: string;
  error?: string;
  message?: string;
  retryAfterSec?: number;
}

export type LibFetch = (url: string, init: { method: 'POST'; headers: Record<string, string>; body: string }) => Promise<{
  status: number;
  headers: { get(name: string): string | null };
  json(): Promise<unknown>;
}>;

const SPEC_RE = /^(?:@[a-z0-9][a-z0-9._~-]*\/)?[a-z0-9][a-z0-9._~-]*@\d+\.\d+\.\d+(?:-[0-9A-Za-z][0-9A-Za-z.-]*)?$/;
/** A full commit or revision: 40 lower-case hex. Never a branch, a tag or a short hash. */
const HEX40 = '[0-9a-f]{40}';
const GH_SPEC_RE = new RegExp(`^gh:[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_][A-Za-z0-9._-]{0,99}@${HEX40}$`);
const HF_SPEC_RE = new RegExp(`^hf:[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9_][A-Za-z0-9._-]{0,95}@${HEX40}$`);
const PYPI_SPEC_RE = /^pypi:[A-Za-z0-9][A-Za-z0-9._-]{0,63}==[0-9]+(?:\.[0-9]+){0,5}(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?(?:\.dev[0-9]+)?$/;

/** The source a spec names: `npm` for `<package>@<exact version>`, or `gh`, `pypi`, `hf`; null when it is none. */
export function libSpecSource(s: string): 'npm' | 'gh' | 'pypi' | 'hf' | null {
  if (typeof s !== 'string' || s.length > 260) return null;
  if (s.startsWith('gh:')) return GH_SPEC_RE.test(s) ? 'gh' : null;
  if (s.startsWith('hf:')) return HF_SPEC_RE.test(s) ? 'hf' : null;
  if (s.startsWith('pypi:')) return PYPI_SPEC_RE.test(s) ? 'pypi' : null;
  return SPEC_RE.test(s) ? 'npm' : null;
}

/** A spec of one of the four forms, checked here only to give a quick answer; the platform checks it again. */
export function isLibSpec(s: string): boolean {
  return libSpecSource(s) !== null;
}

/** What a library a pin names is called on the platform, as the `libs` key: `gh/<owner>/<repo>`, `pypi/<name>`, `model/<org>/<repo>`. */
function extLibraryOf(spec: string): string | null {
  const src = libSpecSource(spec);
  if (src === 'gh') return `gh/${spec.slice(3, spec.lastIndexOf('@')).toLowerCase()}`;
  if (src === 'hf') return `model/${spec.slice(3, spec.lastIndexOf('@')).toLowerCase()}`;
  if (src === 'pypi') return `pypi/${spec.slice(5, spec.indexOf('==')).toLowerCase().replace(/[-_.]+/g, '-')}`;
  return null;
}

/**
 * The gh:, pypi: and hf: pins of a `widget.json`, as specs: each `"<library>": "<pin>"` whose key is the library the
 * pin names (frozen or not). A `pdk:` pin is a platform admin's to add and is returned in `skipped`, as is anything else.
 */
export function extPinsOf(manifest: unknown): { specs: string[]; skipped: string[] } {
  const libs = manifest && typeof manifest === 'object' ? (manifest as { libs?: unknown }).libs : undefined;
  const specs: string[] = [];
  const skipped: string[] = [];
  if (!libs || typeof libs !== 'object' || Array.isArray(libs)) return { specs, skipped };
  for (const [name, raw] of Object.entries(libs as Record<string, unknown>)) {
    if (typeof raw !== 'string' || !/^(gh|pypi|hf):/.test(raw)) {
      skipped.push(name);
      continue;
    }
    const spec = raw.split('#')[0];
    if (!isLibSpec(spec) || extLibraryOf(spec) !== name) {
      skipped.push(name);
      continue;
    }
    if (!specs.includes(spec)) specs.push(spec);
  }
  return { specs, skipped };
}

/** The choices a platform admin may add to a spec. Anyone else is refused by the platform, which says why. */
export interface LibAddChoices {
  only?: string[];
  suffix?: string[];
  licenceFile?: string;
  licenceAccepted?: string;
  wheel?: string;
  pdk?: string;
}

/** `--only a,b` and `--suffix .x,.y` as lists. */
export function splitList(value: string | undefined): string[] | undefined {
  if (value === undefined) return undefined;
  return value.split(',').map((x) => x.trim()).filter(Boolean);
}

/**
 * The npm packages a `widget.json` pins: each `"<pkg>": "npm:<pkg>@<version>"` (or its frozen form with `#<root>`).
 * Other pins (`release/3`, `gh:`, a 64-hex root) are not npm packages and are returned in `skipped`.
 */
export function npmPinsOf(manifest: unknown): { specs: string[]; skipped: string[] } {
  const libs = manifest && typeof manifest === 'object' ? (manifest as { libs?: unknown }).libs : undefined;
  const specs: string[] = [];
  const skipped: string[] = [];
  if (!libs || typeof libs !== 'object' || Array.isArray(libs)) return { specs, skipped };
  for (const [name, raw] of Object.entries(libs as Record<string, unknown>)) {
    if (typeof raw !== 'string' || !raw.startsWith('npm:')) {
      skipped.push(name);
      continue;
    }
    const spec = raw.slice(4).split('#')[0];
    const at = spec.lastIndexOf('@');
    // The key must be the package (the platform refuses a pin whose key is another name).
    if (at <= 0 || spec.slice(0, at) !== name || !isLibSpec(spec)) {
      skipped.push(name);
      continue;
    }
    if (!specs.includes(spec)) specs.push(spec);
  }
  return { specs, skipped };
}

/** Add one library. Never throws for an answer the platform gave; a network failure is an error result. */
export async function addLib(fetchImpl: LibFetch, baseUrl: string, token: string | null, spec: string, integrity?: string, choices?: LibAddChoices): Promise<LibAddResult> {
  if (!isLibSpec(spec)) {
    const ref = /^(gh|hf):/.test(spec);
    return {
      spec,
      ok: false,
      error: 'invalid_spec',
      message: ref
        ? `${spec.slice(0, 160)} does not name a full 40-character ${spec.startsWith('hf:') ? 'revision' : 'commit'}. A branch, a tag or a short hash is refused: only a full id names one set of files.`
        : `${spec.slice(0, 120)} is not <package>@<exact version> (for example littlejsengine@1.31.0), pypi:<package>==<exact version>, gh:<owner>/<repo>@<commit> or hf:<org>/<repo>@<revision>`,
    };
  }
  const extra = Object.fromEntries(Object.entries(choices ?? {}).filter(([, v]) => v !== undefined && !(Array.isArray(v) && v.length === 0)));
  const headers: Record<string, string> = { 'Content-Type': 'application/json', Accept: 'application/json' };
  if (token) headers.Authorization = `Bearer ${token}`;
  let res: Awaited<ReturnType<LibFetch>>;
  try {
    res = await fetchImpl(`${baseUrl.replace(/\/+$/, '')}/api/libraries/vendor`, { method: 'POST', headers, body: JSON.stringify({ spec, ...(integrity ? { integrity } : {}), ...extra }) });
  } catch (e) {
    return { spec, ok: false, error: 'network', message: `could not reach ${baseUrl}: ${(e as Error)?.message ?? String(e)}` };
  }
  const body = (await res.json().catch(() => null)) as Record<string, unknown> | null;
  const str = (v: unknown) => (typeof v === 'string' ? v.slice(0, 600) : undefined);
  if (res.status === 200 || res.status === 201) {
    const status = body?.status === 'released' || body?.status === 'existing' || body?.status === 'unchanged' ? body.status : undefined;
    const served = str(body?.served);
    const library = str(body?.library);
    return { spec, ok: true, status, root: str(body?.root), pin: str(body?.pin), license: str(body?.license), ...(library ? { library } : {}), ...(served ? { served } : {}), ...(body?.declared === true ? { declared: true } : {}) };
  }
  const retry = Number(res.headers.get('retry-after'));
  return {
    spec,
    ok: false,
    error: str(body?.error) ?? `http_${res.status}`,
    message: str(body?.message) ?? (res.status === 401 ? 'sign in first: robutler login (in CI, set WEBAGENTS_TOKEN to a platform key)' : `the platform answered ${res.status}`),
    ...(Number.isFinite(retry) && retry > 0 ? { retryAfterSec: retry } : {}),
  };
}

/** The line printed for one result: the full root and the address it is served at, then the pin. */
export function describeLibResult(r: LibAddResult): string {
  if (r.ok) {
    const what = r.status === 'released' ? 'added' : 'already added';
    // The `libs` key is the package for npm, and the library's name for the other sources.
    const key = libSpecSource(r.spec) === 'npm' ? r.spec.slice(0, r.spec.lastIndexOf('@')) : (r.library ?? extLibraryOf(r.spec) ?? r.spec);
    const served = r.served ?? (r.library && r.root ? `/lib/${r.library}/${r.root}/` : undefined);
    return `${r.spec}  ${what}${r.license ? ` (${r.license})` : ''}${r.declared ? ', files as the repository declares them in robutler-lib.json' : ''}${r.root ? `, release ${r.root}` : ''}${served ? `, served at ${served}` : ''}. Pin it in widget.json: "libs": { ${JSON.stringify(key)}: ${JSON.stringify(r.pin ?? `npm:${r.spec}`)} }`;
  }
  return `${r.spec}  not added: ${r.message ?? r.error}${r.retryAfterSec ? ` (try again in ${r.retryAfterSec}s)` : ''}`;
}

export interface LibAddIo {
  out(line: string): void;
  err(line: string): void;
  readFile(path: string): string;
}

/** `lib add`, whole: the specs from the arguments and `--from`, one request each, in order. */
export async function runLibAdd(
  fetchImpl: LibFetch,
  baseUrl: string,
  token: string | null,
  args: string[],
  opts: { from?: string; integrity?: string } & LibAddChoices,
  io: LibAddIo,
): Promise<{ results: LibAddResult[]; ok: boolean }> {
  const specs = [...args];
  if (opts.from) {
    let manifest: unknown;
    try {
      manifest = JSON.parse(io.readFile(opts.from));
    } catch (e) {
      io.err(`${opts.from}: not readable JSON (${(e as Error)?.message ?? String(e)})`);
      return { results: [], ok: false };
    }
    const npm = npmPinsOf(manifest);
    const ext = extPinsOf(manifest);
    // A key is left alone only when neither reader took it.
    const skipped = npm.skipped.filter((k) => ext.skipped.includes(k));
    if (skipped.length) io.out(`${opts.from}: not npm, gh:, pypi: or hf: pins, left alone: ${skipped.join(', ')}`);
    for (const s of [...npm.specs, ...ext.specs]) if (!specs.includes(s)) specs.push(s);
    if (!specs.length) io.out(`${opts.from}: no npm, gh:, pypi: or hf: pins in "libs"`);
  }
  if (!specs.length) {
    if (!opts.from) io.err('name a library: robutler lib add <package>@<exact version> (or pypi:, gh:, hf:), or --from widget.json');
    return { results: [], ok: !!opts.from };
  }
  if (opts.integrity && specs.length !== 1) {
    io.err('--integrity goes with exactly one package');
    return { results: [], ok: false };
  }
  const choices: LibAddChoices = { only: opts.only, suffix: opts.suffix, licenceFile: opts.licenceFile, licenceAccepted: opts.licenceAccepted, wheel: opts.wheel, pdk: opts.pdk };
  const chose = Object.values(choices).some((v) => v !== undefined);
  // A choice is about one library's files: it never spreads over a list or a widget.json.
  if (chose && (specs.length !== 1 || opts.from)) {
    io.err('--only, --suffix, --licence-file, --licence-accepted, --wheel and --pdk go with exactly one library, named on the command line');
    return { results: [], ok: false };
  }
  const results: LibAddResult[] = [];
  for (const s of specs) {
    const r = await addLib(fetchImpl, baseUrl, token, s, opts.integrity, chose ? choices : undefined);
    results.push(r);
    (r.ok ? io.out : io.err)(describeLibResult(r));
  }
  return { results, ok: results.every((r) => r.ok) };
}
