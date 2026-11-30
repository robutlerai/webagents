/**
 * `robutler lib add`: add third-party npm packages as libraries apps can pin, with no operator step.
 *
 *   lib add <package>@<exact version> [...]      one or more packages
 *   lib add --from widget.json                   every `npm:` pin the app declares in `libs`
 *   lib add <package>@<version> --integrity <sha512-...>   a second witness from a lockfile
 *
 * Each package goes to the platform's `POST /api/libraries/vendor` under the CLI's login (a platform key in CI, set
 * as WEBAGENTS_TOKEN). The platform does every check itself: an exact version only, the registry's own tarball and
 * sha512, the archive read as untrusted bytes, the licence allowlist and the size caps. This command only names the
 * packages and reports what came back. A version already added answers at once and is not fetched again.
 *
 * In CI, run it before pushing the app: it exits non-zero when any package was refused, so the push does not ship an
 * app whose pins cannot resolve.
 */

export interface LibAddResult {
  spec: string;
  ok: boolean;
  status?: 'released' | 'existing' | 'unchanged';
  root?: string;
  pin?: string;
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

/** `<package>@<exact version>`, checked here only to give a quick answer; the platform checks it again. */
export function isLibSpec(s: string): boolean {
  return s.length <= 260 && SPEC_RE.test(s);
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

/** Add one package. Never throws for an answer the platform gave; a network failure is an error result. */
export async function addLib(fetchImpl: LibFetch, baseUrl: string, token: string | null, spec: string, integrity?: string): Promise<LibAddResult> {
  if (!isLibSpec(spec)) return { spec, ok: false, error: 'invalid_spec', message: `${spec.slice(0, 120)} is not <package>@<exact version> (for example littlejsengine@1.31.0)` };
  const headers: Record<string, string> = { 'Content-Type': 'application/json', Accept: 'application/json' };
  if (token) headers.Authorization = `Bearer ${token}`;
  let res: Awaited<ReturnType<LibFetch>>;
  try {
    res = await fetchImpl(`${baseUrl.replace(/\/+$/, '')}/api/libraries/vendor`, { method: 'POST', headers, body: JSON.stringify(integrity ? { spec, integrity } : { spec }) });
  } catch (e) {
    return { spec, ok: false, error: 'network', message: `could not reach ${baseUrl}: ${(e as Error)?.message ?? String(e)}` };
  }
  const body = (await res.json().catch(() => null)) as Record<string, unknown> | null;
  const str = (v: unknown) => (typeof v === 'string' ? v.slice(0, 600) : undefined);
  if (res.status === 200 || res.status === 201) {
    const status = body?.status === 'released' || body?.status === 'existing' || body?.status === 'unchanged' ? body.status : undefined;
    return { spec, ok: true, status, root: str(body?.root), pin: str(body?.pin), license: str(body?.license) };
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

/** The line printed for one result. */
export function describeLibResult(r: LibAddResult): string {
  if (r.ok) {
    const what = r.status === 'released' ? 'added' : 'already added';
    return `${r.spec}  ${what}${r.license ? ` (${r.license})` : ''}${r.root ? `, release ${r.root.slice(0, 12)}` : ''}. Pin it in widget.json: "libs": { ${JSON.stringify(r.spec.slice(0, r.spec.lastIndexOf('@')))}: ${JSON.stringify(r.pin ?? `npm:${r.spec}`)} }`;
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
  opts: { from?: string; integrity?: string },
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
    const { specs: pinned, skipped } = npmPinsOf(manifest);
    if (skipped.length) io.out(`${opts.from}: not npm packages, left alone: ${skipped.join(', ')}`);
    for (const s of pinned) if (!specs.includes(s)) specs.push(s);
    if (!specs.length) io.out(`${opts.from}: no npm package pins in "libs"`);
  }
  if (!specs.length) {
    if (!opts.from) io.err('name a package: robutler lib add <package>@<exact version>, or --from widget.json');
    return { results: [], ok: !!opts.from };
  }
  if (opts.integrity && specs.length !== 1) {
    io.err('--integrity goes with exactly one package');
    return { results: [], ok: false };
  }
  const results: LibAddResult[] = [];
  for (const s of specs) {
    const r = await addLib(fetchImpl, baseUrl, token, s, opts.integrity);
    results.push(r);
    (r.ok ? io.out : io.err)(describeLibResult(r));
  }
  return { results, ok: results.every((r) => r.ok) };
}
