/**
 * `robutler lib add` (src/cli/lib-command.ts): which packages it sends, what it sends, and how it reports the
 * platform's answers, against a fake platform.
 */

import { describe, expect, it } from 'vitest';

import { addLib, describeLibResult, extPinsOf, isLibSpec, libSpecSource, npmPinsOf, runLibAdd, splitList, type LibFetch } from '../../../src/cli/lib-command';

type Call = { url: string; headers: Record<string, string>; body: unknown };

function platform(answer: (spec: string) => { status: number; body: unknown; headers?: Record<string, string> }) {
  const calls: Call[] = [];
  const fetchImpl: LibFetch = async (url, init) => {
    const body = JSON.parse(init.body) as { spec: string };
    calls.push({ url, headers: init.headers, body });
    const a = answer(body.spec);
    return { status: a.status, headers: { get: (n: string) => a.headers?.[n.toLowerCase()] ?? null }, json: async () => a.body };
  };
  return { calls, fetchImpl };
}

const io = () => {
  const out: string[] = [];
  const err: string[] = [];
  const files = new Map<string, string>();
  return { out, err, files, io: { out: (l: string) => void out.push(l), err: (l: string) => void err.push(l), readFile: (p: string) => { const f = files.get(p); if (f === undefined) throw new Error('ENOENT'); return f; } } };
};

describe('specs', () => {
  it.each(['littlejsengine@1.31.0', '@babylonjs/core@8.0.0', 'three@0.186.1', 'x@1.0.0-rc.1'])('%s is a spec', (s) => expect(isLibSpec(s)).toBe(true));
  it.each(['littlejsengine', 'littlejsengine@latest', 'littlejsengine@^1.0.0', 'Three@1.0.0', '../x@1.0.0', 'x@1.0.0+esm', 'gh:a/b@1.0.0'])('%s is not', (s) => expect(isLibSpec(s)).toBe(false));

  it('takes the npm pins of a widget.json, frozen or not, and leaves the rest alone', () => {
    expect(
      npmPinsOf({
        libs: {
          littlejsengine: 'npm:littlejsengine@1.31.0',
          three: `npm:three@0.186.1#${'a'.repeat(64)}`,
          shared: 'release/3',
          'gh/olofk/serv': 'gh:olofk/serv@' + 'b'.repeat(40),
          yjs: 'npm:lib0@1.0.0',
          bad: 42,
        },
      }),
    ).toEqual({ specs: ['littlejsengine@1.31.0', 'three@0.186.1'], skipped: ['shared', 'gh/olofk/serv', 'yjs', 'bad'] });
    expect(npmPinsOf({})).toEqual({ specs: [], skipped: [] });
    expect(npmPinsOf({ libs: ['x'] })).toEqual({ specs: [], skipped: [] });
    expect(npmPinsOf(null)).toEqual({ specs: [], skipped: [] });
  });
});

describe('addLib', () => {
  it('posts the spec with the login as a bearer token to /api/libraries/vendor', async () => {
    const p = platform(() => ({ status: 201, body: { ok: true, status: 'released', root: 'c'.repeat(64), pin: 'npm:littlejsengine@1.31.0', license: 'MIT' } }));
    const r = await addLib(p.fetchImpl, 'https://robutler.ai/', 'tok', 'littlejsengine@1.31.0');
    expect(p.calls).toEqual([{ url: 'https://robutler.ai/api/libraries/vendor', headers: { 'Content-Type': 'application/json', Accept: 'application/json', Authorization: 'Bearer tok' }, body: { spec: 'littlejsengine@1.31.0' } }]);
    expect(r).toEqual({ spec: 'littlejsengine@1.31.0', ok: true, status: 'released', root: 'c'.repeat(64), pin: 'npm:littlejsengine@1.31.0', license: 'MIT' });
    expect(describeLibResult(r)).toContain('"libs": { "littlejsengine": "npm:littlejsengine@1.31.0" }');
  });
  it('sends nothing for a spec that is not an exact version', async () => {
    const p = platform(() => ({ status: 500, body: null }));
    expect(await addLib(p.fetchImpl, 'https://robutler.ai', 'tok', 'littlejsengine@latest')).toMatchObject({ ok: false, error: 'invalid_spec' });
    expect(p.calls).toHaveLength(0);
  });
  it('carries the platform\'s refusal and Retry-After', async () => {
    const p = platform(() => ({ status: 429, body: { error: 'quota', message: 'at most 10 a day' }, headers: { 'retry-after': '3600' } }));
    const r = await addLib(p.fetchImpl, 'https://robutler.ai', 'tok', 'littlejsengine@1.31.0');
    expect(r).toEqual({ spec: 'littlejsengine@1.31.0', ok: false, error: 'quota', message: 'at most 10 a day', retryAfterSec: 3600 });
    expect(describeLibResult(r)).toBe('littlejsengine@1.31.0  not added: at most 10 a day (try again in 3600s)');
  });
  it('a 401 says how to sign in', async () => {
    const p = platform(() => ({ status: 401, body: null }));
    expect((await addLib(p.fetchImpl, 'https://robutler.ai', null, 'littlejsengine@1.31.0')).message).toMatch(/robutler login.*WEBAGENTS_TOKEN/);
    expect(p.calls[0].headers.Authorization).toBeUndefined();
  });
  it('a network failure is a result, not a throw', async () => {
    const r = await addLib(async () => { throw new Error('ECONNREFUSED'); }, 'https://robutler.ai', 'tok', 'littlejsengine@1.31.0');
    expect(r).toMatchObject({ ok: false, error: 'network' });
  });
});

describe('runLibAdd', () => {
  it('--from widget.json adds every npm pin once, with the arguments, and fails when any is refused', async () => {
    const t = io();
    t.files.set('widget.json', JSON.stringify({ libs: { littlejsengine: 'npm:littlejsengine@1.31.0', shared: 'release/2', gplthing: 'npm:gplthing@1.0.0' } }));
    const p = platform((s) => (s.startsWith('gplthing') ? { status: 422, body: { error: 'refused', message: 'licence GPL-3.0 is not on the allowlist' } } : { status: 200, body: { status: 'existing', root: 'e'.repeat(64), pin: `npm:${s}` } }));
    const r = await runLibAdd(p.fetchImpl, 'https://robutler.ai', 'tok', ['littlejsengine@1.31.0'], { from: 'widget.json' }, t.io);
    expect(p.calls.map((c) => (c.body as { spec: string }).spec)).toEqual(['littlejsengine@1.31.0', 'gplthing@1.0.0']);
    expect(r.ok).toBe(false);
    expect(t.out.join('\n')).toContain('left alone: shared');
    expect(t.out.join('\n')).toContain('littlejsengine@1.31.0  already added');
    expect(t.err.join('\n')).toContain('gplthing@1.0.0  not added: licence GPL-3.0');
  });
  it('a widget.json with no npm pins is fine and sends nothing', async () => {
    const t = io();
    t.files.set('widget.json', JSON.stringify({ libs: { shared: 'release/2' } }));
    const p = platform(() => ({ status: 500, body: null }));
    expect((await runLibAdd(p.fetchImpl, 'https://robutler.ai', 'tok', [], { from: 'widget.json' }, t.io)).ok).toBe(true);
    expect(p.calls).toHaveLength(0);
  });
  it('refuses a missing file, no packages, and --integrity with more than one package', async () => {
    const p = platform(() => ({ status: 500, body: null }));
    const t = io();
    expect((await runLibAdd(p.fetchImpl, 'u', 'tok', [], { from: 'nope.json' }, t.io)).ok).toBe(false);
    expect((await runLibAdd(p.fetchImpl, 'u', 'tok', [], {}, t.io)).ok).toBe(false);
    expect((await runLibAdd(p.fetchImpl, 'u', 'tok', ['a@1.0.0', 'b@1.0.0'], { integrity: 'sha512-x' }, t.io)).ok).toBe(false);
    expect(p.calls).toHaveLength(0);
  });
});

describe('other sources and choices', () => {
  const C = 'b'.repeat(40);
  it.each([
    [`gh:OlofK/serv@${C}`, 'gh'],
    [`hf:onnx-community/whisper-base@${C}`, 'hf'],
    ['pypi:scikit-fem==11.0.0', 'pypi'],
    ['pypi:numpy==2.0.0rc1', 'pypi'],
  ])('%s is a %s spec', (s, src) => expect(libSpecSource(s)).toBe(src));
  it.each(['gh:olofk/serv@main', 'gh:olofk/serv@v1.2.0', 'gh:olofk/serv@f200eb2e', `gh:olofk/serv@${'B'.repeat(40)}`, 'hf:org/repo@main', `pdk:sky130@${C}`, 'pypi:numpy>=2.0', 'pypi:numpy==2.*'])('%s is not: a full commit or an exact version only', (s) => expect(isLibSpec(s)).toBe(false));

  it('a branch or tag is refused here, before anything is sent, and says why', async () => {
    const p = platform(() => ({ status: 500, body: null }));
    const r = await addLib(p.fetchImpl, 'https://robutler.ai', 'tok', 'gh:olofk/serv@main');
    expect(r).toMatchObject({ ok: false, error: 'invalid_spec' });
    expect(r.message).toMatch(/full 40-character commit/);
    expect(p.calls).toHaveLength(0);
  });

  it('takes the gh:, pypi: and hf: pins whose key is the library, never pdk:', () => {
    expect(
      extPinsOf({
        libs: {
          'gh/olofk/serv': `gh:olofk/serv@${C}#${'a'.repeat(64)}`,
          'pypi/scikit-fem': 'pypi:scikit_fem==11.0.0',
          'model/onnx-community/whisper-base': `hf:onnx-community/whisper-base@${C}`,
          'pdk/sky130_fd_sc_hd': `pdk:sky130_fd_sc_hd@${C}`,
          'gh/someone/else': `gh:olofk/serv@${C}`,
          three: 'npm:three@0.186.1',
        },
      }),
    ).toEqual({ specs: [`gh:olofk/serv@${C}`, 'pypi:scikit_fem==11.0.0', `hf:onnx-community/whisper-base@${C}`], skipped: ['pdk/sky130_fd_sc_hd', 'gh/someone/else', 'three'] });
  });

  it('sends the choices as fields, and prints the full root, the served path and the pin under the library name', async () => {
    const root = 'd'.repeat(64);
    const p = platform(() => ({ status: 201, body: { status: 'released', root, library: 'gh/olofk/serv', served: `/lib/gh/olofk/serv/${root}/`, pin: `gh:olofk/serv@${C}`, license: 'ISC' } }));
    const r = await addLib(p.fetchImpl, 'https://robutler.ai', 'tok', `gh:olofk/serv@${C}`, undefined, { only: ['rtl/'], suffix: ['.v'], licenceAccepted: undefined });
    expect(p.calls[0].body).toEqual({ spec: `gh:olofk/serv@${C}`, only: ['rtl/'], suffix: ['.v'] });
    expect(describeLibResult(r)).toBe(`gh:olofk/serv@${C}  added (ISC), release ${root}, served at /lib/gh/olofk/serv/${root}/. Pin it in widget.json: "libs": { "gh/olofk/serv": "gh:olofk/serv@${C}" }`);
  });

  it('an npm result prints the full root and its served path too', () => {
    const root = 'c'.repeat(64);
    expect(describeLibResult({ spec: 'three@0.186.1', ok: true, status: 'existing', root, library: 'npm/three', pin: 'npm:three@0.186.1' })).toBe(`three@0.186.1  already added, release ${root}, served at /lib/npm/three/${root}/. Pin it in widget.json: "libs": { "three": "npm:three@0.186.1" }`);
  });

  it('passes the platform\'s refusal through word for word', async () => {
    const message = "this repository declares no file set (robutler-lib.json at that commit), so a platform admin picks one: 'robutler lib add gh:olofk/serv@bbbb --only <path prefix>,...', signed in as a platform admin. Nothing was added.";
    const p = platform(() => ({ status: 422, body: { error: 'operator_only', message } }));
    const r = await addLib(p.fetchImpl, 'https://robutler.ai', 'tok', `gh:olofk/serv@${C}`);
    expect(describeLibResult(r)).toBe(`gh:olofk/serv@${C}  not added: ${message}`);
  });

  it('--from collects every kind of pin; a choice goes with exactly one library on the command line', async () => {
    const t = io();
    t.files.set('widget.json', JSON.stringify({ libs: { three: 'npm:three@0.186.1', 'gh/olofk/serv': `gh:olofk/serv@${C}`, shared: 'release/2' } }));
    const p = platform((s) => ({ status: 200, body: { status: 'existing', root: 'e'.repeat(64), pin: s } }));
    expect((await runLibAdd(p.fetchImpl, 'u', 'tok', [], { from: 'widget.json' }, t.io)).ok).toBe(true);
    expect(p.calls.map((c) => (c.body as { spec: string }).spec)).toEqual(['three@0.186.1', `gh:olofk/serv@${C}`]);
    expect(t.out.join('\n')).toContain('left alone: shared');
    const q = platform(() => ({ status: 500, body: null }));
    expect((await runLibAdd(q.fetchImpl, 'u', 'tok', [], { from: 'widget.json', only: ['a/'] }, io().io)).ok).toBe(false);
    expect((await runLibAdd(q.fetchImpl, 'u', 'tok', ['a@1.0.0', 'b@1.0.0'], { licenceAccepted: 'X' }, io().io)).ok).toBe(false);
    expect(q.calls).toHaveLength(0);
    expect(splitList(' rtl/, cells/ ,')).toEqual(['rtl/', 'cells/']);
  });
});
