/**
 * `robutler lib add` (src/cli/lib-command.ts): which packages it sends, what it sends, and how it reports the
 * platform's answers, against a fake platform.
 */

import { describe, expect, it } from 'vitest';

import { addLib, describeLibResult, isLibSpec, npmPinsOf, runLibAdd, type LibFetch } from '../../../src/cli/lib-command';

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
