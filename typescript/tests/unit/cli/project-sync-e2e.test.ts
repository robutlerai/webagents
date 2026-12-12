/**
 * `robutler project sync --watch`, end to end: the real loop (a real recursive folder watch, real timers, a real
 * WebSocket) against a portal that runs inside the test (project-sync-fake-portal.ts). Nothing leaves 127.0.0.1, and
 * every folder is a temporary one the test removes.
 *
 * One scenario, run twice:
 *   1. clone a project, start `sync --watch`;
 *   2. save three files in a burst: exactly ONE version, `sync: 3 files`, and none after it;
 *   3. someone else changes the project: the folder is updated;
 *   4. both sides change the same file: yours is kept, the project's is beside it, the path is held and not sent while
 *      another save goes through; `sync --take` settles it;
 *   5. `undo` takes the last sync version back and the folder follows;
 *   6. stop: the loop ends cleanly and leaves no lock.
 * First with the portal's watch socket working (`live`), then with the socket refusing to open (`poll`), which proves
 * the fallback: the same changes arrive by asking for the project's version on a timer. A third, short run covers a
 * portal that opens the socket and answers that it does not offer the watch.
 *
 * The status lines are the assertions' subject, and the whole transcript is written to the file named by
 * ROBUTLER_SYNC_E2E_TRANSCRIPT when that is set.
 */

import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

import { type ProjectDeps, type ProjectOptions, runProject } from '../../../src/cli/project-command';
import { FakePortal } from './project-sync-fake-portal';

const P = '11111111-1111-4111-8111-111111111111';
const QUIET_MS = 250;
const POLL_MS = 300;
const TIME = '\\d\\d:\\d\\d:\\d\\d';

function jwt(payload: Record<string, unknown>): string {
  const part = (v: unknown) => Buffer.from(JSON.stringify(v)).toString('base64url');
  return `${part({ alg: 'RS256' })}.${part(payload)}.c2ln`;
}
const PERSON = jwt({ sub: 'u1', scopes: ['agents:own'] });

let portal: FakePortal;
let root = '';
const transcript: string[] = [];

beforeAll(async () => {
  portal = new FakePortal();
  await portal.start();
  root = fs.mkdtempSync(path.join(os.tmpdir(), 'robutler-sync-e2e-'));
});
afterAll(async () => {
  await portal.stop();
  fs.rmSync(root, { recursive: true, force: true });
  const file = process.env.ROBUTLER_SYNC_E2E_TRANSCRIPT;
  if (file) fs.writeFileSync(file, `${transcript.join('\n')}\n`);
});

const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

async function until<T>(what: string, probe: () => T | undefined | null | false, lines: string[], timeoutMs = 6000): Promise<T> {
  const end = Date.now() + timeoutMs;
  for (;;) {
    const hit = probe();
    if (hit) return hit;
    if (Date.now() > end) throw new Error(`timed out waiting for ${what}; the status lines so far:\n${lines.join('\n')}`);
    await sleep(15);
  }
}

function deps(cwd: string, out: string[], over: Partial<ProjectDeps> = {}): ProjectDeps {
  return {
    cwd,
    env: {},
    baseUrl: portal.baseUrl,
    token: PERSON,
    out: (line) => out.push(line),
    err: (line) => out.push(`! ${line}`),
    isTTY: false,
    openDraft: async (id) => portal.open(id),
    ...over,
  };
}

async function cli(cwd: string, command: string, args: string[] = [], options: ProjectOptions = {}): Promise<{ code: number; out: string[] }> {
  const out: string[] = [];
  const code = await runProject({ command, args, options }, deps(cwd, out));
  return { code, out };
}

const put = (dir: string, rel: string, body: string): void => {
  fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true });
  fs.writeFileSync(path.join(dir, rel), body);
};
const read = (dir: string, rel: string): string => fs.readFileSync(path.join(dir, rel), 'utf8');
const has = (dir: string, rel: string): boolean => fs.existsSync(path.join(dir, rel));

interface Watcher {
  lines: string[];
  /** The first status line at or after `from` that matches, waited for. */
  line(re: RegExp, from?: number): Promise<string>;
  stop(): Promise<number>;
}

function startWatch(dir: string, json = false): Watcher {
  const lines: string[] = [];
  const stopper = new AbortController();
  const done = runProject({ command: 'sync', args: [], options: { watch: true }, json }, deps(dir, lines, { sync: { signal: stopper.signal, quietMs: QUIET_MS, pollMs: POLL_MS } }));
  return {
    lines,
    line: (re, from = 0) => until(`a status line like ${re}`, () => lines.slice(from).find((l) => re.test(l)), lines),
    stop: async () => {
      stopper.abort();
      return done;
    },
  };
}

async function scenario(mode: 'live' | 'poll', take: 'theirs' | 'mine'): Promise<void> {
  portal.watchMode = mode === 'live' ? 'on' : 'down';
  portal.projects.clear();
  portal.add(P, 'Aid drone', { 'a.txt': 'base', 'cells/top/sch.json': '{"v":1}' }, { handle: 'aid-drone' });
  transcript.push(`# ${mode === 'live' ? 'watch socket on' : 'watch socket down (polling fallback)'}, conflict settled with --take ${take}`);

  // 1. clone by name, then watch.
  expect((await cli(root, 'clone', ['aid-drone', mode])).code).toBe(0);
  const dir = path.join(root, mode);
  const w = startWatch(dir);
  try {
    expect(await w.line(new RegExp(`^${TIME} watching .+ <-> Aid drone$`))).toBeTruthy();
    if (mode === 'live') {
      await w.line(new RegExp(`^${TIME} live updates are on$`));
      expect(portal.watching(P)).toBe(1);
    } else {
      await w.line(new RegExp(`^${TIME} live updates are not available; checking the project every 0\\.3 s$`));
      expect(portal.watching(P)).toBe(0);
    }
    // The first round sends the ignore file the clone seeded.
    await w.line(new RegExp(`^${TIME} pushed 1 file -> ${portal.head(P)?.slice(0, 8) ?? 'x'}`));
    await until('the seed version', () => portal.messages(P).length === 2, w.lines);

    // 2. A burst of saves, each well inside the quiet window: ONE version.
    let mark = w.lines.length;
    put(dir, 'cells/top/sch.json', '{"v":2}');
    await sleep(60);
    put(dir, 'cells/new/sch.json', '{"n":1}');
    await sleep(60);
    put(dir, 'notes.md', '# notes\n');
    const pushed = await w.line(new RegExp(`^${TIME} pushed 3 files -> [0-9a-f]{8}$`), mark);
    expect(pushed.endsWith(`-> ${(portal.head(P) as string).slice(0, 8)}`)).toBe(true);
    expect(portal.messages(P)).toEqual(['first version', 'sync: 1 file', 'sync: 3 files']);
    // Two more quiet windows: the loop's own bookkeeping makes no further version.
    await sleep(QUIET_MS * 2 + POLL_MS);
    expect(portal.messages(P)).toHaveLength(3);
    expect(portal.files(P)['cells/new/sch.json']).toBe('{"n":1}');

    // 3. Someone else changes the project: the folder is updated.
    mark = w.lines.length;
    const remote = portal.commit(P, { 'from-app.json': '{"app":true}', 'notes.md': null }, 'edited in the app');
    await w.line(new RegExp(`^${TIME} pulled 2 files <- ${remote.slice(0, 8)}$`), mark);
    expect(read(dir, 'from-app.json')).toBe('{"app":true}');
    expect(has(dir, 'notes.md')).toBe(false);
    await sleep(QUIET_MS * 2);
    expect(portal.messages(P)).toHaveLength(4);

    // 4. The same file changes on both sides, while another file is saved too.
    mark = w.lines.length;
    portal.commit(P, { 'a.txt': 'theirs' }, 'edited in the app');
    put(dir, 'a.txt', 'mine');
    put(dir, 'b.txt', 'b');
    const conflict = await w.line(new RegExp(`^${TIME} conflict: a\\.txt changed on both sides; yours is kept, the project's is beside it as a\\.txt\\.portal-[0-9a-f]{8}$`), mark);
    const side = /a\.txt\.portal-[0-9a-f]{8}$/.exec(conflict)?.[0] as string;
    await w.line(new RegExp(`^${TIME} pushed 1 file -> [0-9a-f]{8} \\(1 conflict held: a\\.txt\\)$`), mark);
    expect(read(dir, 'a.txt')).toBe('mine');
    expect(read(dir, side)).toBe('theirs');
    expect(portal.files(P)['a.txt']).toBe('theirs');
    expect(portal.files(P)['b.txt']).toBe('b');
    expect(Object.keys(portal.files(P)).some((f) => f.includes('.portal-'))).toBe(false);
    // Held means held: a further save of the same file is still not sent.
    put(dir, 'a.txt', 'mine, edited again');
    await sleep(QUIET_MS * 2 + 100);
    expect(portal.files(P)['a.txt']).toBe('theirs');
    const before = portal.messages(P).length;

    // `sync --take` from a second terminal settles it; the watcher that is running does the sending.
    mark = w.lines.length;
    const settled = await cli(dir, 'sync', [], { take });
    expect(settled.code).toBe(0);
    expect(settled.out.join('\n')).toContain(`Settled 1 conflict (${take}): a.txt. The sync that is running here sends the result.`);
    await w.line(new RegExp(`^${TIME} settled 1 conflict: a\\.txt$`), mark);
    expect(has(dir, side)).toBe(false);
    if (take === 'theirs') {
      expect(read(dir, 'a.txt')).toBe('theirs');
      await sleep(QUIET_MS * 2);
      expect(portal.messages(P)).toHaveLength(before);
    } else {
      await w.line(new RegExp(`^${TIME} pushed 1 file -> [0-9a-f]{8}$`), mark);
      expect(portal.files(P)['a.txt']).toBe('mine, edited again');
      expect(portal.messages(P)).toHaveLength(before + 1);
    }

    // 5. Undo the last sync version; the watcher brings the folder along.
    mark = w.lines.length;
    const undone = await cli(dir, 'undo');
    expect(undone.code, undone.out.join('\n')).toBe(0);
    expect(undone.out.join('\n')).toContain('Took back 1 sync version');
    expect(undone.out.join('\n')).toContain('The sync that is running here brings the folder along.');
    await w.line(new RegExp(`^${TIME} pulled 1 file <- ${(portal.head(P) as string).slice(0, 8)}$`), mark);
    if (take === 'theirs') {
      // The last sync version was the one that added b.txt.
      expect(has(dir, 'b.txt')).toBe(false);
      expect(portal.files(P)['b.txt']).toBeUndefined();
    } else {
      // The last sync version was the one that sent your a.txt.
      expect(read(dir, 'a.txt')).toBe('theirs');
      expect(portal.files(P)['a.txt']).toBe('theirs');
    }
    expect(portal.messages(P).slice(-1)[0]).toMatch(/^undo: 1 sync version, back to [0-9a-f]{12}$/);
    await sleep(QUIET_MS * 2);
    expect(w.lines.filter((l) => l.startsWith('!'))).toEqual([]);
  } finally {
    // 6. Stop.
    expect(await w.stop()).toBe(0);
    transcript.push(...w.lines, '');
  }
  expect(w.lines[w.lines.length - 1]).toMatch(new RegExp(`^${TIME} stopped; nothing left to send$`));
  expect(has(dir, '.robutler/sync.lock')).toBe(false);
  // Every status line is a time and plain words; the record on disk still reads.
  for (const l of w.lines) expect(l).toMatch(new RegExp(`^${TIME} (watching|live updates|in step|pushed|pulled|conflict:|settled|stopped)`));
  expect(JSON.parse(read(dir, '.robutler/project.json')).base).toBe(portal.head(P));
}

describe('sync --watch against a portal', () => {
  it('with the watch socket: one version per quiet moment, remote changes, a held conflict, --take, undo', async () => {
    await scenario('live', 'theirs');
  }, 30_000);

  it('with the socket down: the same loop by asking for the version on a timer', async () => {
    await scenario('poll', 'mine');
  }, 30_000);

  it('a portal that does not offer the watch is asked on a timer; --json is one line per batch; a second watcher is refused', async () => {
    portal.watchMode = 'off';
    portal.projects.clear();
    portal.add(P, 'Aid drone', { 'a.txt': 'base' });
    expect((await cli(root, 'clone', [P, 'off'])).code).toBe(0);
    const dir = path.join(root, 'off');
    const w = startWatch(dir, true);
    try {
      const facts = (): Array<Record<string, unknown>> => w.lines.map((l) => JSON.parse(l) as Record<string, unknown>);
      await until('the poll mode line', () => facts().find((f) => f.event === 'watching' && f.mode === 'poll'), w.lines);
      await until('the first push', () => facts().find((f) => f.event === 'pushed' && f.files === 1 && f.root === portal.head(P)), w.lines);
      const second = await cli(dir, 'sync', [], { watch: true });
      expect(second.code).toBe(1);
      expect(second.out.join('\n')).toContain('is already running');
      const remote = portal.commit(P, { 'r.txt': 'r' });
      const pulled = await until('the pull', () => facts().find((f) => f.event === 'pulled'), w.lines);
      expect(pulled).toMatchObject({ files: 1, root: remote, written: ['r.txt'], removed: [], held: [] });
      expect(String(pulled.time)).toMatch(/^\d\d:\d\d:\d\d$/);
      // The portal said it does not offer the watch: it is not asked again.
      await sleep(POLL_MS * 3);
      expect(facts().filter((f) => f.event === 'watching')).toHaveLength(1);
    } finally {
      expect(await w.stop()).toBe(0);
      transcript.push('# the portal does not offer the watch (--json: one line per batch)', ...w.lines, '');
    }
    expect(JSON.parse(w.lines[w.lines.length - 1])).toMatchObject({ event: 'stopped', unsent: [] });
  }, 30_000);
});
