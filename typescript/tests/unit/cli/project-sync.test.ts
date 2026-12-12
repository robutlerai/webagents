/**
 * `robutler project clone | link | sync | undo`, the ignore rules and project names, against a portal that runs inside
 * the test (project-sync-fake-portal.ts). No network beyond 127.0.0.1, no keystore, no terminal.
 *
 * Each rule has a test:
 *  - a project is an id, `@me/<handle>`, `@owner/<handle>` or the exact name of one of your own projects, and a name
 *    that fits two is refused with both listed;
 *  - `clone` wants a new or empty folder, records the base and seeds `.robutlerignore`;
 *  - `link` fills an empty project, records the base over the same files, refuses anything else by naming `pull` and
 *    `push --force`, and keeps `.robutler/` out of git through `info/exclude`, never `.gitignore`;
 *  - an ignored path is invisible both ways, `.git` and `.robutler` always are, and `--gitignore` is remembered;
 *  - a file changed on both sides keeps yours, puts the project's beside it, and is held (not pushed) until the side
 *    file is deleted or `--take` settles it;
 *  - `undo` takes back sync versions only, and says so when there are none.
 *
 * The watch loop itself has its own file (project-sync-e2e.test.ts).
 */

import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

import { type ProjectDeps, type ProjectOptions, runProject } from '../../../src/cli/project-command';
import { ignoreRules } from '../../../src/cli/project-ignore';
import { excludeFromGit } from '../../../src/cli/project-sync';
import { FakePortal } from './project-sync-fake-portal';

const P = '11111111-1111-4111-8111-111111111111';
const Q = '22222222-2222-4222-8222-222222222222';
const R = '33333333-3333-4333-8333-333333333333';

function jwt(payload: Record<string, unknown>): string {
  const part = (v: unknown) => Buffer.from(JSON.stringify(v)).toString('base64url');
  return `${part({ alg: 'RS256' })}.${part(payload)}.c2ln`;
}
const PERSON = jwt({ sub: 'u1', scopes: ['agents:own'] });

let portal: FakePortal;
const dirs: string[] = [];

beforeAll(async () => {
  portal = new FakePortal();
  await portal.start();
});
afterAll(async () => {
  await portal.stop();
});
afterEach(() => {
  portal.projects.clear();
  portal.seen.length = 0;
  for (const dir of dirs.splice(0)) fs.rmSync(dir, { recursive: true, force: true });
});

function tmp(files: Record<string, string> = {}): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'robutler-sync-'));
  dirs.push(dir);
  for (const [rel, body] of Object.entries(files)) put(dir, rel, body);
  return dir;
}
function put(dir: string, rel: string, body: string): void {
  fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true });
  fs.writeFileSync(path.join(dir, rel), body);
}
const read = (dir: string, rel: string): string => fs.readFileSync(path.join(dir, rel), 'utf8');
const has = (dir: string, rel: string): boolean => fs.existsSync(path.join(dir, rel));
const recordOf = (dir: string): Record<string, unknown> => JSON.parse(read(dir, '.robutler/project.json')) as Record<string, unknown>;

interface Run {
  code: number;
  out: string[];
  err: string[];
  all: string;
  data: Record<string, unknown>;
}

async function run(cwd: string, command: string, args: string[] = [], options: ProjectOptions = {}, over: Partial<ProjectDeps> = {}, json = false): Promise<Run> {
  const out: string[] = [];
  const err: string[] = [];
  const code = await runProject(
    { command, args, options, json },
    {
      cwd,
      env: {},
      baseUrl: portal.baseUrl,
      token: PERSON,
      out: (line) => out.push(line),
      err: (line) => err.push(line),
      isTTY: false,
      openDraft: async (id) => portal.open(id),
      sync: { clock: () => '12:00:00' },
      ...over,
    },
  );
  let data: Record<string, unknown> = {};
  if (json) {
    try {
      const parsed = JSON.parse(out.join('\n')) as { data?: Record<string, unknown>; error?: Record<string, unknown> };
      data = parsed.data ?? parsed.error ?? {};
    } catch {
      data = {};
    }
  }
  return { code, out, err, all: [...out, ...err].join('\n'), data };
}

// ---------------------------------------------------------------------------

describe('ignore rules', () => {
  it('reads gitignore syntax: comments, anchors, folders only, wildcards, ** and taking a path back', () => {
    const r = ignoreRules([{ name: '.robutlerignore', text: '# build output\nbuild/\n*.log\n!keep.log\n/top.txt\ndocs/**/*.tmp\nsrc/gen\n[ab].bin\n\\#literal\n' }]);
    expect(r.ignored('build', true)).toBe(true);
    expect(r.ignored('build/out.js')).toBe(true);
    expect(r.ignored('pkg/build/out.js')).toBe(true);
    // `build/` names folders only: a file called build is a project file.
    expect(r.ignored('build')).toBe(false);
    expect(r.ignored('a.log')).toBe(true);
    expect(r.ignored('deep/er/b.log')).toBe(true);
    expect(r.ignored('keep.log')).toBe(false);
    expect(r.ignored('top.txt')).toBe(true);
    expect(r.ignored('sub/top.txt')).toBe(false);
    expect(r.ignored('docs/a/b/x.tmp')).toBe(true);
    expect(r.ignored('docs/x.tmp')).toBe(true);
    expect(r.ignored('other/x.tmp')).toBe(false);
    expect(r.ignored('src/gen/a.ts')).toBe(true);
    expect(r.ignored('lib/src/gen/a.ts')).toBe(false);
    expect(r.ignored('a.bin')).toBe(true);
    expect(r.ignored('c.bin')).toBe(false);
    expect(r.ignored('#literal')).toBe(true);
    expect(r.hash).toMatch(/^[0-9a-f]{64}$/);
  });

  it('.git and .robutler are never project files, and a file in an ignored folder cannot be taken back', () => {
    const r = ignoreRules([{ name: '.robutlerignore', text: '!.git/\n!.robutler/\nout/\n!out/keep.txt\n' }]);
    expect(r.ignored('.git/config')).toBe(true);
    expect(r.ignored('sub/.git/HEAD')).toBe(true);
    expect(r.ignored('.robutler/project.json')).toBe(true);
    expect(r.ignored('out/keep.txt')).toBe(true);
    // The side file of a conflict is never a project file either.
    expect(r.ignored('cells/a.json.portal-0a1b2c3d')).toBe(true);
    expect(r.ignored('cells/a.json.portal-deleted')).toBe(true);
    expect(ignoreRules([]).hash).toBeNull();
  });

  it('an ignored path is invisible both ways: not sent, not removed from the project, not written by a pull', async () => {
    portal.add(P, 'Aid drone', { 'a.txt': 'a', 'secret/key.pem': 'remote key', 'cache.tmp': 'remote cache' });
    const dir = tmp({ '.robutlerignore': 'secret/\n*.tmp\n' });
    expect((await run(dir, 'pull', [], { project: P, take: 'mine' })).code).toBe(0);
    expect(read(dir, 'a.txt')).toBe('a');
    expect(has(dir, 'secret/key.pem')).toBe(false);
    expect(has(dir, 'cache.tmp')).toBe(false);
    put(dir, 'secret/mine.pem', 'local key');
    put(dir, 'notes.tmp', 'scratch');
    put(dir, 'b.txt', 'b');
    const pushed = await run(dir, 'push', [], {}, {}, true);
    expect(pushed.code).toBe(0);
    expect(pushed.data.written).toEqual(['.robutlerignore', 'b.txt']);
    expect(pushed.data.removed).toEqual([]);
    expect(portal.files(P)).toEqual({ '.robutlerignore': 'secret/\n*.tmp\n', 'a.txt': 'a', 'b.txt': 'b', 'secret/key.pem': 'remote key', 'cache.tmp': 'remote cache' });
  });

  it('--gitignore reads .gitignore too, .robutlerignore has the last word, and the folder remembers the option', async () => {
    portal.add(P, 'Aid drone');
    const dir = tmp({ '.gitignore': 'dist/\n*.map\n', '.robutlerignore': '!keep.map\n', 'src/a.js': '1', 'dist/a.js': '2', 'a.map': '3', 'keep.map': '4' });
    const linked = await run(dir, 'link', [], { project: P, gitignore: true }, {}, true);
    expect(linked.code).toBe(0);
    expect(Object.keys(portal.files(P)).sort()).toEqual(['.gitignore', '.robutlerignore', 'keep.map', 'src/a.js']);
    expect(recordOf(dir).gitignore).toBe(true);
    // The next push does not say --gitignore, and still leaves dist/ out.
    put(dir, 'dist/b.js', '5');
    put(dir, 'src/b.js', '6');
    const pushed = await run(dir, 'push', [], {}, {}, true);
    expect(pushed.data.written).toEqual(['src/b.js']);
    // Without the option .gitignore is not read at all.
    portal.add(Q, 'Other');
    const plain = tmp({ '.gitignore': 'dist/\n', 'dist/a.js': '2' });
    expect((await run(plain, 'link', [], { project: Q })).code).toBe(0);
    expect(Object.keys(portal.files(Q)).sort()).toEqual(['.gitignore', 'dist/a.js']);
  });
});

// ---------------------------------------------------------------------------

describe('project names', () => {
  it('takes an id, @me/<handle>, @<your name>/<handle>, @owner/<handle> and a bare handle or display name', async () => {
    portal.add(P, 'Aid drone', { 'a.txt': 'a' }, { handle: 'aid-drone' });
    portal.add(Q, 'Shared rover', { 'r.txt': 'r' }, { handle: 'rover', owner: 'bob' });
    const base = tmp();
    for (const [i, ref] of [P, '@me/aid-drone', '@ada/aid-drone', 'aid-drone', 'Aid drone'].entries()) {
      const r = await run(base, 'clone', [ref, `c${i}`], {}, {}, true);
      expect(r.code, r.all).toBe(0);
      expect(r.data.project).toBe(P);
      expect(read(base, `c${i}/a.txt`)).toBe('a');
    }
    const other = await run(base, 'clone', ['@bob/rover'], {}, {}, true);
    expect(other.code, other.all).toBe(0);
    expect(other.data.project).toBe(Q);
    // With no folder named, the handle names it.
    expect(read(base, 'rover/r.txt')).toBe('r');
  });

  it('REFUSES an ambiguous name and lists the candidates as @owner/handle (id); an unknown name is not_found', async () => {
    portal.add(P, 'Demo', { 'a.txt': 'a' }, { handle: 'demo-one' });
    portal.add(Q, 'Demo', { 'b.txt': 'b' }, { handle: 'demo-two' });
    portal.add(R, 'Demo', { 'c.txt': 'c' });
    const base = tmp();
    const r = await run(base, 'clone', ['Demo', 'x'], {}, {}, true);
    expect(r.code).toBe(1);
    expect(r.data.code).toBe('ambiguous');
    expect(r.data.message).toContain(`@ada/demo-one (${P})`);
    expect(r.data.message).toContain(`@ada/demo-two (${Q})`);
    expect(r.data.message).toContain(`"Demo" (${R})`);
    expect(has(base, 'x')).toBe(false);
    const none = await run(base, 'clone', ['demo', 'y'], {}, {}, true);
    expect(none.data.code).toBe('not_found');
    // A near miss is not a match: names are exact.
    expect((await run(base, 'clone', ['demo-on', 'z'], {}, {}, true)).data.code).toBe('not_found');
    const unpublished = await run(base, 'clone', ['@bob/nothing', 'w'], {}, {}, true);
    expect(unpublished.data.code).toBe('not_found');
    expect((await run(base, 'clone', ['@bad owner/x', 'v'], {}, {}, true)).code).toBe(2);
  });

  it('a name works for --project of push, pull and sync as well', async () => {
    portal.add(P, 'Aid drone', {}, { handle: 'aid-drone' });
    const dir = tmp({ 'a.txt': 'a' });
    expect((await run(dir, 'push', [], { project: 'Aid drone' })).code).toBe(0);
    expect(portal.files(P)).toEqual({ 'a.txt': 'a' });
    expect((await run(dir, 'sync', [], { project: 'aid-drone' })).code).toBe(0);
  });
});

// ---------------------------------------------------------------------------

describe('project clone', () => {
  it('pulls into a new folder, records the base and seeds .robutlerignore', async () => {
    portal.add(P, 'Aid drone', { 'project.json': '{}', 'cells/a/sch.json': '{"a":1}' }, { handle: 'aid-drone' });
    const base = tmp();
    const r = await run(base, 'clone', ['@me/aid-drone', 'work']);
    expect(r.code, r.all).toBe(0);
    const dir = path.join(base, 'work');
    expect(read(dir, 'cells/a/sch.json')).toBe('{"a":1}');
    expect(read(dir, '.robutlerignore')).toBe('.git/\nnode_modules/\n');
    const rec = recordOf(dir);
    expect(rec.project).toBe(P);
    expect(rec.base).toBe(portal.head(P));
    expect(Object.keys(rec.files as object).sort()).toEqual(['cells/a/sch.json', 'project.json']);
    expect(rec.ignore).toMatch(/^[0-9a-f]{64}$/);
    expect(r.all).toContain('Cloned Aid drone');
    // Nothing was sent by the clone itself.
    expect(portal.messages(P)).toEqual(['first version']);
  });

  it('keeps the ignore file a project already has, and refuses a folder that holds files', async () => {
    portal.add(P, 'Aid drone', { '.robutlerignore': 'out/\n', 'a.txt': 'a' });
    const base = tmp({ 'full/x.txt': 'x' });
    expect((await run(base, 'clone', [P, 'c'])).code).toBe(0);
    expect(read(base, 'c/.robutlerignore')).toBe('out/\n');
    const full = await run(base, 'clone', [P, 'full'], {}, {}, true);
    expect(full.code).toBe(1);
    expect(full.data.code).toBe('not_empty');
    expect(full.data.fix).toContain('robutler project link');
    expect(has(base, 'full/.robutler')).toBe(false);
    // An empty folder that exists is fine.
    fs.mkdirSync(path.join(base, 'empty'));
    expect((await run(base, 'clone', [P, 'empty'])).code).toBe(0);
    expect((await run(base, 'clone', [])).code).toBe(2);
    // With --project, the one argument is the folder.
    expect((await run(base, 'clone', ['flagged'], { project: P })).code).toBe(0);
    expect(read(base, 'flagged/a.txt')).toBe('a');
  });
});

// ---------------------------------------------------------------------------

describe('project link', () => {
  it('an EMPTY project: the folder becomes its first version', async () => {
    portal.add(P, 'Aid drone');
    const dir = tmp({ 'a.txt': 'a', 'cells/b.json': '{}' });
    const r = await run(dir, 'link', [], { project: P }, {}, true);
    expect(r.code, r.all).toBe(0);
    expect(r.data.state).toBe('first_version');
    expect(portal.files(P)).toEqual({ 'a.txt': 'a', 'cells/b.json': '{}' });
    expect(portal.messages(P)).toEqual(['link: 2 files']);
    expect(recordOf(dir).base).toBe(portal.head(P));
  });

  it('the SAME files: only the base is recorded, nothing is sent', async () => {
    portal.add(P, 'Aid drone', { 'a.txt': 'a', 'cells/b.json': '{}' });
    const dir = tmp({ 'a.txt': 'a', 'cells/b.json': '{}' });
    const r = await run(dir, 'link', [], { project: P }, {}, true);
    expect(r.code, r.all).toBe(0);
    expect(r.data.state).toBe('same');
    expect(portal.messages(P)).toEqual(['first version']);
    expect(recordOf(dir).base).toBe(portal.head(P));
    // Linked: a later push sends only what changed.
    put(dir, 'a.txt', 'a2');
    expect((await run(dir, 'push', [], {}, {}, true)).data.written).toEqual(['a.txt']);
    // Linking again says so and changes nothing.
    expect((await run(dir, 'link', [], { project: P }, {}, true)).data.state).toBe('already');
  });

  it('DIFFERENT files: refused, naming pull and push --force, and nothing changes on either side', async () => {
    portal.add(P, 'Aid drone', { 'a.txt': 'theirs', 'only-there.txt': 't' });
    const dir = tmp({ 'a.txt': 'mine', 'only-here.txt': 'h' });
    const r = await run(dir, 'link', [], { project: P }, {}, true);
    expect(r.code).toBe(1);
    expect(r.data.code).toBe('differs');
    expect(r.data.message).toContain('1 file only here (only-here.txt)');
    expect(r.data.message).toContain('1 file only in the project (only-there.txt)');
    expect(r.data.message).toContain('1 file that differ (a.txt)');
    expect(r.data.fix).toContain(`robutler project pull --project ${P}`);
    expect(r.data.fix).toContain(`robutler project push --force --project ${P}`);
    expect(has(dir, '.robutler/project.json')).toBe(false);
    expect(read(dir, 'a.txt')).toBe('mine');
    expect(portal.messages(P)).toEqual(['first version']);
    // A folder tied to one project is not tied to another.
    portal.add(Q, 'Other');
    expect((await run(dir, 'pull', [], { project: P, take: 'mine' })).code).toBe(0);
    expect((await run(dir, 'link', [], { project: Q }, {}, true)).data.code).toBe('other_project');
    expect((await run(dir, 'link', [], {})).code).toBe(2);
  });

  it('in a git work tree, .robutler/ goes into info/exclude (never .gitignore), from a subfolder too, once', async () => {
    portal.add(P, 'Aid drone');
    const repo = tmp({ '.git/HEAD': 'ref: refs/heads/main\n', '.git/info/exclude': '# local\n*.swp', '.gitignore': 'node_modules/\n', 'projects/drone/a.txt': 'a' });
    const dir = path.join(repo, 'projects/drone');
    const r = await run(dir, 'link', [], { project: P }, {}, true);
    expect(r.code, r.all).toBe(0);
    expect(read(repo, '.git/info/exclude')).toBe('# local\n*.swp\n.robutler/\n');
    expect(read(repo, '.gitignore')).toBe('node_modules/\n');
    expect(r.data.gitExclude).toBe(path.join(repo, '.git/info/exclude'));
    // Again: the line is there already.
    expect(excludeFromGit(dir)).toBe(path.join(repo, '.git/info/exclude'));
    expect(read(repo, '.git/info/exclude')).toBe('# local\n*.swp\n.robutler/\n');
    // A linked work tree: `.git` is a file, and the exclude file is the shared repository's.
    const main = tmp({ 'repo.git/worktrees/w/commondir': '../..\n' });
    const wt = tmp({ 'a.txt': 'a' });
    fs.writeFileSync(path.join(wt, '.git'), `gitdir: ${path.join(main, 'repo.git/worktrees/w')}\n`);
    expect(excludeFromGit(wt)).toBe(path.join(main, 'repo.git/info/exclude'));
    expect(read(main, 'repo.git/info/exclude')).toBe('.robutler/\n');
    expect(excludeFromGit(tmp())).toBeNull();
  });
});

// ---------------------------------------------------------------------------

describe('project sync (one round)', () => {
  async function linked(files: Record<string, string>): Promise<string> {
    portal.add(P, 'Aid drone', files, { handle: 'aid-drone' });
    const base = tmp();
    expect((await run(base, 'clone', [P, 'w'])).code).toBe(0);
    const dir = path.join(base, 'w');
    // The seeded ignore file goes up with the first round.
    expect((await run(dir, 'sync')).code).toBe(0);
    return dir;
  }

  it('pulls then pushes, one version for everything the folder changed, with a status line each way', async () => {
    const dir = await linked({ 'a.txt': 'a', 'b.txt': 'b' });
    expect(portal.messages(P)).toEqual(['first version', 'sync: 1 file']);
    portal.commit(P, { 'remote.txt': 'r' }, 'edited in the app');
    put(dir, 'a.txt', 'a2');
    put(dir, 'c.txt', 'c');
    fs.rmSync(path.join(dir, 'b.txt'));
    const r = await run(dir, 'sync');
    expect(r.code, r.all).toBe(0);
    const head = portal.head(P) as string;
    expect(r.out).toHaveLength(2);
    expect(r.out[0]).toMatch(/^12:00:00 pulled 1 file <- [0-9a-f]{8}$/);
    expect(r.out[1]).toBe(`12:00:00 pushed 3 files -> ${head.slice(0, 8)}`);
    expect(portal.messages(P).slice(-1)).toEqual(['sync: 3 files']);
    expect(portal.files(P)).toEqual({ '.robutlerignore': '.git/\nnode_modules/\n', 'a.txt': 'a2', 'c.txt': 'c', 'remote.txt': 'r' });
    expect(read(dir, 'remote.txt')).toBe('r');
    const again = await run(dir, 'sync');
    expect(again.out).toEqual([`12:00:00 in step at ${head.slice(0, 8)}`]);
    expect(portal.head(P)).toBe(head);
  });

  it('refuses a folder that is not tied to a project, --dry-run, and a bad --take', async () => {
    portal.add(P, 'Aid drone');
    const dir = tmp({ 'a.txt': 'a' });
    const r = await run(dir, 'sync', [], { project: P }, {}, true);
    expect(r.data.code).toBe('not_linked');
    expect(r.data.fix).toContain('robutler project link');
    expect((await run(dir, 'sync', [], { dryRun: true })).code).toBe(2);
    expect((await run(dir, 'sync', [], { take: 'both' })).code).toBe(2);
  });

  it('a CONFLICT keeps yours, writes the project\'s beside it and HOLDS the path: no push sends it', async () => {
    const dir = await linked({ 'cells/a.json': 'base', 'b.txt': 'b' });
    portal.commit(P, { 'cells/a.json': 'theirs' });
    put(dir, 'cells/a.json', 'mine');
    put(dir, 'b.txt', 'b2');
    const r = await run(dir, 'sync', [], {}, {}, true);
    expect(r.code, r.all).toBe(0);
    const side = (r.data.conflicts as Array<{ path: string; side: string }>)[0].side;
    expect(side).toMatch(/^cells\/a\.json\.portal-[0-9a-f]{8}$/);
    expect(read(dir, 'cells/a.json')).toBe('mine');
    expect(read(dir, side)).toBe('theirs');
    expect(r.data.held).toEqual(['cells/a.json']);
    // b.txt went; the held file did not, and its side file is never a project file.
    expect(portal.files(P)['b.txt']).toBe('b2');
    expect(portal.files(P)['cells/a.json']).toBe('theirs');
    expect(Object.keys(portal.files(P)).some((f) => f.includes('.portal-'))).toBe(false);
    expect((recordOf(dir).held as Record<string, unknown>)['cells/a.json']).toEqual({ side, theirs: expect.stringMatching(/^[0-9a-f]{64}$/) });

    // It stays held: another round, and a plain push, both leave it alone and say so.
    put(dir, 'b.txt', 'b3');
    const next = await run(dir, 'sync');
    expect(next.out).toEqual([expect.stringMatching(/^12:00:00 pushed 1 file -> [0-9a-f]{8} \(1 conflict held: cells\/a\.json\)$/)]);
    put(dir, 'cells/a.json', 'mine again');
    const plain = await run(dir, 'push');
    expect(plain.all).toContain('1 file is held back');
    expect(portal.files(P)['cells/a.json']).toBe('theirs');
  });

  it('deleting the side file releases the hold and sends yours', async () => {
    const dir = await linked({ 'a.txt': 'base' });
    portal.commit(P, { 'a.txt': 'theirs' });
    put(dir, 'a.txt', 'mine');
    const first = await run(dir, 'sync');
    expect(first.out[0]).toMatch(/^12:00:00 conflict: a\.txt changed on both sides; yours is kept, the project's is beside it as a\.txt\.portal-[0-9a-f]{8}$/);
    const side = fs.readdirSync(dir).find((f) => f.includes('.portal-')) as string;
    fs.rmSync(path.join(dir, side));
    const r = await run(dir, 'sync');
    expect(r.out).toEqual(['12:00:00 settled 1 conflict: a.txt', expect.stringMatching(/^12:00:00 pushed 1 file -> [0-9a-f]{8}$/)]);
    expect(portal.files(P)['a.txt']).toBe('mine');
    expect(recordOf(dir).held).toBeUndefined();
  });

  it('--take theirs puts the project\'s in place; --take mine sends yours; both remove the side file', async () => {
    const dir = await linked({ 'a.txt': 'base', 'gone.txt': 'base' });
    portal.commit(P, { 'a.txt': 'theirs', 'gone.txt': null });
    put(dir, 'a.txt', 'mine');
    put(dir, 'gone.txt', 'mine');
    const held = await run(dir, 'sync', [], {}, {}, true);
    expect(held.data.held).toEqual(['a.txt', 'gone.txt']);
    // The project removed gone.txt: the side file says so by its name, and is empty.
    expect(read(dir, 'gone.txt.portal-deleted')).toBe('');
    const theirs = await run(dir, 'sync', [], { take: 'theirs' }, {}, true);
    expect(theirs.code, theirs.all).toBe(0);
    expect(read(dir, 'a.txt')).toBe('theirs');
    expect(has(dir, 'gone.txt')).toBe(false);
    expect(fs.readdirSync(dir).filter((f) => f.includes('.portal-'))).toEqual([]);
    expect(theirs.data.held).toEqual([]);
    expect(portal.files(P)['a.txt']).toBe('theirs');

    portal.commit(P, { 'a.txt': 'theirs 2' });
    put(dir, 'a.txt', 'mine 2');
    expect((await run(dir, 'sync', [], {}, {}, true)).data.held).toEqual(['a.txt']);
    const mine = await run(dir, 'sync', [], { take: 'mine' }, {}, true);
    expect(mine.code, mine.all).toBe(0);
    expect(portal.files(P)['a.txt']).toBe('mine 2');
    expect(fs.readdirSync(dir).filter((f) => f.includes('.portal-'))).toEqual([]);
    expect(recordOf(dir).held).toBeUndefined();
  });

  it('a held path the project changes again gets a fresh side file; one both sides came to agree on is released', async () => {
    const dir = await linked({ 'a.txt': 'base' });
    portal.commit(P, { 'a.txt': 'theirs 1' });
    put(dir, 'a.txt', 'mine');
    await run(dir, 'sync');
    const first = fs.readdirSync(dir).find((f) => f.includes('.portal-')) as string;
    portal.commit(P, { 'a.txt': 'theirs 2' });
    await run(dir, 'sync');
    const sides = fs.readdirSync(dir).filter((f) => f.includes('.portal-'));
    expect(sides).toHaveLength(1);
    expect(sides[0]).not.toBe(first);
    expect(read(dir, sides[0])).toBe('theirs 2');
    expect(read(dir, 'a.txt')).toBe('mine');
    // Someone makes the project hold exactly what the folder holds: nothing is left to settle.
    portal.commit(P, { 'a.txt': 'mine' });
    const r = await run(dir, 'sync', [], {}, {}, true);
    expect(r.data.held).toEqual([]);
    expect(fs.readdirSync(dir).filter((f) => f.includes('.portal-'))).toEqual([]);
  });

  it('a push that loses a race starts the round over instead of failing', async () => {
    const dir = await linked({ 'a.txt': 'a' });
    put(dir, 'mine.txt', 'm');
    let opens = 0;
    const r = await run(dir, 'sync', [], {}, {
      openDraft: async (id) => {
        opens += 1;
        // The project moves after the first pull has read it and before the push opens it.
        if (opens === 2) portal.commit(P, { 'raced.txt': 'r' });
        return portal.open(id);
      },
    });
    expect(r.code, r.all).toBe(0);
    expect(read(dir, 'raced.txt')).toBe('r');
    expect(portal.files(P)['mine.txt']).toBe('m');
    expect(portal.files(P)['raced.txt']).toBe('r');
  });
});

// ---------------------------------------------------------------------------

describe('project undo', () => {
  it('REFUSES, and says why, when there is no sync version to undo', async () => {
    portal.add(P, 'Aid drone', { 'a.txt': 'a' });
    const base = tmp();
    await run(base, 'clone', [P, 'w']);
    const dir = path.join(base, 'w');
    const r = await run(dir, 'undo', [], {}, {}, true);
    expect(r.code).toBe(1);
    expect(r.data.code).toBe('nothing_to_undo');
    expect(r.data.message).toContain('it has no sync versions to undo');
    expect(r.data.message).toContain('"first version"');
    expect(portal.messages(P)).toEqual(['first version']);
    expect((await run(dir, 'undo', ['0'])).code).toBe(2);
    expect((await run(dir, 'undo', ['x'])).code).toBe(2);
  });

  it('restores the version before the last N sync versions as a new version, and the folder follows', async () => {
    portal.add(P, 'Aid drone', { 'a.txt': 'v1' });
    const base = tmp();
    await run(base, 'clone', [P, 'w']);
    const dir = path.join(base, 'w');
    await run(dir, 'sync'); // sync: 1 file (the ignore file)
    put(dir, 'a.txt', 'v2');
    await run(dir, 'sync');
    put(dir, 'a.txt', 'v3');
    put(dir, 'b.txt', 'new');
    await run(dir, 'sync');
    expect(portal.messages(P)).toEqual(['first version', 'sync: 1 file', 'sync: 1 file', 'sync: 2 files']);

    const one = await run(dir, 'undo');
    expect(one.code, one.all).toBe(0);
    expect(one.all).toContain('Took back 1 sync version');
    expect(portal.files(P)['a.txt']).toBe('v2');
    expect(read(dir, 'a.txt')).toBe('v2');
    expect(has(dir, 'b.txt')).toBe(false);
    // One more version, nothing removed from the history.
    expect(portal.messages(P)).toHaveLength(5);
    expect(portal.messages(P)[4]).toMatch(/^undo: 1 sync version, back to [0-9a-f]{12}$/);

    // A second undo goes further back: what the first one took back is not counted again.
    const two = await run(dir, 'undo', ['2'], {}, {}, true);
    expect(two.code, two.all).toBe(0);
    expect(portal.files(P)).toEqual({ 'a.txt': 'v1' });
    expect(read(dir, 'a.txt')).toBe('v1');
    expect(two.data.folder).toBe('pulled');

    // Nothing sync made is left.
    const none = await run(dir, 'undo', [], {}, {}, true);
    expect(none.data.code).toBe('nothing_to_undo');
  });

  it('never walks back over a version sync did not make, and keeps an edit that was not sent yet', async () => {
    portal.add(P, 'Aid drone', { 'a.txt': 'v1' });
    const base = tmp();
    await run(base, 'clone', [P, 'w']);
    const dir = path.join(base, 'w');
    await run(dir, 'sync');
    put(dir, 'a.txt', 'v2');
    await run(dir, 'sync');
    const many = await run(dir, 'undo', ['5'], {}, {}, true);
    expect(many.data.code).toBe('nothing_to_undo');
    expect(many.data.message).toContain('it has only 2 sync versions to undo, not 5');
    portal.commit(P, { 'app.txt': 'made in an app' }, 'edited in the app');
    await run(dir, 'sync');
    const blocked = await run(dir, 'undo', [], {}, {}, true);
    expect(blocked.data.code).toBe('nothing_to_undo');
    expect(blocked.data.message).toContain('"edited in the app"');
    // A local edit that was never sent survives an undo: the pull is a merge.
    put(dir, 'draft.txt', 'sent, then taken back');
    put(dir, 'a.txt', 'v3');
    await run(dir, 'sync');
    put(dir, 'later.txt', 'still local');
    const r = await run(dir, 'undo');
    expect(r.code, r.all).toBe(0);
    expect(read(dir, 'later.txt')).toBe('still local');
    expect(read(dir, 'a.txt')).toBe('v2');
    expect(has(dir, 'draft.txt')).toBe(false);
  });
});
