/**
 * Ctrl-C on `robutler project sync --watch`, with a real signal to a real process.
 *
 * The command runs as its own process (the CLI's source, through the tsx loader, with a temporary HOME) against the
 * portal of project-sync-fake-portal.ts, here serving the project over HTTP the way the platform does: nothing in the
 * process is replaced by a test double. SIGINT is sent with `kill`, as a terminal would.
 *
 * What a stop must do, each asserted:
 *  1. THE BATCH IN FLIGHT IS FLUSHED OR NAMED. A round that is under way when the signal arrives finishes: its files
 *     are in the project and its status line is printed before `stopped`. Saves still waiting for their quiet moment
 *     are not sent, and the last line names them by path.
 *  2. THE RECORD IS NEVER HALF WRITTEN. `.robutler/project.json` is read every few milliseconds for the whole run and
 *     always parses; after the stop it names the project's current version, and no temporary file is left.
 *  3. THE LOCK IS RELEASED. `.robutler/sync.lock` is gone, and a second `sync --watch` on the same folder starts
 *     right away and sends what the first one left.
 */

import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { type ChildProcess, spawn } from 'node:child_process';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import { FakePortal } from './project-sync-fake-portal';

const P = '11111111-1111-4111-8111-111111111111';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const LOADER = pathToFileURL(path.join(ROOT, 'node_modules/tsx/dist/loader.mjs')).href;
const ENTRY = path.join(ROOT, 'src/cli/robutler.ts');

function jwt(payload: Record<string, unknown>): string {
  const part = (v: unknown) => Buffer.from(JSON.stringify(v)).toString('base64url');
  return `${part({ alg: 'RS256' })}.${part(payload)}.c2ln`;
}

let portal: FakePortal;
let root = '';

beforeAll(async () => {
  portal = new FakePortal();
  await portal.start();
  root = fs.mkdtempSync(path.join(os.tmpdir(), 'robutler-sync-sigint-'));
  fs.mkdirSync(path.join(root, 'home'));
});
afterAll(async () => {
  await portal.stop();
  fs.rmSync(root, { recursive: true, force: true });
});

interface Proc {
  child: ChildProcess;
  out: string[];
  exit: Promise<number | null>;
}

function robutler(...args: string[]): Proc {
  const home = path.join(root, 'home');
  const child = spawn(process.execPath, ['--import', LOADER, ENTRY, 'project', ...args], {
    cwd: root,
    env: { ...process.env, HOME: home, XDG_CACHE_HOME: path.join(home, '.cache'), XDG_CONFIG_HOME: path.join(home, '.config'), ROBUTLER_API_URL: portal.baseUrl, WEBAGENTS_TOKEN: jwt({ sub: 'u1', scopes: ['agents:own'] }) },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  const out: string[] = [];
  let buf = '';
  const take = (b: Buffer): void => {
    buf += b.toString();
    let i: number;
    while ((i = buf.indexOf('\n')) >= 0) {
      out.push(buf.slice(0, i));
      buf = buf.slice(i + 1);
    }
  };
  child.stdout?.on('data', take);
  child.stderr?.on('data', take);
  return { child, out, exit: new Promise((resolve) => child.on('close', (code) => resolve(code))) };
}

const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

async function until<T>(what: string, probe: () => T | undefined | null | false, lines: string[], timeoutMs = 20_000): Promise<T> {
  const end = Date.now() + timeoutMs;
  for (;;) {
    const hit = probe();
    if (hit) return hit;
    if (Date.now() > end) throw new Error(`timed out waiting for ${what}; output so far:\n${lines.join('\n')}`);
    await sleep(10);
  }
}

const line = (p: Proc, re: RegExp): Promise<string> => until(`a line like ${re}`, () => p.out.find((l) => re.test(l)), p.out);

describe('Ctrl-C on sync --watch (a real SIGINT to a spawned process)', () => {
  it('finishes the round under way, names what was not sent, never leaves half a record, and frees the folder for the next watcher', async () => {
    portal.add(P, 'Aid drone', {}, { handle: 'aid-drone', store: true });
    const dir = path.join(root, 'work');
    fs.mkdirSync(dir);
    fs.writeFileSync(path.join(dir, 'a.txt'), 'a');
    const linked = robutler('link', dir, '--project', 'aid-drone');
    expect(await linked.exit, linked.out.join('\n')).toBe(0);
    expect(portal.messages(P)).toEqual(['link: 1 file']);

    const recordFile = path.join(dir, '.robutler', 'project.json');
    const record = (): { base: string | null; files: Record<string, string> } => JSON.parse(fs.readFileSync(recordFile, 'utf8')) as { base: string | null; files: Record<string, string> };
    // 2. The record is read all the way through the test; every read must be a whole record.
    let reads = 0;
    let torn = '';
    const reader = setInterval(() => {
      try {
        record();
        reads += 1;
      } catch (error) {
        torn = (error as Error).message;
      }
    }, 3);

    try {
      // ── a round under way when the signal arrives ──
      const first = robutler('sync', dir, '--watch');
      await line(first, /^\d\d:\d\d:\d\d watching .+ <-> Aid drone$/);
      await line(first, /^\d\d:\d\d:\d\d live updates are on$/);
      await line(first, /^\d\d:\d\d:\d\d in step at [0-9a-f]{8}$/);
      portal.commitDelayMs = 1200;
      const commits = (): number => portal.seen.filter((s) => s.startsWith('POST') && s.endsWith('/commit')).length;
      const before = commits();
      fs.writeFileSync(path.join(dir, 'in-flight.txt'), 'being sent when the signal arrives');
      await until('the commit of the batch to reach the portal', () => commits() > before, first.out);
      // The portal is holding the commit: the round is under way, right now.
      expect(portal.messages(P)).toEqual(['link: 1 file']);
      first.child.kill('SIGINT');
      expect(await first.exit, first.out.join('\n')).toBe(0);
      portal.commitDelayMs = 0;
      // 1. Flushed: sent, said, and only then stopped.
      expect(portal.messages(P)).toEqual(['link: 1 file', 'sync: 1 file']);
      const pushedAt = first.out.findIndex((l) => new RegExp(`^\\d\\d:\\d\\d:\\d\\d pushed 1 file -> ${(portal.head(P) as string).slice(0, 8)}$`).test(l));
      expect(pushedAt, first.out.join('\n')).toBeGreaterThan(0);
      expect(first.out.slice(pushedAt + 1)).toEqual([expect.stringMatching(/^\d\d:\d\d:\d\d stopped; nothing left to send$/)]);
      // 2. and 3.
      expect(record().base).toBe(portal.head(P));
      expect(Object.keys(record().files).sort()).toEqual(['a.txt', 'in-flight.txt']);
      expect(fs.readdirSync(path.join(dir, '.robutler')).sort()).toEqual(['project.json']);

      // ── saves still waiting for their quiet moment ──
      // 3. The second watcher starts right after the first one stopped.
      const second = robutler('sync', dir, '--watch');
      await line(second, /^\d\d:\d\d:\d\d watching .+ <-> Aid drone$/);
      await line(second, /^\d\d:\d\d:\d\d live updates are on$/);
      // Its first round found nothing to do, and says so.
      await line(second, new RegExp(`^\\d\\d:\\d\\d:\\d\\d in step at ${(portal.head(P) as string).slice(0, 8)}$`));
      expect(fs.existsSync(path.join(dir, '.robutler', 'sync.lock'))).toBe(true);
      fs.mkdirSync(path.join(dir, 'cells'));
      fs.writeFileSync(path.join(dir, 'cells', 'late.json'), '{"late":true}');
      fs.writeFileSync(path.join(dir, 'a.txt'), 'a, edited');
      await sleep(150);
      second.child.kill('SIGINT');
      expect(await second.exit, second.out.join('\n')).toBe(0);
      // 1. Not sent, and named by path.
      expect(second.out[second.out.length - 1]).toMatch(/^\d\d:\d\d:\d\d stopped; not sent: a\.txt, cells\/late\.json \(the next sync sends them\)$/);
      expect(second.out.some((l) => / pushed /.test(l))).toBe(false);
      expect(portal.messages(P)).toHaveLength(2);
      expect(record().base).toBe(portal.head(P));
      expect(fs.readdirSync(path.join(dir, '.robutler')).sort()).toEqual(['project.json']);

      // ── and the next watcher sends them ──
      const third = robutler('sync', dir, '--watch');
      await line(third, /^\d\d:\d\d:\d\d pushed 2 files -> [0-9a-f]{8}$/);
      third.child.kill('SIGINT');
      expect(await third.exit, third.out.join('\n')).toBe(0);
      expect(third.out[third.out.length - 1]).toMatch(/^\d\d:\d\d:\d\d stopped; nothing left to send$/);
      expect(portal.messages(P)).toEqual(['link: 1 file', 'sync: 1 file', 'sync: 2 files']);
      expect(record().base).toBe(portal.head(P));
      expect(fs.existsSync(path.join(dir, '.robutler', 'sync.lock'))).toBe(false);
    } finally {
      clearInterval(reader);
    }
    expect(torn).toBe('');
    expect(reads).toBeGreaterThan(100);
  }, 90_000);
});
