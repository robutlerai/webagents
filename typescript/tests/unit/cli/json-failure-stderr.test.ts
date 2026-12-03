/**
 * A `--json` failure also says so on stderr, in one human line (2026-12-02).
 *
 * Why: the owner ran `robutler app status --json | grep -m1 '"id"'` while the
 * CLI was signed out, on the production demo path. The one `not_signed_in`
 * document went into grep, grep found no `"id"`, and the terminal showed
 * nothing at all. Stdout still carries exactly one JSON document (the
 * contract in `output.ts`); the human line goes where diagnostics already go.
 *
 * The scan at the end keeps every hand-written `--json` failure writer in the
 * CLI on this rule, so a new command cannot bring the silent failure back.
 */
import { afterAll, describe, expect, it } from 'vitest';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

import { runApp } from '../../../src/cli/app-command';
import { jsonFailureLine } from '../../../src/cli/output';

const dirs: string[] = [];
afterAll(() => {
  for (const d of dirs) fs.rmSync(d, { recursive: true, force: true });
});

async function signedOut(argv: string[]) {
  const cwd = fs.mkdtempSync(path.join(os.tmpdir(), 'robutler-json-err-'));
  dirs.push(cwd);
  const out: string[] = [];
  const err: string[] = [];
  const code = await runApp(argv, {
    cwd,
    env: {},
    baseUrl: 'https://robutler.example',
    token: null,
    out: (line) => out.push(line),
    err: (line) => err.push(line),
    openBrowser: () => {
      throw new Error('the browser was opened');
    },
    readSecret: async () => {
      throw new Error('standard input was read');
    },
    openDraft: async () => {
      throw new Error('the draft was opened');
    },
    sleep: async () => {},
  });
  return { code, out, err };
}

describe('jsonFailureLine', () => {
  it('is one line: the message, then the fix', () => {
    expect(jsonFailureLine('You are not signed in to robutler.ai.', 'Run `robutler login`.')).toBe(
      'Error: You are not signed in to robutler.ai. Run `robutler login`.',
    );
    expect(jsonFailureLine('The command failed.')).toBe('Error: The command failed.');
    expect(jsonFailureLine('two\nlines', 'and\r\n a fix')).toBe('Error: two lines and a fix');
  });
});

describe('robutler app status --json, signed out', () => {
  it('prints one error document on stdout AND one human line on stderr', async () => {
    const r = await signedOut(['status', '--json']);
    expect(r.code).not.toBe(0);
    expect(r.out).toHaveLength(1);
    const doc = JSON.parse(r.out[0]);
    expect(doc).toMatchObject({ ok: false, error: { code: 'not_signed_in' } });
    expect(r.err).toEqual([jsonFailureLine(doc.error.message, doc.error.fix)]);
    expect(r.err[0]).toMatch(/^Error: You are not signed in to robutler\.example\. Run `robutler login`\.$/);
  });

  it('without --json, says it on stderr as before and prints nothing on stdout', async () => {
    const r = await signedOut(['status']);
    expect(r.code).not.toBe(0);
    expect(r.out).toEqual([]);
    expect(r.err).toEqual(['You are not signed in to robutler.example.', 'Run `robutler login`.']);
  });
});

describe('every --json failure writer in the CLI', () => {
  it('writes the human line next to the error document', () => {
    const dir = path.resolve(__dirname, '../../../src/cli');
    const writers: string[] = [];
    for (const name of fs.readdirSync(dir)) {
      if (!name.endsWith('.ts')) continue;
      const lines = fs.readFileSync(path.join(dir, name), 'utf8').split('\n');
      lines.forEach((line, i) => {
        // A document written out, not a value returned or typed.
        if (!/JSON\.stringify\(\{ ok: false, error/.test(line)) return;
        writers.push(name);
        const near = lines.slice(i, i + 3).join('\n');
        expect(near, `${name}:${i + 1} writes a --json failure without jsonFailureLine`).toMatch(/jsonFailureLine\(/);
      });
    }
    // output.ts, agent, app, lib owner, lib release, package, project.
    expect(writers.length).toBeGreaterThanOrEqual(7);
  });
});
