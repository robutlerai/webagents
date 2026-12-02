/**
 * `robutler: command not found` right after `npm install -g robutler`
 * (2026-12-01, the owner's machine): npm's global bin folder was not on PATH,
 * and nothing said so. `src/cli/path-hint.ts` finds that from where the
 * running file is installed and gives the line that fixes it; `robutler
 * doctor` reports it and `robutler` says it once when run by its full path.
 * Every platform's rules run here on fakes.
 */

import { afterAll, describe, expect, it } from 'vitest';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import {
  commandCheck,
  commandFacts,
  commandFactsAt,
  isNpxRun,
  globalPrefixOf,
  hintLines,
  hintOnce,
  pathFixLines,
  type PathIo,
} from '../../../src/cli/path-hint';
import { robutlerCommand, USAGE } from '../../../src/cli/robutler-args';

// The owner's layout: node unpacked by hand, node and npm symlinked into ~/.local/bin.
const OWNER_FILE = '/home/u/.local/node-v24.22.0/lib/node_modules/robutler/node_modules/webagents/dist/cli/robutler.js';
const OWNER_BIN = '/home/u/.local/node-v24.22.0/bin';

function io(over: Partial<PathIo> & { files?: string[]; links?: Record<string, string> } = {}): PathIo {
  const files = new Set(over.files ?? [`${OWNER_BIN}/robutler`]);
  const links = over.links ?? {};
  return {
    platform: over.platform ?? 'linux',
    env: over.env ?? { PATH: '/home/u/.local/bin:/usr/local/bin:/usr/bin:/bin', SHELL: '/bin/bash' },
    exists: over.exists ?? ((file) => files.has(file)),
    realpath: over.realpath ?? ((file) => links[file.replace(/\/+$/, '')] ?? file),
  };
}

describe('where npm put the command', () => {
  it('reads the prefix from the outermost node_modules of a global install', () => {
    expect(globalPrefixOf(OWNER_FILE, 'linux')).toBe('/home/u/.local/node-v24.22.0');
    expect(globalPrefixOf('/usr/local/lib/node_modules/webagents/dist/cli/robutler.js', 'darwin')).toBe('/usr/local');
    expect(globalPrefixOf('C:\\Users\\u\\AppData\\Roaming\\npm\\node_modules\\robutler\\node_modules\\webagents\\dist\\cli\\robutler.js', 'win32')).toBe(
      'C:\\Users\\u\\AppData\\Roaming\\npm',
    );
  });

  it('is not a global install from a checkout, a project, or npx', () => {
    expect(globalPrefixOf('/home/u/src/webagents/typescript/dist/cli/robutler.js', 'linux')).toBeNull();
    expect(globalPrefixOf('/home/u/app/node_modules/webagents/dist/cli/robutler.js', 'linux')).toBeNull();
    expect(globalPrefixOf('/home/u/.npm/_npx/1a2b/node_modules/robutler/node_modules/webagents/dist/cli/robutler.js', 'linux')).toBeNull();
    // A Windows project: the "prefix" has no robutler.cmd, so there is no global command.
    const win = io({ platform: 'win32', env: { Path: 'C:\\Windows' }, files: [] });
    expect(commandFacts('C:\\app\\node_modules\\webagents\\dist\\cli\\robutler.js', win)).toBeNull();
  });
});

describe('whether PATH reaches it', () => {
  it("the owner's case: the global bin is not on PATH", () => {
    expect(commandFacts(OWNER_FILE, io())).toEqual({ command: 'robutler', binDir: OWNER_BIN, onPath: false });
  });

  it('on PATH as it is, with a trailing slash, or through a link', () => {
    expect(commandFacts(OWNER_FILE, io({ env: { PATH: `/usr/bin:${OWNER_BIN}` } }))?.onPath).toBe(true);
    expect(commandFacts(OWNER_FILE, io({ env: { PATH: `/usr/bin:${OWNER_BIN}/` } }))?.onPath).toBe(true);
    const linked = io({ env: { PATH: '/home/u/.local/node/bin:/usr/bin' }, links: { '/home/u/.local/node/bin': OWNER_BIN } });
    expect(commandFacts(OWNER_FILE, linked)?.onPath).toBe(true);
  });

  it('names webagents when that package alone was installed', () => {
    const only = io({ files: [`${OWNER_BIN}/webagents`] });
    expect(commandFacts('/home/u/.local/node-v24.22.0/lib/node_modules/webagents/dist/cli/robutler.js', only)?.command).toBe('webagents');
  });

  it('Windows: the prefix is the bin folder, Path is ;-separated and case-blind', () => {
    const prefix = 'C:\\Users\\u\\AppData\\Roaming\\npm';
    const file = `${prefix}\\node_modules\\robutler\\node_modules\\webagents\\dist\\cli\\robutler.js`;
    const off = io({ platform: 'win32', env: { Path: 'C:\\Windows;C:\\Program Files\\nodejs' }, files: [`${prefix}\\robutler.cmd`] });
    expect(commandFacts(file, off)).toEqual({ command: 'robutler', binDir: prefix, onPath: false });
    const on = io({ platform: 'win32', env: { Path: 'C:\\Windows;c:\\users\\u\\appdata\\roaming\\npm\\' }, files: [`${prefix}\\robutler.cmd`] });
    expect(commandFacts(file, on)?.onPath).toBe(true);
  });
});

describe('asked from npx', () => {
  it('knows an npx run, and checks the global install at the prefix npm names', () => {
    expect(isNpxRun('/home/u/.npm/_npx/1a2b/node_modules/robutler/node_modules/webagents/dist/cli/doctor.js')).toBe(true);
    expect(isNpxRun('C:\\Users\\u\\AppData\\Local\\npm-cache\\_npx\\1a2b\\node_modules\\x.js')).toBe(true);
    expect(isNpxRun(OWNER_FILE)).toBe(false);
    expect(commandFactsAt('/home/u/.local/node-v24.22.0', io())).toEqual({ command: 'robutler', binDir: OWNER_BIN, onPath: false });
    expect(commandFactsAt('/usr/local', io())).toBeNull();
  });
});

describe('the line that fixes it', () => {
  it("for the user's own shell", () => {
    expect(pathFixLines(OWNER_BIN, { platform: 'linux', env: { SHELL: '/usr/bin/zsh' } })).toEqual([
      `zsh:  echo 'export PATH="${OWNER_BIN}:$PATH"' >> ~/.zshrc && source ~/.zshrc`,
    ]);
    expect(pathFixLines(OWNER_BIN, { platform: 'linux', env: { SHELL: '/usr/bin/fish' } })).toEqual([`fish: fish_add_path '${OWNER_BIN}'`]);
  });

  it('for bash, zsh and fish when the shell is not known', () => {
    const lines = pathFixLines(OWNER_BIN, { platform: 'linux', env: {} });
    expect(lines.map((l) => l.split(':')[0])).toEqual(['bash', 'zsh', 'fish']);
  });

  it("in npm's own words when the folder would not survive the quoting", () => {
    const [line] = pathFixLines("/home/o'neil/node/bin", { platform: 'linux', env: { SHELL: '/bin/bash' } });
    expect(line).toBe(`bash: echo 'export PATH="$(npm prefix -g)/bin:$PATH"' >> ~/.bashrc && source ~/.bashrc`);
  });

  it('the doctor line: ok when reached, a warning with the fix when not', () => {
    const env = { platform: 'linux' as const, env: { SHELL: '/bin/bash' } };
    expect(commandCheck({ command: 'robutler', binDir: OWNER_BIN, onPath: true }, env)).toEqual({
      name: 'command',
      status: 'ok',
      detail: `\`robutler\` is on PATH (${OWNER_BIN})`,
    });
    const warn = commandCheck({ command: 'robutler', binDir: OWNER_BIN, onPath: false }, env);
    expect(warn.status).toBe('warn');
    expect(warn.detail).toContain('command not found');
    expect(warn.fix).toBe(`bash: echo 'export PATH="${OWNER_BIN}:$PATH"' >> ~/.bashrc && source ~/.bashrc`);
  });

  it('the run-time hint names the folder and the fix, and no developer words', () => {
    const text = hintLines({ command: 'robutler', binDir: OWNER_BIN, onPath: false }, { platform: 'linux', env: { SHELL: '/bin/bash' } }).join('\n');
    expect(text).toContain(OWNER_BIN);
    expect(text).toContain('export PATH=');
    expect(text).not.toMatch(/\u2014|widget/i);
  });
});

describe('said once, at a terminal, never on CI', () => {
  const dirs: string[] = [];
  afterAll(() => dirs.forEach((d) => fs.rmSync(d, { recursive: true, force: true })));
  const seenFile = () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'path-hint-'));
    dirs.push(dir);
    return path.join(dir, 'sub', 'path-hint-seen');
  };

  it('prints once per folder, then remembers it', () => {
    const seen = seenFile();
    const out: string[] = [];
    expect(hintOnce(OWNER_FILE, seen, (t) => out.push(t), { isTTY: true, io: io() })).toBe(true);
    expect(hintOnce(OWNER_FILE, seen, (t) => out.push(t), { isTTY: true, io: io() })).toBe(false);
    expect(out).toHaveLength(1);
    expect(fs.readFileSync(seen, 'utf8')).toBe(`${OWNER_BIN}\n`);
  });

  it('says nothing when not at a terminal, on CI, when on PATH, or outside a global install', () => {
    const out: string[] = [];
    const w = (t: string) => out.push(t);
    expect(hintOnce(OWNER_FILE, seenFile(), w, { isTTY: false, io: io() })).toBe(false);
    expect(hintOnce(OWNER_FILE, seenFile(), w, { isTTY: true, io: io({ env: { PATH: '/usr/bin', CI: 'true' } }) })).toBe(false);
    expect(hintOnce(OWNER_FILE, seenFile(), w, { isTTY: true, io: io({ env: { PATH: OWNER_BIN } }) })).toBe(false);
    expect(hintOnce('/home/u/src/webagents/typescript/dist/cli/robutler.js', seenFile(), w, { isTTY: true, io: io() })).toBe(false);
    expect(out).toEqual([]);
  });

  it('never throws, even when it cannot remember', () => {
    const blocked = seenFile();
    fs.mkdirSync(path.dirname(path.dirname(blocked)), { recursive: true });
    fs.writeFileSync(path.dirname(blocked), 'a file where the folder would go');
    expect(() => hintOnce(OWNER_FILE, blocked, () => {}, { isTTY: true, io: io() })).not.toThrow();
  });
});

describe('robutler doctor', () => {
  it('is passed to the main CLI and listed in the help', () => {
    expect(robutlerCommand(['doctor'])).toEqual({ kind: 'run', argv: ['doctor'] });
    expect(USAGE).toContain('robutler doctor');
  });
});
