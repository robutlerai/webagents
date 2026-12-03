/**
 * Whether the `robutler` command npm installed can be found on PATH, and the
 * line that makes it so (2026-12-01).
 *
 * WHY: `npm install -g robutler` succeeded and the next line, `robutler`, said
 * "command not found". npm links a global package's commands into its global
 * bin folder (`<prefix>/bin`; on Windows the prefix itself), and nothing puts
 * that folder on PATH: an installer, nvm or a distro package usually does, a
 * Node unpacked by hand does not. The owner's machine had node and npm
 * symlinked into ~/.local/bin and the global bin at ~/.local/node/bin, which
 * no shell knew about. npm says nothing about it.
 *
 * WHERE IT IS SAID: `robutler doctor` (the `command` line) and, once per
 * folder, on stderr when `robutler` is run from a global install whose folder
 * is not on PATH (reached by its full path). NOT in an npm postinstall: on npm
 * 11 any install script in a global install prints a "not yet covered by
 * allowScripts" warning on every install, and npm blocks dependency install
 * scripts outright once strict mode is on (webagents is a dependency of
 * `robutler`), so the hint would cost every user a warning and still not show.
 * The docs carry the same lines for the case where nothing can run at all.
 *
 * WHAT COUNTS AS "ON PATH": what the shell
 * would run, not only npm's folder. The first version asked only whether npm's
 * global bin folder was a PATH entry, so a `robutler` reached through a link
 * in ~/.local/bin (already on PATH) was reported "command not found" while
 * `command -v robutler` found it. Now PATH is searched for the command itself,
 * as the shell does; npm's folder being on PATH is one way of being found.
 *
 * Everything that touches the machine comes in as `PathIo`, so the tests run
 * every platform's rules on any one.
 */

import * as fs from 'node:fs';
import * as nodePath from 'node:path';

export interface PathIo {
  platform: NodeJS.Platform;
  env: NodeJS.ProcessEnv;
  exists(file: string): boolean;
  /** The real path, or the path itself when it cannot be resolved. */
  realpath(file: string): string;
}

export interface CommandFacts {
  /** The command npm linked: `robutler`, or `webagents` for an install of that package alone. */
  command: string;
  /** npm's global bin folder, where the command is. */
  binDir: string;
  /** Whether typing the command finds one: npm's folder is on PATH, or another PATH folder has the command. */
  onPath: boolean;
  /** What the shell would run for the command: the first match on PATH (`command -v`), or null. */
  resolved: string | null;
  /** Whether `resolved` is the command npm linked (same file once links are followed). False when it is another one. */
  sameCommand: boolean;
}

const pathFor = (platform: NodeJS.Platform) => (platform === 'win32' ? nodePath.win32 : nodePath.posix);

/**
 * npm's global prefix, read from where a file of an installed package is:
 * `<prefix>/lib/node_modules/...` on POSIX, `<prefix>\node_modules\...` on
 * Windows. The OUTERMOST node_modules decides, since `robutler` carries
 * webagents in its own. Null when the file is not in such a layout (a
 * checkout, a project's dependency is caught later by the bin check).
 */
export function globalPrefixOf(file: string, platform: NodeJS.Platform): string | null {
  const p = pathFor(platform);
  const parts = p.normalize(file).split(p.sep);
  const at = parts.indexOf('node_modules');
  if (at <= 0) return null;
  if (platform === 'win32') return parts.slice(0, at).join(p.sep) || null;
  if (parts[at - 1] !== 'lib') return null;
  return parts.slice(0, at - 1).join(p.sep) || p.sep;
}

export function globalBinDir(prefix: string, platform: NodeJS.Platform): string {
  return platform === 'win32' ? prefix : pathFor(platform).join(prefix, 'bin');
}

/** Whether `dir` is one of PATH's folders, compared after resolving links and trailing separators. */
export function isOnPath(dir: string, io: PathIo): boolean {
  const p = pathFor(io.platform);
  const raw = io.env.PATH ?? io.env.Path ?? '';
  const norm = (d: string) => {
    const real = p.normalize(io.realpath(d)).replace(/[\\/]+$/, '');
    return io.platform === 'win32' ? real.toLowerCase() : real;
  };
  const want = norm(dir);
  return raw
    .split(io.platform === 'win32' ? ';' : ':')
    .filter(Boolean)
    .some((entry) => norm(entry) === want);
}

/**
 * What the shell would run for `name`: the first PATH folder holding it, as `command -v` answers. On Windows the
 * names PATHEXT lists (`.cmd`, `.exe`, ...) are tried as cmd.exe does. Null when no PATH folder has it.
 */
export function resolveOnPath(name: string, io: PathIo): string | null {
  const p = pathFor(io.platform);
  const raw = io.env.PATH ?? io.env.Path ?? '';
  const names =
    io.platform === 'win32'
      ? (io.env.PATHEXT ?? '.COM;.EXE;.BAT;.CMD').split(';').filter(Boolean).map((ext) => `${name}${ext.toLowerCase()}`)
      : [name];
  for (const entry of raw.split(io.platform === 'win32' ? ';' : ':')) {
    // An empty POSIX entry means the current folder; the shell searches it, and so does this.
    const dir = entry || '.';
    for (const candidate of names) {
      const file = p.join(dir, candidate);
      if (io.exists(file)) return file;
    }
  }
  return null;
}

/**
 * The command a global install linked, where, and whether PATH reaches it.
 * Null when `file` is not part of a global npm install (a checkout, npx's
 * cache, a project's node_modules): there is no global command to find.
 */
export function commandFacts(file: string, io: PathIo): CommandFacts | null {
  const prefix = globalPrefixOf(file, io.platform);
  return prefix ? commandFactsAt(prefix, io) : null;
}

/** Whether `file` runs from npx's cache (`.../_npx/<hash>/node_modules/...`), not from an install. */
export function isNpxRun(file: string): boolean {
  return /[\\/]_npx[\\/]/.test(file);
}

/**
 * The same, for a prefix found some other way: `npx robutler@latest doctor`
 * runs from npx's cache, so the global install it is asked about is found
 * with `npm prefix -g` (doctor.ts). Null when no global install linked a
 * command there.
 */
export function commandFactsAt(prefix: string, io: PathIo): CommandFacts | null {
  const binDir = globalBinDir(prefix, io.platform);
  const p = pathFor(io.platform);
  const link = (name: string) => p.join(binDir, io.platform === 'win32' ? `${name}.cmd` : name);
  const command = ['robutler', 'webagents'].find((name) => io.exists(link(name)));
  if (!command) return null;
  const resolved = resolveOnPath(command, io);
  const sameCommand = resolved !== null && sameFile(resolved, link(command), io);
  return { command, binDir, onPath: isOnPath(binDir, io) || resolved !== null, resolved, sameCommand };
}

function sameFile(a: string, b: string, io: PathIo): boolean {
  const p = pathFor(io.platform);
  const norm = (f: string) => {
    const real = p.normalize(io.realpath(f));
    return io.platform === 'win32' ? real.toLowerCase() : real;
  };
  return norm(a) === norm(b);
}

/** A folder that can sit inside a single-quoted shell line as it is. */
const plainFolder = (dir: string) => !/['"$`\\\n]/.test(dir);

/**
 * The line that puts `binDir` on PATH for the user's shell (from $SHELL), or
 * for bash, zsh and fish when the shell is not known. A folder with quotes or
 * `$` in it gets npm's own answer instead of a line that would mis-quote it.
 */
export function pathFixLines(binDir: string, io: Pick<PathIo, 'platform' | 'env'>): string[] {
  if (io.platform === 'win32') {
    return [`Add ${binDir} to your Path (Settings > System > About > Advanced system settings > Environment Variables), then open a new terminal.`];
  }
  const exportLine = plainFolder(binDir) ? `export PATH="${binDir}:$PATH"` : 'export PATH="$(npm prefix -g)/bin:$PATH"';
  const fish = plainFolder(binDir) ? `fish_add_path '${binDir}'` : 'fish_add_path (npm prefix -g)/bin';
  const lines = {
    bash: `bash: echo '${exportLine}' >> ~/.bashrc && source ~/.bashrc`,
    zsh: `zsh:  echo '${exportLine}' >> ~/.zshrc && source ~/.zshrc`,
    fish: `fish: ${fish}`,
  };
  const shell = nodePath.posix.basename(io.env.SHELL ?? '');
  if (shell === 'bash' || shell === 'zsh' || shell === 'fish') return [lines[shell]];
  return [lines.bash, lines.zsh, lines.fish];
}

/** The `command` line of `robutler doctor`, in the shape of `doctor.ts`'s `Check`. */
export function commandCheck(facts: CommandFacts, io: Pick<PathIo, 'platform' | 'env'>): {
  name: 'command';
  status: 'ok' | 'warn';
  detail: string;
  fix?: string;
} {
  if (facts.onPath && facts.resolved && !facts.sameCommand) {
    // Found, but not the one npm just installed: an older install, or a link to somewhere else, runs instead.
    return {
      name: 'command',
      status: 'warn',
      detail: `\`${facts.command}\` runs ${facts.resolved}, not the one npm installed in ${facts.binDir}`,
      fix: `Remove or update ${facts.resolved}, or put ${facts.binDir} earlier on PATH`,
    };
  }
  if (facts.onPath) return { name: 'command', status: 'ok', detail: `\`${facts.command}\` is on PATH (${facts.resolved ?? facts.binDir})` };
  return {
    name: 'command',
    status: 'warn',
    detail: `${facts.binDir} is not on PATH, so \`${facts.command}\` is "command not found" in a new terminal`,
    fix: pathFixLines(facts.binDir, io).join('; '),
  };
}

/** What `robutler` prints on stderr when it runs from a global install PATH does not reach. */
export function hintLines(facts: CommandFacts, io: Pick<PathIo, 'platform' | 'env'>): string[] {
  return [
    `Note: npm installed \`${facts.command}\` in ${facts.binDir}, which is not on your PATH, so typing \`${facts.command}\` in a new terminal says "command not found". To fix it:`,
    ...pathFixLines(facts.binDir, io).map((line) => `  ${line}`),
    '',
  ];
}

/** The machine as it is. */
export function systemPathIo(): PathIo {
  return {
    platform: process.platform,
    env: process.env,
    exists: (file) => {
      try {
        return fs.statSync(file, { throwIfNoEntry: false }) !== undefined;
      } catch {
        return false;
      }
    },
    realpath: (file) => {
      try {
        return fs.realpathSync(file);
      } catch {
        return file;
      }
    },
  };
}

/**
 * The run-time hint (see the file comment): printed once per folder, only at
 * a terminal, never on CI. `seenFile` remembers the folders already named, so
 * someone who chose to run it by its full path is told once, not every time.
 * Never throws: a hint must not stop the command it is about.
 */
export function hintOnce(
  file: string,
  seenFile: string,
  write: (text: string) => void,
  opts: { isTTY: boolean; io?: PathIo },
): boolean {
  try {
    const io = opts.io ?? systemPathIo();
    if (!opts.isTTY || io.env.CI) return false;
    const facts = commandFacts(file, io);
    if (!facts || facts.onPath) return false;
    let seen = '';
    try {
      seen = fs.readFileSync(seenFile, 'utf8');
    } catch {
      seen = '';
    }
    if (seen.split('\n').includes(facts.binDir)) return false;
    write(`${hintLines(facts, io).join('\n')}\n`);
    fs.mkdirSync(nodePath.dirname(seenFile), { recursive: true });
    fs.appendFileSync(seenFile, `${facts.binDir}\n`);
    return true;
  } catch {
    // The hint is a courtesy.
    return false;
  }
}
