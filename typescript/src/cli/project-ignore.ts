/**
 * Which files of a folder are NOT part of its project: the rules `robutler project` push, pull, clone, link and sync
 * all read the same way.
 *
 *  - `.robutlerignore` at the top of the folder, in gitignore syntax: blank lines and `#` comments, `!` to take a path
 *    back, a trailing `/` for folders only, a leading or inner `/` to anchor at the top, `*`, `?`, `[a-z]` and `**`.
 *  - with `--gitignore`, the top-level `.gitignore` as well. Its rules are read first, so `.robutlerignore` has the
 *    last word. A `.gitignore` deeper in the tree is not read.
 *  - `.git` and `.robutler`, at any depth, are never part of a project, whatever either file says, and neither is a
 *    side file sync wrote for a conflict (`<name>.portal-<8 hex>` or `<name>.portal-deleted`).
 *
 * An ignored path is invisible in both directions: it is never sent, never removed from the project because the
 * folder lacks it, and never written by a pull. As in git, a file inside an ignored folder cannot be taken back with
 * `!`.
 */

import { createHash } from 'node:crypto';
import * as fs from 'node:fs';
import * as path from 'node:path';

export const IGNORE_FILE = '.robutlerignore';
/** What `clone` seeds a new folder's ignore file with. */
export const IGNORE_SEED = '.git/\nnode_modules/\n';
/** A file sync wrote beside a conflicting one. */
export const SIDE_FILE = /\.portal-(?:[0-9a-f]{8}|deleted)$/;
const ALWAYS = new Set(['.git', '.robutler']);

interface Rule {
  re: RegExp;
  negate: boolean;
  dirOnly: boolean;
}

/** One gitignore pattern (already without `!` and the trailing `/`) as an anchored regular expression over a forward-slash path. */
function patternToRegExp(pattern: string): RegExp {
  let p = pattern;
  const anchored = p.includes('/');
  if (p.startsWith('/')) p = p.slice(1);
  let re = '';
  for (let i = 0; i < p.length; i++) {
    const c = p[i];
    if (c === '*') {
      if (p[i + 1] === '*') {
        const before = i === 0 || p[i - 1] === '/';
        if (before && p[i + 2] === '/') {
          re += '(?:.*/)?';
          i += 2;
        } else {
          re += '.*';
          i += 1;
        }
      } else re += '[^/]*';
    } else if (c === '?') re += '[^/]';
    else if (c === '[') {
      const end = p.indexOf(']', i + 2);
      if (end < 0) re += '\\[';
      else {
        let body = p.slice(i + 1, end);
        if (body.startsWith('!')) body = `^${body.slice(1)}`;
        re += `[${body.replace(/\\/g, '\\\\')}]`;
        i = end;
      }
    } else if (c === '\\' && i + 1 < p.length) {
      re += p[i + 1].replace(/[.*+?^${}()|[\]\\/]/g, '\\$&');
      i += 1;
    } else re += c.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  }
  return new RegExp(`^${anchored ? '' : '(?:.*/)?'}${re}$`);
}

/** The rules of one ignore file, in order. A line that does not compile is skipped. */
export function parseIgnore(text: string): Rule[] {
  const rules: Rule[] = [];
  for (const raw of text.split(/\r?\n/)) {
    // Trailing spaces do not count unless escaped.
    let line = raw.replace(/(?<!\\)\s+$/, '');
    if (!line || line.startsWith('#')) continue;
    let negate = false;
    if (line.startsWith('!')) {
      negate = true;
      line = line.slice(1);
    }
    let dirOnly = false;
    if (line.endsWith('/')) {
      dirOnly = true;
      line = line.replace(/\/+$/, '');
    }
    if (!line) continue;
    try {
      rules.push({ re: patternToRegExp(line), negate, dirOnly });
    } catch {
      // An unreadable pattern ignores nothing.
    }
  }
  return rules;
}

export interface IgnoreRules {
  /** True when `rel` (forward slashes, from the top of the folder) is not part of the project. */
  ignored(rel: string, isDir?: boolean): boolean;
  /** The sha256 of the rule files in use, or null when there are none. */
  hash: string | null;
  /** The rule files that were read, by name. */
  sources: string[];
}

/** Rules from their text. `texts` are in reading order: a later file's rules win. */
export function ignoreRules(texts: Array<{ name: string; text: string }>): IgnoreRules {
  const rules = texts.flatMap((t) => parseIgnore(t.text));
  const verdict = (rel: string, isDir: boolean): boolean => {
    let out = false;
    for (const rule of rules) if ((!rule.dirOnly || isDir) && rule.re.test(rel)) out = !rule.negate;
    return out;
  };
  const hash = texts.length ? createHash('sha256').update(texts.map((t) => `${t.name}\n${t.text}`).join('\n\u0000')).digest('hex') : null;
  return {
    hash,
    sources: texts.map((t) => t.name),
    ignored(rel, isDir = false) {
      const segs = rel.split('/');
      if (segs.some((s) => ALWAYS.has(s))) return true;
      if (!isDir && SIDE_FILE.test(segs[segs.length - 1])) return true;
      // A folder that is ignored takes everything under it along.
      for (let i = 1; i <= segs.length; i++) {
        if (verdict(segs.slice(0, i).join('/'), i < segs.length || isDir)) return true;
      }
      return false;
    },
  };
}

/** The rules of the folder `dir`. A rule file that is missing is simply not read; one that is a symbolic link is not followed. */
export function loadIgnore(dir: string, options: { gitignore?: boolean } = {}): IgnoreRules {
  const texts: Array<{ name: string; text: string }> = [];
  for (const name of [...(options.gitignore ? ['.gitignore'] : []), IGNORE_FILE]) {
    try {
      const file = path.join(dir, name);
      if (!fs.lstatSync(file).isFile()) continue;
      texts.push({ name, text: fs.readFileSync(file, 'utf8') });
    } catch {
      // No such file.
    }
  }
  return ignoreRules(texts);
}
