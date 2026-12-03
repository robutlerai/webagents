/** The suite never reads or writes the real `~/.webagents` (see `tests/setup/isolated-home.ts`). */

import { describe, expect, it } from 'vitest';
import * as crypto from 'node:crypto';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { ConfigStore, globalDir } from '../../src/cli/config-store';

const real = path.resolve(process.env.WEBAGENTS_TESTS_REAL_HOME ?? '');
const realConfig = path.join(real, '.webagents', 'config.json');
const fingerprint = (file: string) => {
  try {
    return crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
  } catch {
    return 'absent';
  }
};

describe('the real home', () => {
  it('is replaced by a throwaway folder for every test file', () => {
    expect(process.env.WEBAGENTS_TESTS_REAL_HOME).toBeTruthy();
    expect(path.resolve(os.homedir())).not.toBe(real);
    expect(path.resolve(globalDir()).startsWith(`${real}${path.sep}`)).toBe(false);
  });

  it('a config write lands in the throwaway folder and leaves the real one as it was', () => {
    // Checked first, so a broken isolation fails here without writing anything real.
    if (path.resolve(globalDir()).startsWith(`${real}${path.sep}`)) throw new Error('HOME is the real home; refusing to write');
    const before = fingerprint(realConfig);
    const written = new ConfigStore().set('platform.url', 'http://isolation-check.test');
    expect(path.resolve(String(written)).startsWith(`${real}${path.sep}`)).toBe(false);
    expect(fs.readFileSync(path.join(globalDir(), 'config.json'), 'utf8')).toContain('http://isolation-check.test');
    expect(fingerprint(realConfig)).toBe(before);
  });
});
