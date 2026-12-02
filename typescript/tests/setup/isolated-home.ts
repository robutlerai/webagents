/**
 * Every test file runs with HOME pointed at a throwaway folder.
 *
 * The CLI keeps its sign-in and its `platform.url` under `~/.webagents`
 * (`os.homedir()`, which reads HOME), and a test that signs in or passes
 * `--url` writes there. A test that forgot to point HOME elsewhere would
 * rewrite the real `~/.webagents/config.json` of whoever ran the suite. So HOME
 * is replaced here, before each test file runs; a test that sets its own HOME
 * still can, and children the tests start inherit it. Caches keep the real
 * `~/.cache`. `tests/unit/real-home-untouched.test.ts` fails if this stops
 * being true.
 */

import { afterAll } from 'vitest';
import * as fs from 'node:fs';
import { createRequire, syncBuiltinESMExports } from 'node:module';
import * as os from 'node:os';
import * as path from 'node:path';

const realHome = process.env.WEBAGENTS_TESTS_REAL_HOME ?? os.homedir();
const testHome = fs.mkdtempSync(path.join(os.tmpdir(), 'webagents-tests-home-'));

process.env.WEBAGENTS_TESTS_REAL_HOME = realHome;
process.env.XDG_CACHE_HOME ??= path.join(realHome, '.cache');
process.env.HOME = testHome;
if (process.platform === 'win32') process.env.USERPROFILE = testHome;

// HOME alone is not enough everywhere: in a worker THREAD `process.env` is the thread's own copy, and `os.homedir()`
// reads the process environment, so it would still answer the real home. `os.homedir` itself answers the throwaway
// folder, in the CommonJS object and (synced) in every `import * as os from 'node:os'`.
const nodeOs = createRequire(import.meta.url)('node:os') as typeof os;
nodeOs.homedir = () => process.env.HOME ?? testHome;
syncBuiltinESMExports();

afterAll(() => fs.rmSync(testHome, { recursive: true, force: true }));
