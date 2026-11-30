/**
 * The CLI's platform credential, in the OS keystore.
 *
 * WHY (2026-09-23, logged as S-211). `saveAuth` was `fs.writeFileSync` with no
 * `mode`, into a directory created 0755, so the token landed at 0644 and any
 * other local user could read it. The Python CLI had the identical bug in a
 * differently-named file.
 *
 * This does NOT implement a credential store. This SDK already ships a good one
 * for `SecretsSkill` (`src/skills/secrets/store.ts`): keystore first via
 * `@napi-rs/keyring`, an owner-only 0600 file in a 0700 directory as the
 * documented fallback, and a re-`chmod` after writing because `mode` on
 * `writeFile` only applies when the file is created. Writing a third store
 * would mean getting those details right a third time.
 *
 * A KEYSTORE CAN BLOCK. On macOS the first access by a given binary may raise
 * an authorization dialog, and a process with nobody to click it waits.
 * Observed 2026-09-23: this CLI hung on exactly that in a headless shell while
 * the Python one did not, because the two use different keyring bindings and
 * macOS authorises per binary. Anything that must not block should pass
 * `--token` or set the env var, both of which are checked BEFORE the keystore
 * is opened.
 *
 * SINCE 2026-09-27 NOTHING WAITS ON THAT DIALOG (`skills/secrets/keychain-ux.ts`).
 * The token is filed under `webagents (TypeScript) cli` (this SDK's own name,
 * so the Python CLI's items never raise a dialog here). A read that may ask
 * (node changed since the item was last used, or an old shared item) happens
 * only in a terminal, after four lines saying what the dialog is; anywhere
 * else it is refused in one sentence naming `webagents whoami`, which settles
 * it. The cost: each CLI signs in once, since each reads only its own item.
 *
 * PRECEDENCE for reading a token, matching Python:
 *
 *   1. an explicit `--token` flag
 *   2. `WEBAGENTS_TOKEN` in the environment
 *   3. the keystore (or its 0600 file fallback)
 */

import * as path from 'node:path';
import { globalDir, profileName, scopedNamespace } from './config-store';

/** Keystore namespace. Distinct from any agent's own secrets. */
export const CLI_NAMESPACE = 'cli';

/** The single entry inside it. */
export const TOKEN_KEY = 'platform_token';

/** Read before the keystore. Named for the CLI, because it is the CLI's credential. */
export const TOKEN_ENV_VAR = 'WEBAGENTS_TOKEN';

async function store(profile?: string) {
  const { openSecretStore } = await import('../skills/secrets/store.js');
  // The FACTORY, not the constructor: it is what probes for a keystore and
  // decides the backend.
  //
  // Under a profile BOTH the namespace and the fallback directory move. Only
  // the directory used to, which isolated two profiles' tokens on a machine
  // with no keystore and shared one keychain entry on a machine with one
  // (S-219, fixed on this side 2026-09-23, after the Python side).
  const resolved = profileName(profile);
  return openSecretStore({
    namespace: scopedNamespace(CLI_NAMESPACE, resolved),
    secretsDir: path.join(globalDir(resolved), 'secrets'),
    quiet: true,
  });
}

/**
 * `--token`, for this run only. Kept here rather than in `process.env`: the
 * environment is handed to every command the `shell` skill runs, and a
 * platform token has no business there (the Python CLI's `set_flag_token`).
 */
let flagToken: string | undefined;

export function setFlagToken(token: string | undefined): void {
  flagToken = token || undefined;
}

/** The platform token, by the precedence in the module docstring. */
export async function getToken(explicit?: string, profile?: string): Promise<string | null> {
  if (explicit) return explicit;
  if (flagToken) return flagToken;
  const fromEnv = process.env[TOKEN_ENV_VAR];
  if (fromEnv) return fromEnv;
  try {
    return await (await store(profile)).get(TOKEN_KEY);
  } catch {
    // No keystore and no fallback: the caller treats null as "not logged in".
    return null;
  }
}

/** Store the token. Returns the backend it landed in. */
export async function setToken(token: string, profile?: string): Promise<'keystore' | 'file'> {
  const s = await store(profile);
  // `set` returns the backend the value actually landed in, which is the
  // honest answer rather than what was probed for at open.
  const backend = await s.set(TOKEN_KEY, token);
  const refused = s.lastWriteFallback();
  lastTokenFile = backend === 'file' ? { path: refused?.path ?? s.status().path ?? '', keystoreRefused: refused?.reason ?? null } : null;
  return backend;
}

/**
 * Where the last `setToken` put the token when it went to the owner-only file, and, when a keystore was present but
 * refused the write (a locked Linux Secret Service), why. The store is opened quiet, so `login` says this once, in
 * plain words, after "Signed in" (2026-11-30: the store's own warning made a working sign-in read like a failure).
 */
let lastTokenFile: { path: string; keystoreRefused: string | null } | null = null;

export function tokenFileNote(): { path: string; keystoreRefused: string | null } | null {
  return lastTokenFile;
}

/** Old `webagents:` items the last `clearToken` left, for `logout` to name (keychain-ux). */
let lastLeftBehind: Array<{ item: string; account: string }> = [];

/**
 * Remove the stored token.
 *
 * Throws `KeychainDialogBlocked` (its message is the one sentence) when
 * removing it needs macOS to ask and nobody can answer: `logout` must not say
 * "signed out" while the token is still there.
 */
export async function clearToken(profile?: string): Promise<boolean> {
  const { KeychainDialogBlocked } = await import('../skills/secrets/keychain-ux');
  lastLeftBehind = [];
  try {
    const s = await store(profile);
    const removed = await s.delete(TOKEN_KEY);
    lastLeftBehind = [...s.leftBehind];
    return removed;
  } catch (error) {
    if (error instanceof KeychainDialogBlocked) throw error;
    return false;
  }
}

/** What the last `clearToken` left: old items only a dialog could remove. */
export function leftBehind(): Array<{ item: string; account: string }> {
  return [...lastLeftBehind];
}

/**
 * Whether this run refused to read the stored token because macOS may ask and
 * nobody can answer (`whoami` then says the one sentence).
 */
export async function tokenBlocked(profile?: string): Promise<boolean> {
  const { legacyServiceName, serviceName, wasBlocked } = await import('../skills/secrets/keychain-ux');
  const namespace = scopedNamespace(CLI_NAMESPACE, profileName(profile));
  return wasBlocked(serviceName(namespace), TOKEN_KEY) || wasBlocked(legacyServiceName(namespace), TOKEN_KEY);
}

/**
 * Which backend is in use and why. What `doctor` prints.
 *
 * "I thought my token was in the Keychain" is the exact failure the underlying
 * store was written to prevent, and it can only be prevented by SAYING which
 * backend answered.
 */
export async function backendStatus(profile?: string): Promise<Record<string, unknown>> {
  let status: Record<string, unknown>;
  try {
    const s = await store(profile);
    status = { ...s.status() };
  } catch (e) {
    status = { backend: 'unavailable', reason: (e as Error).message };
  }
  status.envVarSet = Boolean(process.env[TOKEN_ENV_VAR]);
  if (status.envVarSet) {
    // Worth saying plainly: an env var silently outranks whatever is stored, so
    // a stale export explains "I logged in and it still uses the old account".
    status.note = `${TOKEN_ENV_VAR} is set and takes precedence over the stored token.`;
  }
  return status;
}
