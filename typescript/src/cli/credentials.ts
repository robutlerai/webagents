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
 *   3. the stored sign-in (below)
 *
 * ON LINUX THE SIGN-IN IS THE OWNER-ONLY FILE, ALWAYS. Which store `@napi-rs/keyring` reaches on Linux depends on the
 * environment: the Secret Service when a D-Bus session answers, the kernel keyring when none does. A sign-in saved
 * with one could not be read with the other, so `login` in one shell said "saved in the system keychain" and the
 * next command in another said "not signed in"; and a locked Secret Service made the save wait forever. One file,
 * 0600 in a 0700 folder, is the same store in every shell, over SSH, under cron and in a container. A sign-in an
 * earlier version saved in a keystore is read from there once (bounded, never waited on) and moved into the file.
 * macOS and Windows keep their keychains, which do not change with the environment; every call there is bounded
 * too, and "saved in the system keychain" is said only after the keychain gives the token back.
 */

import * as path from 'node:path';
import { globalDir, profileName, scopedNamespace } from './config-store';

/** Keystore namespace. Distinct from any agent's own secrets. */
export const CLI_NAMESPACE = 'cli';

/** The single entry inside it. */
export const TOKEN_KEY = 'platform_token';

/** Read before the keystore. Named for the CLI, because it is the CLI's credential. */
export const TOKEN_ENV_VAR = 'WEBAGENTS_TOKEN';

/** Whether the sign-in is kept in the owner-only file on this platform (see the module comment). */
export function signInOnFile(platform: string = process.platform): boolean {
  return platform === 'linux';
}

/** The store the sign-in lives in: the file on Linux, else the keychain with the file as its fallback. */
async function signInStore(profile?: string) {
  return store(profile, signInOnFile() ? 'file' : undefined);
}

async function store(profile?: string, backend?: 'file') {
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
    ...(backend ? { backend } : {}),
  });
}

/**
 * Linux: a sign-in an earlier version saved in a keystore, moved into the file the first time it is needed. Bounded
 * like every keystore call (`KEYSTORE_STALL_MS`); a keystore that does not answer or has nothing reads as absent.
 */
async function moveFromKeystore(profile: string | undefined, file: { set(name: string, value: string): Promise<unknown> }): Promise<string | null> {
  try {
    const keystore = await store(profile);
    if (keystore.status().backend !== 'keystore') return null;
    const value = await keystore.get(TOKEN_KEY);
    if (!value) return null;
    await file.set(TOKEN_KEY, value);
    return value;
  } catch {
    return null;
  }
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
    const signIn = await signInStore(profile);
    const value = await signIn.get(TOKEN_KEY);
    if (value || !signInOnFile()) return value;
    return await moveFromKeystore(profile, signIn);
  } catch {
    // No keystore and no fallback: the caller treats null as "not logged in".
    return null;
  }
}

/** Store the token. Returns the backend it landed in. */
export async function setToken(token: string, profile?: string): Promise<'keystore' | 'file'> {
  const s = await signInStore(profile);
  // `set` returns the backend the value actually landed in (a keychain write counts only once it is read back),
  // which is the honest answer rather than what was probed for at open.
  const backend = await s.set(TOKEN_KEY, token);
  const refused = s.lastWriteFallback();
  lastTokenFile =
    backend === 'file'
      ? {
          path: refused?.path ?? String(s.status().path ?? ''),
          keystoreRefused: refused?.reason ?? null,
          why: signInOnFile() ? 'linux' : refused ? 'refused' : 'no-keychain',
        }
      : null;
  return backend;
}

/**
 * Where the last `setToken` put the token when it went to the owner-only file, and, when a keystore was present but
 * refused the write (a locked Linux Secret Service), why. The store is opened quiet, so `login` says this once, in
 * plain words, after "Signed in" (2026-11-30: the store's own warning made a working sign-in read like a failure).
 */
export interface TokenFileNote {
  path: string;
  keystoreRefused: string | null;
  /** `linux`: the sign-in always lives in the file there. `refused`: the keychain refused, stalled or lost it. */
  why: 'linux' | 'refused' | 'no-keychain';
}

let lastTokenFile: TokenFileNote | null = null;

export function tokenFileNote(): TokenFileNote | null {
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
    // The keychain-backed store, on Linux too: it removes the file copy AND any copy an earlier version left in a
    // keystore (bounded), so signing out leaves nothing behind in either.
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
    const s = await signInStore(profile);
    status = { ...s.status() };
    if (signInOnFile()) status.reason = 'on Linux the sign-in is kept in an owner-only file, the same in every shell';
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
