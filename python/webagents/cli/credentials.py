"""
The CLI's platform credential, in the OS keystore.

WHY (2026-09-23, logged as S-211). The token was written with a bare
`path.write_text` and no mode, so it landed at 0644: any other local user could
read a 7-day platform JWT scoped `agents:own` out of
`~/.webagents/credentials.json`. The TypeScript CLI did the same into
`auth.json`, and the two names meant logging in with one SDK left the other
logged out.

This does NOT implement a credential store. Both SDKs already ship a good one
for `SecretsSkill` (`agents/skills/local/secrets/store.py` and
`typescript/src/skills/secrets/store.ts`): keystore first via `keyring`, an
owner-only 0600 file in a 0700 directory as the documented fallback, and,
crucially, a check of the BACKEND rather than the import, because
`import keyring` succeeds on a headless box and then hands back a `fail`
backend that only raises on use. Writing a third store would mean getting that
subtlety right a third time. This opens theirs under a `cli` namespace.

A KEYSTORE CAN BLOCK. On macOS the first access by a given binary may raise an
authorization dialog, and a process with nobody to click it waits. Observed
2026-09-23: the TypeScript CLI hung on exactly this in a headless shell while
Python did not, because the two use different keyring bindings and macOS
authorises per binary. Anything that must not block (CI, a container, a
script) should pass `--token` or set the env var, both of which are checked
BEFORE the keystore is opened.

SINCE 2026-09-27 NOTHING WAITS ON THAT DIALOG (`keychain_ux.py` beside the
store). The token is filed under `webagents (Python) cli` (this SDK's own
name, so the TypeScript CLI's items never raise a dialog here), every read is
tried with macOS's dialogs switched off first, and only a terminal gets the
read that may ask, after four lines saying what the dialog is. Elsewhere the
read is refused in one sentence naming `webagents whoami`, which settles it.
The cost: each CLI signs in once, since each reads only its own item.

PRECEDENCE for reading a token, highest first:

    1. an explicit `--token` flag
    2. `WEBAGENTS_TOKEN` in the environment
    3. the keystore (or its 0600 file fallback)

The env var is the CI answer. A container has no keystore, which is exactly why
the file fallback exists, but a token in an env var is better than a token in a
file on a build agent either way.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

#: The keystore namespace. Distinct from any agent's own secrets, which are
#: namespaced per agent, so `reset --scope credentials` cannot take them out.
CLI_NAMESPACE = "cli"

#: The single entry inside that namespace.
TOKEN_KEY = "platform_token"

#: Read for a token before the keystore. Named for the CLI, not the platform,
#: because it is this CLI's credential.
TOKEN_ENV_VAR = "WEBAGENTS_TOKEN"

#: The `--token` flag for this process, handed over by the root callback.
#:
#: THE FLAG USED TO BE DROPPED (S-222, 2026-09-24). The callback read it into
#: `ctx.obj`, and nothing below the callback looks there: `get_token()` is
#: reached with no `explicit` argument from every command. So `webagents
#: --token "$T" deploy` ran as whoever was logged in on the machine, which on a
#: shared CI runner is the wrong account. Deliberately NOT fixed by exporting
#: `WEBAGENTS_TOKEN`: that would also hand the bearer to every child process
#: (the daemon auto-start among them), which the flag never asked for.
_flag_token: Optional[str] = None


def set_flag_token(token: Optional[str]) -> None:
    """Record this invocation's `--token` (or clear it with None)."""
    global _flag_token
    _flag_token = token or None


def sign_in_on_file(platform: Optional[str] = None) -> bool:
    """Whether the sign-in is kept in the owner-only file on this platform.

    ON LINUX IT IS, ALWAYS. Which store a keyring library reaches on Linux depends on the environment (the Secret
    Service when a D-Bus session answers, something else or nothing when none does), so a sign-in saved in one shell
    could be missing in the next, and a locked Secret Service made the save wait forever. One file, 0600 in a 0700
    folder, is the same store in every shell, over SSH, under cron and in a container. A sign-in an earlier version
    saved in a keystore is read from there once (bounded) and moved into the file. macOS and Windows keep their
    keychains; every call there is bounded too, and a save counts only once it is read back. The TypeScript CLI
    does the same (`signInOnFile`)."""
    return (platform or sys.platform).startswith("linux")


def _sign_in_store(profile: Optional[str] = None):
    """The store the sign-in lives in: the file on Linux, else the keychain with the file as its fallback."""
    return _store(profile, quiet=True, backend="file" if sign_in_on_file() else None)


def _move_from_keystore(profile: Optional[str], file_store: Any) -> Optional[str]:
    """Linux: a sign-in an earlier version saved in a keystore, moved into the file the first time it is needed.
    Bounded like every keystore call; a keystore that does not answer or has nothing reads as absent."""
    try:
        keystore = _store(profile)
        if not keystore.keystore:
            return None
        value = keystore.get(TOKEN_KEY)
        if not value:
            return None
        file_store.set(TOKEN_KEY, value)
        return value
    except Exception:  # noqa: BLE001 - nothing to move
        return None


def _store(profile: Optional[str] = None, quiet: bool = True, backend: Optional[str] = None):
    """Open the shared secret store for the CLI namespace."""
    from ..agents.skills.local.secrets.store import open_secret_store
    from .config_store import global_dir, profile_name, scoped_namespace

    # BOTH have to carry the profile. Scoping only `secrets_dir` moved the
    # fallback FILE and left the keychain entry shared, so `--profile` isolated
    # the token on machines with no keystore and not on machines with one
    # (S-219, measured 2026-09-23).
    resolved = profile_name(profile)
    secrets_dir = str(global_dir(resolved) / "secrets")
    return open_secret_store(
        namespace=scoped_namespace(CLI_NAMESPACE, resolved),
        secrets_dir=secrets_dir,
        quiet=quiet,
        backend=backend,
    )


def get_token(explicit: Optional[str] = None, profile: Optional[str] = None) -> Optional[str]:
    """The platform token, by the precedence in the module docstring."""
    if explicit:
        return explicit
    if _flag_token:
        return _flag_token
    from_env = os.environ.get(TOKEN_ENV_VAR)
    if from_env:
        return from_env
    try:
        sign_in = _sign_in_store(profile)
        value = sign_in.get(TOKEN_KEY)
        if value or not sign_in_on_file():
            return value
        return _move_from_keystore(profile, sign_in)
    except Exception:
        # A missing keystore must not make the CLI unusable; the caller treats
        # None as "not logged in" and says so.
        return None


def set_token(token: str, profile: Optional[str] = None, quiet: bool = False) -> str:
    """Store the token. Returns the backend it landed in: 'keystore' or 'file'.

    `quiet` for a caller that says where it went in its own words (the sign-in
    flows: "token stored in an owner-only file"), so the person does not read
    the same fact twice, once as a log warning."""
    global _last_token_file
    store = _sign_in_store(profile) if sign_in_on_file() else _store(profile, quiet=quiet)
    # What `set` returns is where the token actually landed: a keystore that is present but locked, or that did not
    # answer, sends it to the owner-only file, and `store.keystore` alone would still say "keystore".
    backend = store.set(TOKEN_KEY, token)
    refused = store.last_write_fallback() if hasattr(store, "last_write_fallback") else None
    _last_token_file = (
        {
            "path": (refused or {}).get("path") or str(store.status().get("path") or ""),
            "keystore_refused": (refused or {}).get("reason"),
            "why": "linux" if sign_in_on_file() else ("refused" if refused else "no-keychain"),
        }
        if backend == "file"
        else None
    )
    return backend


#: Where the last `set_token` put the token when it went to the owner-only file, and, when a keystore was present but
#: refused the write or did not answer, why. The TypeScript `tokenFileNote`: `login` says it once, in plain words.
_last_token_file: Optional[Dict[str, Any]] = None


def token_file_note() -> Optional[Dict[str, Any]]:
    """`{path, keystore_refused}` after a `set_token` that went to the file, else None."""
    return _last_token_file


#: Old `webagents:` items the last `clear_token` could not remove without a
#: macOS dialog, as `{item, account}`, for `logout` to name (keychain-ux).
_left_behind: List[Dict[str, str]] = []


def clear_token(profile: Optional[str] = None) -> bool:
    """Remove the stored token. True if there was one.

    Raises `KeychainDialogBlocked` (its message is the one sentence) when
    removing it needs macOS to ask and nobody can answer: `logout` must not
    say "signed out" while the token is still there."""
    from ..agents.skills.local.secrets.keychain_ux import KeychainDialogBlocked

    _left_behind.clear()
    try:
        # The keychain-backed store, on Linux too: it removes the file copy AND any copy an earlier version left in a
        # keystore (bounded), so signing out leaves nothing behind in either.
        store = _store(profile)
        removed = store.delete(TOKEN_KEY)
    except KeychainDialogBlocked:
        raise
    except Exception:
        return False
    _left_behind.extend(getattr(store, "left_behind", []) or [])
    return removed


def left_behind() -> List[Dict[str, str]]:
    """What the last `clear_token` left: old items only a dialog could remove."""
    return list(_left_behind)


def token_blocked(profile: Optional[str] = None) -> bool:
    """Whether this run refused to read the stored token because macOS may
    ask and nobody can answer (`whoami` then says the one sentence)."""
    from ..agents.skills.local.secrets.keychain_ux import was_blocked
    from ..agents.skills.local.secrets.store import legacy_service_key, service_key
    from .config_store import profile_name, scoped_namespace

    namespace = scoped_namespace(CLI_NAMESPACE, profile_name(profile))
    return was_blocked(service_key(namespace), TOKEN_KEY) or was_blocked(legacy_service_key(namespace), TOKEN_KEY)


def backend_status(profile: Optional[str] = None) -> Dict[str, Any]:
    """Which backend is in use and why.

    This is what `doctor` prints. "I thought my token was in the Keychain" is
    the exact failure the underlying store was written to prevent, and it can
    only be prevented by SAYING which backend answered.
    """
    try:
        store = _sign_in_store(profile)
        status = dict(store.status())
        if sign_in_on_file():
            status["reason"] = "on Linux the sign-in is kept in an owner-only file, the same in every shell"
    except Exception as e:
        status = {"backend": "unavailable", "reason": str(e)}
    status["env_var_set"] = bool(os.environ.get(TOKEN_ENV_VAR))
    if status["env_var_set"]:
        # Worth saying plainly: an env var silently outranks whatever is stored,
        # so a stale export explains "I logged in and it still uses the old
        # account" better than anything else will.
        status["note"] = (
            f"{TOKEN_ENV_VAR} is set and takes precedence over the stored token."
        )
    return status
