"""A Linux or Windows keystore that never answers: with a locked login
keyring, `robutler login --code` accepted the code and then hung forever,
because the token save went to a locked Secret Service over D-Bus and nothing
came back; a read hung the same way. `keychain_ux.py` now stops waiting after
the stall time, the store writes its owner-only file instead, a marker beside
it keeps later runs from waiting again, and a later write the keystore accepts
clears the marker. The TypeScript twin is
`typescript/tests/unit/skills/keystore-stall.test.ts`.
"""

import json
import stat
import threading
import time

import pytest

from webagents.agents.skills.local.secrets import keychain_ux as kx
from webagents.agents.skills.local.secrets.store import SecretStore

# Obvious dummies. Nothing here is or resembles a real credential.
DUMMY = "dummy-value-not-a-real-secret"
NEWER = "newer-dummy-value-not-a-real-secret"
STALL = 0.1


class LinuxKeyring:
    """A Linux keystore as `keyring` meets the Secret Service. `stuck` = locked, prompting nobody: a call blocks."""

    def __init__(self) -> None:
        self.items = {}
        self.stuck = True
        self.calls = []
        self._never = threading.Event()

    def _wait_if_stuck(self) -> None:
        if self.stuck:
            self.calls.append("stuck")
            self._never.wait(30)  # a daemon thread; the test has long stopped waiting

    def get_password(self, service, account):
        self._wait_if_stuck()
        self.calls.append("get")
        return self.items.get((service, account))

    def set_password(self, service, account, value):
        self._wait_if_stuck()
        self.calls.append("set")
        self.items[(service, account)] = value

    def delete_password(self, service, account):
        self._wait_if_stuck()
        self.calls.append("delete")
        if (service, account) not in self.items:
            raise KeyError(account)
        del self.items[(service, account)]


def linux_store(tmp_path, keyring: LinuxKeyring) -> SecretStore:
    secrets = tmp_path / "secrets"
    access = kx.KeychainAccess(keyring, "cli", secrets, mac=None, stall_seconds=STALL)
    return SecretStore(namespace="cli", keyring_module=keyring, unavailable_reason="fake Linux", file_path=secrets / "cli.json", quiet=True, keychain=access)


def marker(tmp_path):
    return tmp_path / "secrets" / f"cli.{kx.STALL_MARKER_FILE}"


@pytest.fixture(autouse=True)
def _fresh_process():
    kx.reset_keystore_stall()
    yield
    kx.reset_keystore_stall()


def test_a_write_falls_back_to_the_owner_only_file_within_the_stall_time(tmp_path):
    keyring = LinuxKeyring()
    store = linux_store(tmp_path, keyring)
    started = time.monotonic()
    assert store.set("platform_token", DUMMY) == "file"
    assert time.monotonic() - started < STALL * 20
    assert store.last_write_fallback()["reason"] == "it did not answer within 0.1 s"
    file = tmp_path / "secrets" / "cli.json"
    assert json.loads(file.read_text())["platform_token"] == DUMMY
    assert stat.S_IMODE(file.stat().st_mode) == 0o600
    assert kx.keystore_stalled()
    assert marker(tmp_path).exists()
    assert stat.S_IMODE(marker(tmp_path).stat().st_mode) == 0o600


def test_later_calls_in_the_same_run_do_not_wait_again(tmp_path):
    keyring = LinuxKeyring()
    store = linux_store(tmp_path, keyring)
    store.set("platform_token", DUMMY)
    stuck_before = keyring.calls.count("stuck")
    assert store.get("platform_token") == DUMMY
    assert store.set("other", DUMMY) == "file"
    # Not asked again at all (a time bound here would only measure how busy the machine is).
    assert keyring.calls.count("stuck") == stuck_before


def test_a_later_run_reads_the_file_without_asking_the_keystore(tmp_path):
    keyring = LinuxKeyring()
    linux_store(tmp_path, keyring).set("platform_token", DUMMY)
    kx.reset_keystore_stall()  # a new process
    keyring.calls = []
    assert linux_store(tmp_path, keyring).get("platform_token") == DUMMY
    assert keyring.calls == []


def test_a_read_that_stalls_answers_from_the_file_copy_and_never_hangs(tmp_path):
    keyring = LinuxKeyring()
    keyring.stuck = False
    linux_store(tmp_path, keyring).set("platform_token", DUMMY)
    (tmp_path / "secrets" / "cli.json").write_text(json.dumps({"platform_token": DUMMY}))
    keyring.stuck = True
    assert linux_store(tmp_path, keyring).get("platform_token") == DUMMY
    assert kx.keystore_stalled()


def test_once_the_keystore_answers_a_write_clears_the_marker(tmp_path):
    keyring = LinuxKeyring()
    linux_store(tmp_path, keyring).set("platform_token", DUMMY)
    kx.reset_keystore_stall()
    keyring.stuck = False
    assert linux_store(tmp_path, keyring).set("platform_token", NEWER) == "keystore"
    assert not marker(tmp_path).exists()
    keyring.calls = []
    assert linux_store(tmp_path, keyring).get("platform_token") == NEWER
    assert "get" in keyring.calls


def test_a_keystore_error_still_carries_its_own_words(tmp_path):
    class Refusing(LinuxKeyring):
        def set_password(self, service, account, value):
            raise RuntimeError("Prompt dismissed\nsecond line")

    keyring = Refusing()
    keyring.stuck = False
    store = linux_store(tmp_path, keyring)
    assert store.set("platform_token", DUMMY) == "file"
    assert store.last_write_fallback()["reason"] == "Prompt dismissed"
    assert not kx.keystore_stalled()
    # A refused write marks the file as holding the value written last, as a stalled one does.
    assert marker(tmp_path).exists()


class TestLogin:
    """`login`: "Signed in" before the save, and the save's real outcome after it."""

    def test_signed_in_comes_first_and_a_stalled_save_is_named(self, tmp_path, monkeypatch, capsys):
        import webagents.cli.account as account
        import webagents.cli.platform.auth as auth

        # Its own HOME, and a configured portal equal to the one signed in to, so nothing writes a config anywhere real.
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("ROBUTLER_API_URL", "http://portal.test")

        order = []
        monkeypatch.setattr(auth, "code_login", lambda **kw: order.append(("flow", kw.get("save"))) or {"username": "me", "token": "jwt-x"})

        def save(token, username, **extra):
            order.append(("save", token))
            import webagents.cli.credentials as credentials

            credentials._last_token_file = {"path": "/home/me/.webagents/secrets/cli.json", "keystore_refused": "it did not answer within 5 s"}

        monkeypatch.setattr(auth, "save_sign_in", save)
        assert account.login_command("http://portal.test", None, code=True) == 0
        out = capsys.readouterr().out.splitlines()
        assert order == [("flow", False), ("save", "jwt-x")]
        signed = out.index("Signed in as @me on http://portal.test.")
        saved = [i for i, line in enumerate(out) if line.startswith("Your sign-in is saved in")]
        assert saved and saved[0] > signed
        assert out[saved[0]] == (
            "Your sign-in is saved in /home/me/.webagents/secrets/cli.json, readable only by you "
            "(the system keychain could not keep it: it did not answer within 5 s)."
        )
