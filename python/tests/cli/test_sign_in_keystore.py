"""The sign-in against a keystore that hangs, or that changes with the
environment: `login`, `whoami` and a command that sends the sign-in, all
through `webagents/cli/credentials.py`. The TypeScript twin is
`typescript/tests/unit/cli/sign-in-keystore.test.ts`.

On Linux, which store a keyring library reaches depends on the environment,
and a locked Secret Service never answers. So on Linux the sign-in is the
owner-only file whatever keystore is there, and a keystore is touched only to
move a sign-in an earlier version saved there, bounded. These tests swap the
keyring module between commands, as a change of environment does, and make it
hang, as a locked Secret Service does.
"""

import json
import stat
import threading
import time

import pytest

import webagents.agents.skills.local.secrets.store as store_module
from webagents.agents.skills.local.secrets import keychain_ux as kx
from webagents.cli import credentials

# Obvious dummies. Nothing here is or resembles a real credential.
TOKEN = "dummy-sign-in-not-a-real-token"
OLD_TOKEN = "dummy-earlier-sign-in-not-a-real-token"
SERVICE = kx.service_name("cli")

pytestmark = pytest.mark.skipif(not credentials.sign_in_on_file(), reason="the Linux rule")


class Keyring:
    """A keyring module. `hang`: every call waits, as on a locked Secret Service."""

    def __init__(self, hang=False):
        self.hang = hang
        self.items = {}
        self.calls = []
        self._never = threading.Event()

    def _wait(self):
        if self.hang:
            self.calls.append("hung")
            self._never.wait(30)  # a daemon thread; nobody waits for it

    def get_password(self, service, account):
        self._wait()
        self.calls.append("get")
        return self.items.get((service, account))

    def set_password(self, service, account, value):
        self._wait()
        self.calls.append("set")
        self.items[(service, account)] = value

    def delete_password(self, service, account):
        self._wait()
        self.calls.append("delete")
        if (service, account) not in self.items:
            raise KeyError(account)
        del self.items[(service, account)]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("WEBAGENTS_TOKEN", raising=False)
    monkeypatch.delenv("WEBAGENTS_SECRETS_BACKEND", raising=False)
    monkeypatch.delenv("WEBAGENTS_PROFILE", raising=False)
    monkeypatch.setenv("ROBUTLER_API_URL", "http://portal.test")
    monkeypatch.setattr(kx, "KEYSTORE_STALL_SECONDS", 0.1)
    kx.reset_keystore_stall()
    yield tmp_path
    kx.reset_keystore_stall()


def use(monkeypatch, keyring):
    """The keyring module every store opened from now on gets (None: no keystore here)."""
    monkeypatch.setattr(store_module, "_load_keyring", lambda: (keyring, "fake") if keyring else (None, "no keystore here"))


def test_login_with_a_hanging_keystore_saves_at_once_in_the_owner_only_file(home, monkeypatch):
    hanging = Keyring(hang=True)
    use(monkeypatch, hanging)
    started = time.monotonic()
    assert credentials.set_token(TOKEN) == "file"
    assert time.monotonic() - started < 1
    assert hanging.calls == []
    note = credentials.token_file_note()
    assert note["why"] == "linux"
    path = home / ".webagents" / "secrets" / "cli.json"
    assert note["path"] == str(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_saved_with_one_keystore_found_with_another_or_a_hanging_one(home, monkeypatch):
    use(monkeypatch, Keyring())
    credentials.set_token(TOKEN)
    use(monkeypatch, Keyring(hang=True))
    started = time.monotonic()
    assert credentials.get_token() == TOKEN
    assert time.monotonic() - started < 1
    use(monkeypatch, None)
    assert credentials.get_token() == TOKEN


def test_an_earlier_keystore_sign_in_is_moved_into_the_file_once(home, monkeypatch):
    earlier = Keyring()
    earlier.items[(SERVICE, credentials.TOKEN_KEY)] = OLD_TOKEN
    use(monkeypatch, earlier)
    assert credentials.get_token() == OLD_TOKEN
    data = json.loads((home / ".webagents" / "secrets" / "cli.json").read_text())
    assert data[credentials.TOKEN_KEY] == OLD_TOKEN
    earlier.calls = []
    assert credentials.get_token() == OLD_TOKEN
    assert earlier.calls == []


def test_no_sign_in_and_a_hanging_keystore_is_not_signed_in_never_a_hang(home, monkeypatch):
    use(monkeypatch, Keyring(hang=True))
    started = time.monotonic()
    assert credentials.get_token() is None
    assert time.monotonic() - started < 2


def test_login_command_says_signed_in_first_and_saves_with_a_hanging_keystore(home, monkeypatch, capsys):
    import webagents.cli.account as account
    import webagents.cli.platform.auth as auth

    use(monkeypatch, Keyring(hang=True))
    monkeypatch.setattr(auth, "code_login", lambda **kw: {"username": "me", "token": TOKEN})
    started = time.monotonic()
    assert account.login_command("http://portal.test", None, code=True) == 0
    assert time.monotonic() - started < 2
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "Signed in as @me on http://portal.test."
    assert out[-1] == f"Your sign-in is saved in {home / '.webagents' / 'secrets' / 'cli.json'}, readable only by you."
    assert credentials.get_token() == TOKEN


def test_whoami_finds_the_sign_in_with_a_hanging_keystore(home, monkeypatch):
    import httpx

    from webagents.cli.account import who_am_i

    use(monkeypatch, Keyring())
    credentials.set_token(TOKEN)
    use(monkeypatch, Keyring(hang=True))
    seen = []

    def fake_get(url, headers=None, timeout=None):
        seen.append(headers["Authorization"])
        return httpx.Response(200, json={"user": {"username": "me"}}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)
    result = who_am_i()
    assert result.ok
    assert result.message == "Signed in as @me on portal.test."
    assert seen == [f"Bearer {TOKEN}"]


def test_logout_removes_the_file_and_an_earlier_keystore_copy(home, monkeypatch):
    earlier = Keyring()
    earlier.items[(SERVICE, credentials.TOKEN_KEY)] = OLD_TOKEN
    use(monkeypatch, earlier)
    credentials.set_token(TOKEN)
    assert credentials.clear_token() is True
    assert earlier.items == {}
    assert credentials.get_token() is None
    use(monkeypatch, Keyring(hang=True))
    credentials.set_token(TOKEN)
    started = time.monotonic()
    credentials.clear_token()
    assert time.monotonic() - started < 2
    assert credentials.get_token() is None
