"""`webagents login --code`: signing in from a machine whose browser is elsewhere, by a one-time code.

The TypeScript CLI's `codeLogin` (typescript/tests/unit/cli/browser-login.test.ts) is the reference; this holds the
Python port to the same two facts: only the S256 challenge goes in the link and the verifier goes only to the exchange,
and a refused code ends with the portal's own sentence.
"""

import base64
import hashlib
from urllib.parse import parse_qs, urlparse

import pytest

from webagents.cli.platform import auth


class _Answer:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        return self._body


class _State:
    def __init__(self):
        self.saved = None

    def set_credentials(self, **kwargs):
        self.saved = kwargs


@pytest.fixture
def state(monkeypatch):
    s = _State()
    monkeypatch.setattr(auth, "get_state", lambda: s)
    return s


def test_sends_only_the_challenge_in_the_link_and_the_verifier_to_the_exchange(state):
    lines = []
    sent = []

    def post(url, payload):
        sent.append((url, payload))
        return _Answer(200, {"token": "tok", "username": "ada"})

    result = auth.code_login(ask=lambda _q: " abcd-efgh ", say=lines.append, base="https://portal.example/", post=post)

    assert result == {"username": "ada", "auth_type": "jwt", "token": "tok"}
    link = next(l for l in lines if "/cli/auth?mode=code&challenge=" in l).strip()
    challenge = parse_qs(urlparse(link).query)["challenge"][0]
    url, payload = sent[0]
    assert url == "https://portal.example/api/auth/cli/exchange"
    assert payload["code"] == "abcd-efgh"
    digest = base64.urlsafe_b64encode(hashlib.sha256(payload["verifier"].encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    assert digest == challenge
    assert payload["verifier"] not in link
    assert state.saved["access_token"] == "tok"
    assert state.saved["username"] == "ada"


def test_a_refused_code_ends_with_the_portals_sentence(state):
    def post(_url, _payload):
        return _Answer(400, {"error": "invalid_code", "message": "That code is not valid."})

    with pytest.raises(ValueError, match="That code is not valid."):
        auth.code_login(ask=lambda _q: "ABCD-EFGH", say=lambda _l: None, base="https://portal.example", post=post)
    assert state.saved is None


def test_no_code_entered_stops_before_any_request(state):
    def post(_url, _payload):  # pragma: no cover - must not be reached
        raise AssertionError("no request without a code")

    with pytest.raises(ValueError, match="No code entered."):
        auth.code_login(ask=lambda _q: "  ", say=lambda _l: None, base="https://portal.example", post=post)


def test_a_portal_message_is_cleaned_before_it_is_printed(state):
    """S-798: a portal the user pointed the CLI at cannot write terminal escape sequences through its refusal."""

    def post(_url, _payload):
        return _Answer(400, {"message": "Bad code\x1b[2J\x1b]0;owned\x07 \u202eevil"})

    with pytest.raises(ValueError) as err:
        auth.code_login(ask=lambda _q: "ABCD-EFGH", say=lambda _l: None, base="https://portal.example", post=post)
    text = str(err.value)
    assert "\x1b" not in text and "\x07" not in text and "\u202e" not in text
    assert text.startswith("Bad code")
