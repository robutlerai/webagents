"""`robutler agent login | logout | devices`, the device sign-in client and
the store, against a stand-in portal that VERIFIES every signature the way the
platform does: it rebuilds the signature base from the request it received and
checks the Ed25519 signature with the key the device sent. No network, no
keystore: `run_agent` takes each as a dependency. The TypeScript twin is
`typescript/tests/unit/cli/agent-command.test.ts`."""

import base64
import hashlib
import json
import re
import stat
import sys
from email.utils import formatdate
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx
import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric import ed25519

from webagents import robutler_entry
from webagents.cli import account
from webagents.cli.agent_command import AGENT_USAGE, AgentDeps, clean, parse_agent_args, run_agent
from webagents.crypto.device_identity import DeviceIdentity, device_fingerprint, device_thumbprint
from webagents.utils.device_login import DeviceApiError, DeviceClient, DeviceTokenSource
from webagents.utils.device_store import DeviceStore, device_key_name, load_device_sign_in, stored_key_name

PORTAL = "https://portal.test"
AGENT_ID = "22222222-2222-4222-8222-222222222222"
BINDING = "33333333-3333-4333-8333-333333333333"
DEVICE_CODE = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8"
ACCESS_TOKEN = "eyJhbGciOiJSUzI1NiJ9.eyJ0eXAiOiJhZ2VudF9kZXZpY2UifQ.c2ln"
EMPTY_OBJECT_DIGEST = "sha-256=:RBNvo1WzZ4oRRq0W9+hknpT7T8If536DEMBg9hyq/4o=:"
DELETE_ROUTE = f"DELETE /api/agents/{AGENT_ID}/devices/{BINDING}"

_INPUT = re.compile(
    r'^sig1=\(([^)]*)\);created=(\d+);expires=(\d+);keyid="([A-Za-z0-9_-]{43})";alg="ed25519";nonce="([^"]+)";tag="web-bot-auth"$'
)


class Seen:
    def __init__(self, request: httpx.Request) -> None:
        self.method = request.method
        self.path = request.url.raw_path.decode("ascii")
        self.headers = {k.lower(): v for k, v in request.headers.items()}
        self.body = request.content.decode("utf-8")
        #: Whether the signature verified, or why not. `unsigned` for a request with none.
        self.signature = "unsigned"
        self.keyid = ""
        self.created = 0


class Portal:
    """The stand-in portal: an `httpx` transport that records, verifies and answers by route."""

    def __init__(self) -> None:
        self.seen: List[Seen] = []
        self.routes: Dict[str, Callable[[Seen], Dict[str, Any]]] = {}
        #: thumbprint -> public JWK x, learned from D1 bodies.
        self.keys: Dict[str, str] = {}
        self.nonces: set = set()
        self.date: Optional[str] = None
        self.down = False
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("connection refused", request=request)
        seen = Seen(request)
        if "signature-input" in seen.headers:
            self._verify(request, seen)
        self.seen.append(seen)
        route = self.routes.get(f"{seen.method} {request.url.path}")
        answer = route(seen) if route else {"status": 404, "body": {"error": "not_found"}}
        headers = dict(answer.get("headers") or {})
        if self.date:
            headers["date"] = self.date
        if "body" in answer:
            return httpx.Response(answer["status"], json=answer["body"], headers=headers)
        return httpx.Response(answer["status"], headers=headers)

    def _verify(self, request: httpx.Request, seen: Seen) -> None:
        match = _INPUT.match(seen.headers["signature-input"])
        if not match:
            seen.signature = "signature_malformed"
            return
        covered_raw, created, expires, keyid, nonce = match.groups()
        seen.keyid, seen.created = keyid, int(created)
        if int(expires) - int(created) > 3600:
            seen.signature = "signature_params_invalid"
            return
        if "signature-agent" in seen.headers:
            seen.signature = "signature_agent_sent"
            return
        covered = [c.strip('"') for c in covered_raw.split(" ")]
        if seen.body and "content-digest" not in covered:
            seen.signature = "signature_coverage_insufficient"
            return
        if "authorization" in seen.headers and "authorization" not in covered:
            seen.signature = "signature_coverage_insufficient"
            return
        if seen.body:
            digest = base64.b64encode(hashlib.sha256(seen.body.encode("utf-8")).digest()).decode("ascii")
            if seen.headers.get("content-digest") != f"sha-256=:{digest}:":
                seen.signature = "content_digest_mismatch"
                return
            # D1 teaches the portal the key.
            if request.url.path == "/api/agents/device/authorize":
                x = json.loads(seen.body)["public_key"]["x"]
                if device_thumbprint({"x": x}) != keyid:
                    seen.signature = "signature_key_unknown"
                    return
                self.keys[keyid] = x
        x = self.keys.get(keyid)
        if not x:
            seen.signature = "signature_agent_invalid"
            return
        if nonce in self.nonces:
            seen.signature = "signature_replayed"
            return
        self.nonces.add(nonce)
        query = request.url.query.decode("ascii")
        values = {
            "@method": seen.method,
            "@authority": request.url.netloc.decode("ascii"),
            "@path": request.url.path,
            "@query": f"?{query}" if query else "?",
            "content-digest": seen.headers.get("content-digest", ""),
            "authorization": seen.headers.get("authorization", ""),
        }
        lines = [f'"{c}": {values[c]}' for c in covered]
        lines.append(f'"@signature-params": {seen.headers["signature-input"][len("sig1="):]}')
        signature = base64.b64decode(re.match(r"^sig1=:(.+):$", seen.headers["signature"]).group(1))
        public = ed25519.Ed25519PublicKey.from_public_bytes(base64.urlsafe_b64decode(x + "="))
        try:
            public.verify(signature, "\n".join(lines).encode("ascii"))
            seen.signature = "ok"
        except InvalidSignature:
            seen.signature = "signature_invalid"


class MemorySecrets:
    """A secret store in memory, with the store's own name rule."""

    def __init__(self) -> None:
        self.values: Dict[str, str] = {}
        self.fail = False

    def get(self, name: str) -> Optional[str]:
        return self.values.get(name)

    def set(self, name: str, value: str) -> str:
        if self.fail:
            raise RuntimeError("keystore locked")
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", name):
            raise ValueError(f"invalid secret name {name}")
        self.values[name] = value
        return "file"

    def delete(self, name: str) -> bool:
        return self.values.pop(name, None) is not None


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.portal = Portal()
        self.dir = tmp_path / "robutler"
        self.secrets = MemorySecrets()
        self.store = DeviceStore(self.dir, self.secrets)
        self.out: List[str] = []
        self.err: List[str] = []
        self.sleeps: List[float] = []

    def deps(self, **extra: Any) -> AgentDeps:
        values: Dict[str, Any] = dict(
            base_url=PORTAL,
            out=self.out.append,
            err=self.err.append,
            token=None,
            is_tty=False,
            store=self.store,
            transport=self.portal.transport,
            sleep=self.sleeps.append,
            hostname=lambda: "pi5",
            sdk="webagents-py/test",
        )
        values.update(extra)
        return AgentDeps(**values)

    def run(self, *argv: str, **extra: Any) -> int:
        return run_agent(list(argv), self.deps(**extra))

    def paths(self, path: str) -> List[Seen]:
        return [s for s in self.portal.seen if s.path == path]

    def sign_in_routes(self, polls: Optional[List[Dict[str, Any]]] = None) -> None:
        """The happy routes: D1 answers a code, D4 answers `polls` in order, then the token."""
        portal = self.portal
        portal.routes["GET /.well-known/jwks.json"] = lambda req: {"status": 200, "body": {"keys": []}}

        def authorize(req: Seen) -> Dict[str, Any]:
            if req.signature != "ok":
                return {"status": 401, "body": {"error": "Unauthorized", "error_code": req.signature, "error_description": "The signature was refused."}}
            return {
                "status": 200,
                "body": {
                    "device_code": DEVICE_CODE,
                    "user_code": "BCDF-GHJK",
                    "verification_uri": f"{PORTAL}/device",
                    "verification_uri_complete": f"{PORTAL}/device?code=BCDF-GHJK",
                    "expires_in": 600,
                    "interval": 5,
                    "fingerprint": device_fingerprint(req.keyid),
                    "agent": {"id": AGENT_ID, "username": "weather-station"},
                },
            }

        queue = list(polls or [])

        def token(req: Seen) -> Dict[str, Any]:
            if req.signature != "ok":
                return {"status": 401, "body": {"error": "Unauthorized", "error_code": req.signature}}
            if queue:
                return queue.pop(0)
            return {
                "status": 200,
                "body": {
                    "access_token": ACCESS_TOKEN,
                    "token_type": "Bearer",
                    "expires_in": 3600,
                    "agent": {"id": AGENT_ID, "username": "weather-station"},
                    "binding_id": BINDING,
                },
            }

        portal.routes["POST /api/agents/device/authorize"] = authorize
        portal.routes["POST /api/agents/device/token"] = token


PENDING = {"status": 400, "body": {"error": "authorization_pending", "error_description": "Not allowed yet.", "interval": 5}}


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


# -- arguments ---------------------------------------------------------------


def test_prints_its_help_and_exits_2_with_no_command(world: World):
    assert world.run("--help") == 0
    assert "\n".join(world.out) == AGENT_USAGE
    world.out.clear()
    assert world.run() == 2
    assert "\n".join(world.out) == AGENT_USAGE


def test_refuses_what_it_does_not_know_with_exit_2_and_no_request(world: World):
    for argv in (
        ["login"],
        ["frobnicate", "@a"],
        ["login", "@a", "--nope"],
        ["login", "@a", "extra"],
        ["login", "@a", "--portal", "not a url"],
        ["login", "@a", "--name"],
    ):
        assert world.run(*argv) == 2
    assert world.portal.seen == []
    assert parse_agent_args(["login", "@a", "--name", "Pi 5", "--no-qr"])[1]["--name"] == "Pi 5"


def test_the_help_is_the_typescript_commands_help():
    source = (Path(__file__).resolve().parents[3] / "typescript" / "src" / "cli" / "agent-command.ts").read_text(encoding="utf-8")
    assert f"export const AGENT_USAGE = `{AGENT_USAGE}`;" in source


# -- login -------------------------------------------------------------------


def test_signs_in_shows_the_address_the_code_and_the_fingerprint_polls_stores_and_says_so(world: World):
    world.sign_in_routes([PENDING])
    code = world.run("login", "@weather-station", "--name", "Raspberry Pi 5")
    assert world.err == []
    assert code == 0

    d1 = world.paths("/api/agents/device/authorize")[0]
    assert d1.signature == "ok"
    assert "signature-agent" not in d1.headers
    assert '("@method" "@authority" "@path" "@query" "content-digest")' in d1.headers["signature-input"]
    sent = json.loads(d1.body)
    assert sent["agent"] == "@weather-station"
    assert sent["device_name"] == "Raspberry Pi 5"
    assert set(sent["public_key"]) == {"kty", "crv", "x"}
    assert sent["device_info"]["sdk"] == "webagents-py/test"

    polls = world.paths("/api/agents/device/token")
    assert len(polls) == 2
    assert all(p.signature == "ok" and p.keyid == d1.keyid for p in polls)
    assert json.loads(polls[0].body) == {"device_code": DEVICE_CODE, "grant_type": "urn:ietf:params:oauth:grant-type:device_code"}
    # The first poll at once, then one interval.
    assert world.sleeps == [5]

    text = "\n".join(world.out)
    assert f"  {PORTAL}/device" in text
    assert "BCDF-GHJK" in text
    assert device_fingerprint(d1.keyid) in text
    assert world.out[-2] == "Signed in as @weather-station on portal.test."
    # Not a terminal: no QR and no prefilled address. Neither the token nor the private key is printed.
    assert "?code=" not in text
    assert ACCESS_TOKEN not in text

    name = stored_key_name("portal.test", AGENT_ID)
    assert name == f"agent-device_3aportal.test_3a{AGENT_ID}"
    stored = json.loads(world.secrets.values[name])
    assert stored["binding_id"] == BINDING
    assert re.fullmatch(r"[A-Za-z0-9_-]{43}", stored["jwk"]["d"])
    assert stored["jwk"]["d"] not in text
    file = (world.dir / "agents.json").read_text()
    assert stored["jwk"]["d"] not in file and ACCESS_TOKEN not in file
    entry = json.loads(file)["agents"][f"portal.test:{AGENT_ID}"]
    assert {k: entry[k] for k in ("agentId", "username", "bindingId", "portal", "host", "thumbprint", "deviceName")} == {
        "agentId": AGENT_ID,
        "username": "weather-station",
        "bindingId": BINDING,
        "portal": PORTAL,
        "host": "portal.test",
        "thumbprint": d1.keyid,
        "deviceName": "Raspberry Pi 5",
    }
    assert stat.S_IMODE((world.dir / "agents.json").stat().st_mode) == 0o600
    assert stat.S_IMODE(world.dir.stat().st_mode) & 0o077 == 0


def test_slow_down_replaces_the_interval_and_a_429_waits_out_retry_after(world: World):
    world.sign_in_routes(
        [
            PENDING,
            {"status": 400, "body": {"error": "slow_down", "interval": 10}},
            {"status": 429, "body": {"error": "rate_limited"}, "headers": {"retry-after": "30"}},
            PENDING,
        ]
    )
    assert world.run("login", "@weather-station") == 0
    assert world.sleeps == [5, 10, 30, 10]
    assert json.loads(world.paths("/api/agents/device/authorize")[0].body)["device_name"] == "pi5"


@pytest.mark.parametrize("error", ["access_denied", "expired_token"])
def test_stops_on_a_refusal_exit_1_and_stores_nothing(world: World, error: str):
    world.sign_in_routes([{"status": 400, "body": {"error": error, "error_description": "No."}}])
    assert world.run("login", "@weather-station") == 1
    assert "robutler agent login" in "\n".join(world.err)
    assert world.secrets.values == {}
    assert not (world.dir / "agents.json").exists()
    assert len(world.paths("/api/agents/device/token")) == 1


def test_gives_up_when_the_code_lapses_before_it_is_allowed(world: World):
    clock = [1_800_000_000.0]
    world.sign_in_routes([PENDING] * 200)

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    assert world.run("login", "@weather-station", clock=lambda: clock[0], sleep=sleep) == 1
    assert "expired" in world.err[0]
    assert len(world.paths("/api/agents/device/token")) <= 120


def test_on_409_key_already_bound_makes_a_new_key_and_retries_once_and_only_once(world: World):
    world.sign_in_routes()
    happy = world.portal.routes["POST /api/agents/device/authorize"]
    refusals = [1]

    def authorize(req: Seen) -> Dict[str, Any]:
        if refusals[0] > 0:
            refusals[0] -= 1
            return {"status": 409, "body": {"error": "key_already_bound", "error_description": "This key was bound before."}}
        return happy(req)

    world.portal.routes["POST /api/agents/device/authorize"] = authorize
    assert world.run("login", "@weather-station") == 0
    d1 = world.paths("/api/agents/device/authorize")
    assert len(d1) == 2 and d1[0].keyid != d1[1].keyid

    world.portal.seen.clear()
    world.err.clear()
    refusals[0] = 2
    assert world.run("login", "@weather-station") == 1
    assert len(world.paths("/api/agents/device/authorize")) == 2
    assert world.err[0] == "This key was bound before."


def test_shows_the_portal_error_and_a_next_step_for_an_unknown_agent(world: World):
    world.sign_in_routes()
    world.portal.routes["POST /api/agents/device/authorize"] = lambda req: {
        "status": 404,
        "body": {"error": "agent_not_found", "error_description": "No such agent.\u001b[31m"},
    }
    assert world.run("login", "@nobody", "--json") == 1
    doc = json.loads("\n".join(world.out))
    assert doc["ok"] is False
    assert doc["error"]["code"] == "agent_not_found"
    assert doc["error"]["message"] == "No such agent."
    assert doc["error"]["fix"]


def test_uses_the_platform_clock_an_unsigned_get_for_date_then_an_offset(world: World):
    world.sign_in_routes()
    # The device thinks it is 1970; the platform says otherwise.
    world.portal.date = formatdate(1_795_651_200, usegmt=True)
    assert world.run("login", "@weather-station", clock=lambda: 5.0) == 0
    first = world.portal.seen[0]
    assert (first.method, first.path, first.signature) == ("GET", "/.well-known/jwks.json", "unsigned")
    assert "authorization" not in first.headers
    assert abs(world.portal.seen[1].created - 1_795_651_200) <= 1


def test_draws_a_qr_of_the_prefilled_address_in_a_terminal_only_and_never_with_no_qr(world: World):
    world.sign_in_routes()
    drawn: List[str] = []

    def qr(text: str) -> str:
        drawn.append(text)
        return "▄▄▄\n█ █"

    assert world.run("login", "@weather-station", is_tty=True, qr=qr) == 0
    assert drawn == [f"{PORTAL}/device?code=BCDF-GHJK"]
    assert "▄▄▄" in world.out

    drawn.clear()
    assert world.run("login", "@weather-station", "--no-qr", is_tty=True, qr=qr) == 0
    assert world.run("login", "@weather-station", is_tty=False, qr=qr) == 0
    assert drawn == []

    # No QR package: the address is printed instead.
    world.out.clear()
    assert world.run("login", "@weather-station", is_tty=True, qr=lambda text: None) == 0
    assert f"Or open: {PORTAL}/device?code=BCDF-GHJK" in world.out


@pytest.mark.parametrize(
    "patch",
    [{"verification_uri": "https://evil.example/device"}, {"user_code": "ABCD-EFGH"}, {"fingerprint": "BBBB-BBBB-BBBB-BBBB"}],
    ids=["another host", "not a code", "not this key"],
)
def test_refuses_an_answer_that_is_not_a_sign_in_for_this_portal_and_this_key(world: World, patch: Dict[str, str]):
    world.sign_in_routes()
    happy = world.portal.routes["POST /api/agents/device/authorize"]

    def authorize(req: Seen) -> Dict[str, Any]:
        answer = happy(req)
        return {**answer, "body": {**answer["body"], **patch}}

    world.portal.routes["POST /api/agents/device/authorize"] = authorize
    assert world.run("login", "@weather-station") == 1
    assert "evil.example" not in "\n".join(world.out)
    assert world.paths("/api/agents/device/token") == []
    assert world.secrets.values == {}


def test_signing_in_again_replaces_the_key_and_signs_the_old_one_out(world: World):
    world.sign_in_routes()
    deleted: List[Seen] = []

    def delete(req: Seen) -> Dict[str, Any]:
        deleted.append(req)
        return {"status": 200, "body": {"ok": True, "signed_out": True}}

    world.portal.routes[DELETE_ROUTE] = delete
    assert world.run("login", "@weather-station") == 0
    first = world.paths("/api/agents/device/authorize")[0].keyid
    world.portal.seen.clear()
    assert world.run("login", "@weather-station") == 0
    second = world.paths("/api/agents/device/authorize")[0].keyid
    assert second != first
    assert len(deleted) == 1 and deleted[0].keyid == first and deleted[0].signature == "ok"
    assert world.store.load("portal.test", AGENT_ID)[0].thumbprint == second


def test_undoes_the_sign_in_when_the_key_cannot_be_stored(world: World):
    world.sign_in_routes()
    undone: List[Seen] = []

    def delete(req: Seen) -> Dict[str, Any]:
        undone.append(req)
        return {"status": 200, "body": {"ok": True, "signed_out": True}}

    world.portal.routes[DELETE_ROUTE] = delete
    world.secrets.fail = True
    assert world.run("login", "@weather-station") == 1
    assert len(undone) == 1
    assert "could not be stored" in world.err[0]


# -- logout ------------------------------------------------------------------


def signed_in(world: World) -> str:
    world.sign_in_routes()
    assert world.run("login", "@weather-station") == 0
    keyid = world.paths("/api/agents/device/authorize")[0].keyid
    world.portal.seen.clear()
    world.out.clear()
    return keyid


def test_signs_itself_out_with_a_signed_delete_then_removes_the_key_and_the_entry(world: World):
    keyid = signed_in(world)
    world.portal.routes[DELETE_ROUTE] = lambda req: {"status": 200, "body": {"ok": True, "signed_out": True}}
    assert world.run("logout", "weather-station") == 0
    assert len(world.portal.seen) == 1
    seen = world.portal.seen[0]
    assert (seen.method, seen.signature, seen.keyid, seen.body) == ("DELETE", "ok", keyid, "")
    assert "content-digest" not in seen.headers
    assert world.secrets.values == {}
    assert world.store.list() == []
    assert world.out[0] == "Signed out @weather-station on portal.test. The key was removed from this device."


def test_counts_401_device_signed_out_as_done(world: World):
    signed_in(world)
    world.portal.routes[DELETE_ROUTE] = lambda req: {
        "status": 401,
        "body": {"error": "Unauthorized", "error_code": "device_signed_out", "error_description": "This device was signed out."},
    }
    assert world.run("logout", "@weather-station", "--json") == 0
    assert json.loads("\n".join(world.out))["data"]["signedOut"] is False
    assert world.secrets.values == {}


def test_keeps_the_key_when_the_portal_cannot_be_reached_or_refuses_and_exits_1(world: World):
    signed_in(world)
    world.portal.down = True
    assert world.run("logout", "@weather-station") == 1
    assert world.err[0] == "Could not reach the portal."
    world.portal.down = False
    world.portal.routes[DELETE_ROUTE] = lambda req: {"status": 403, "body": {"error": "forbidden", "error_description": "Not your binding."}}
    assert world.run("logout", "@weather-station") == 1
    assert len(world.secrets.values) == 1
    assert len(world.store.list()) == 1


def test_a_redirect_is_never_followed_with_a_signed_request(world: World):
    signed_in(world)
    world.portal.routes[DELETE_ROUTE] = lambda req: {"status": 307, "headers": {"location": "https://evil.example/collect"}}
    assert world.run("logout", "@weather-station") == 1
    assert [s.path for s in world.portal.seen] == [f"/api/agents/{AGENT_ID}/devices/{BINDING}"]
    assert len(world.secrets.values) == 1


def test_says_so_when_this_device_is_not_signed_in_as_the_agent(world: World):
    assert world.run("logout", "@weather-station") == 1
    assert world.err[0] == "This device is not signed in as @weather-station on portal.test."
    assert world.portal.seen == []


def test_a_sign_in_on_one_portal_is_not_found_on_another(world: World):
    signed_in(world)
    assert world.run("logout", "@weather-station", "--portal", "https://other.test") == 1
    assert world.portal.seen == []
    assert len(world.secrets.values) == 1


# -- devices -----------------------------------------------------------------


def test_devices_on_401_says_where_the_list_is_exit_1(world: World):
    world.portal.routes["GET /api/agents/weather-station/devices"] = lambda req: {"status": 401, "body": {"error": "login_required"}}
    assert world.run("devices", "@weather-station") == 1
    assert world.err[0] == "The list is in the agent's settings, under Devices. It is shown to the agent's owner in the browser."
    assert PORTAL in world.err[1]
    # The owner's list is never asked for with a device key.
    assert world.portal.seen[0].signature == "unsigned"


def test_devices_prints_the_list_when_the_portal_answers_it_as_data(world: World):
    world.portal.routes["GET /api/agents/weather-station/devices"] = lambda req: {
        "status": 200,
        "body": {
            "agent": {"id": AGENT_ID, "username": "weather-station"},
            "devices": [
                {
                    "id": BINDING,
                    "name": "Pi\u001b[2J 5",
                    "fingerprint": "BCDF-GHJK-LMNP-QRST",
                    "created_at": "2026-11-26T12:00:00.000Z",
                    "last_used_at": None,
                    "last_country": "DE",
                    "signed_out_at": None,
                }
            ],
        },
    }
    assert world.run("devices", "weather-station", token="person-token") == 0
    assert world.portal.seen[0].headers["authorization"] == "Bearer person-token"
    assert world.out[0] == "Pi 5  BCDF-GHJK-LMNP-QRST  signed in 2026-11-26T12:00:00.000Z  last used never (DE)"


# -- the client --------------------------------------------------------------


def bound(world: World, **extra: Any):
    key = DeviceIdentity.generate()
    world.portal.keys[key.thumbprint] = key.public_jwk()["x"]
    return DeviceClient(PORTAL, transport=world.portal.transport, **extra), key


TOKEN_BODY = {"access_token": ACCESS_TOKEN, "token_type": "Bearer", "expires_in": 3600, "agent": {"id": AGENT_ID, "username": "w"}, "binding_id": BINDING}


def test_refresh_and_ws_ticket_send_an_empty_object_covered_by_content_digest(world: World):
    client, key = bound(world)
    world.portal.routes["POST /api/agents/device/refresh"] = lambda req: {"status": 200, "body": TOKEN_BODY}
    world.portal.routes["POST /api/agents/device/ws-ticket"] = lambda req: {"status": 200, "body": {"ticket": "wst_abc", "expires_in": 60}}
    token = client.refresh(key)
    assert (token.access_token, token.binding_id, token.expires_in) == (ACCESS_TOKEN, BINDING, 3600)
    assert client.ws_ticket(key) == ("wst_abc", 60)
    for seen in world.portal.seen:
        assert (seen.body, seen.signature) == ("{}", "ok")
        assert seen.headers["content-digest"] == EMPTY_OBJECT_DIGEST


def test_a_signed_call_needs_no_token_and_a_bearer_when_sent_is_covered(world: World):
    client, key = bound(world)
    world.portal.routes["GET /api/user"] = lambda req: {"status": 200, "body": {"id": AGENT_ID}}
    client.request(key, "GET", "/api/user")
    client.request(key, "GET", "/api/user?x=1", bearer=ACCESS_TOKEN, headers={"Authorization": "Bearer other", "Signature-Agent": "x"})
    first, second = world.portal.seen
    assert first.signature == "ok" and "authorization" not in first.headers
    assert second.signature == "ok"
    assert second.headers["authorization"] == f"Bearer {ACCESS_TOKEN}"
    assert '"@query" "authorization")' in second.headers["signature-input"]
    assert "signature-agent" not in second.headers


def test_never_leaves_the_portal(world: World):
    client, key = bound(world)
    for path in ("https://evil.example/x", "//evil.example/x"):
        with pytest.raises(ValueError):
            client.request(key, "GET", path)
    assert world.portal.seen == []
    with pytest.raises(ValueError):
        DeviceClient("ftp://portal.test")
    world.portal.routes["GET /api/user"] = lambda req: {"status": 302, "headers": {"location": "https://evil.example/"}}
    with pytest.raises(DeviceApiError) as refused:
        client.request(key, "GET", "/api/user")
    assert refused.value.code == "redirect_refused"
    assert len(world.portal.seen) == 1


def test_reads_both_error_shapes_and_retry_after(world: World):
    client, key = bound(world)
    world.portal.routes["POST /api/agents/device/refresh"] = lambda req: {
        "status": 401,
        "body": {"error": "Unauthorized", "error_code": "device_signed_out", "error_description": "Signed out."},
    }
    with pytest.raises(DeviceApiError) as refused:
        client.refresh(key)
    assert (refused.value.status, refused.value.code, str(refused.value)) == (401, "device_signed_out", "Signed out.")
    world.portal.routes["POST /api/agents/device/refresh"] = lambda req: {
        "status": 429,
        "body": {"error": "rate_limited"},
        "headers": {"retry-after": "12"},
    }
    with pytest.raises(DeviceApiError) as limited:
        client.refresh(key)
    assert (limited.value.code, limited.value.retry_after) == ("rate_limited", 12)


def test_keeps_polling_across_a_dropped_link(world: World):
    world.sign_in_routes()

    def sleep(seconds: float) -> None:
        world.portal.down = False

    client = DeviceClient(PORTAL, transport=world.portal.transport, sleep=sleep)
    key = DeviceIdentity.generate()
    authorization = client.authorize(key, "@weather-station", "pi")
    world.portal.down = True
    assert client.poll_token(key, authorization).binding_id == BINDING


def test_the_token_source_keeps_a_token_in_memory_and_renews_it_near_its_expiry(world: World):
    clock = [1_800_000_000.0]
    client, key = bound(world, clock=lambda: clock[0])
    minted = [0]

    def refresh(req: Seen) -> Dict[str, Any]:
        minted[0] += 1
        return {"status": 200, "body": {**TOKEN_BODY, "access_token": f"t{minted[0]}"}}

    world.portal.routes["POST /api/agents/device/refresh"] = refresh
    source = DeviceTokenSource(client, key)
    assert source.get().access_token == "t1"
    assert source.get().access_token == "t1"
    clock[0] += 3550
    assert source.get().access_token == "t2"


# -- the store ---------------------------------------------------------------


def test_names_the_key_encoded_for_the_secret_store_one_to_one():
    assert device_key_name("Portal.Test:8443", AGENT_ID) == f"agent-device:portal.test:8443:{AGENT_ID}"
    assert stored_key_name("portal.test:8443", AGENT_ID) == f"agent-device_3aportal.test_3a8443_3a{AGENT_ID}"
    assert stored_key_name("a_b", "x") != stored_key_name("a:b", "x")
    assert re.fullmatch(r"[A-Za-z0-9._-]{1,128}", stored_key_name("portal.test", AGENT_ID))


def test_finds_a_sign_in_by_id_by_name_and_by_the_last_part_of_owner_name_per_portal(world: World):
    key = DeviceIdentity.generate()
    world.store.save(key, agent_id=AGENT_ID, username="alice.helper", binding_id=BINDING, portal=PORTAL, host="portal.test")
    assert world.store.find("@alice.helper", PORTAL).agentId == AGENT_ID
    assert world.store.find("helper", PORTAL).agentId == AGENT_ID
    assert world.store.find(AGENT_ID, PORTAL).username == "alice.helper"
    assert world.store.find("helper", "https://other.test") is None
    assert world.store.find("elper", PORTAL) is None
    other = DeviceIdentity.generate()
    world.store.save(other, agent_id="44444444-4444-4444-8444-444444444444", username="bob.helper", binding_id="b2", portal=PORTAL, host="portal.test")
    # Two agents answer to the short name: neither is chosen.
    assert world.store.find("helper", PORTAL) is None
    assert world.store.load("portal.test", AGENT_ID)[0].thumbprint == key.thumbprint


def test_refuses_to_rewrite_an_agents_json_it_cannot_read(world: World):
    world.dir.mkdir(parents=True)
    (world.dir / "agents.json").write_text("{ not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        world.store.save(DeviceIdentity.generate(), agent_id=AGENT_ID, username="w", binding_id=BINDING, portal=PORTAL, host="portal.test")
    assert (world.dir / "agents.json").read_text() == "{ not json"


def test_caches_an_access_token_in_a_0600_file_and_never_reads_it_past_its_expiry(world: World):
    client, key = bound(world, clock=lambda: 1_999_996_400.0)
    world.portal.routes["POST /api/agents/device/refresh"] = lambda req: {"status": 200, "body": TOKEN_BODY}
    token = client.refresh(key)
    assert token.expires_at == 2_000_000_000
    world.store.cache_token("portal.test", AGENT_ID, token)
    file = world.dir / "cache" / f"{stored_key_name('portal.test', AGENT_ID)}.token.json"
    assert stat.S_IMODE(file.stat().st_mode) == 0o600
    assert world.store.cached_token("portal.test", AGENT_ID, now=1_999_990_000).access_token == ACCESS_TOKEN
    assert world.store.cached_token("portal.test", AGENT_ID, now=1_999_999_990) is None
    assert not file.exists()


def test_both_sdks_write_the_same_agents_json(world: World):
    """The file is shared by the TypeScript CLI: the same keys, in camel case."""
    world.store.save(DeviceIdentity.generate(), agent_id=AGENT_ID, username="w", binding_id=BINDING, portal=PORTAL, host="portal.test", device_name="pi")
    document = json.loads((world.dir / "agents.json").read_text())
    assert document["v"] == 1
    assert set(document["agents"][f"portal.test:{AGENT_ID}"]) == {"agentId", "username", "bindingId", "portal", "host", "thumbprint", "deviceName"}


# -- connect and serve pick the sign-in up -----------------------------------


def test_the_real_store_keeps_the_key_in_an_owner_only_file_where_there_is_no_keystore(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("WEBAGENTS_SECRETS_BACKEND", "file")
    monkeypatch.delenv("WEBAGENTS_PROFILE", raising=False)
    monkeypatch.delenv("WEBAGENTS_SECRETS_DIR", raising=False)
    key = DeviceIdentity.generate()
    real = DeviceStore()
    assert real.dir == tmp_path / ".robutler"
    assert real.save(key, agent_id=AGENT_ID, username="alice.helper", binding_id=BINDING, portal=PORTAL, host="portal.test") == "file"
    sign_in, identity = load_device_sign_in("helper", PORTAL)
    assert identity.thumbprint == key.thumbprint and sign_in.bindingId == BINDING
    assert load_device_sign_in("helper", "https://other.test") is None
    assert load_device_sign_in("stranger", PORTAL) is None
    secrets_dir = tmp_path / ".webagents" / "secrets"
    assert stat.S_IMODE(secrets_dir.stat().st_mode) & 0o077 == 0
    files = [p for p in secrets_dir.iterdir() if p.is_file()]
    assert files and all(stat.S_IMODE(p.stat().st_mode) & 0o077 == 0 for p in files)


def test_the_portal_skill_opens_the_socket_with_a_device_sign_in(world: World, tmp_path, monkeypatch):
    import asyncio

    from webagents.agents.skills.robutler.portal_connect import skill as portal_skill

    key = DeviceIdentity.generate()
    monkeypatch.setattr(portal_skill, "find_device_credential", lambda name, url: (key.signing_key, "alice.helper") if name == "helper" else None)

    async def scenario() -> None:
        skill = portal_skill.PortalConnectSkill({"portal_ws_url": "wss://portal.test/ws", "autostart": False})
        skill.portal_ws_url = "wss://portal.test/ws"
        skill.agents = [{"name": "helper", "token": ""}]
        started: List[bool] = []

        async def no_socket() -> None:
            started.append(True)

        monkeypatch.setattr(skill, "_connect_and_serve", no_socket)
        await skill.start()
        await asyncio.sleep(0)
        assert started == [True]
        assert skill._device_active is True
        headers = skill._sign_upgrade_as_device()
        assert sorted(headers) == ["Signature", "Signature-Input"]
        assert f'keyid="{key.thumbprint}"' in headers["Signature-Input"]
        assert '("@method" "@authority" "@path" "@query");' in headers["Signature-Input"]

        # With no sign-in for the agent, the refusal names the way in.
        stranger = portal_skill.PortalConnectSkill({"portal_ws_url": "wss://portal.test/ws", "autostart": False})
        stranger.agents = [{"name": "stranger", "token": ""}]
        with pytest.raises(portal_skill.PortalCredentialError, match="robutler agent login"):
            await stranger.start()

    asyncio.run(scenario())
    # The handshake verifies as the platform verifies it.
    world.portal.keys[key.thumbprint] = key.public_jwk()["x"]
    world.portal.routes["GET /ws"] = lambda req: {"status": 200}
    from webagents.crypto.http_signature import sign_device_request

    signed = sign_device_request(key.signing_key, "GET", "https://portal.test/ws")
    with httpx.Client(transport=world.portal.transport) as client:
        client.get("https://portal.test/ws", headers=signed.headers)
    assert world.portal.seen[-1].signature == "ok"


# -- `robutler agent` and the retired key exchange ---------------------------


def test_robutler_agent_runs_the_agent_command(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["robutler", "agent", "--help"])
    with pytest.raises(SystemExit) as done:
        robutler_entry.main()
    assert done.value.code == 0
    assert capsys.readouterr().out == AGENT_USAGE + "\n"


def _answer(status: int, body: Any) -> Callable[..., httpx.Response]:
    return lambda *args, **kwargs: httpx.Response(status, json=body, request=httpx.Request("POST", "https://portal.test/api/auth/cli/token"))


def test_shows_the_portal_sentence_for_403_key_exchange_retired(monkeypatch):
    sentence = "API keys are no longer exchanged here. Run `robutler login`,\u001b[31m or `robutler agent login <agent>`."
    monkeypatch.setattr(httpx, "post", _answer(403, {"error": "key_exchange_retired", "error_description": sentence}))
    assert account.validate_key(PORTAL, "rok_key") == {
        "ok": False,
        "retired": True,
        "reason": "API keys are no longer exchanged here. Run `robutler login`, or `robutler agent login <agent>`.",
    }


def test_leaves_every_other_refusal_as_it_was(monkeypatch):
    monkeypatch.setattr(httpx, "post", _answer(403, {"error": "forbidden"}))
    assert account.validate_key(PORTAL, "rok_key") == {"ok": False, "reason": "the portal rejected that key"}
    monkeypatch.setattr(httpx, "post", _answer(401, {}))
    assert account.validate_key(PORTAL, "rok_key") == {"ok": False, "reason": "the portal rejected that key"}


def test_clean_removes_what_could_move_the_cursor_or_hide_text():
    assert clean("a\u001b[31mb‮c\r\nd") == "abc d"
    assert clean(None) == "" and clean(5) == "5"
