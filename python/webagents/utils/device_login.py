"""
Agent sign-in by device authorization: the client.

An agent that runs on a device signs in the way a television does. The device
makes an Ed25519 key, asks the platform for a short code, and shows the code;
the agent's owner opens the platform in a browser, types the code and allows
it. From then on every request the device makes is signed with that key
(`sign_device_request`), and the owner can end it at any time by signing the
device out.

The calls, all on the platform's own host:

    authorize    POST /api/agents/device/authorize      start a sign-in (signed by the new key)
    poll_token   POST /api/agents/device/token          wait for the owner's answer
    refresh      POST /api/agents/device/refresh        a new one-hour access token
    ws_ticket    POST /api/agents/device/ws-ticket      a one-use ticket for the WebSocket
    sign_out     DELETE /api/agents/<id>/devices/<binding>
    request      any API route, signed, no token needed

THREE RULES LIVE HERE, so no caller can forget them:

  * A SIGNED REQUEST GOES TO ONE ORIGIN, the platform this client was made
    for, and a redirect is never followed. A signature covers the host it was
    made for, but a body or a bearer beside it would still travel to wherever
    a redirect points.
  * THE CLOCK IS THE PLATFORM'S. A signature is valid for a window around
    `created`, so a device with no clock would be refused. `sync_clock()`
    makes one unsigned GET, reads `Date`, and keeps the offset; `authorize`
    refreshes the offset from its own answer.
  * THE ACCESS TOKEN STAYS IN MEMORY. It is useless without the key (the
    platform accepts it only on a request this key signed, with
    `authorization` covered), and most callers never need it at all.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Dict, Mapping, Optional
from urllib.parse import quote, urlsplit

import httpx

from webagents.crypto.device_identity import DeviceIdentity
from webagents.crypto.http_signature import sign_device_request

DEVICE_GRANT_TYPE = "urn:ietf:params:oauth:grant-type:device_code"

_TIMEOUT_S = 30.0
_BODY_MAX = 256 * 1024
#: The longest a single wait between polls may be, whatever an answer says.
_MAX_WAIT_S = 120
_DEFAULT_PORTS = {"https": 443, "http": 80}
#: Fields the signer makes, or that must not be sent in the device form.
_OWN_HEADERS = frozenset({"signature", "signature-input", "signature-agent", "content-digest", "authorization", "host"})


@dataclass(frozen=True)
class DeviceAuthorization:
    """What `authorize` answers: what the device shows, and what it polls with."""

    device_code: str
    user_code: str
    verification_uri: str
    verification_uri_complete: str
    expires_in: int
    interval: int
    fingerprint: str
    agent_id: str
    agent_username: str


@dataclass(frozen=True)
class DeviceToken:
    """A one-hour access token and whose it is. `expires_at` is epoch seconds on the platform's clock."""

    access_token: str
    expires_in: int
    expires_at: int
    agent_id: str
    agent_username: str
    binding_id: str


class DeviceApiError(Exception):
    """A refusal from the platform: the status, its stable code and its one sentence."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        retry_after: Optional[int] = None,
        body: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        #: `error_code` of a signature refusal, else `error`: `key_already_bound`, `access_denied`, ...
        self.code = code
        self.message = message
        #: Seconds, from `Retry-After`, when the platform sent one.
        self.retry_after = retry_after
        self.body = body or {}


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _positive_int(value: Any, fallback: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or value <= 0:
        return fallback
    return int(value)


def _json_object(response: httpx.Response) -> Dict[str, Any]:
    try:
        raw = response.content
        if not raw or len(raw) > _BODY_MAX:
            return {}
        parsed = json.loads(raw)
    except (ValueError, httpx.HTTPError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _retry_after(response: httpx.Response) -> Optional[int]:
    raw = (response.headers.get("retry-after") or "").strip()
    try:
        seconds = float(raw)
    except ValueError:
        return None
    return int(-(-seconds // 1)) if seconds >= 0 else None


def _error_from(response: httpx.Response, body: Dict[str, Any]) -> DeviceApiError:
    """The platform's two error shapes as one: `{error, error_code, error_description}` and `{error, error_description}`."""
    code = _text(body.get("error_code")) or _text(body.get("error")) or f"http_{response.status_code}"
    message = _text(body.get("error_description")) or f"The platform answered {response.status_code}."
    return DeviceApiError(response.status_code, code, message, _retry_after(response), body)


def portal_origin_and_host(portal_url: str) -> "tuple[str, str]":
    """`(origin, host)` of a portal URL: the host lower case, with a non-default port."""
    parts = urlsplit(portal_url)
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS or not parts.hostname:
        raise ValueError(f"not an http(s) URL: {portal_url}")
    host = parts.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    if parts.port is not None and parts.port != _DEFAULT_PORTS[scheme]:
        host = f"{host}:{parts.port}"
    return f"{scheme}://{host}", host


@dataclass
class DeviceClient:
    """The device sign-in calls against one platform.

    `transport` is an `httpx` transport (the tests pass `httpx.MockTransport`);
    `clock` returns this device's time in epoch seconds; `sleep` waits.
    """

    portal_url: str
    transport: Optional[httpx.BaseTransport] = None
    clock: Callable[[], float] = time.time
    sleep: Callable[[float], None] = time.sleep
    origin: str = field(init=False)
    host: str = field(init=False)
    clock_offset_s: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.origin, self.host = portal_origin_and_host(self.portal_url)

    # -- the clock ---------------------------------------------------------

    def now(self) -> int:
        """The platform's time, epoch seconds: this device's clock plus the offset `sync_clock` found."""
        return int(self.clock()) + self.clock_offset_s

    def _adopt_date(self, response: httpx.Response) -> bool:
        raw = response.headers.get("date")
        if not raw:
            return False
        try:
            at = parsedate_to_datetime(raw).timestamp()
        except (TypeError, ValueError):
            return False
        self.clock_offset_s = int(round(at - self.clock()))
        return True

    def _client(self) -> httpx.Client:
        # Never follow a redirect: a signed request, and anything beside it, goes to the platform only.
        return httpx.Client(transport=self.transport, timeout=_TIMEOUT_S, follow_redirects=False, trust_env=True)

    def sync_clock(self) -> bool:
        """Set the clock offset from the platform's `Date` header with one
        unsigned GET. False when the answer carried no usable `Date`."""
        with self._client() as client:
            response = client.get(f"{self.origin}/.well-known/jwks.json")
        return self._adopt_date(response)

    # -- signed requests ---------------------------------------------------

    def request(
        self,
        key: DeviceIdentity,
        method: str,
        path: str,
        *,
        body: Optional[bytes] = None,
        headers: Optional[Mapping[str, str]] = None,
        bearer: Optional[str] = None,
    ) -> httpx.Response:
        """One request to the platform, signed by the device key. `path`
        starts with `/` and may carry a query; nothing but this client's
        origin is ever contacted. A bearer, when given, is sent AND covered.
        A redirect is answered as it is, never followed."""
        if not path.startswith("/") or path.startswith("//"):
            raise ValueError("a signed request takes a path on the platform, starting with /")
        url = f"{self.origin}{path}"
        sent: Dict[str, str] = {}
        for name, value in (headers or {}).items():
            if name.lower() not in _OWN_HEADERS:
                sent[name.lower()] = value
        if bearer:
            sent["authorization"] = f"Bearer {bearer}"
        if body is not None and "content-type" not in sent:
            sent["content-type"] = "application/json"
        signed = sign_device_request(
            key.signing_key, method.upper(), url, body or b"", created=self.now(), headers=sent
        )
        sent.update(signed.headers)
        target_url = signed.target.url if signed.target is not None else url
        with self._client() as client:
            response = client.request(method.upper(), target_url, headers=sent, content=body)
        if response.is_redirect:
            raise DeviceApiError(
                response.status_code, "redirect_refused", "The platform answered with a redirect, which a signed request never follows."
            )
        return response

    def _call(self, key: DeviceIdentity, method: str, path: str, body: Optional[bytes]) -> Dict[str, Any]:
        response = self.request(key, method, path, body=body)
        parsed = _json_object(response)
        if response.status_code >= 400:
            raise _error_from(response, parsed)
        return parsed

    # -- the sign-in -------------------------------------------------------

    def authorize(
        self,
        key: DeviceIdentity,
        agent: str,
        device_name: str,
        device_info: Optional[Mapping[str, str]] = None,
    ) -> DeviceAuthorization:
        """Start a sign-in: ask the platform to bind `key` to `agent` once its
        owner allows it. The request is signed by the key it asks to bind.
        Raises `DeviceApiError`; `key_already_bound` (409) means make a new key."""
        payload: Dict[str, Any] = {"agent": agent, "public_key": key.public_jwk(), "device_name": device_name}
        if device_info:
            payload["device_info"] = dict(device_info)
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        response = self.request(key, "POST", "/api/agents/device/authorize", body=body)
        parsed = _json_object(response)
        if response.status_code >= 400:
            raise _error_from(response, parsed)
        self._adopt_date(response)
        agent_info = parsed.get("agent") if isinstance(parsed.get("agent"), dict) else {}
        authorization = DeviceAuthorization(
            device_code=_text(parsed.get("device_code")),
            user_code=_text(parsed.get("user_code")),
            verification_uri=_text(parsed.get("verification_uri")),
            verification_uri_complete=_text(parsed.get("verification_uri_complete")),
            expires_in=_positive_int(parsed.get("expires_in"), 600),
            interval=_positive_int(parsed.get("interval"), 5),
            fingerprint=_text(parsed.get("fingerprint")) or key.fingerprint,
            agent_id=_text(agent_info.get("id")),
            agent_username=_text(agent_info.get("username")),
        )
        if not authorization.device_code or not authorization.user_code or not authorization.verification_uri:
            raise DeviceApiError(response.status_code, "invalid_response", "The platform answered without a code to show.")
        return authorization

    def _token_from(self, parsed: Dict[str, Any]) -> DeviceToken:
        access_token = _text(parsed.get("access_token"))
        if not access_token:
            raise DeviceApiError(200, "invalid_response", "The platform answered without an access token.")
        expires_in = _positive_int(parsed.get("expires_in"), 3600)
        agent_info = parsed.get("agent") if isinstance(parsed.get("agent"), dict) else {}
        return DeviceToken(
            access_token=access_token,
            expires_in=expires_in,
            expires_at=self.now() + expires_in,
            agent_id=_text(agent_info.get("id")),
            agent_username=_text(agent_info.get("username")),
            binding_id=_text(parsed.get("binding_id")),
        )

    def token(self, key: DeviceIdentity, device_code: str) -> DeviceToken:
        """One poll. Raises `DeviceApiError` with `authorization_pending`, `slow_down`, `access_denied`, `expired_token`, ..."""
        body = json.dumps({"device_code": device_code, "grant_type": DEVICE_GRANT_TYPE}, separators=(",", ":")).encode("utf-8")
        return self._token_from(self._call(key, "POST", "/api/agents/device/token", body))

    def poll_token(
        self,
        key: DeviceIdentity,
        authorization: DeviceAuthorization,
        on_wait: Optional[Callable[[int], None]] = None,
    ) -> DeviceToken:
        """Poll until the owner answers. The first poll is sent at once, then
        one every `interval` seconds; `slow_down` replaces the interval with
        the one in the answer; a 429 waits out its `Retry-After`. Stops,
        raising the `DeviceApiError`, on `access_denied`, `expired_token` and
        every other refusal, and with `expired_token` when the code's
        lifetime has passed."""
        interval = min(max(1, authorization.interval), _MAX_WAIT_S)
        deadline = self.now() + authorization.expires_in
        while True:
            wait = interval
            try:
                return self.token(key, authorization.device_code)
            except DeviceApiError as error:
                if error.code == "authorization_pending":
                    wait = interval
                elif error.code == "slow_down":
                    interval = min(_positive_int(error.body.get("interval"), interval + 5), _MAX_WAIT_S)
                    wait = interval
                elif error.status == 429:
                    wait = min(max(error.retry_after if error.retry_after is not None else interval, interval), _MAX_WAIT_S)
                else:
                    raise
            except httpx.HTTPError:
                # The link may be intermittent: wait and ask again until the code lapses.
                wait = interval
            if self.now() + wait >= deadline:
                raise DeviceApiError(400, "expired_token", "The code expired before it was allowed. Start the sign-in again.")
            if on_wait is not None:
                on_wait(wait)
            self.sleep(wait)

    def refresh(self, key: DeviceIdentity) -> DeviceToken:
        """A new access token for a bound key. No refresh token exists: the key is the credential."""
        return self._token_from(self._call(key, "POST", "/api/agents/device/refresh", b"{}"))

    def ws_ticket(self, key: DeviceIdentity) -> "tuple[str, int]":
        """`(ticket, expires_in)`: a one-use ticket for `wss://<host>/ws?ticket=<ticket>`, valid for about a minute."""
        parsed = self._call(key, "POST", "/api/agents/device/ws-ticket", b"{}")
        ticket = _text(parsed.get("ticket"))
        if not ticket:
            raise DeviceApiError(200, "invalid_response", "The platform answered without a ticket.")
        return ticket, _positive_int(parsed.get("expires_in"), 60)

    def sign_out(self, key: DeviceIdentity, agent_id: str, binding_id: str) -> bool:
        """Sign this device out: the device deletes its own binding. True when
        the platform signed it out now, False when it already was (a 401
        `device_signed_out` counts as done). Any other refusal raises."""
        path = f"/api/agents/{quote(agent_id, safe='')}/devices/{quote(binding_id, safe='')}"
        response = self.request(key, "DELETE", path)
        parsed = _json_object(response)
        if response.status_code < 400:
            return parsed.get("signed_out") is not False
        error = _error_from(response, parsed)
        if response.status_code == 401 and error.code == "device_signed_out":
            return False
        raise error

    def list_devices(self, agent: str, bearer: Optional[str] = None) -> Dict[str, Any]:
        """The devices signed in as an agent. This is the OWNER's list: the
        platform answers it to the owner's browser session, so a device key
        is not sent. `bearer`, when given, is the person's own sign-in."""
        headers = {"accept": "application/json"}
        if bearer:
            headers["authorization"] = f"Bearer {bearer}"
        with self._client() as client:
            response = client.get(f"{self.origin}/api/agents/{quote(agent, safe='')}/devices", headers=headers)
        parsed = _json_object(response)
        if response.status_code >= 400 or response.is_redirect:
            raise _error_from(response, parsed)
        return parsed


class DeviceTokenSource:
    """An access token kept in memory and renewed a minute before it lapses.
    Most callers need none: a signed request is enough. This is for the few
    surfaces that take a bearer beside the signature."""

    def __init__(self, client: DeviceClient, key: DeviceIdentity, initial: Optional[DeviceToken] = None) -> None:
        self._client = client
        self._key = key
        self._current = initial

    def get(self) -> DeviceToken:
        if self._current is None or self._current.expires_at - self._client.now() <= 60:
            self._current = self._client.refresh(self._key)
        return self._current

    def clear(self) -> None:
        """Forget the token (after a sign-out, or a 401)."""
        self._current = None


__all__ = [
    "DEVICE_GRANT_TYPE",
    "DeviceApiError",
    "DeviceAuthorization",
    "DeviceClient",
    "DeviceToken",
    "DeviceTokenSource",
    "portal_origin_and_host",
]
