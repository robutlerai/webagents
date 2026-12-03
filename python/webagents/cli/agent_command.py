"""
`robutler agent`: sign a device in as one of your agents.

    agent login <@agent|id> [--name <device name>] [--no-qr] [--portal <url>]
    agent logout <@agent|id> [--portal <url>]
    agent devices <@agent|id> [--portal <url>]

THE SECURITY MODEL, in plain words:

  * A KEY PER DEVICE. `login` makes a new Ed25519 key on this device, every
    time. The private key never leaves it: it is kept in the operating
    system's keystore (or an owner-only file where there is none).
  * THE OWNER APPROVES. The device shows a short code and a fingerprint of its
    key. The agent's owner opens the address in a browser, signs in, checks
    the fingerprint and allows it. Nothing on the device can approve itself,
    and this command never opens the browser for you: the person who allows
    it should be looking at this device.
  * SIGN OUT ENDS ACCESS. `logout` (or "Sign out" in the agent's settings)
    ends everything that key could do, at once. A key is bound once, so
    signing in again always makes a new one.

What the commands will not do: follow a redirect with a signed request, print
the private key or an access token, show an address on any host but the
portal's own, or call a sign-out done when the platform did not say so.

The TypeScript package's `robutler agent` (`typescript/src/cli/agent-command.ts`)
is the same, command for command and sentence for sentence. `run_agent` takes
everything it touches as `AgentDeps`, so the tests drive every command against
a stand-in portal with no network and no keystore.
"""

from __future__ import annotations

import json
import platform
import re
import socket
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import httpx

from webagents.crypto.device_identity import DeviceIdentity, normalize_user_code
from webagents.utils.device_login import DeviceApiError, DeviceAuthorization, DeviceClient
from webagents.utils.device_store import DeviceStore, portal_host

AGENT_USAGE = """robutler agent - sign a device in as one of your agents

Usage:
  robutler agent <command> <@agent|id> [options]

Commands:
  login <@agent|id>             Sign this device in as the agent (its owner allows it in a browser)
  logout <@agent|id>            Sign this device out and remove its key
  devices <@agent|id>           List the devices signed in as the agent

Options:
      --portal <url>            The portal to use instead of the configured one
      --json                    One JSON document on stdout, diagnostics on stderr
  -h, --help                    Show this help

  login:    --name <device name>  --no-qr
"""

# ESC-introduced sequences: CSI, OSC, and two-character escapes.
_ESCAPES = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?|\x1b[@-Z\\-_]")
# C0 and C1 controls, DEL, and the Unicode direction and invisible-format characters.
_CONTROLS = re.compile("[\u0000-\u001f\u007f-\u009f؜​-‏‪-‮⁠-⁩﻿]")


def clean(value: Any, limit: int = 2000) -> str:
    """A server string, made safe to print on one line: escape sequences,
    control characters and direction overrides are removed."""
    if isinstance(value, str):
        text = value
    elif value is None:
        text = ""
    elif isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, (int, float)):
        text = str(value)
    else:
        try:
            text = json.dumps(value)
        except (TypeError, ValueError):
            text = ""
    text = _ESCAPES.sub("", text)
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = _CONTROLS.sub("", text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


class AgentCliError(Exception):
    """What a command failed with: a stable code, one sentence, and what to do
    next when there is something to do. `exit_code`: 1 failed, 2 usage."""

    def __init__(self, code: str, message: str, fix: str = "", exit_code: int = 1) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.fix = fix
        self.exit_code = exit_code


def _usage(message: str) -> AgentCliError:
    return AgentCliError("usage", message, "Run `robutler agent --help`.", 2)


@dataclass
class AgentDeps:
    """Everything `robutler agent` touches."""

    #: The configured portal's origin. `--portal` overrides it.
    base_url: str
    #: Standard output: results.
    out: Callable[[str], None]
    #: Standard error: everything a pipeline should not capture.
    err: Callable[[str], None]
    #: The person's own CLI sign-in, or None. Sent only by `devices`.
    token: Optional[str] = None
    #: Whether standard output is a terminal: a QR is drawn only there.
    is_tty: bool = False
    #: Where sign-ins are kept. Default: the keystore and `~/.robutler/agents.json`.
    store: Optional[DeviceStore] = None
    #: Draw a QR of a text for a terminal, or None when it cannot be drawn.
    qr: Optional[Callable[[str], Optional[str]]] = None
    #: Seams for the tests.
    transport: Optional[httpx.BaseTransport] = None
    sleep: Optional[Callable[[float], None]] = None
    clock: Optional[Callable[[], float]] = None
    hostname: Callable[[], str] = socket.gethostname
    new_key: Callable[[], DeviceIdentity] = DeviceIdentity.generate
    #: This SDK's name and version, sent as `device_info.sdk`.
    sdk: Optional[str] = None


_VALUE_FLAGS = frozenset({"--name", "--portal"})
_BOOL_FLAGS = frozenset({"--json", "--no-qr"})


def parse_agent_args(argv: List[str]) -> Tuple[List[str], Dict[str, Any], bool]:
    """`(words, flags, help)`. Refuses what it does not know."""
    words: List[str] = []
    flags: Dict[str, Any] = {}
    show_help = False
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("-h", "--help"):
            show_help = True
        elif arg in _VALUE_FLAGS:
            if i + 1 >= len(argv):
                raise _usage(f"Missing value for {arg}")
            i += 1
            flags[arg] = argv[i]
        elif arg in _BOOL_FLAGS:
            flags[arg] = True
        elif arg.startswith("-") and arg != "-":
            raise _usage(f"Unknown option: {clean(arg, 60)}")
        else:
            words.append(arg)
        i += 1
    return words, flags, show_help


_FIXES = {
    "agent_not_found": "Check the name (`@agent`) or id, and that the agent is yours and active.",
    "rate_limited": "Wait a few minutes and try again.",
    "not_ready": "Signing a device in is not available on this portal yet.",
    "access_denied": "Run `robutler agent login` again if that was a mistake.",
    "expired_token": "Run `robutler agent login` again; a code lasts ten minutes.",
    "signature_expired": "Check this device's clock.",
    "device_signed_out": "Sign in again with `robutler agent login`.",
}

_UNREACHABLE_FIX = "Check the network and the portal address (`--portal`, or `webagents config get platform.url`)."


def _to_cli_error(error: BaseException) -> AgentCliError:
    if isinstance(error, AgentCliError):
        return error
    if isinstance(error, DeviceApiError):
        code = re.sub(r"[^A-Za-z0-9:_.-]", "_", clean(error.code, 80)) or "failed"
        return AgentCliError(code, clean(error.message) or "The portal refused the request.", _FIXES.get(code, ""))
    if isinstance(error, httpx.HTTPError):
        return AgentCliError("unreachable", "Could not reach the portal.", _UNREACHABLE_FIX)
    return AgentCliError("failed", clean(str(error)) or "The command failed.")


@dataclass
class _Ctx:
    deps: AgentDeps
    client: DeviceClient
    store: DeviceStore
    flags: Dict[str, Any]
    json: bool
    say: Callable[[str], None] = field(default=print)


def run_agent(argv: List[str], deps: AgentDeps) -> int:
    """Run `robutler agent <argv>`. Returns the process exit code."""
    as_json = "--json" in argv
    try:
        words, flags, show_help = parse_agent_args(argv)
        as_json = flags.get("--json") is True
        if show_help or not words:
            deps.out(AGENT_USAGE)
            return 0 if show_help else 2
        portal = flags.get("--portal")
        try:
            client = DeviceClient(portal if isinstance(portal, str) else deps.base_url, transport=deps.transport)
        except ValueError:
            raise _usage("--portal takes an http(s) address, like https://robutler.ai") from None
        if deps.clock is not None:
            client.clock = deps.clock
        if deps.sleep is not None:
            client.sleep = deps.sleep
        ctx = _Ctx(
            deps=deps,
            client=client,
            store=deps.store or DeviceStore(),
            flags=flags,
            json=as_json,
            say=deps.err if as_json else deps.out,
        )
        command, agent, extra = words[0], (words[1] if len(words) > 1 else ""), words[2:]
        if command not in ("login", "logout", "devices"):
            raise _usage(f"Unknown command: agent {clean(command, 60)}")
        if not agent:
            raise _usage(f"Name the agent: robutler agent {command} <@agent|id>")
        if extra:
            raise _usage(f"Unexpected argument: {clean(extra[0], 60)}")
        if len(agent) > 128:
            raise _usage("An agent name or id is at most 128 characters.")
        data = {"login": _login, "logout": _logout, "devices": _devices}[command](ctx, agent)
        if as_json:
            deps.out(json.dumps({"ok": True, "data": data}, indent=2))
        return 0
    except Exception as error:  # noqa: BLE001 - one sentence and an exit code, never a stack
        e = _to_cli_error(error)
        if as_json:
            body: Dict[str, Any] = {"code": e.code, "message": e.message}
            if e.fix:
                body["fix"] = e.fix
            deps.out(json.dumps({"ok": False, "error": body}, indent=2))
            from .output import json_failure_line  # lazy, as main.py imports output

            deps.err(json_failure_line(e.message, e.fix))
        else:
            deps.err(e.message)
            if e.fix:
                deps.err(e.fix)
        return e.exit_code


def _clean_device_name(raw: str) -> str:
    return clean(raw, 200).strip()[:64]


def _on_portal(ctx: _Ctx, raw: str) -> Optional[str]:
    """A URL the platform sent, if it is on the portal's own host; else None.
    Never print an address on another host."""
    try:
        parts = urlsplit(raw)
        if parts.scheme in ("http", "https") and portal_host(raw) == ctx.client.host:
            return clean(raw, 500)
    except ValueError:
        pass
    return None


def terminal_qr(text: str) -> Optional[str]:
    """A QR code in Unicode half blocks, by the optional `segno` package
    (`pip install 'webagents[qr]'`). None when the package is not installed
    or fails: the address is printed either way, so the QR is only a
    convenience."""
    try:
        import io

        import segno  # type: ignore[import-not-found]

        buffer = io.StringIO()
        segno.make(text, error="m").terminal(out=buffer, compact=True, border=1)
        drawn = buffer.getvalue()
        return drawn or None
    except Exception:  # noqa: BLE001 - absent or failing, the address is still printed
        return None


def _draw_qr(ctx: _Ctx, text: str) -> Optional[str]:
    try:
        return (ctx.deps.qr or terminal_qr)(text)
    except Exception:  # noqa: BLE001
        return None


def _login(ctx: _Ctx, agent: str) -> Dict[str, Any]:
    named = ctx.flags.get("--name")
    device_name = _clean_device_name(named if isinstance(named, str) else ctx.deps.hostname())
    if not device_name:
        raise _usage('Give the device a name: --name "Raspberry Pi 5"')
    device_info = {"os": clean(f"{platform.system()} {platform.machine()}", 64)}
    if ctx.deps.sdk:
        device_info["sdk"] = clean(ctx.deps.sdk, 64)

    # The platform's clock, so a device with none still signs inside the window.
    try:
        ctx.client.sync_clock()
    except httpx.HTTPError:
        pass

    key = ctx.deps.new_key()
    try:
        authorization: DeviceAuthorization = ctx.client.authorize(key, agent, device_name, device_info)
    except DeviceApiError as error:
        # A key is bound once. One retry with another new key; never more.
        if error.code != "key_already_bound":
            raise
        key = ctx.deps.new_key()
        authorization = ctx.client.authorize(key, agent, device_name, device_info)

    username = clean(authorization.agent_username, 80).lstrip("@")
    code = normalize_user_code(authorization.user_code)
    page = _on_portal(ctx, authorization.verification_uri)
    if not code or not page or not authorization.agent_id:
        raise AgentCliError(
            "invalid_response", f"{ctx.client.host} answered with something that is not a sign-in code for this portal."
        )
    sent = clean(authorization.fingerprint, 40)
    if sent and sent != key.fingerprint:
        raise AgentCliError("fingerprint_mismatch", "The portal's fingerprint is not this device's key. Nothing was signed in.")
    complete = _on_portal(ctx, authorization.verification_uri_complete) or f"{page}?code={code}"
    minutes = max(1, round(authorization.expires_in / 60))

    shown = username or clean(agent, 80).lstrip("@")
    ctx.say(f"To sign this device in as @{shown}, open this address in a browser, signed in as the agent's owner:")
    ctx.say("")
    ctx.say(f"  {page}")
    ctx.say("")
    ctx.say(f"and enter the code:  {code}")
    ctx.say(f"Fingerprint:         {key.fingerprint}")
    ctx.say("")
    ctx.say(
        f"Allow it only if the page shows the same fingerprint. The code lasts {minutes} minute{'' if minutes == 1 else 's'}."
    )
    if ctx.flags.get("--no-qr") is not True and ctx.deps.is_tty and not ctx.json:
        drawn = _draw_qr(ctx, complete)
        ctx.say("")
        if drawn:
            for line in drawn.rstrip("\n").split("\n"):
                ctx.say(line)
        else:
            ctx.say(f"Or open: {complete}")
    ctx.say("")
    ctx.say("Waiting for the owner to allow it...")

    try:
        token = ctx.client.poll_token(key, authorization)
    except DeviceApiError as error:
        if error.code == "access_denied":
            raise AgentCliError("access_denied", "The sign-in was not allowed.", _FIXES["access_denied"]) from None
        raise
    if token.agent_id and token.agent_id != authorization.agent_id:
        raise AgentCliError("invalid_response", "The portal answered for another agent. Nothing was stored.")

    host = ctx.client.host
    agent_id = authorization.agent_id
    final_username = clean(token.agent_username, 80).lstrip("@") or username
    now = (ctx.deps.clock or datetime.now(timezone.utc).timestamp)()
    signed_in_at = datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    # One key per agent per device: the sign-in this one replaces is signed out, best effort.
    try:
        previous = ctx.store.load(host, agent_id)
    except Exception:  # noqa: BLE001
        previous = None
    try:
        backend = ctx.store.save(
            key,
            agent_id=agent_id,
            username=final_username,
            binding_id=token.binding_id,
            portal=ctx.client.origin,
            host=host,
            device_name=device_name,
            signed_in_at=signed_in_at,
        )
    except Exception as error:  # noqa: BLE001
        # A key that cannot be kept must not stay signed in.
        try:
            ctx.client.sign_out(key, agent_id, token.binding_id)
        except Exception:  # noqa: BLE001
            pass
        raise AgentCliError(
            "not_stored",
            f"The key could not be stored on this device ({clean(str(error), 200)}), so the sign-in was undone.",
        ) from None
    if previous is not None and previous[0].thumbprint != key.thumbprint and previous[1]:
        try:
            ctx.client.sign_out(previous[0], agent_id, previous[1])
        except Exception:  # noqa: BLE001
            pass

    ctx.say(f"Signed in as @{final_username} on {host}.")
    ctx.say(
        "No OS keystore here; the key is in an owner-only file (0600)." if backend == "file" else "The key is in your OS keystore."
    )
    return {
        "agent": {"id": agent_id, "username": final_username},
        "bindingId": token.binding_id,
        "fingerprint": key.fingerprint,
        "portal": ctx.client.origin,
        "host": host,
    }


def _logout(ctx: _Ctx, agent: str) -> Dict[str, Any]:
    host = ctx.client.host
    sign_in = ctx.store.find(agent, ctx.client.origin)
    if sign_in is None:
        raise AgentCliError(
            "not_signed_in",
            f"This device is not signed in as {clean(agent, 80)} on {host}.",
            "Sign-ins on this device are listed in ~/.robutler/agents.json.",
        )
    name = clean(sign_in.username, 80)
    loaded = ctx.store.load(sign_in.host, sign_in.agentId)
    if loaded is None:
        ctx.store.remove(sign_in.host, sign_in.agentId)
        raise AgentCliError(
            "key_missing",
            f"No key for @{name} was found on this device, so it could not sign itself out. Its entry was removed.",
            f"If the device is still listed, sign it out in the agent's settings, under Devices: {ctx.client.origin}",
        )
    identity, binding_id = loaded
    try:
        signed_out = ctx.client.sign_out(identity, sign_in.agentId, binding_id or sign_in.bindingId)
    except DeviceApiError as error:
        # A key the platform does not know as a bound device key has nothing left to end.
        if error.status != 401 or error.code != "signature_agent_invalid":
            raise
        signed_out = False
    ctx.store.remove(sign_in.host, sign_in.agentId)
    ctx.say(
        f"Signed out @{name} on {host}. The key was removed from this device."
        if signed_out
        else f"@{name} was already signed out on {host}. The key was removed from this device."
    )
    return {"agent": {"id": sign_in.agentId, "username": sign_in.username}, "signedOut": signed_out, "host": host}


def _devices(ctx: _Ctx, agent: str) -> Dict[str, Any]:
    name = agent[1:] if agent.startswith("@") else agent
    try:
        body = ctx.client.list_devices(name, bearer=ctx.deps.token)
    except DeviceApiError as error:
        if error.status == 401:
            raise AgentCliError(
                "browser_only",
                "The list is in the agent's settings, under Devices. It is shown to the agent's owner in the browser.",
                f"Open {ctx.client.origin} and the agent's settings.",
            ) from None
        raise
    rows = body.get("devices") if isinstance(body.get("devices"), list) else []
    listed = [
        {
            "id": clean(row.get("id"), 80),
            "name": clean(row.get("name"), 80),
            "fingerprint": clean(row.get("fingerprint"), 40),
            "createdAt": clean(row.get("created_at"), 40),
            "lastUsedAt": clean(row.get("last_used_at"), 40),
            "lastCountry": clean(row.get("last_country"), 8),
            "signedOutAt": clean(row.get("signed_out_at"), 40),
        }
        for row in rows
        if isinstance(row, dict)
    ]
    here = {entry.bindingId for entry in ctx.store.list() if entry.host == ctx.client.host}
    if not listed:
        ctx.say("No device is signed in as this agent.")
    for d in listed:
        if d["signedOutAt"]:
            state = f"signed out {d['signedOutAt']}"
        else:
            state = f"last used {d['lastUsedAt'] or 'never'}" + (f" ({d['lastCountry']})" if d["lastCountry"] else "")
        mark = " (this device)" if d["id"] in here else ""
        ctx.say(f"{d['name'] or '(no name)'}{mark}  {d['fingerprint']}  signed in {d['createdAt'] or '?'}  {state}")
    return {"devices": listed}


def main(argv: List[str]) -> int:
    """`robutler agent <argv>` with what it needs from this machine: the
    portal the CLI is pointed at, the person's sign-in (sent only by
    `devices`), and whether a QR can be drawn."""
    from .config_store import resolve_platform_url

    base_url = resolve_platform_url()[0]
    token = None
    if "devices" in argv:
        # Only `devices` sends the person's sign-in, so only it reads the keystore.
        try:
            from .credentials import get_token

            token = get_token()
        except Exception:  # noqa: BLE001
            token = None
    sdk = "webagents-py"
    try:
        from importlib.metadata import version

        sdk = f"webagents-py/{version('webagents')}"
    except Exception:  # noqa: BLE001 - the version is a courtesy to the owner reading the list
        pass
    return run_agent(
        argv,
        AgentDeps(
            base_url=base_url,
            token=token,
            out=lambda line: print(line),
            err=lambda line: print(line, file=sys.stderr),
            is_tty=sys.stdout.isatty(),
            sdk=sdk,
        ),
    )


__all__ = ["AGENT_USAGE", "AgentCliError", "AgentDeps", "clean", "main", "parse_agent_args", "run_agent", "terminal_qr"]
