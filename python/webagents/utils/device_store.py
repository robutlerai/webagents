"""
Where a device sign-in is kept on the device.

TWO PLACES, one secret and one not:

  * THE PRIVATE KEY goes in the secret store the CLI's own sign-in uses: the
    operating system's keystore first, else an owner-only file (0600) in an
    owner-only directory (0700). Its name is
    `agent-device:<portal host>:<agent id>`. The store accepts names made of
    letters, digits, `.`, `_` and `-`, so every other character of that name
    is written as `_` and its two hex digits (`:` is `_3a`); the mapping is
    one to one. The value is a small JSON document: the private JWK and the
    binding it belongs to.
  * `~/.robutler/agents.json` lists the sign-ins, with nothing secret in it:
    the agent's id and name, the binding id, the portal, the key's
    thumbprint. It is what `connect` and `serve` read to find out whether
    this device is signed in as an agent.

ONE KEY PER AGENT PER DEVICE. Signing in again replaces the entry; a key is
never bound twice.

AN ACCESS TOKEN, when cached at all, is a 0600 file that is never read past
its expiry and is removed with the sign-in.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from webagents.crypto.device_identity import DeviceIdentity

from .device_login import DeviceToken, portal_origin_and_host

AGENTS_FILE = "agents.json"

_PLAIN = re.compile(r"^[A-Za-z0-9.-]$")


@dataclass(frozen=True)
class DeviceSignIn:
    """One sign-in, as `agents.json` lists it. Nothing here is secret."""

    agentId: str
    username: str
    bindingId: str
    #: The platform's origin, `https://robutler.ai`.
    portal: str
    #: The platform's host, lower case, with a non-default port.
    host: str
    #: The RFC 7638 thumbprint of the device key.
    thumbprint: str
    deviceName: Optional[str] = None
    signedInAt: Optional[str] = None


def robutler_dir() -> Path:
    """`~/.robutler`."""
    return Path.home() / ".robutler"


def portal_host(url: str) -> str:
    """The host of a URL as the key is named by it: lower case, with a non-default port."""
    return portal_origin_and_host(url)[1]


def device_key_name(host: str, agent_id: str) -> str:
    """The name of a device key: `agent-device:<portal host>:<agent id>`."""
    return f"agent-device:{host.lower()}:{agent_id}"


def stored_key_name(host: str, agent_id: str) -> str:
    """`device_key_name` as the secret store files it: every character outside
    `A-Z a-z 0-9 . -` is `_` and two hex digits."""
    out = []
    for char in device_key_name(host, agent_id):
        if _PLAIN.match(char):
            out.append(char)
        else:
            out.extend(f"_{byte:02x}" for byte in char.encode("utf-8"))
    name = "".join(out)
    if len(name) > 128:
        raise ValueError("the portal host and agent id make too long a key name")
    return name


def _cli_secret_store() -> Any:
    from webagents.cli.credentials import _store

    return _store()


def _entry_key(host: str, agent_id: str) -> str:
    return f"{host.lower()}:{agent_id}"


_REQUIRED = ("agentId", "username", "bindingId", "portal", "host", "thumbprint")


def _sign_in_from(value: Any) -> Optional[DeviceSignIn]:
    if not isinstance(value, dict) or any(not isinstance(value.get(name), str) for name in _REQUIRED):
        return None
    device_name = value.get("deviceName")
    signed_in_at = value.get("signedInAt")
    return DeviceSignIn(
        **{name: value[name] for name in _REQUIRED},
        deviceName=device_name if isinstance(device_name, str) else None,
        signedInAt=signed_in_at if isinstance(signed_in_at, str) else None,
    )


class DeviceStore:
    """The sign-ins on this device. `directory` holds `agents.json` (default
    `~/.robutler`); `secrets` is anything with `get`, `set` and `delete`
    (default: the CLI's own store, keystore first, else a 0600 file)."""

    def __init__(self, directory: Optional[Path] = None, secrets: Any = None) -> None:
        self.dir = Path(directory) if directory is not None else robutler_dir()
        self._secrets = secrets

    @property
    def file(self) -> Path:
        return self.dir / AGENTS_FILE

    def _store(self) -> Any:
        return self._secrets if self._secrets is not None else _cli_secret_store()

    def _read(self) -> Dict[str, DeviceSignIn]:
        try:
            raw = self.file.read_text(encoding="utf-8")
        except OSError:
            return {}
        try:
            parsed = json.loads(raw)
        except ValueError as error:
            raise ValueError(f"{self.file} is not valid JSON. Fix it or move it aside; nothing was changed.") from error
        agents = parsed.get("agents") if isinstance(parsed, dict) else None
        out: Dict[str, DeviceSignIn] = {}
        if isinstance(agents, dict):
            for key, value in agents.items():
                entry = _sign_in_from(value)
                if entry is not None:
                    out[key] = entry
        return out

    def _write(self, agents: Dict[str, DeviceSignIn]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        document = {
            "v": 1,
            "agents": {key: {k: v for k, v in asdict(entry).items() if v is not None} for key, entry in agents.items()},
        }
        tmp = self.file.with_name(f"{self.file.name}.{os.getpid()}.{time.time_ns()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(document, indent=2) + "\n")
            os.replace(tmp, self.file)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def list(self) -> List[DeviceSignIn]:
        """Every sign-in listed on this device."""
        return list(self._read().values())

    def find(self, agent: str, portal_url: str) -> Optional[DeviceSignIn]:
        """The sign-in for an agent on a portal: by id, by `@name` or `name`,
        or by the last part of an `owner.name` username. `None` when there is
        none, or when more than one agent on that portal answers to the name."""
        host = portal_host(portal_url)
        wanted = (agent[1:] if agent.startswith("@") else agent).lower()
        if not wanted:
            return None
        on_portal = [entry for entry in self.list() if entry.host == host]
        exact = [e for e in on_portal if e.agentId.lower() == wanted or e.username.lower() == wanted]
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            return None
        by_suffix = [e for e in on_portal if e.username.lower().endswith(f".{wanted}")]
        return by_suffix[0] if len(by_suffix) == 1 else None

    def save(
        self,
        identity: DeviceIdentity,
        *,
        agent_id: str,
        username: str,
        binding_id: str,
        portal: str,
        host: str,
        device_name: Optional[str] = None,
        signed_in_at: Optional[str] = None,
    ) -> str:
        """Keep a sign-in: the key in the secret store, then the entry in
        `agents.json`. Returns where the key landed: `keystore` or `file`."""
        store = self._store()
        stored = {"v": 1, "jwk": identity.private_jwk(), "agent_id": agent_id, "binding_id": binding_id}
        result = store.set(stored_key_name(host, agent_id), json.dumps(stored, separators=(",", ":")))
        agents = self._read()
        agents[_entry_key(host, agent_id)] = DeviceSignIn(
            agentId=agent_id,
            username=username,
            bindingId=binding_id,
            portal=portal,
            host=host.lower(),
            thumbprint=identity.thumbprint,
            deviceName=device_name,
            signedInAt=signed_in_at,
        )
        self._write(agents)
        if result in ("keystore", "file"):
            return result
        return "keystore" if getattr(store, "keystore", False) else "file"

    def load(self, host: str, agent_id: str) -> Optional[Tuple[DeviceIdentity, str]]:
        """`(identity, binding id)` of a sign-in, the binding being the one
        the KEY belongs to (the secret store's own record, which wins over
        `agents.json`). `None` when this store holds no key for it."""
        raw = self._store().get(stored_key_name(host, agent_id))
        if not raw:
            return None
        try:
            stored = json.loads(raw)
            identity = DeviceIdentity.from_private_jwk(stored.get("jwk") if isinstance(stored, dict) else None)
        except ValueError as error:
            raise ValueError(
                f"the stored key {device_key_name(host, agent_id)} cannot be read. Sign in again with `robutler agent login`."
            ) from error
        binding = stored.get("binding_id")
        return identity, binding if isinstance(binding, str) else ""

    def remove(self, host: str, agent_id: str) -> None:
        """Remove a sign-in: the key, the cached token and the `agents.json` entry."""
        self._store().delete(stored_key_name(host, agent_id))
        self.clear_token(host, agent_id)
        agents = self._read()
        if agents.pop(_entry_key(host, agent_id), None) is not None:
            self._write(agents)

    # -- the optional access-token cache, for short-lived processes ---------

    def _token_file(self, host: str, agent_id: str) -> Path:
        return self.dir / "cache" / f"{stored_key_name(host, agent_id)}.token.json"

    def cache_token(self, host: str, agent_id: str, token: DeviceToken) -> None:
        """Cache an access token in an owner-only file. It is never read past its expiry."""
        file = self._token_file(host, agent_id)
        file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = file.with_name(f"{file.name}.{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(token)))
        os.chmod(tmp, 0o600)
        os.replace(tmp, file)

    def cached_token(self, host: str, agent_id: str, now: Optional[int] = None) -> Optional[DeviceToken]:
        """The cached token, or `None`: absent, unreadable, or within a minute of its expiry (it is then deleted)."""
        now_s = int(time.time()) if now is None else now
        try:
            token = DeviceToken(**json.loads(self._token_file(host, agent_id).read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return None
        if isinstance(token.access_token, str) and isinstance(token.expires_at, int) and token.expires_at - now_s > 60:
            return token
        self.clear_token(host, agent_id)
        return None

    def clear_token(self, host: str, agent_id: str) -> None:
        try:
            self._token_file(host, agent_id).unlink()
        except OSError:
            pass


def load_device_sign_in(
    agent_name: str, portal_url: str, store: Optional[DeviceStore] = None
) -> Optional[Tuple[DeviceSignIn, DeviceIdentity]]:
    """The stored sign-in for an agent on a portal, ready to sign with, or
    `None`. What `connect` and `serve` call when no other credential is
    configured. A store that cannot be read is the same as no sign-in here."""
    try:
        store = store or DeviceStore()
        sign_in = store.find(agent_name, portal_url)
        if sign_in is None:
            return None
        loaded = store.load(sign_in.host, sign_in.agentId)
        if loaded is None:
            return None
        return sign_in, loaded[0]
    except Exception:  # noqa: BLE001 - unreadable is the same as absent here
        return None


__all__ = [
    "AGENTS_FILE",
    "DeviceSignIn",
    "DeviceStore",
    "device_key_name",
    "load_device_sign_in",
    "portal_host",
    "robutler_dir",
    "stored_key_name",
]
