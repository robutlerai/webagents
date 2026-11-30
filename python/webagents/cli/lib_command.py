"""
`webagents lib add` / `robutler lib add`: add third-party npm packages as libraries apps can pin.

The Python twin of `typescript/src/cli/lib-command.ts`, with the same requests and the same lines:

    lib add <package>@<exact version> [...]
    lib add --from widget.json          every "npm:" pin the app declares in "libs"
    lib add <pkg>@<ver> --integrity <sha512-...>

Each package goes to the platform's `POST /api/libraries/vendor` under the CLI's sign-in. The platform does every
check itself (an exact version, the registry's own tarball and sha512, an allowed licence, size limits); this only
names the packages and reports the answers. It exits non-zero when any package was refused.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

_SPEC_RE = re.compile(r"^(?:@[a-z0-9][a-z0-9._~-]*/)?[a-z0-9][a-z0-9._~-]*@\d+\.\d+\.\d+(?:-[0-9A-Za-z][0-9A-Za-z.-]*)?$")


def is_lib_spec(s: str) -> bool:
    return len(s) <= 260 and bool(_SPEC_RE.match(s))


def npm_pins_of(manifest: Any) -> Tuple[List[str], List[str]]:
    """The npm packages a widget.json pins, and the names of the other pins (left alone)."""
    specs: List[str] = []
    skipped: List[str] = []
    libs = manifest.get("libs") if isinstance(manifest, dict) else None
    if not isinstance(libs, dict):
        return specs, skipped
    for name, raw in libs.items():
        if not isinstance(raw, str) or not raw.startswith("npm:"):
            skipped.append(name)
            continue
        spec = raw[4:].split("#")[0]
        at = spec.rfind("@")
        if at <= 0 or spec[:at] != name or not is_lib_spec(spec):
            skipped.append(name)
            continue
        if spec not in specs:
            specs.append(spec)
    return specs, skipped


@dataclass
class LibAddResult:
    spec: str
    ok: bool
    status: Optional[str] = None
    root: Optional[str] = None
    pin: Optional[str] = None
    license: Optional[str] = None
    error: Optional[str] = None
    message: Optional[str] = None
    retry_after_sec: Optional[int] = None

    def as_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"spec": self.spec, "ok": self.ok}
        for key, value in (("status", self.status), ("root", self.root), ("pin", self.pin), ("license", self.license), ("error", self.error), ("message", self.message), ("retryAfterSec", self.retry_after_sec)):
            if value is not None:
                out[key] = value
        return out


#: (url, headers, body) -> (status, headers, parsed JSON or None). The tests pass a fake platform.
Post = Callable[[str, Dict[str, str], bytes], Tuple[int, Dict[str, str], Any]]


def urllib_post(url: str, headers: Dict[str, str], body: bytes) -> Tuple[int, Dict[str, str], Any]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=300) as res:  # noqa: S310 - the platform URL the CLI is configured for
            status, hdrs, raw = res.status, {k.lower(): v for k, v in res.headers.items()}, res.read(1 << 20)
    except urllib.error.HTTPError as e:
        status, hdrs, raw = e.code, {k.lower(): v for k, v in (e.headers or {}).items()}, e.read(1 << 20)
    try:
        return status, hdrs, json.loads(raw.decode("utf-8")) if raw else None
    except ValueError:
        return status, hdrs, None


def _str(v: Any) -> Optional[str]:
    return v[:600] if isinstance(v, str) else None


def add_lib(post: Post, base_url: str, token: Optional[str], spec: str, integrity: Optional[str] = None) -> LibAddResult:
    if not is_lib_spec(spec):
        return LibAddResult(spec, False, error="invalid_spec", message=f"{spec[:120]} is not <package>@<exact version> (for example littlejsengine@1.31.0)")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    payload = {"spec": spec, "integrity": integrity} if integrity else {"spec": spec}
    try:
        status, hdrs, body = post(base_url.rstrip("/") + "/api/libraries/vendor", headers, json.dumps(payload).encode("utf-8"))
    except Exception as e:  # noqa: BLE001 - a network failure is a result, not a crash
        return LibAddResult(spec, False, error="network", message=f"could not reach {base_url}: {e}")
    b = body if isinstance(body, dict) else {}
    if status in (200, 201):
        st = b.get("status") if b.get("status") in ("released", "existing", "unchanged") else None
        return LibAddResult(spec, True, status=st, root=_str(b.get("root")), pin=_str(b.get("pin")), license=_str(b.get("license")))
    retry: Optional[int] = None
    try:
        retry = int(hdrs.get("retry-after", "")) or None
    except ValueError:
        retry = None
    message = _str(b.get("message")) or ("sign in first: robutler login (in CI, set WEBAGENTS_TOKEN to a platform key)" if status == 401 else f"the platform answered {status}")
    return LibAddResult(spec, False, error=_str(b.get("error")) or f"http_{status}", message=message, retry_after_sec=retry)


def describe_lib_result(r: LibAddResult) -> str:
    if r.ok:
        what = "added" if r.status == "released" else "already added"
        pkg = r.spec[: r.spec.rfind("@")]
        lic = f" ({r.license})" if r.license else ""
        root = f", release {r.root[:12]}" if r.root else ""
        return f'{r.spec}  {what}{lic}{root}. Pin it in widget.json: "libs": {{ {json.dumps(pkg)}: {json.dumps(r.pin or "npm:" + r.spec)} }}'
    wait = f" (try again in {r.retry_after_sec}s)" if r.retry_after_sec else ""
    return f"{r.spec}  not added: {r.message or r.error}{wait}"


@dataclass
class LibAddIo:
    out: Callable[[str], None]
    err: Callable[[str], None]
    read_file: Callable[[str], str]
    results: List[LibAddResult] = field(default_factory=list)


def run_lib_add(post: Post, base_url: str, token: Optional[str], args: List[str], from_file: Optional[str], integrity: Optional[str], io: LibAddIo) -> bool:
    specs = list(args)
    if from_file:
        try:
            manifest = json.loads(io.read_file(from_file))
        except (OSError, ValueError) as e:
            io.err(f"{from_file}: not readable JSON ({e})")
            return False
        pinned, skipped = npm_pins_of(manifest)
        if skipped:
            io.out(f"{from_file}: not npm packages, left alone: {', '.join(skipped)}")
        for s in pinned:
            if s not in specs:
                specs.append(s)
        if not specs:
            io.out(f'{from_file}: no npm package pins in "libs"')
    if not specs:
        if not from_file:
            io.err("name a package: robutler lib add <package>@<exact version>, or --from widget.json")
        return bool(from_file)
    if integrity and len(specs) != 1:
        io.err("--integrity goes with exactly one package")
        return False
    for s in specs:
        r = add_lib(post, base_url, token, s, integrity)
        io.results.append(r)
        (io.out if r.ok else io.err)(describe_lib_result(r))
    return all(r.ok for r in io.results)
