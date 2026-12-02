"""
`webagents lib add` / `robutler lib add`: add third-party libraries apps can pin, with no operator step.

The Python twin of `typescript/src/cli/lib-command.ts`, with the same requests and the same lines:

    lib add <package>@<exact version> [...]              npm packages
    lib add pypi:<package>==<exact version>              a Python wheel, as published
    lib add gh:<owner>/<repo>@<40-character commit>      files of a git commit
    lib add hf:<org>/<repo>@<40-character revision>      files of a Hugging Face model
    lib add --from widget.json                           every npm:, gh:, pypi: and hf: pin the app declares in "libs"
    lib add <pkg>@<ver> --integrity <sha512-...>         a second witness from a lockfile

A commit or a model revision has no file set "as published", so the platform takes the one the repository declares at
that exact commit in `robutler-lib.json`. A file set chosen by hand (`--only`, `--suffix`, `--licence-file`), a licence
accepted by hand (`--licence-accepted`), a wheel other than the default (`--wheel`) and a PDK name (`--pdk`) are a
platform admin's: anyone else is refused by the platform, with the reason. A commit or revision is always a full
40-character id: a branch or a tag names different files tomorrow, so it is refused here before anything is sent.

GAINED THE OTHER SOURCES AND THE CHOICES (2026-12-01): the TypeScript command took them in 0.3.12 and this one still
took npm only, so `tests/cli/test_cli_parity.py` failed on every Python version and held the Python release. The
platform does all of the work (`POST /api/libraries/vendor`), so this is the same request with the same fields, not a
pointer to the other CLI.

Each spec goes to the platform under the CLI's sign-in. The platform does every check itself (an exact version, the
upstream's own hashes, an allowed licence, size limits); this only names the libraries and reports the answers. It
exits non-zero when any library was refused.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

_SPEC_RE = re.compile(r"^(?:@[a-z0-9][a-z0-9._~-]*/)?[a-z0-9][a-z0-9._~-]*@\d+\.\d+\.\d+(?:-[0-9A-Za-z][0-9A-Za-z.-]*)?$")
#: A full commit or revision: 40 lower-case hex. Never a branch, a tag or a short hash.
_HEX40 = "[0-9a-f]{40}"
_GH_SPEC_RE = re.compile(rf"^gh:[A-Za-z0-9][A-Za-z0-9-]{{0,38}}/[A-Za-z0-9_][A-Za-z0-9._-]{{0,99}}@{_HEX40}$")
_HF_SPEC_RE = re.compile(rf"^hf:[A-Za-z0-9][A-Za-z0-9._-]{{0,95}}/[A-Za-z0-9_][A-Za-z0-9._-]{{0,95}}@{_HEX40}$")
_PYPI_SPEC_RE = re.compile(r"^pypi:[A-Za-z0-9][A-Za-z0-9._-]{0,63}==[0-9]+(?:\.[0-9]+){0,5}(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?(?:\.dev[0-9]+)?$")


def lib_spec_source(s: Any) -> Optional[str]:
    """The source a spec names: "npm" for <package>@<exact version>, or "gh", "pypi", "hf"; None when it is none."""
    if not isinstance(s, str) or len(s) > 260:
        return None
    if s.startswith("gh:"):
        return "gh" if _GH_SPEC_RE.match(s) else None
    if s.startswith("hf:"):
        return "hf" if _HF_SPEC_RE.match(s) else None
    if s.startswith("pypi:"):
        return "pypi" if _PYPI_SPEC_RE.match(s) else None
    return "npm" if _SPEC_RE.match(s) else None


def is_lib_spec(s: Any) -> bool:
    """A spec of one of the four forms, checked here only to give a quick answer; the platform checks it again."""
    return lib_spec_source(s) is not None


def _ext_library_of(spec: str) -> Optional[str]:
    """What the library a pin names is called on the platform, as the "libs" key."""
    src = lib_spec_source(spec)
    if src == "gh":
        return "gh/" + spec[3 : spec.rfind("@")].lower()
    if src == "hf":
        return "model/" + spec[3 : spec.rfind("@")].lower()
    if src == "pypi":
        return "pypi/" + re.sub(r"[-_.]+", "-", spec[5 : spec.index("==")].lower())
    return None


def _libs_of(manifest: Any) -> Optional[Dict[str, Any]]:
    libs = manifest.get("libs") if isinstance(manifest, dict) else None
    return libs if isinstance(libs, dict) else None


def npm_pins_of(manifest: Any) -> Tuple[List[str], List[str]]:
    """The npm packages a widget.json pins (frozen or not), and the names of the other pins (left alone)."""
    specs: List[str] = []
    skipped: List[str] = []
    libs = _libs_of(manifest)
    if libs is None:
        return specs, skipped
    for name, raw in libs.items():
        if not isinstance(raw, str) or not raw.startswith("npm:"):
            skipped.append(name)
            continue
        spec = raw[4:].split("#")[0]
        at = spec.rfind("@")
        # The key must be the package (the platform refuses a pin whose key is another name).
        if at <= 0 or spec[:at] != name or not is_lib_spec(spec):
            skipped.append(name)
            continue
        if spec not in specs:
            specs.append(spec)
    return specs, skipped


def ext_pins_of(manifest: Any) -> Tuple[List[str], List[str]]:
    """The gh:, pypi: and hf: pins whose key is the library the pin names. A pdk: pin is a platform admin's: skipped."""
    specs: List[str] = []
    skipped: List[str] = []
    libs = _libs_of(manifest)
    if libs is None:
        return specs, skipped
    for name, raw in libs.items():
        if not isinstance(raw, str) or not re.match(r"^(gh|pypi|hf):", raw):
            skipped.append(name)
            continue
        spec = raw.split("#")[0]
        if not is_lib_spec(spec) or _ext_library_of(spec) != name:
            skipped.append(name)
            continue
        if spec not in specs:
            specs.append(spec)
    return specs, skipped


@dataclass
class LibAddChoices:
    """The choices a platform admin may add to a spec. Anyone else is refused by the platform, which says why."""

    only: Optional[List[str]] = None
    suffix: Optional[List[str]] = None
    licence_file: Optional[str] = None
    licence_accepted: Optional[str] = None
    wheel: Optional[str] = None
    pdk: Optional[str] = None

    def chosen(self) -> bool:
        return any(v is not None for v in (self.only, self.suffix, self.licence_file, self.licence_accepted, self.wheel, self.pdk))

    def as_fields(self) -> Dict[str, Any]:
        """The request fields, with the TypeScript CLI's names; an unset choice or an empty list is not sent."""
        pairs = (("only", self.only), ("suffix", self.suffix), ("licenceFile", self.licence_file), ("licenceAccepted", self.licence_accepted), ("wheel", self.wheel), ("pdk", self.pdk))
        return {k: v for k, v in pairs if v is not None and not (isinstance(v, list) and not v)}


def split_list(value: Optional[str]) -> Optional[List[str]]:
    """`--only a,b` and `--suffix .x,.y` as lists."""
    if value is None:
        return None
    return [x.strip() for x in value.split(",") if x.strip()]


@dataclass
class LibAddResult:
    spec: str
    ok: bool
    status: Optional[str] = None
    #: The full release root (64 hex): part of the address, never shortened.
    root: Optional[str] = None
    pin: Optional[str] = None
    library: Optional[str] = None
    #: Where the release is served: /lib/<library>/<root>/.
    served: Optional[str] = None
    #: The file set is the one the repository declares in robutler-lib.json.
    declared: bool = False
    license: Optional[str] = None
    error: Optional[str] = None
    message: Optional[str] = None
    retry_after_sec: Optional[int] = None

    def as_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"spec": self.spec, "ok": self.ok}
        for key, value in (
            ("status", self.status),
            ("root", self.root),
            ("pin", self.pin),
            ("library", self.library),
            ("served", self.served),
            ("license", self.license),
            ("error", self.error),
            ("message", self.message),
            ("retryAfterSec", self.retry_after_sec),
        ):
            if value is not None:
                out[key] = value
        if self.declared:
            out["declared"] = True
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


def add_lib(
    post: Post,
    base_url: str,
    token: Optional[str],
    spec: str,
    integrity: Optional[str] = None,
    choices: Optional[LibAddChoices] = None,
) -> LibAddResult:
    """Add one library. Never raises for an answer the platform gave; a network failure is an error result."""
    if not is_lib_spec(spec):
        if re.match(r"^(gh|hf):", spec or ""):
            kind = "revision" if spec.startswith("hf:") else "commit"
            message = f"{spec[:160]} does not name a full 40-character {kind}. A branch, a tag or a short hash is refused: only a full id names one set of files."
        else:
            message = f"{spec[:120]} is not <package>@<exact version> (for example littlejsengine@1.31.0), pypi:<package>==<exact version>, gh:<owner>/<repo>@<commit> or hf:<org>/<repo>@<revision>"
        return LibAddResult(spec, False, error="invalid_spec", message=message)
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    payload: Dict[str, Any] = {"spec": spec}
    if integrity:
        payload["integrity"] = integrity
    if choices is not None:
        payload.update(choices.as_fields())
    try:
        status, hdrs, body = post(base_url.rstrip("/") + "/api/libraries/vendor", headers, json.dumps(payload).encode("utf-8"))
    except Exception as e:  # noqa: BLE001 - a network failure is a result, not a crash
        return LibAddResult(spec, False, error="network", message=f"could not reach {base_url}: {e}")
    b = body if isinstance(body, dict) else {}
    if status in (200, 201):
        st = b.get("status") if b.get("status") in ("released", "existing", "unchanged") else None
        return LibAddResult(
            spec,
            True,
            status=st,
            root=_str(b.get("root")),
            pin=_str(b.get("pin")),
            library=_str(b.get("library")),
            served=_str(b.get("served")),
            declared=b.get("declared") is True,
            license=_str(b.get("license")),
        )
    retry: Optional[int] = None
    try:
        retry = int(hdrs.get("retry-after", "")) or None
    except ValueError:
        retry = None
    if retry is not None and retry <= 0:
        retry = None
    message = _str(b.get("message")) or ("sign in first: robutler login (in CI, set WEBAGENTS_TOKEN to a platform key)" if status == 401 else f"the platform answered {status}")
    return LibAddResult(spec, False, error=_str(b.get("error")) or f"http_{status}", message=message, retry_after_sec=retry)


def describe_lib_result(r: LibAddResult) -> str:
    """The line printed for one result: the full root and the address it is served at, then the pin."""
    if r.ok:
        what = "added" if r.status == "released" else "already added"
        # The "libs" key is the package for npm, and the library's name for the other sources.
        key = r.spec[: r.spec.rfind("@")] if lib_spec_source(r.spec) == "npm" else (r.library or _ext_library_of(r.spec) or r.spec)
        served = r.served or (f"/lib/{r.library}/{r.root}/" if r.library and r.root else None)
        lic = f" ({r.license})" if r.license else ""
        declared = ", files as the repository declares them in robutler-lib.json" if r.declared else ""
        root = f", release {r.root}" if r.root else ""
        at = f", served at {served}" if served else ""
        return f'{r.spec}  {what}{lic}{declared}{root}{at}. Pin it in widget.json: "libs": {{ {json.dumps(key)}: {json.dumps(r.pin or "npm:" + r.spec)} }}'
    wait = f" (try again in {r.retry_after_sec}s)" if r.retry_after_sec else ""
    return f"{r.spec}  not added: {r.message or r.error}{wait}"


@dataclass
class LibAddIo:
    out: Callable[[str], None]
    err: Callable[[str], None]
    read_file: Callable[[str], str]
    results: List[LibAddResult] = field(default_factory=list)


def run_lib_add(
    post: Post,
    base_url: str,
    token: Optional[str],
    args: List[str],
    from_file: Optional[str],
    integrity: Optional[str],
    io: LibAddIo,
    choices: Optional[LibAddChoices] = None,
) -> bool:
    """`lib add`, whole: the specs from the arguments and --from, one request each, in order."""
    specs = list(args)
    if from_file:
        try:
            manifest = json.loads(io.read_file(from_file))
        except (OSError, ValueError) as e:
            io.err(f"{from_file}: not readable JSON ({e})")
            return False
        npm, npm_skipped = npm_pins_of(manifest)
        ext, ext_skipped = ext_pins_of(manifest)
        # A key is left alone only when neither reader took it.
        skipped = [k for k in npm_skipped if k in ext_skipped]
        if skipped:
            io.out(f"{from_file}: not npm, gh:, pypi: or hf: pins, left alone: {', '.join(skipped)}")
        for s in [*npm, *ext]:
            if s not in specs:
                specs.append(s)
        if not specs:
            io.out(f'{from_file}: no npm, gh:, pypi: or hf: pins in "libs"')
    if not specs:
        if not from_file:
            io.err("name a library: robutler lib add <package>@<exact version> (or pypi:, gh:, hf:), or --from widget.json")
        return bool(from_file)
    if integrity and len(specs) != 1:
        io.err("--integrity goes with exactly one package")
        return False
    chose = choices is not None and choices.chosen()
    # A choice is about one library's files: it never spreads over a list or a widget.json.
    if chose and (len(specs) != 1 or from_file):
        io.err("--only, --suffix, --licence-file, --licence-accepted, --wheel and --pdk go with exactly one library, named on the command line")
        return False
    for s in specs:
        r = add_lib(post, base_url, token, s, integrity, choices if chose else None)
        io.results.append(r)
        (io.out if r.ok else io.err)(describe_lib_result(r))
    return all(r.ok for r in io.results)
