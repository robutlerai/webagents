"""`webagents lib add` (webagents/cli/lib_command.py), the twin of typescript/tests/unit/cli/lib-command.test.ts."""

import json
from typing import Any, Dict, List, Tuple

import pytest

from webagents.cli.lib_command import LibAddIo, add_lib, describe_lib_result, is_lib_spec, npm_pins_of, run_lib_add


def platform(answer):
    calls: List[Tuple[str, Dict[str, str], Any]] = []

    def post(url: str, headers: Dict[str, str], body: bytes):
        payload = json.loads(body)
        calls.append((url, headers, payload))
        status, b, hdrs = answer(payload["spec"])
        return status, hdrs, b

    return calls, post


@pytest.mark.parametrize("s", ["littlejsengine@1.31.0", "@babylonjs/core@8.0.0", "x@1.0.0-rc.1"])
def test_specs(s):
    assert is_lib_spec(s)


@pytest.mark.parametrize("s", ["littlejsengine", "littlejsengine@latest", "x@^1.0.0", "Three@1.0.0", "x@1.0.0+esm", "gh:a/b@1.0.0"])
def test_not_specs(s):
    assert not is_lib_spec(s)


def test_npm_pins_of():
    manifest = {"libs": {"littlejsengine": "npm:littlejsengine@1.31.0", "three": "npm:three@0.186.1#" + "a" * 64, "shared": "release/3", "yjs": "npm:lib0@1.0.0", "bad": 42}}
    assert npm_pins_of(manifest) == (["littlejsengine@1.31.0", "three@0.186.1"], ["shared", "yjs", "bad"])
    assert npm_pins_of({}) == ([], [])
    assert npm_pins_of(None) == ([], [])


def test_add_lib_posts_with_bearer():
    calls, post = platform(lambda s: (201, {"status": "released", "root": "c" * 64, "pin": f"npm:{s}", "license": "MIT"}, {}))
    r = add_lib(post, "https://robutler.ai/", "tok", "littlejsengine@1.31.0")
    assert calls == [("https://robutler.ai/api/libraries/vendor", {"Content-Type": "application/json", "Accept": "application/json", "Authorization": "Bearer tok"}, {"spec": "littlejsengine@1.31.0"})]
    assert r.ok and r.status == "released" and r.license == "MIT"
    assert '"libs": { "littlejsengine": "npm:littlejsengine@1.31.0" }' in describe_lib_result(r)


def test_add_lib_refusal_and_retry_after():
    _, post = platform(lambda s: (429, {"error": "quota", "message": "at most 10 a day"}, {"retry-after": "3600"}))
    r = add_lib(post, "https://robutler.ai", "tok", "littlejsengine@1.31.0")
    assert (r.ok, r.error, r.retry_after_sec) == (False, "quota", 3600)
    assert describe_lib_result(r) == "littlejsengine@1.31.0  not added: at most 10 a day (try again in 3600s)"


def test_add_lib_sends_nothing_for_a_bad_spec_and_survives_the_network():
    calls, post = platform(lambda s: (500, None, {}))
    assert add_lib(post, "u", "tok", "x@latest").error == "invalid_spec"
    assert calls == []

    def broken(*_a):
        raise OSError("ECONNREFUSED")

    assert add_lib(broken, "u", "tok", "x@1.0.0").error == "network"


def test_run_lib_add_from_widget_json():
    out: List[str] = []
    err: List[str] = []
    files = {"widget.json": json.dumps({"libs": {"littlejsengine": "npm:littlejsengine@1.31.0", "shared": "release/2", "gplthing": "npm:gplthing@1.0.0"}})}
    calls, post = platform(lambda s: (422, {"error": "refused", "message": "licence GPL-3.0"}, {}) if s.startswith("gplthing") else (200, {"status": "existing", "root": "e" * 64}, {}))
    io = LibAddIo(out=out.append, err=err.append, read_file=lambda p: files[p])
    ok = run_lib_add(post, "u", "tok", ["littlejsengine@1.31.0"], "widget.json", None, io)
    assert not ok
    assert [c[2]["spec"] for c in calls] == ["littlejsengine@1.31.0", "gplthing@1.0.0"]
    assert any("left alone: shared" in l for l in out)
    assert any("gplthing@1.0.0  not added: licence GPL-3.0" in l for l in err)


def test_run_lib_add_refusals():
    calls, post = platform(lambda s: (500, None, {}))
    io = LibAddIo(out=lambda l: None, err=lambda l: None, read_file=lambda p: (_ for _ in ()).throw(OSError("ENOENT")))
    assert not run_lib_add(post, "u", "tok", [], "nope.json", None, io)
    assert not run_lib_add(post, "u", "tok", [], None, None, io)
    assert not run_lib_add(post, "u", "tok", ["a@1.0.0", "b@1.0.0"], None, "sha512-x", io)
    assert calls == []


# `lib create|link|transfer|push|release` live in the TypeScript CLI only (2026-12-01). This CLI declares them with the
# same words, for test_cli_parity, and refuses each by name: exit 1, and one `Lib:NotInPython` document under --json.
@pytest.mark.parametrize(
    "args",
    [
        ["create", "my-lib"],
        ["link", "my-lib", "o/r", "--path", "lib"],
        ["transfer", "my-lib", "@ada"],
        ["push", "shared", "--ref", "v1.0.0"],
        ["release", "shared", "--ref", "v1.0.0", "--expect-commit", "abc", "--dry-run"],
    ],
)
def test_owner_and_release_commands_name_the_typescript_cli(args):
    from typer.testing import CliRunner

    from webagents.cli.main import app

    plain = CliRunner().invoke(app, ["lib", *args])
    assert plain.exit_code == 1
    assert f"`lib {args[0]}` is in the TypeScript CLI (npm package webagents)" in plain.output
    as_json = CliRunner().invoke(app, ["--json", "lib", *args])
    assert as_json.exit_code == 1
    doc = json.loads(as_json.stdout)
    assert doc["ok"] is False and doc["error"]["code"] == "Lib:NotInPython"
