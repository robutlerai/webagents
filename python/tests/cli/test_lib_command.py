"""`webagents lib add` (webagents/cli/lib_command.py), the twin of typescript/tests/unit/cli/lib-command.test.ts."""

import json
from typing import Any, Dict, List, Tuple

import pytest

from webagents.cli.lib_command import (
    LibAddChoices,
    LibAddIo,
    LibAddResult,
    add_lib,
    describe_lib_result,
    ext_pins_of,
    is_lib_spec,
    lib_spec_source,
    npm_pins_of,
    run_lib_add,
    split_list,
)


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


# Other sources and the admin choices (2026-12-01): the cases of lib-command.test.ts "other sources and choices", so the
# two CLIs send the same request and print the same line.
C = "b" * 40


@pytest.mark.parametrize("s,src", [(f"gh:OlofK/serv@{C}", "gh"), (f"hf:onnx-community/whisper-base@{C}", "hf"), ("pypi:scikit-fem==11.0.0", "pypi"), ("pypi:numpy==2.0.0rc1", "pypi")])
def test_other_sources(s, src):
    assert lib_spec_source(s) == src


@pytest.mark.parametrize("s", ["gh:olofk/serv@main", "gh:olofk/serv@v1.2.0", "gh:olofk/serv@f200eb2e", "gh:olofk/serv@" + "B" * 40, "hf:org/repo@main", f"pdk:sky130@{C}", "pypi:numpy>=2.0", "pypi:numpy==2.*"])
def test_a_full_commit_or_an_exact_version_only(s):
    assert not is_lib_spec(s)


def test_a_branch_or_tag_is_refused_before_anything_is_sent():
    calls, post = platform(lambda s: (500, None, {}))
    r = add_lib(post, "https://robutler.ai", "tok", "gh:olofk/serv@main")
    assert (r.ok, r.error) == (False, "invalid_spec")
    assert "full 40-character commit" in r.message
    assert calls == []


def test_ext_pins_of_takes_pins_keyed_by_their_library_never_pdk():
    manifest = {
        "libs": {
            "gh/olofk/serv": f"gh:olofk/serv@{C}#" + "a" * 64,
            "pypi/scikit-fem": "pypi:scikit_fem==11.0.0",
            "model/onnx-community/whisper-base": f"hf:onnx-community/whisper-base@{C}",
            "pdk/sky130_fd_sc_hd": f"pdk:sky130_fd_sc_hd@{C}",
            "gh/someone/else": f"gh:olofk/serv@{C}",
            "three": "npm:three@0.186.1",
        }
    }
    assert ext_pins_of(manifest) == (
        [f"gh:olofk/serv@{C}", "pypi:scikit_fem==11.0.0", f"hf:onnx-community/whisper-base@{C}"],
        ["pdk/sky130_fd_sc_hd", "gh/someone/else", "three"],
    )


def test_choices_are_sent_as_fields_and_the_line_has_the_full_root_and_served_path():
    root = "d" * 64
    calls, post = platform(lambda s: (201, {"status": "released", "root": root, "library": "gh/olofk/serv", "served": f"/lib/gh/olofk/serv/{root}/", "pin": f"gh:olofk/serv@{C}", "license": "ISC"}, {}))
    r = add_lib(post, "https://robutler.ai", "tok", f"gh:olofk/serv@{C}", None, LibAddChoices(only=["rtl/"], suffix=[".v"], licence_accepted=None))
    assert calls[0][2] == {"spec": f"gh:olofk/serv@{C}", "only": ["rtl/"], "suffix": [".v"]}
    assert describe_lib_result(r) == f'gh:olofk/serv@{C}  added (ISC), release {root}, served at /lib/gh/olofk/serv/{root}/. Pin it in widget.json: "libs": {{ "gh/olofk/serv": "gh:olofk/serv@{C}" }}'


def test_every_choice_has_the_typescript_field_name():
    choices = LibAddChoices(only=["a/"], suffix=[".v"], licence_file="LICENSE", licence_accepted="CERN-OHL-S-2.0", wheel="x.whl", pdk="sky130")
    assert choices.as_fields() == {"only": ["a/"], "suffix": [".v"], "licenceFile": "LICENSE", "licenceAccepted": "CERN-OHL-S-2.0", "wheel": "x.whl", "pdk": "sky130"}
    assert LibAddChoices(only=[]).as_fields() == {}


def test_an_npm_result_prints_the_full_root_and_its_served_path():
    root = "c" * 64
    r = LibAddResult("three@0.186.1", True, status="existing", root=root, library="npm/three", pin="npm:three@0.186.1")
    assert describe_lib_result(r) == f'three@0.186.1  already added, release {root}, served at /lib/npm/three/{root}/. Pin it in widget.json: "libs": {{ "three": "npm:three@0.186.1" }}'


def test_a_declared_file_set_is_said():
    r = LibAddResult(f"gh:olofk/serv@{C}", True, status="released", root="e" * 64, library="gh/olofk/serv", declared=True)
    assert ", files as the repository declares them in robutler-lib.json, release " in describe_lib_result(r)
    assert r.as_json()["declared"] is True


def test_the_platform_refusal_is_passed_through_word_for_word():
    message = "this repository declares no file set (robutler-lib.json at that commit), so a platform admin picks one. Nothing was added."
    _, post = platform(lambda s: (422, {"error": "operator_only", "message": message}, {}))
    r = add_lib(post, "https://robutler.ai", "tok", f"gh:olofk/serv@{C}")
    assert describe_lib_result(r) == f"gh:olofk/serv@{C}  not added: {message}"


def test_from_collects_every_kind_and_a_choice_goes_with_one_library_only():
    files = {"widget.json": json.dumps({"libs": {"three": "npm:three@0.186.1", "gh/olofk/serv": f"gh:olofk/serv@{C}", "shared": "release/2"}})}
    out: List[str] = []
    calls, post = platform(lambda s: (200, {"status": "existing", "root": "e" * 64, "pin": s}, {}))
    assert run_lib_add(post, "u", "tok", [], "widget.json", None, LibAddIo(out=out.append, err=lambda l: None, read_file=lambda p: files[p]))
    assert [c[2]["spec"] for c in calls] == ["three@0.186.1", f"gh:olofk/serv@{C}"]
    assert any("left alone: shared" in l for l in out)
    calls2, post2 = platform(lambda s: (500, None, {}))
    quiet = LibAddIo(out=lambda l: None, err=lambda l: None, read_file=lambda p: files[p])
    assert not run_lib_add(post2, "u", "tok", [], "widget.json", None, quiet, LibAddChoices(only=["a/"]))
    assert not run_lib_add(post2, "u", "tok", ["a@1.0.0", "b@1.0.0"], None, None, quiet, LibAddChoices(licence_accepted="X"))
    assert calls2 == []
    assert split_list(" rtl/, cells/ ,") == ["rtl/", "cells/"]


def test_the_command_takes_the_choices(monkeypatch):
    from typer.testing import CliRunner

    import webagents.cli.config_store as config_store
    import webagents.cli.credentials as credentials
    import webagents.cli.lib_command as lib_command
    from webagents.cli import main as cli_main

    seen: List[Any] = []

    def fake_run(post, base_url, token, args, from_file, integrity, io, choices=None):
        seen.append((base_url, token, args, choices))
        return True

    # No keychain and no platform: the command is only asked to hand the options over.
    monkeypatch.setattr(lib_command, "run_lib_add", fake_run)
    monkeypatch.setattr(credentials, "get_token", lambda *a, **k: "tok")
    monkeypatch.setattr(config_store, "resolve_platform_url", lambda *a, **k: ("https://robutler.ai", "test"))
    result = CliRunner().invoke(cli_main.app, ["lib", "add", f"gh:olofk/serv@{C}", "--only", "rtl/,cells/", "--suffix", ".v", "--licence-file", "LICENSE", "--licence-accepted", "ISC", "--pdk", "x"])
    assert result.exit_code == 0, result.output
    assert seen == [("https://robutler.ai", "tok", [f"gh:olofk/serv@{C}"], LibAddChoices(only=["rtl/", "cells/"], suffix=[".v"], licence_file="LICENSE", licence_accepted="ISC", wheel=None, pdk="x"))]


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
        ["push", "shared", "--from-dir", "lib"],
        ["release", "shared", "--version", "v1.0.0", "--expect-root", "abc", "--dry-run"],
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
