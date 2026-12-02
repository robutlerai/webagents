"""A `--json` failure also says so on stderr, in one human line (2026-12-02).

The twin of typescript/tests/unit/cli/json-failure-stderr.test.ts. A pipe can
swallow the stdout envelope whole (`robutler app status --json | grep -m1 '"id"'`
while signed out showed nothing at all), so `fail` and the agent command write
one line on stderr too. Stdout still carries exactly one document.
"""

import json

import pytest
import typer

from webagents.cli.agent_command import AgentDeps, run_agent
from webagents.cli.output import fail, json_failure_line


def test_line_is_message_then_fix_on_one_line():
    assert json_failure_line("Not signed in.", "Run `robutler login`.") == "Error: Not signed in. Run `robutler login`."
    assert json_failure_line("The command failed.") == "Error: The command failed."
    assert json_failure_line("two\nlines", "and\r\n a fix") == "Error: two lines and a fix"


def test_fail_writes_one_document_and_one_stderr_line(capsys):
    with pytest.raises(typer.Exit) as raised:
        fail("not_signed_in", "You are not signed in to [robutler.ai].", "Run `robutler login`.")
    assert raised.value.exit_code == 1
    captured = capsys.readouterr()
    doc = json.loads(captured.out)
    assert doc == {
        "ok": False,
        "error": {"code": "not_signed_in", "message": "You are not signed in to [robutler.ai].", "fix": "Run `robutler login`."},
    }
    # Brackets survive: the line is written plainly, never read as rich markup.
    assert captured.err == "Error: You are not signed in to [robutler.ai]. Run `robutler login`.\n"


def test_agent_command_json_failure_says_it_on_stderr():
    out, err = [], []
    deps = AgentDeps(base_url="https://robutler.example", token=None, out=out.append, err=err.append)
    code = run_agent(["frobnicate", "@a", "--json"], deps)
    assert code != 0
    assert len(out) == 1
    doc = json.loads(out[0])
    assert doc["ok"] is False
    assert err == [json_failure_line(doc["error"]["message"], doc["error"].get("fix", ""))]
