"""halo_env.cli_compiler: Runner.compile through the pinned agentrun-dsl CLI. The CLI is a stand-in script run by
this Python (no Node, no compiler build), placed at ``<pin>/dist/cli.mjs`` like the real one."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from halo_env import cli_compiler
from halo_env.cli_compiler import CliCompiler, CompilerFault

STUB = """\
import json, sys
argv = sys.argv[1:]
assert argv[:2] == ["compile-script", "-"] and argv[2] == "--tools", argv
tools = json.load(open(argv[3]))
source = sys.stdin.read()
if "FAULT" in source:
    sys.stderr.write("compiler fault: boom"); sys.exit(2)
if "NOJSON" in source:
    print("not json"); sys.exit(0)
if "bad" in source:
    print(json.dumps({"ok": False, "diagnostics": [{"line": 1, "column": 1, "code": "x", "reason": "no"}], "facts": {}})); sys.exit(1)
print(json.dumps({"ok": True, "workflow": {"name": "w", "tools": [t["name"] for t in tools]}, "diagnostics": [], "facts": {"tools": []}}))
"""


@pytest.fixture()
def cli(tmp_path):
    path = tmp_path / cli_compiler.PIN / "dist" / "cli.mjs"
    path.parent.mkdir(parents=True)
    path.write_text(STUB)
    return path


def test_the_cli_result_comes_back_unchanged(cli):
    compiler = CliCompiler(str(cli), sys.executable)
    ok = compiler("return 1;", [{"name": "get_order"}])
    assert ok == {"ok": True, "workflow": {"name": "w", "tools": ["get_order"]}, "diagnostics": [], "facts": {"tools": []}}
    bad = compiler("bad", [])  # exit 1: diagnostics, still a result
    assert bad["ok"] is False and bad["diagnostics"][0]["code"] == "x"


def test_a_compiler_fault_raises(cli):
    compiler = CliCompiler(str(cli), sys.executable)
    with pytest.raises(CompilerFault, match="exited 2: compiler fault: boom"):
        compiler("FAULT", [])
    with pytest.raises(CompilerFault, match="no JSON"):
        compiler("NOJSON", [])


def test_the_pin_is_enforced_and_recorded(cli, tmp_path, monkeypatch):
    monkeypatch.delenv("HALO_COMPILER_PIN", raising=False)
    other = tmp_path / "0fc9ad1f4e" / "dist" / "cli.mjs"
    other.parent.mkdir(parents=True)
    other.write_text(STUB)
    with pytest.raises(CompilerFault, match="build 0fc9ad1f4e, the pin is 842ec2db70"):
        CliCompiler(str(other), sys.executable)
    monkeypatch.delenv("HALO_COMPILER_CLI", raising=False)
    with pytest.raises(CompilerFault, match="HALO_COMPILER_CLI"):
        CliCompiler(None, sys.executable)
    meta = CliCompiler(str(cli), sys.executable).meta
    assert meta["pin"] == "842ec2db70" and meta["via"] == "cli" and meta["node"].startswith("Python")
    assert meta["sha256"] == hashlib.sha256(cli.read_bytes()).hexdigest()
    assert meta["cli"] == f"{cli.parts[-4]}/842ec2db70/dist/cli.mjs"  # no machine path in run meta
    assert str(Path.home()) not in json.dumps(meta)


def test_the_runner_compiles_through_the_cli(cli, monkeypatch):
    monkeypatch.setenv("HALO_COMPILER_CLI", str(cli))
    monkeypatch.setenv("HALO_COMPILER_NODE", sys.executable)
    runner = cli_compiler.CliCompileRunner()
    from halo_env import js_format

    js_format.require_compiler(runner)
    assert runner.compile("return 1;", [])["ok"] and runner.compiler_meta()["pin"] == cli_compiler.PIN
