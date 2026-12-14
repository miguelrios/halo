"""CompileCore.verify: a launch preflight that fails says why, so a refused dry run is a one-line diagnosis."""

from __future__ import annotations

import pytest

from halo_env import fakes
from halo_env.compile_core import CompileCore

# The bridge's answer when an untrusted host meets a workflow with a code node (agentrun_bridge.Runner.dry_run).
REFUSED = {
    "ok": False,
    "errors": [{"code": "REQUEST_INVALID", "path": "",
                "message": 'workflow "replace-damaged-goods" has code nodes, and this host runs no authored code'}],
    "report": {"status": "refused"},
}


def make_core() -> CompileCore:
    return CompileCore(worlds="halo_env.fakes", runner="halo_env.fakes:FakeRunner", node_adapters="no.such:factory")


def test_verify_passes_on_a_working_interpreter():
    make_core().verify()


def test_a_failed_dry_run_names_its_errors(monkeypatch):
    monkeypatch.setattr(fakes.FakeRunner, "dry_run", lambda self, wf, inputs=None, **kw: REFUSED)
    with pytest.raises(RuntimeError, match="known-good") as caught:
        make_core().verify()
    message = str(caught.value)
    assert "REQUEST_INVALID" in message
    assert "has code nodes" in message
    assert "refused" in message


def test_a_failed_dry_run_without_errors_still_shows_the_report(monkeypatch):
    monkeypatch.setattr(fakes.FakeRunner, "dry_run",
                        lambda self, wf, inputs=None, **kw: {"ok": False, "errors": [], "report": {"status": "timeout"}})
    with pytest.raises(RuntimeError, match="timeout"):
        make_core().verify()
