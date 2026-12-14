"""Workflow mode decides, code mode is the comparison arm (HILLCLIMB.md 4ffe494): one script, two executors, so the
model must read the same prompts under both. Offline: renders every spec eval under both modes; no request."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

CARD = Path(__file__).resolve().parents[1] / "cards" / "eval-q3b" / "prompt_parity.py"


def _parity():
    spec = importlib.util.spec_from_file_location("prompt_parity", CARD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_workflow_argv_swaps_only_the_mode_and_tag():
    pp = _parity()
    got = pp.workflow_argv(["--model", "m", "--n", "5", "--mode", "codemode", "--max_turns", "2", "--tag", "codemode__m__seed0"])
    assert got == ["--model", "m", "--n", "5", "--mode", "emit", "--format", "js", "--engine", "lite", "--max_turns", "2",
                   "--tag", "emit-js__m__seed0"]  # fmt: skip


def test_both_modes_show_the_same_prompts_on_every_spec_eval():
    pp = _parity()
    report = pp.compare(json.loads(pp.SPEC.read_text()))
    assert report["identical"], pp.text(report)
    assert {n: e["items"] for n, e in report["evals"].items()} == {"curated": 150, "heldout": 111, "dev": 80}
    assert all(e["compiler"]["commit"].startswith("fd651a1507") for e in report["evals"].values())
