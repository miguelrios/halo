"""Per-seed adapters (``adapters_for``): a core given one asks it for (run_node, run_judge) on every seed it runs, and
answers that seed's model calls with them, so a judge can be bound to the instance (the replay's oracle)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from halo_env import codemode_mode, fakes
from halo_env.compile_core import CompileCore

HERE = Path(__file__).resolve().parent
FAKE = [sys.executable, str(HERE / "fake_codemode_runner.py")]
REFUND = "shop.refund_if_eligible"
RECORD = {"family_id": REFUND, "prompt_seed": 7, "unseen_seeds": [100, 200]}
CONTEXT = {"state": {"t": "x"}, "questions": {"b": {"type": "bool", "instructions": "?", "criteria": {"true": "y", "false": "n"}}}}


def _per_seed(asked: list):
    def adapters_for(family, seed):
        asked.append((family.id, seed))

        def run_judge(request):
            asked.append(("judge", seed))
            return {"answers": {"b": {"type": "noul", "noul": 0.9}}}

        return (lambda request: pytest.fail("no node call")), run_judge

    return adapters_for


def test_codemode_core_asks_for_adapters_per_seed_and_uses_them():
    asked: list = []
    core = codemode_mode.CodemodeCore("halo_env.fakes", run_judge=lambda r: pytest.fail("the fixed judge was used"),
                                      command=FAKE, adapters_for=_per_seed(asked))  # fmt: skip
    script = json.dumps({"calls": [["classify", "models.classify", [{"provider": "p", "id": "m"}, CONTEXT]]]}) + "\n"
    runs = core.run_all(script, RECORD)
    assert [r.seed for r in runs] == [100, 200, 7]
    assert asked == [(REFUND, 100), ("judge", 100), (REFUND, 200), ("judge", 200), (REFUND, 7), ("judge", 7)]


def test_compile_core_asks_for_adapters_per_seed_and_never_builds_the_fixed_pair():
    asked: list = []
    core = CompileCore(worlds="halo_env.fakes", runner="halo_env.fakes:FakeRunner", node_adapters="no.such:factory",
                       run_target=True, adapters_for=_per_seed(asked))  # fmt: skip
    runs = core.run_all(fakes.WORKFLOWS["refund-correct"], RECORD)
    assert [r.seed for r in runs] == [100, 200, 7]
    assert asked == [(REFUND, 100), (REFUND, 200), (REFUND, 7)]


def test_without_adapters_for_the_fixed_pair_answers_every_seed():
    seen: list = []
    core = codemode_mode.CodemodeCore("halo_env.fakes", run_judge=lambda r: seen.append(1) or {"answers": {"b": {"type": "noul", "noul": 0.9}}},
                                      command=FAKE)  # fmt: skip
    script = json.dumps({"calls": [["classify", "models.classify", [{"provider": "p", "id": "m"}, CONTEXT]]]}) + "\n"
    assert [r.seed for r in core.run_all(script, RECORD)] == [100, 200, 7] and len(seen) == 3
