"""The gold probe's executor (lead 12-02 (ii)): spec.json records it beside the evals'. The probe runs the hand-written
gold workflows on the AgentRun interpreter, so it is workflow mode by construction; pair refuses a probe report whose
rows carry QuickJS's own counters, and labels the guardrail with where it ran."""
from __future__ import annotations

import copy
import json

import pytest

from test_evalspec import WORK, _card


def test_spec_records_the_gold_probe_executor():
    card = _card()
    probe = json.loads(card.SPEC.read_text())["gold_probe"]
    assert probe["executor"] == "workflow" and probe["argv"] is None
    assert "AgentRun interpreter" in probe["runs_on"] and "no code-mode probe" in probe["runs_on"]
    assert {k: probe[k] for k in card.GOLD_EXECUTOR} == card.GOLD_EXECUTOR


@pytest.mark.skipif(not (WORK / _card().GOLD).exists(), reason="the base gold probe is not in this tree")
def test_a_gold_probe_that_ran_in_quickjs_is_not_read(tmp_path):
    card = _card()
    spec = json.loads(card.SPEC.read_text())
    report = json.loads((WORK / card.GOLD).read_text())
    assert card.gold_executor_problem(spec, report) is None  # the base probe: interpreter counters only
    good = tmp_path / "good.json"
    good.write_text(json.dumps(report))
    guards = card.guardrails_of(spec, {}, None, model=report["model"], weights=None, gold_path=str(good),
                                gencheck_path=None, manifests=None, executor="workflow")  # fmt: skip
    assert guards["gold_probe"][1].endswith("[workflow mode: the gold workflows on the AgentRun interpreter]")
    bad = copy.deepcopy(report)
    bad["as_served"]["rows"][0]["counters"]["judge_ms"] = 12
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    fid = bad["as_served"]["rows"][0]["family_id"]
    with pytest.raises(SystemExit, match=f"NOT COMPARABLE: gold probe rows carry QuickJS counters .*: {fid}"):
        card.guardrails_of(spec, {}, None, model=report["model"], weights=None, gold_path=str(path),
                           gencheck_path=None, manifests=None, executor="workflow")  # fmt: skip
    unrecorded = {**spec, "gold_probe": {k: v for k, v in spec["gold_probe"].items() if k != "executor"}}
    assert "names no executor" in card.gold_executor_problem(unrecorded, report)
