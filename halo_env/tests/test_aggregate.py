"""Eval aggregation math, by hand-computed expectations."""

from __future__ import annotations

import math

import pytest

from halo_env.aggregate import episode_cost, group_summaries, markdown_table, summarize


def rec(solved, *, family="f1", split="dev", calls=1, tokens=100, wall=1.0, wf_calls=0, wf_tokens=0, wf_wall=0.0, compile=None, invalid=False):
    return {
        "family_id": family,
        "split": split,
        "solved": solved,
        "invalid": invalid,
        "policy": {"calls": calls, "prompt_tokens": tokens, "completion_tokens": 0, "tokens": tokens, "wall_s": wall},
        "workflow": {"llm_calls": wf_calls, "tokens": wf_tokens, "wall_s": wf_wall},
        "compile": compile,
    }


def test_episode_cost_adds_policy_and_workflow():
    cost = episode_cost(rec(True, calls=1, tokens=2000, wall=3.0, wf_calls=2, wf_tokens=300, wf_wall=0.5))
    assert cost == {
        "model_calls": 3.0,
        "tokens": 2300.0,
        "latency_s": 3.5,
        "run_model_calls": 2.0,
        "run_tokens": 300.0,
        "run_latency_s": 0.5,
    }


def test_success_rate_leaves_generation_errors_out():
    s = summarize([rec(True), rec(False), rec(None), rec(True), rec(False, invalid=True)])
    assert s["episodes"] == 5 and s["scored"] == 4 and s["generation_errors"] == 1
    assert s["solved"] == 2 and s["success_rate"] == pytest.approx(0.5)
    assert s["invalid"] == 1


def test_per_solved_and_amortized_costs():
    rows = [
        rec(True, calls=2, tokens=1000, wall=2.0),
        rec(True, calls=4, tokens=3000, wall=4.0),
        rec(False, calls=10, tokens=8000, wall=10.0),
        rec(None, calls=99, tokens=99999, wall=99.0),  # a generation error costs nothing in either view
    ]
    s = summarize(rows)
    assert s["per_solved"] == {"model_calls": 3.0, "tokens": 2000.0, "latency_s": 3.0}
    assert s["amortized"] == {"model_calls": 8.0, "tokens": 6000.0, "latency_s": 8.0}


def test_nothing_solved_has_no_cost_per_solve():
    s = summarize([rec(False), rec(False)])
    assert s["success_rate"] == 0.0
    assert s["per_solved"]["model_calls"] is None and s["amortized"]["tokens"] is None


def test_empty_bucket():
    s = summarize([rec(None)])
    assert s["success_rate"] is None and s["scored"] == 0


def test_run_only_and_compile_means_for_emit():
    c = {"objective": 1.0, "pass_rate": 1.0, "parse": 1, "valid": 1, "dry_run": 1}
    rows = [
        rec(True, calls=1, tokens=3000, wf_calls=1, wf_tokens=200, compile=c),
        rec(True, calls=2, tokens=5000, wf_calls=3, wf_tokens=400, compile={**c, "objective": 0.8}),
        rec(False, compile={"objective": 0.05, "pass_rate": 0.0, "parse": 1, "valid": 0, "dry_run": 0}),
    ]
    s = summarize(rows)
    assert s["run_only"] == {"model_calls": 2.0, "tokens": 300.0, "latency_s": 0.0}
    assert s["compile"]["objective"] == pytest.approx((1.0 + 0.8 + 0.05) / 3)
    assert s["compile"]["valid"] == pytest.approx(2 / 3)
    assert "run_only" not in summarize([rec(True)])


def test_grouping_by_split_and_family():
    rows = [rec(True, family="a", split="dev"), rec(False, family="b", split="dev"), rec(True, family="a", split="heldout_family")]
    g = group_summaries(rows)
    assert set(g) == {"dev", "heldout_family"}
    assert g["dev"]["all"]["success_rate"] == 0.5
    assert g["dev"]["families"]["a"]["success_rate"] == 1.0 and g["dev"]["families"]["b"]["success_rate"] == 0.0
    assert set(g["heldout_family"]["families"]) == {"a"}


def test_markdown_has_one_row_per_family_plus_totals():
    rows = [rec(True, family="a"), rec(False, family="b")]
    table = markdown_table(group_summaries(rows), title="t")
    lines = [line for line in table.splitlines() if line.startswith("| dev")]
    assert len(lines) == 3
    assert "50.0%" in lines[0] and "**all**" in lines[0]
    assert not any(math.isnan(0.0) for _ in lines)


# --- failure modes and ambiguous items (the headline columns) -----------------------------------------------------


def eff(rec_, *, stage="ran", calls=2, changed=False, correct=None, ambiguous=False):
    rec_["effects"] = {"stage": stage, "tool_calls": calls, "changed": changed, "state_correct": correct, "ambiguous": ambiguous}
    return rec_


def test_failure_modes_partition_the_failed_episodes():
    records = [
        eff(rec(True), changed=True, correct=True),                     # solved: in no failure bucket
        eff(rec(False), changed=True, correct=False),                   # wrong or partial writes
        eff(rec(False), changed=True, correct=False, calls=5),          # wrong or partial writes
        eff(rec(False), changed=True, correct=True),                    # right writes, wrong output
        eff(rec(False), changed=False, calls=3),                        # read, then nothing written
        eff(rec(False), stage="invalid", calls=0, changed=False),       # caught by validation
        eff(rec(False), stage="unparseable", calls=0, changed=False),   # caught at parse
        rec(False),                                                     # an older record: unknown
        eff(rec(False, invalid=True), changed=True, correct=False),     # the host failed: in no bucket
        eff(rec(None), changed=True, correct=False),                    # generation error: in no bucket
    ]
    f = summarize(records)["failures"]
    assert f["failed"] == 7
    assert (f["wrong_writes"], f["right_writes_wrong_output"], f["no_writes"], f["writes_unknown"]) == (2, 1, 3, 1)
    assert f["wrong_writes"] + f["right_writes_wrong_output"] + f["writes_unchecked"] + f["no_writes"] + f["writes_unknown"] == 7
    assert (f["before_tool_call"], f["after_tool_call"], f["after_writes"], f["tool_calls_unknown"]) == (2, 4, 3, 1)
    assert f["before_tool_call_by_stage"] == {"invalid": 1, "unparseable": 1}


def test_ambiguous_items_are_handed_over_wrongly_acted_on_or_left():
    records = [
        eff(rec(True), changed=True, correct=True, ambiguous=True),     # handed over and answered
        eff(rec(False), changed=True, correct=True, ambiguous=True),    # handed over, output wrong
        eff(rec(False), changed=True, correct=False, ambiguous=True),   # acted as if the text were clear
        eff(rec(False), changed=False, ambiguous=True),                 # did nothing
        eff(rec(False), stage="invalid", calls=0, changed=False, ambiguous=True),
        eff(rec(True), changed=True, correct=True),                     # not ambiguous
        eff(rec(False, invalid=True), changed=False, ambiguous=True),   # the host failed: left out
    ]
    a = summarize(records)["ambiguous"]
    assert a == {"items": 5, "solved": 1, "handed_over": 2, "wrong_action": 1, "no_action": 2, "unknown": 0}


def test_records_without_effects_summarize_as_none_not_zero():
    s = summarize([rec(True), rec(False)])
    assert s["failures"] is None and s["ambiguous"] is None
    assert "wrong/partial writes" not in markdown_table(group_summaries([rec(False)]), title="t")


def test_the_failure_table_prints_counts_and_shares():
    records = [eff(rec(False), changed=True, correct=False), eff(rec(False), stage="invalid", calls=0, changed=False, ambiguous=True)]
    md = markdown_table(group_summaries(records), title="t")
    assert "| dev | **all** | 2 | 1 (50%) | 0 (0%) | 1 (50%) | 1 (50%) | 1 (50%) | 1 (50%) | 1 | 0 (0%) | 0 (0%) | 1 (100%) |" in md


def test_all_solved_with_effects_reports_zero_failures():
    f = summarize([eff(rec(True), changed=True, correct=True)])["failures"]
    assert f["failed"] == 0 and f["wrong_writes"] == 0 and f["before_tool_call"] == 0
