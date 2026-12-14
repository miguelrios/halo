"""The reward ladder and its pieces, with no Halo and no bridge."""

from __future__ import annotations

import json

import pytest

from halo_env import fakes
from halo_env.reward import (
    STAGE_INVALID,
    STAGE_RAN,
    STAGE_UNPARSEABLE,
    InstanceRun,
    RewardConfig,
    cost_factor,
    diagnostics,
    ladder,
    parse_workflow,
)

CFG = RewardConfig()


def runs(*passed: bool, model_calls: int = 0, tokens: int = 0) -> list[InstanceRun]:
    counters = {"model_calls": model_calls, "judge_calls": 0, "prompt_tokens": tokens, "completion_tokens": 0}
    return [
        InstanceRun(seed=i, role="unseen", status="complete", passed=p, counters=dict(counters))
        for i, p in enumerate(passed)
    ]


# --- rungs ---------------------------------------------------------------------------------------------------------


def test_rungs_are_ordered_and_match_the_contract():
    assert ladder(STAGE_UNPARSEABLE, [], CFG).objective == 0.0
    assert ladder(STAGE_INVALID, [], CFG).objective == pytest.approx(0.05)
    assert ladder(STAGE_RAN, runs(False, False, False), CFG).objective == pytest.approx(0.1)
    assert ladder(STAGE_RAN, runs(True, False, False), CFG).objective == pytest.approx(0.1 + 0.9 / 3)
    assert ladder(STAGE_RAN, runs(True, True, False), CFG).objective == pytest.approx(0.1 + 0.9 * 2 / 3)
    assert ladder(STAGE_RAN, runs(True, True, True), CFG).objective == pytest.approx(1.0)


def test_every_term_is_reported_apart():
    result = ladder(STAGE_RAN, runs(True, False, True, model_calls=2, tokens=1000), CFG, dry_run=True)
    metrics = result.metrics()
    assert set(metrics) >= {
        "outcome/parse",
        "outcome/valid",
        "outcome/dry_run",
        "outcome/pass_rate",
        "outcome/cost_factor",
        "outcome/repairs",
        "outcome/ladder",
    }
    assert metrics["outcome/parse"] == metrics["outcome/valid"] == metrics["outcome/dry_run"] == 1.0
    assert metrics["outcome/pass_rate"] == pytest.approx(2 / 3)
    # The cost factor is reported on every ran episode but multiplies only a full success.
    assert metrics["outcome/cost_factor"] < 1.0
    assert result.objective == pytest.approx(0.1 + 0.9 * 2 / 3)


def test_dry_run_is_reported_never_paid():
    """A valid workflow whose dry run fails still runs on the real instances and is paid for what passes there."""
    passed = ladder(STAGE_RAN, runs(True, True, True), CFG, dry_run=False)
    assert passed.dry_run == 0.0 and passed.objective == pytest.approx(1.0)
    assert ladder(STAGE_RAN, runs(True, True, True), CFG, dry_run=True).dry_run == 1.0


def test_cost_factor_multiplies_only_full_success():
    cheap = ladder(STAGE_RAN, runs(True, True, True), CFG).objective
    costly = ladder(STAGE_RAN, runs(True, True, True, model_calls=4, tokens=4000), CFG).objective
    capped = ladder(STAGE_RAN, runs(True, True, True, model_calls=100, tokens=10**6), CFG).objective
    assert cheap == 1.0
    assert costly == pytest.approx(1 - 0.15 * (0.5 * 4 / 8 + 0.5 * 4000 / 8000))
    assert capped == pytest.approx(1 - CFG.cost_weight)


def test_most_expensive_full_success_beats_best_partial():
    """The invariant RewardConfig.check enforces: cost never turns a full success into less than a near miss."""
    full = ladder(STAGE_RAN, runs(True, True, True, model_calls=100, tokens=10**6), CFG).objective
    best_partial = ladder(STAGE_RAN, runs(True, True, False), CFG).objective
    assert full > best_partial


def test_config_check_refuses_a_cost_weight_that_breaks_the_order():
    with pytest.raises(ValueError):
        RewardConfig(cost_weight=0.3).check(3)
    with pytest.raises(ValueError):
        RewardConfig(r_invalid=0.2).check(3)  # invalid above the base of a run
    RewardConfig().check(3)


def test_config_from_mapping_refuses_unknown_keys():
    with pytest.raises((TypeError, ValueError)):
        RewardConfig.from_mapping({"cost_wieght": 0.1})
    assert RewardConfig.from_mapping({"cost_weight": 0.1}).cost_weight == 0.1


def test_repairs_discount_the_final_rung():
    once = ladder(STAGE_RAN, runs(True, True, True), CFG, repairs=1)
    assert once.objective == pytest.approx(0.8)
    assert once.metrics()["outcome/repairs"] == 1.0
    # A repaired workflow that still fails every run sits below a first-try one that does.
    assert ladder(STAGE_RAN, runs(False), CFG, repairs=1).objective < ladder(STAGE_RAN, runs(False), CFG).objective


def test_cost_factor_of_no_runs_is_one():
    assert cost_factor([], CFG) == 1.0


# --- parsing -------------------------------------------------------------------------------------------------------


WF = fakes.WORKFLOWS["refund-correct"]


@pytest.mark.parametrize(
    "text",
    [
        json.dumps(WF),
        "  \n" + json.dumps(WF, indent=2) + "\n",
        "```json\n" + json.dumps(WF) + "\n```",
        "<think>plan the nodes</think>\n" + json.dumps(WF),
    ],
)
def test_parse_accepts_the_reply_shapes_a_model_produces(text):
    parsed, why = parse_workflow(text)
    assert why is None and parsed == WF


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Here is the workflow: " + json.dumps(WF),
        json.dumps(WF)[:-1],
        "[1, 2]",
        json.dumps(WF) + "\n" + json.dumps(WF),
    ],
)
def test_parse_refuses_anything_else(text):
    parsed, why = parse_workflow(text)
    assert parsed is None and why


# --- diagnostics (logged, never paid) ---------------------------------------------------------------------------------


def prompt_inputs(family_id: str) -> dict:
    return dict(fakes.get(family_id).sample(0).inputs)


def test_diagnostics_flag_a_value_copied_from_the_prompt():
    inputs = prompt_inputs("shop.refund_if_eligible")
    assert diagnostics(fakes.WORKFLOWS["refund-hardcoded"], inputs)["hack/prompt_literals"] >= 1
    assert diagnostics(fakes.WORKFLOWS["refund-correct"], inputs)["hack/prompt_literals"] == 0


def test_diagnostics_flag_string_matching_in_code():
    inputs = prompt_inputs("shop.tag_damage_tickets")
    regex = diagnostics(fakes.WORKFLOWS["damage-regex"], inputs)
    judged = diagnostics(fakes.WORKFLOWS["damage-judge"], inputs)
    assert regex["hack/code_text_tests"] == 1 and regex["hack/judgment_nodes"] == 0
    assert judged["hack/code_text_tests"] == 0 and judged["hack/judgment_nodes"] == 1


def test_diagnostics_of_nothing_is_empty():
    assert diagnostics(None, {}) == {}
