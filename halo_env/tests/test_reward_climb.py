"""The accuracy climb's reward: any full success beats any partial one at every repair count the env allows.

The headline counts passes after repair, so a ladder that pays a first-reply 3/4 more than a 4/4 after one repair
trains against the metric. The defaults (cost_weight 0.15, repair_discount 0.8) do exactly that: 0.775 vs 0.68-0.80.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import pytest
import yaml

from halo_env.reward import STAGE_RAN, InstanceRun, RewardConfig, ladder

RECIPE = Path(__file__).resolve().parents[2] / "recipe" / "qwen3.8-27b" / "env_grpo.yaml"


def runs(k: int, passed: int, *, calls: int, tokens: int) -> list[InstanceRun]:
    return [InstanceRun(seed=i, role="unseen", status="complete", passed=i < passed,
                        counters={"model_calls": calls, "prompt_tokens": tokens}) for i in range(k)]  # fmt: skip


def full_vs_partial(cfg: RewardConfig, k: int, max_repairs: int) -> tuple[float, float]:
    """(the lowest full success, the highest partial one) over every repair count up to ``max_repairs`` and the
    cheapest and the most expensive runs."""
    costs = [(0, 0), (10**6, 10**9)]
    full = min(ladder(STAGE_RAN, runs(k, k, calls=c, tokens=t), cfg, repairs=r).objective
               for r, (c, t) in itertools.product(range(max_repairs + 1), costs))  # fmt: skip
    partial = max(ladder(STAGE_RAN, runs(k, p, calls=c, tokens=t), cfg, repairs=r).objective
                  for r, p, (c, t) in itertools.product(range(max_repairs + 1), range(k), costs))  # fmt: skip
    return full, partial


def test_the_defaults_pay_a_partial_first_reply_over_a_repaired_full_success():
    cfg = RewardConfig()
    full, partial = full_vs_partial(cfg, 4, 1)
    assert full == pytest.approx(0.8 * 0.85) and partial == pytest.approx(0.775) and full < partial
    cfg.check(4)  # no repairs: the old guard passes
    with pytest.raises(ValueError, match="repair"):
        cfg.check(4, max_repairs=1)


@pytest.mark.parametrize(("cost_weight", "repair_discount", "ok"), [
    (0.0, 1.0, True),  # the accuracy climb
    (0.15, 1.0, True),  # 0.85 > 0.775
    (0.0, 0.8, True),  # 0.8 > 0.775
    (0.0, 0.77, False),
    (0.15, 0.8, False),  # the defaults
    (0.23, 1.0, False),  # 0.77: the cost guard alone already refuses this one
])
def test_check_guards_repairs_exactly_where_the_ladder_inverts(cost_weight, repair_discount, ok):
    cfg = RewardConfig(cost_weight=cost_weight, repair_discount=repair_discount)
    full, partial = full_vs_partial(cfg, 4, 1)
    assert (full > partial) is ok
    if ok:
        cfg.check(4, max_repairs=1)
    else:
        with pytest.raises(ValueError):
            cfg.check(4, max_repairs=1)


def test_the_recipe_passes_the_accuracy_ladder():
    """The config the recipe actually passes (``environment_kwargs.ladder`` of the env GRPO yaml, which CompileEnv
    hands to RewardConfig) keeps every full success above every partial one at every allowed repair count."""
    config = yaml.safe_load(RECIPE.read_text())
    env = config["environment_kwargs"]
    assert "ladder" in env, "env_grpo.yaml passes no ladder, so the env runs the defaults (0.15, 0.8)"
    cfg = RewardConfig.from_mapping(env["ladder"])
    assert (cfg.cost_weight, cfg.repair_discount) == (0, 1)
    max_repairs = config["max_turns"] - 1
    full, partial = full_vs_partial(cfg, env["k_unseen"], max_repairs)
    assert full > partial
    cfg.check(env["k_unseen"], max_repairs=max_repairs)


FAKES = {"worlds": "halo_env.fakes", "runner": "halo_env.fakes:FakeRunner", "node_adapters": "halo_env.fakes:scripted_adapters",
         "k_unseen": 4}  # fmt: skip
CLIMB = {"cost_weight": 0, "repair_discount": 1}


def test_the_env_refuses_the_default_ladder_once_a_repair_turn_exists():
    from halo_env.compile_env import AgentRunCompileEnv

    AgentRunCompileEnv(**FAKES, max_turns=1)  # no repair turn: only the cost guard applies, and the defaults pass it
    with pytest.raises(ValueError, match="repair"):
        AgentRunCompileEnv(**FAKES, max_turns=2)
    assert AgentRunCompileEnv(**FAKES, max_turns=2, ladder=CLIMB).reward_config.repair_discount == 1
    # eval reports the ladder and never trains on it, so its records keep the defaults they were scored with
    assert AgentRunCompileEnv(**FAKES, max_turns=2, reward_guard=False).reward_config.repair_discount == 0.8


def test_the_ladder_goes_under_environment_kwargs_ladder_never_flat():
    """Halo forwards the whole environment_kwargs to the env, and an unknown key raises: a flat ``cost_weight`` never
    reaches RewardConfig."""
    from halo.environments.registry import build_environment

    import halo_env.register  # noqa: F401

    env = build_environment("agentrun_compile", {**FAKES, "max_turns": 2, "ladder": CLIMB})
    assert (env.reward_config.cost_weight, env.reward_config.repair_discount) == (0, 1)
    with pytest.raises(Exception, match="cost_weight"):
        build_environment("agentrun_compile", {**FAKES, "max_turns": 2, **CLIMB})
