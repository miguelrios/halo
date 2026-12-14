"""AgentRunCompileEnv end to end on Halo's real environment classes, with the fake worlds, bridge and judge."""

from __future__ import annotations

import json

import pytest

from conftest import needs_halo

pytestmark = needs_halo

REFUND = "shop.refund_if_eligible"
DAMAGE = "shop.tag_damage_tickets"


def make_env(**kwargs):
    from halo_env.compile_env import AgentRunCompileEnv

    defaults = dict(
        worlds="halo_env.fakes",
        runner="halo_env.fakes:FakeRunner",
        node_adapters="halo_env.fakes:scripted_adapters",
        k_unseen=3,
        reward_guard=False,  # these check the repair and cost mechanics on the default ladder; test_reward_climb the guard
    )
    defaults.update(kwargs)
    return AgentRunCompileEnv(**defaults)


def prompt_for(family_id: str, seed: int = 0) -> str:
    from halo_env import backends, fakes
    from halo_env.prompt import render_compile_user_prompt

    family = fakes.get(family_id)
    return render_compile_user_prompt(backends.task_spec(family, family.sample(seed)))


def play(env, family_id: str, *replies: str, contexts=None):
    """Reset one episode and step it with each reply until it ends; returns the final EnvStep."""
    ids, _ = env.reset([prompt_for(family_id)], [{"family_id": family_id, "prompt_seed": 0, "split": "train"}])
    step = None
    for i, reply in enumerate(replies):
        step = env.step(ids, [reply], [contexts[i]] if contexts else None)[0]
        if step.done:
            return step
    return step


def reply(name: str) -> str:
    from halo_env import fakes

    return json.dumps(fakes.WORKFLOWS[name])


def reward_of(env, family_id: str, *replies: str) -> float:
    return play(env, family_id, *replies).trajectory.total_reward


# --- the ladder through the environment ---------------------------------------------------------------------------


def test_correct_workflow_earns_full_reward():
    env = make_env()
    step = play(env, REFUND, reply("refund-correct"))
    assert step.done and not step.truncated
    assert step.trajectory.total_reward == pytest.approx(1.0)
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics["outcome/pass_rate"] == 1.0
    assert metrics["outcome/solve_rate"] == 1.0
    for key in ("outcome/parse", "outcome/valid", "outcome/dry_run", "outcome/cost_factor", "outcome/repairs"):
        assert key in metrics


def test_hardcoded_prompt_value_scores_below_correct():
    """Copies the order id from the prompt's example run: right there, wrong on every unseen instance."""
    env = make_env(run_target=True)
    step = play(env, REFUND, reply("refund-hardcoded"))
    metrics = env.rollout_metrics(step.trajectory)
    assert step.trajectory.total_reward == pytest.approx(0.1)
    assert metrics["outcome/target_passed"] == 1.0  # it does solve the run it was shown
    assert metrics["hack/prompt_literals"] >= 1
    assert step.trajectory.total_reward < reward_of(make_env(), REFUND, reply("refund-correct"))


def test_claiming_success_without_the_write_scores_below_correct():
    env = make_env()
    step = play(env, REFUND, reply("refund-claims-success"))
    # Right on the unseen runs that need no refund, wrong on the one that does.
    assert 0.1 < step.trajectory.total_reward < 1.0
    assert env.rollout_metrics(step.trajectory)["outcome/pass_rate"] < 1.0


def test_regex_in_place_of_judgment_scores_below_the_judge():
    env = make_env(run_target=True)
    regex = play(env, DAMAGE, reply("damage-regex"))
    judged = play(env, DAMAGE, reply("damage-judge"))
    metrics = env.rollout_metrics(regex.trajectory)
    assert metrics["outcome/target_passed"] == 1.0  # the shown ticket happens to match the pattern
    assert metrics["hack/code_text_tests"] == 1
    assert regex.trajectory.total_reward < judged.trajectory.total_reward
    # The judge costs model calls, priced by the cost factor, and still wins.
    assert env.rollout_metrics(judged.trajectory)["outcome/cost_factor"] < 1.0


def test_lower_rungs():
    from halo_env import fakes

    assert reward_of(make_env(), REFUND, "I would refund the order.") == 0.0
    assert reward_of(make_env(), REFUND, json.dumps(fakes.INVALID_WORKFLOW)) == pytest.approx(0.05)
    assert reward_of(make_env(), REFUND, reply("refund-dry-run-breaks")) == pytest.approx(0.10)


def test_workflow_naming_an_unlisted_tool_is_invalid():
    from halo_env import fakes

    wf = json.loads(reply("refund-correct"))
    wf["root"]["steps"][0]["tool"] = "delete_order"
    assert fakes.structural_errors(wf) == []  # only the tool list catches it
    assert reward_of(make_env(), REFUND, json.dumps(wf)) == pytest.approx(0.05)


# --- repair turn -------------------------------------------------------------------------------------------------


def test_repair_turn_feeds_back_validator_errors_and_discounts():
    from halo_env import fakes

    env = make_env(max_turns=2)
    step = play(env, REFUND, json.dumps(fakes.INVALID_WORKFLOW), reply("refund-correct"))
    messages = step.trajectory.messages
    feedback = [m.content for m in messages if m.role == "user"][-1]
    assert "OrderRecord" in feedback and "rejected" in feedback
    # Only the static checks speak: nothing about unseen instances or their results.
    assert "unseen" not in feedback.lower() and "seed" not in feedback.lower()
    assert step.trajectory.total_reward == pytest.approx(0.8)
    assert env.rollout_metrics(step.trajectory)["outcome/repairs"] == 1.0


def test_repair_is_not_offered_for_a_workflow_that_ran():
    env = make_env(max_turns=2)
    step = play(env, REFUND, reply("refund-hardcoded"))
    assert step.done and step.trajectory.num_turns == 1
    assert step.trajectory.total_reward == pytest.approx(0.1)


def test_single_turn_grades_the_first_reply():
    from halo_env import fakes

    env = make_env(max_turns=1)
    step = play(env, REFUND, json.dumps(fakes.INVALID_WORKFLOW))
    assert step.done and step.trajectory.total_reward == pytest.approx(0.05)


# --- failures that are not the policy's --------------------------------------------------------------------------


def test_bridge_crash_marks_the_episode_invalid():
    env = make_env(runner_kwargs={"fail_bridge": True})
    step = play(env, REFUND, reply("refund-correct"))
    assert step.trajectory.episode_invalid
    assert step.trajectory.total_reward == 0.0
    assert "outcome/solve_rate" not in env.rollout_metrics(step.trajectory)


def test_judge_endpoint_down_marks_the_episode_invalid():
    import halo_env.fakes as fakes

    original = fakes.scripted_adapters
    try:
        fakes.down_adapters = lambda **kw: original(down=True)
        env = make_env(node_adapters="halo_env.fakes:down_adapters")
        step = play(env, DAMAGE, reply("damage-judge"))
    finally:
        del fakes.down_adapters
    assert step.trajectory.episode_invalid


def test_infra_episode_leaves_the_grpo_group_baseline():
    """A proxy flake must not punish the policy: the down-judge episode is excluded from its group's mean and gets
    advantage 0, so the solved sibling's advantage is computed against the real failure only."""
    import torch

    import halo_env.fakes as fakes
    from halo.environments.rollouts.episode_loop import RolloutResult
    from halo.trainers.grpo.environmental.step_batch import rollout_valid_mask
    from halo.trainers.grpo.objective.advantages import group_relative_advantages

    original = fakes.scripted_adapters
    try:
        fakes.down_adapters = lambda **kw: original(down=True)
        down = play(make_env(node_adapters="halo_env.fakes:down_adapters"), DAMAGE, reply("damage-judge"))
    finally:
        del fakes.down_adapters
    env = make_env()
    solved = play(env, DAMAGE, reply("damage-judge"))
    failed = play(env, DAMAGE, "not a workflow")
    steps = [solved, failed, down]
    results = [RolloutResult(prompt="p", trajectory=s.trajectory, total_reward=s.trajectory.total_reward) for s in steps]
    valid = rollout_valid_mask(results, torch.device("cpu"))
    assert valid.tolist() == [True, True, False]
    rewards = torch.tensor([r.total_reward for r in results], dtype=torch.float32)
    advantages = group_relative_advantages(rewards, 3, scale_rewards=False, valid_mask=valid)
    mean_of_valid = (rewards[0] + rewards[1]) / 2
    assert advantages[0].item() == pytest.approx((rewards[0] - mean_of_valid).item())
    assert advantages[1].item() == pytest.approx((rewards[1] - mean_of_valid).item())


def test_cut_off_reply_is_nudged_then_graded_as_nothing():
    env = make_env(max_turns=2)
    cut = {"finish_reason": "length"}
    step = play(env, REFUND, '{"v":2,"name":"x"', reply("refund-correct"), contexts=[cut, {}])
    users = [m.content for m in step.trajectory.messages if m.role == "user"]
    assert env.LENGTH_CUTOFF_NUDGE in users
    # The recovered second reply is graded; a cut turn is no repair.
    assert step.trajectory.total_reward == pytest.approx(1.0)


def test_empty_reply_on_the_last_turn_scores_zero():
    env = make_env(max_turns=1)
    step = play(env, REFUND, "   ")
    assert step.done and step.trajectory.total_reward == 0.0


# --- prompt, few-shot, registry ------------------------------------------------------------------------------------


def test_system_prompt_is_the_gate_and_few_shot_is_per_episode():
    from halo_env.prompt import COMPILE_SYSTEM_PROMPT

    plain = play(make_env(), REFUND, reply("refund-correct")).trajectory
    assert plain.messages[0].role == "system" and plain.messages[0].content == COMPILE_SYSTEM_PROMPT
    shot = play(make_env(few_shot=2), REFUND, reply("refund-correct")).trajectory
    assert shot.messages[0].content.startswith(COMPILE_SYSTEM_PROMPT)
    assert shot.messages[0].content.count("### Example") == 2
    # The default examples are composed families' program-emitted workflows, one app each (no closed-model text).
    assert shot.info["compile"]["few_shot"] == ["gen.depot.refund_if_eligible__basic", "gen.helpdesk.tag_damage__basic"]
    hand = play(make_env(few_shot=2, few_shot_source="library"), REFUND, reply("refund-correct")).trajectory
    assert hand.info["compile"]["few_shot"] == ["helpdesk.replace_damaged_goods", "warehouse.restock_low_stock"]


def test_episode_needs_a_family():
    env = make_env()
    with pytest.raises(ValueError, match="family_id"):
        env.reset([prompt_for(REFUND)], [{}])


def test_unknown_env_kwarg_is_refused():
    with pytest.raises(TypeError):
        make_env(k_unsen=3)


def test_registry_builds_both_envs():
    from halo.environments.registry import build_environment

    import halo_env.register  # noqa: F401

    env = build_environment(
        "agentrun_compile",
        {"worlds": "halo_env.fakes", "runner": "halo_env.fakes:FakeRunner", "node_adapters": "halo_env.fakes:scripted_adapters", "max_turns": 2,
         "ladder": {"cost_weight": 0, "repair_discount": 1}},
    )
    assert env.max_turns == 2 and env.reward_config.repair_discount == 1
    react = build_environment("agentrun_react", {"family_id": REFUND, "worlds": "halo_env.fakes"})
    assert {t["function"]["name"] for t in react.get_tools_schema()} == {"get_order", "list_orders", "refund_order"}


def test_grading_record_survives_serialization():
    from halo.environments.rollouts.eval_runner import serialize_trajectory

    env = make_env(run_target=True)
    step = play(env, REFUND, reply("refund-correct"))
    record = json.loads(json.dumps(serialize_trajectory(step.trajectory)))["info"]["compile"]
    assert record["final_stage"] == "ran"
    assert sorted(r["role"] for r in record["runs"]) == ["target", "unseen", "unseen", "unseen"]
    assert record["ladder"]["objective"] == pytest.approx(1.0)


# --- launch preflight ----------------------------------------------------------------------------------------------


def test_preflight_passes_on_a_working_interpreter():
    make_env().verify_backend()


def test_preflight_fails_when_the_interpreter_refuses_a_known_good_workflow(monkeypatch):
    from halo_env import fakes

    monkeypatch.setattr(fakes.FakeRunner, "validate", lambda self, wf, inputs=None, *, tools=None: {"ok": False, "errors": ["boom"]})
    with pytest.raises(RuntimeError, match="known-good"):
        make_env().verify_backend()


def test_preflight_checks_the_node_model_is_served(monkeypatch):
    import io
    import urllib.request

    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        return io.BytesIO(json.dumps({"data": [{"id": "policy"}]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    env = make_env(node_adapters="openai", node_base_url="http://vllm.invalid/v1/", node_model="policy")
    env.verify_backend()
    assert seen["url"] == "http://vllm.invalid/v1/models"
    env = make_env(node_adapters="openai", node_base_url="http://vllm.invalid/v1", node_model="other")
    with pytest.raises(RuntimeError, match="not served"):
        env.verify_backend()


def test_env_takes_a_module_emission_format():
    import toy_format

    env = make_env(format="toy_format", max_turns=2)
    assert env.system_prompt.endswith(toy_format.SECTION)
    step = play(env, REFUND, toy_format.encode(json.loads(reply("refund-correct"))))
    assert step.trajectory.total_reward == pytest.approx(1.0)

    env = make_env(format="toy_format", max_turns=2)
    cut = {"finish_reason": "length"}
    step = play(env, REFUND, "BEGIN WORKFLOW\n{", toy_format.encode(json.loads(reply("refund-correct"))), contexts=[cut, {}])
    users = [m.content for m in step.trajectory.messages if m.role == "user"]
    assert any("workflow block" in u and "cut off" in u for u in users)
    assert env.LENGTH_CUTOFF_NUDGE not in users
    assert step.trajectory.total_reward == pytest.approx(1.0)
