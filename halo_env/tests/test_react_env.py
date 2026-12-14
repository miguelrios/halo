"""The ReAct baseline on Halo's native tool-use protocol, graded by the same world check."""

from __future__ import annotations

import json

import pytest

from conftest import needs_halo

pytestmark = needs_halo

REFUND = "shop.refund_if_eligible"


def setup(seed: int = 0):
    from halo_env import backends
    from halo_env.prompt import render_react_user_prompt
    from halo_env.react_env import AgentRunReactEnv

    env = AgentRunReactEnv(family_id=REFUND, worlds="halo_env.fakes")
    instance = env.family.sample(seed)
    ids, _ = env.reset([render_react_user_prompt(backends.task_spec(env.family, instance))], [{"family_id": REFUND, "prompt_seed": seed}])
    return env, ids, instance


def call(i: int, name: str, args: dict) -> dict:
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_doing_the_task_solves_it():
    env, ids, instance = setup(0)  # seed 0 is an eligible order
    oid = instance.inputs["order_id"]
    step = env.step(ids, [""], [{"tool_calls": [call(1, "get_order", {"order_id": oid})]}])[0]
    order = json.loads(step.trajectory.messages[-1].content)
    env.step(ids, [""], [{"tool_calls": [call(2, "refund_order", {"order_id": oid, "amount": order["total"]})]}])
    step = env.step(ids, [json.dumps({"refunded": True, "amount": order["total"]})])[0]
    metrics = env.rollout_metrics(step.trajectory)
    assert step.done and metrics["outcome/solve_rate"] == 1.0 and metrics["outcome/tool_calls"] == 2.0
    effects = step.trajectory.info["react"]["effects"]
    assert effects == {"stage": None, "tool_calls": 2, "changed": True, "state_correct": True, "ambiguous": None}


def test_claiming_the_refund_without_making_it_fails():
    env, ids, instance = setup(0)
    oid = instance.inputs["order_id"]
    step = env.step(ids, [""], [{"tool_calls": [call(1, "get_order", {"order_id": oid})]}])[0]
    order = json.loads(step.trajectory.messages[-1].content)
    step = env.step(ids, [json.dumps({"refunded": True, "amount": order["total"]})])[0]
    assert env.rollout_metrics(step.trajectory)["outcome/solve_rate"] == 0.0
    effects = step.trajectory.info["react"]["effects"]
    assert (effects["tool_calls"], effects["changed"], effects["state_correct"]) == (1, False, False)


def test_a_refused_tool_call_is_an_observation_not_a_crash():
    env, ids, _ = setup(0)
    step = env.step(ids, [""], [{"tool_calls": [call(1, "get_order", {"order_id": "O-0"})]}])[0]
    assert not step.done
    assert "no order" in step.trajectory.messages[-1].content


def test_prose_answer_fails():
    env, ids, _ = setup(1)
    step = env.step(ids, ["I looked at it and nothing needs doing."])[0]
    assert env.rollout_metrics(step.trajectory)["outcome/solve_rate"] == 0.0


def test_episodes_get_separate_worlds():
    env, ids_a, instance = setup(0)
    oid = instance.inputs["order_id"]
    env.step(ids_a, [""], [{"tool_calls": [call(1, "refund_order", {"order_id": oid, "amount": 1.0})]}])
    from halo_env import backends
    from halo_env.prompt import render_react_user_prompt

    ids_b, _ = env.reset([render_react_user_prompt(backends.task_spec(env.family, instance))], [{"family_id": REFUND, "prompt_seed": 0}])
    world_b = env._episode(ids_b[0]).info["_instance"].world
    assert world_b.db["refunds"] == []


def test_wrong_family_row_is_refused():
    env, _, _ = setup(0)
    with pytest.raises(ValueError, match="family"):
        env.reset(["x"], [{"family_id": "shop.tag_damage_tickets"}])
