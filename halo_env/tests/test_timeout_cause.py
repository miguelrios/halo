"""Who pays for a timeout. A run or a check that passes its deadline is split by cause, read from the bridge's
structured ``timeout_cause`` and never from its message:

- the run was waiting on a model or tool answer (``adapter_wait``): the host's failure, no signal, an invalid episode;
- the script's own code never returned (``script``): the student's failure, graded;
- a check (validate) that never returns runs only the script's code: an invalid reply, sent to repair.

Every case here runs the real bridge (and the real QuickJS host for the code-mode arm) on the churn family's gold
script with one planted line, with scripted model answers and short deadlines. No network.
"""

from __future__ import annotations

import asyncio
import time

import pytest
import yaml

from conftest import needs_halo
from test_codemode_env import CHURN, CONFIGS, PAIRS, churn_row, clear_churn_row, fenced, oracle, play, prompt_of

pytestmark = needs_halo

GOLD = (PAIRS / CHURN / "script.js").read_text()
AFTER_READ = "const churn = read"
assert AFTER_READ in GOLD

# Loops the check itself runs into: validate executes the script's code and never comes back.
CHECK_LOOPS = {
    "while_true": "while (true) {}\n" + GOLD,
    "for_ever": "for (;;) {}\n" + GOLD,
    "loop_after_the_first_read": GOLD.replace("return ", "while (true) {}\nreturn ", 1),
    "loop_to_1e12": "let x = 0; for (let i = 0; i < 1e12; i++) { x += i; }\n" + GOLD,
}
# A loop on the ticket's own text: the check's sample inputs pass it, every real instance spins.
RUNTIME_LOOP = GOLD.replace(AFTER_READ, "while (ticket.body.length > 5) {}\n" + AFTER_READ, 1)


# Deadlines are wide enough for a loaded box: the gold script's own check and its own QuickJS time must fit inside them
# with room, or the test would read the box's stall as the script's.
CHECK_DEADLINE_S = 15


def build(env_type: str, **overrides):
    from halo.environments.registry import build_environment

    import halo_env.register  # noqa: F401

    cfg = yaml.safe_load(CONFIGS[env_type].read_text())
    env = build_environment(env_type, {**cfg["environment_kwargs"], "max_turns": cfg["max_turns"], **overrides})
    env.core.adapters_for = oracle
    return env


def close(env) -> None:
    runner = getattr(env, "runner", None)
    if runner is not None:
        runner.close()


def slow_judge(seconds: float):
    def adapters(family, seed):
        run_node, run_judge = oracle(family, seed)

        def judge(request):
            time.sleep(seconds)
            return run_judge(request)

        return run_node, judge

    return adapters


# --- the mapping, on the bridge's result shape -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cause", "status"),
    [("adapter_wait", "infra_error"), ("script", "failed"), (None, "failed")],
)
def test_a_run_timeout_is_the_hosts_only_when_the_bridge_says_it_waited_on_an_adapter(cause, status):
    from halo_env.backends import _output_of

    error = {"name": "TimeoutError", "message": "run took longer than 120.0 s"}
    if cause:
        error["timeout_cause"] = cause
    assert _output_of({"ok": False, "error": error, "trace": []})[0] == status


def test_the_message_text_decides_nothing():
    """The two causes with each other's prose: only the field is read."""
    from halo_env.backends import _output_of

    waited = {"name": "TimeoutError", "message": "run took longer than 6 s; the host was restarted", "timeout_cause": "adapter_wait"}
    spun = {"name": "TimeoutError", "message": "run took longer than 6 s and was cancelled", "timeout_cause": "script"}
    assert _output_of({"ok": False, "error": waited, "trace": []})[0] == "infra_error"
    assert _output_of({"ok": False, "error": spun, "trace": []})[0] == "failed"


# --- the compile env on the real bridge --------------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(CHECK_LOOPS))
def test_a_script_whose_check_never_returns_is_an_invalid_reply_that_goes_to_repair(name):
    """Not the compiler's fault and not an episode without signal: the student is told, and its second reply (the
    gold) is run and graded."""
    env = build("agentrun_compile", runner_kwargs={"timeout": 60, "check_timeout": CHECK_DEADLINE_S})
    try:
        reward, record, trajectory = play(env, clear_churn_row(), fenced(CHECK_LOOPS[name]), fenced(GOLD))
    finally:
        close(env)
    first, second = record["attempts"]
    assert first["stage"] == "invalid" and not first.get("compiler_fault"), first
    assert "TIMEOUT" in first["errors"][0] and "took longer" in first["errors"][0]
    assert second["stage"] == "ran" and [r["passed"] for r in record["runs"]] == [True] * 4
    assert not trajectory.episode_invalid and reward == pytest.approx(1.0)


def test_a_check_that_never_returns_twice_pays_the_invalid_reward():
    env = build("agentrun_compile", runner_kwargs={"timeout": 60, "check_timeout": CHECK_DEADLINE_S})
    try:
        looped = fenced(CHECK_LOOPS["while_true"])
        reward, record, trajectory = play(env, clear_churn_row(), looped, looped)
    finally:
        close(env)
    assert [a["stage"] for a in record["attempts"]] == ["invalid", "invalid"] and not record.get("runs")
    assert not trajectory.episode_invalid and reward == pytest.approx(env.core.reward_config.r_invalid)


def test_a_script_that_spins_on_the_instances_own_data_fails_its_runs_and_is_graded():
    env = build("agentrun_compile", runner_kwargs={"timeout": 6, "check_timeout": 30})
    try:
        reward, record, trajectory = play(env, clear_churn_row(), fenced(RUNTIME_LOOP))
    finally:
        close(env)
    assert record["final_stage"] == "ran"
    assert [(r["status"], r["passed"]) for r in record["runs"]] == [("failed", False)] * 4, record["runs"]
    assert [r["error"]["name"] for r in record["runs"]] == ["TimeoutError"] * 4
    assert [r["error"]["timeout_cause"] for r in record["runs"]] == ["script"] * 4
    assert not trajectory.episode_invalid and reward == pytest.approx(env.core.reward_config.r_ran_base)


def test_a_judge_that_answers_past_the_deadline_is_the_hosts_failure_and_no_signal():
    """The script is the gold; it is the judge endpoint that was slow."""
    env = build("agentrun_compile", runner_kwargs={"timeout": 4, "check_timeout": 30})
    env.core.adapters_for = slow_judge(8.0)
    try:
        _, record, trajectory = play(env, churn_row(), fenced(GOLD))
    finally:
        close(env)
    assert record["final_stage"] == "ran"
    assert [r["status"] for r in record["runs"]] == ["infra_error"] * 4, record["runs"]
    assert [r["error"]["run_error"]["timeout_cause"] for r in record["runs"]] == ["adapter_wait"] * 4
    assert trajectory.episode_invalid and "ladder" not in record


# --- the code-mode env: the same two verdicts, by its script-time rule --------------------------------------------------


@pytest.mark.parametrize("script", [CHECK_LOOPS["while_true"], CHECK_LOOPS["loop_to_1e12"], RUNTIME_LOOP], ids=["while_true", "loop_to_1e12", "runtime_data"])
def test_code_mode_grades_a_script_that_spins_as_failed_runs(script):
    """QuickJS runs no check before the runs, so every planted loop ends in the runs: failed, graded, never invalid."""
    env = build("agentrun_codemode", codemode_timeout=2.0)
    reward, record, trajectory = play(env, clear_churn_row(), fenced(script))
    assert [(r["status"], r["passed"]) for r in record["runs"]] == [("failed", False)] * 4, record["runs"]
    assert not trajectory.episode_invalid and reward == pytest.approx(env.core.reward_config.r_ran_base)


def test_code_mode_reads_a_slow_judge_as_the_hosts_failure_too():
    env = build("agentrun_codemode", codemode_timeout=4.0)
    env.core.adapters_for = slow_judge(10.0)
    _, record, trajectory = play(env, churn_row(), fenced(GOLD))
    assert [r["status"] for r in record["runs"]] == ["infra_error"] * 4, record["runs"]
    assert trajectory.episode_invalid and "ladder" not in record


# --- the eval path -----------------------------------------------------------------------------------------------------


def eval_episode(env, row, reply: str) -> dict:
    """One item through Halo's rollout driver and ``halo_env.eval.episode_record``, as an eval scores it."""
    from halo.environments.rollout_config import RolloutConfig
    from halo.environments.rollouts.eval_runner import collect_results
    from openai.types.chat import ChatCompletion

    from halo_env import dataset
    from halo_env import eval as eval_module

    class Completions:
        async def create(self, **request):
            return ChatCompletion.model_validate({
                "id": "s", "object": "chat.completion", "created": 0, "model": "student",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": reply}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            })  # fmt: skip

    class Student:
        chat = type("Chat", (), {"completions": Completions()})()

    rows = [{**row, "prompt": prompt_of(row)}]
    rollout = RolloutConfig(temperature=1.0, top_p=1.0, max_tokens=1280, model_name="student", request_timeout=120.0)
    (result,) = asyncio.run(collect_results(env, dataset.to_examples(rows), Student(), rollout=rollout, num_samples=1,
                                            max_workers=1, collect_trajectories=True))  # fmt: skip
    (sample,) = result["samples"]
    return eval_module.episode_record(result, sample, row, {}, "emit")


def test_an_eval_marks_the_slow_judge_episode_invalid_not_failed():
    env = build("agentrun_compile", runner_kwargs={"timeout": 4, "check_timeout": 30}, reward_guard=False)
    env.core.adapters_for = slow_judge(8.0)
    try:
        episode = eval_episode(env, churn_row(), fenced(GOLD))
    finally:
        close(env)
    assert episode["invalid"] is True and episode["error"], episode
    assert episode["solved"] is False  # counted, scored as unsolved, and listed apart from the failures


def test_an_eval_scores_the_spinning_script_as_a_failed_item():
    env = build("agentrun_compile", runner_kwargs={"timeout": 6, "check_timeout": 30}, reward_guard=False)
    try:
        episode = eval_episode(env, clear_churn_row(), fenced(RUNTIME_LOOP))
    finally:
        close(env)
    assert episode["invalid"] is False and not episode["error"], episode
    assert episode["solved"] is False
