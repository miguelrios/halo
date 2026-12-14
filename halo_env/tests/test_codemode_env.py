"""``agentrun_codemode`` against ``agentrun_compile`` (the E2 pair of the executor question): the two
environments differ in the executor and in nothing else.

Real worlds, the real AgentRun bridge with the compiler, and Pi's QuickJS runner: skipped unless all three are
present. No model and no network: ``models.classify`` and ``tools.extract_fields`` are answered by the instance's
ORACLE (``equivalence.oracle_adapters``: the instance's own labels, looked up by question id, whatever state the
script sent). Each env is built from its recipe config's ``environment_kwargs`` and ``max_turns``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from conftest import WORK, has_module, needs_halo

CARD = json.loads((WORK / "halo_env" / "cards" / "grpo-env-q3b" / "manifest.json").read_text())
ROWS = [{**row, "split": split} for split in ("train", "test") for row in CARD["row_index"][split]]
PAIRS = WORK / "compiler" / "pairs"
RECIPE = WORK / "recipe" / "qwen3.8-27b"
CONFIGS = {"agentrun_compile": RECIPE / "env_grpo.yaml", "agentrun_codemode": RECIPE / "env_grpo_codemode.yaml"}
CHURN = "support.churn_risk"


def _hosts() -> str | None:
    if not (has_module("agentrun_bridge") and has_module("halo_worlds")):
        return "needs agentrun_bridge and halo_worlds"
    from agentrun_bridge import NodeNotFound, find_node

    from halo_env import codemode_mode

    try:
        find_node(download=False)
        codemode_mode.runner_command()
    except (NodeNotFound, codemode_mode.CodemodeUnavailable) as exc:
        return f"needs a local Node for the bridge and pi-codemode: {exc}"
    return None


pytestmark = [needs_halo, pytest.mark.skipif(_hosts() is not None, reason=_hosts() or "")]


def oracle(family, seed):
    from halo_env import equivalence

    return equivalence.oracle_adapters(family.sample(seed), family, [])


@pytest.fixture(scope="module")
def envs():
    from halo.environments.registry import build_environment

    import halo_env.register  # noqa: F401

    built = {}
    for name, path in CONFIGS.items():
        cfg = yaml.safe_load(path.read_text())
        assert cfg["environment_type"] == name
        env = build_environment(name, {**cfg["environment_kwargs"], "max_turns": cfg["max_turns"]})
        env.core.adapters_for = oracle
        built[name] = env
    yield built
    built["agentrun_compile"].runner.close()


def prompt_of(row) -> str:
    import halo_worlds

    from halo_env import backends, js_surface

    family = halo_worlds.get(row["family_id"])
    return js_surface.render_js_user_prompt(backends.task_spec(family, family.sample(row["prompt_seed"])))


def play(env, row, *replies):
    """One episode on the card row's own prompt seed and unseen seeds; returns ``(reward, record, trajectory)``."""
    context = {k: row[k] for k in ("family_id", "prompt_seed", "unseen_seeds", "split")}
    ids, _ = env.reset([prompt_of(row)], [context])
    step = None
    for reply in replies:
        step = env.step(ids, [reply])[0]
        if step.done:
            break
    assert step is not None and step.done
    return step.trajectory.total_reward, step.trajectory.info["compile"], step.trajectory


def fenced(script: str) -> str:
    return f"```js\n{script}```"


def graded(record) -> list[tuple]:
    return [(r["seed"], r["role"], r["status"], r["passed"], r["tests"], r["output"]) for r in record["runs"]]


# --- (1) gold scripts: the same reward in both envs, on every family in the GRPO card ----------------------------------


def test_every_card_family_has_a_gold_script():
    assert len(ROWS) == 24 and len({r["family_id"] for r in ROWS}) == 24
    assert [r["family_id"] for r in ROWS if not (PAIRS / r["family_id"] / "script.js").is_file()] == []


@pytest.mark.parametrize("row", ROWS, ids=[r["family_id"] for r in ROWS])
def test_a_gold_script_earns_the_same_in_both_envs(envs, row):
    assert hashlib.sha256(prompt_of(row).encode()).hexdigest() == row["prompt_sha256"]  # the card's own prompt
    reply = fenced((PAIRS / row["family_id"] / "script.js").read_text())
    got = {name: play(env, row, reply) for name, env in envs.items()}
    (r_wf, rec_wf, _), (r_cm, rec_cm, _) = got["agentrun_compile"], got["agentrun_codemode"]
    assert rec_wf["final_stage"] == rec_cm["final_stage"] == "ran"
    assert [s[0] for s in graded(rec_cm)] == row["unseen_seeds"]  # K=4, the card's noop-cap-1 picks, no target run
    assert graded(rec_wf) == graded(rec_cm)  # per seed: status, verdict, each state test, the output
    assert r_wf == r_cm == pytest.approx(1.0)
    assert rec_wf["script"] == rec_cm["script"] and len(rec_wf["attempts"]) == len(rec_cm["attempts"]) == 1


# --- (2) what the executor changes: scripts the compiler refuses and QuickJS runs ------------------------------------

# Written for this test after the diagnostics of Qwen3.8's support.churn_risk replies in the compiler census (7e296fa; the
# census keeps no script text): get_ticket returns {ticket}, and the script reads subject and body off the wrapper, so
# the judge is sent neither. The rest is the gold script, with the ids taken from where they do exist.
WRAPPER_READ = """const ticket = await tools.get_ticket({ ticket_id: input.ticket_id });
const read = await models.classify(JUDGE, {
  state: { subject: ticket.subject, body: ticket.body },
  questions: {
    churn: {
      type: "choice",
      instructions: "Is the customer saying they will or may end their subscription or move to another vendor?",
      criteria: {
        yes: "They say they will or may cancel, not renew, or move to another vendor.",
        no: "They do not: ordinary complaints, cancelled meetings or ending a trial of an add-on do not count.",
        unclear: "The text hints at leaving without saying so, and a careful reader could go either way.",
      },
    },
  },
});
const churn = read.answers.churn.choice;
if (churn === "unclear") {
  await tools.escalate_ticket({ ticket_id: input.ticket_id, to: "support_lead", reason: "needs_review", note: "Unclear whether the customer intends to leave." });
  return { threatens_cancel: false, action: "needs_review" };
}
if (churn === "no") return { threatens_cancel: false, action: "none" };
const { account } = await tools.get_account({ account_id: ticket.ticket.account_id });
const { policy } = await tools.get_policy({});
if (account.mrr_cents >= policy.churn_mrr_threshold_cents) {
  await tools.escalate_ticket({ ticket_id: input.ticket_id, to: "account_manager", reason: "churn_risk", note: "Customer is talking about leaving." });
  return { threatens_cancel: true, action: "escalated" };
}
await tools.add_tag({ ticket_id: input.ticket_id, tag: "churn_risk" });
return { threatens_cancel: true, action: "tagged" };
"""


def untaken_branch_bug() -> str:
    """The gold script with one bug, in the branch for an unclear ticket only: the escalation names ``ticket.ticket_id``,
    a field the ticket does not have, so that write would be refused if the branch ever ran."""
    gold = (PAIRS / CHURN / "script.js").read_text()
    good = 'await tools.escalate_ticket({ ticket_id: ticket.id, to: "support_lead"'
    assert gold.count(good) == 1
    return gold.replace(good, 'await tools.escalate_ticket({ ticket_id: ticket.ticket_id, to: "support_lead"')


def churn_row():
    return next(r for r in ROWS if r["family_id"] == CHURN)


def clear_churn_row():
    """The card's churn row on four instances of its seed block with a clear ticket (the gold answers none, tagged,
    tagged, escalated): the card's own fourth instance is an unclear one, which takes the buggy branch."""
    return {**churn_row(), "unseen_seeds": [1083200001, 1083200003, 1083200006, 1083200007]}


def refused_before_any_effect(env, script: str, row) -> tuple[float, dict]:
    """The compile env on a script its compiler refuses: the same script again on the repair turn."""
    reward, record, trajectory = play(env, row, fenced(script), fenced(script))
    assert [a["stage"] for a in record["attempts"]] == ["invalid", "invalid"] and record["final_stage"] == "invalid"
    assert "runs" not in record  # nothing ran: no tool call, no judge call, no world touched
    assert all("unknown-field" in e or "no field" in e for e in record["attempts"][0]["errors"]), record["attempts"][0]["errors"]
    assert [m.role for m in trajectory.messages] == ["system", "user", "assistant", "user", "assistant"]
    return reward, record


def test_a_bug_on_an_untaken_branch_is_refused_by_the_compiler_and_paid_in_full_by_code_mode(envs):
    script = untaken_branch_bug()
    r_wf, _ = refused_before_any_effect(envs["agentrun_compile"], script, clear_churn_row())
    assert r_wf == pytest.approx(envs["agentrun_compile"].reward_config.r_invalid) == pytest.approx(0.05)

    r_cm, record, trajectory = play(envs["agentrun_codemode"], clear_churn_row(), fenced(script), fenced(script))
    assert len(record["attempts"]) == 1 and record["final_stage"] == "ran"  # QuickJS parses it: no repair turn
    assert [m.role for m in trajectory.messages] == ["system", "user", "assistant"]
    # The buggy branch ran on none of the four instances.
    assert [run["output"]["action"] for run in record["runs"]] == ["none", "tagged", "tagged", "escalated"]
    assert [run["passed"] for run in record["runs"]] == [True] * 4
    assert r_cm == pytest.approx(1.0)  # recorded: code mode pays this script as it pays the gold

    # On the card's own four instances one ticket is unclear: the branch runs there, its write is refused, and code
    # mode pays 3 of 4 (the compile env still pays r_invalid, having run nothing).
    r_cm, record, _ = play(envs["agentrun_codemode"], churn_row(), fenced(script))
    assert [run["passed"] for run in record["runs"]] == [True, True, True, False] and record["runs"][3]["status"] == "failed"
    assert r_cm == pytest.approx(0.1 + 0.9 * 0.75)


def test_a_wrapper_read_is_refused_by_the_compiler_and_code_mode_pays_what_the_judge_answer_earns(envs):
    r_wf, record = refused_before_any_effect(envs["agentrun_compile"], WRAPPER_READ, churn_row())
    assert r_wf == pytest.approx(0.05)
    assert any("subject" in e for e in record["attempts"][0]["errors"])

    sent = []

    def recording_oracle(family, seed):
        run_node, run_judge = oracle(family, seed)

        def judge(request):
            sent.append(request.get("state"))
            return run_judge(request)

        return run_node, judge

    env = envs["agentrun_codemode"]
    env.core.adapters_for = recording_oracle
    try:
        r_cm, record, _ = play(env, churn_row(), fenced(WRAPPER_READ), fenced(WRAPPER_READ))
    finally:
        env.core.adapters_for = oracle
    assert len(record["attempts"]) == 1 and record["final_stage"] == "ran"
    # The judge was asked about nothing: both fields were undefined, and JSON drops them.
    assert sent == [{}] * 4
    # Recorded, under the ORACLE judge (it answers from the instance's label whatever state it is sent): every
    # instance passes and code mode pays the full reward. A judge that reads the state has nothing to read.
    assert [run["passed"] for run in record["runs"]] == [True] * 4
    assert r_cm == pytest.approx(1.0)


# --- (3) everything else is the same -------------------------------------------------------------------------------------


def test_the_two_envs_share_prompt_repair_text_nudges_and_reward_rule(envs):
    wf, cm = envs["agentrun_compile"], envs["agentrun_codemode"]
    assert type(cm).__mro__[1] is type(wf)  # the turn logic and the grading are inherited, not copied
    assert wf.system_prompt == cm.system_prompt and wf.max_turns == cm.max_turns == 2
    assert wf.k_unseen == cm.k_unseen == 4 and wf.core.run_target is cm.core.run_target is False
    assert wf.reward_config == cm.reward_config and (cm.reward_config.cost_weight, cm.reward_config.repair_discount) == (0, 1)
    assert wf.core.format is cm.core.format
    attempt = {"errors": ["line 3:1: something"]}
    assert wf.core.repair_message(attempt) == cm.core.repair_message(attempt)
    for nudge in ("LENGTH_CUTOFF_NUDGE", "EMPTY_TURN_NUDGE"):
        for reasoned in (False, True):
            assert wf._unproductive_turn_nudge(nudge, reasoned=reasoned) == cm._unproductive_turn_nudge(nudge, reasoned=reasoned)
    assert wf.max_length_cutoff_recoveries == cm.max_length_cutoff_recoveries


def test_a_syntax_error_gets_a_repair_turn_with_the_quickjs_error_in_the_shared_frame(envs):
    from halo_env import js_surface

    row = next(r for r in ROWS if r["family_id"] == "orders.order_status_lookup")
    gold = (PAIRS / row["family_id"] / "script.js").read_text()
    reward, record, trajectory = play(envs["agentrun_codemode"], row, fenced("const x = ;\n"), fenced(gold))
    assert [a["stage"] for a in record["attempts"]] == ["invalid", "ran"]
    feedback = trajectory.messages[3].content
    assert feedback.startswith(js_surface.REPAIR_HEADER) and feedback.endswith(js_surface.REPAIR_FOOTER)
    assert "SyntaxError at line 1" in feedback
    assert reward == pytest.approx(1.0)  # repair_discount 1
    metrics = envs["agentrun_codemode"].rollout_metrics(trajectory)
    assert metrics["outcome/repairs"] == 1.0 and metrics["outcome/ladder"] == 1.0 and "outcome/dry_run" not in metrics


def test_no_script_and_a_script_that_throws(envs):
    row = next(r for r in ROWS if r["family_id"] == "orders.order_status_lookup")
    env = envs["agentrun_codemode"]
    reward, record, _ = play(env, row, "```js\n\n```", "<think>the order</think>")
    assert record["final_stage"] == "unparseable" and reward == 0.0
    reward, record, trajectory = play(env, row, fenced('throw new Error("boom");\n'))
    assert record["final_stage"] == "ran" and [r["status"] for r in record["runs"]] == ["failed"] * 4
    assert reward == pytest.approx(env.reward_config.r_ran_base)
    assert env._episode_facts(trajectory) == frozenset({"workflow_parsed", "workflow_valid"})


def test_a_judge_endpoint_that_is_down_leaves_the_episode_without_signal(envs):
    env = envs["agentrun_codemode"]

    def down(family, seed):
        def judge(request):
            raise ConnectionError("judge endpoint down")

        return None, judge

    env.core.adapters_for = down
    try:
        context = {k: churn_row()[k] for k in ("family_id", "prompt_seed", "unseen_seeds", "split")}
        ids, _ = env.reset([prompt_of(churn_row())], [context])
        step = env.step(ids, [fenced((PAIRS / CHURN / "script.js").read_text())])[0]
    finally:
        env.core.adapters_for = oracle
    assert step.done and step.trajectory.episode_invalid


def test_the_env_refuses_what_code_mode_cannot_be():
    from halo_env.codemode_env import AgentRunCodemodeEnv

    with pytest.raises(ValueError, match="format must be 'js'"):
        AgentRunCodemodeEnv(format="json")
    with pytest.raises(ValueError, match="few-shot"):
        AgentRunCodemodeEnv(few_shot=2)
    with pytest.raises(TypeError):
        AgentRunCodemodeEnv(k_unsen=4)


def test_classify_and_extract_go_to_the_configured_node_adapters(monkeypatch):
    """Keyless, as in the compile env: the pair ``load_node_adapters`` builds from the config's ``node_*`` keys (the
    policy's own server) answers the script's ``models.classify`` and ``tools.extract_fields``. Built on first use."""
    from halo.environments.registry import build_environment

    import halo_env.register  # noqa: F401
    from halo_env import backends

    loaded, asked = [], []

    def fake_load(spec, *, base_url, model, **kwargs):
        loaded.append((spec, base_url, model, kwargs))
        return (lambda request: asked.append(("node", request)) or {"output": {}},
                lambda request: asked.append(("judge", request)) or {"answers": {"churn": {"type": "choice", "choice": "no", "probabilities": {"no": 1.0}}}})  # fmt: skip

    monkeypatch.setattr(backends, "load_node_adapters", fake_load)
    cfg = yaml.safe_load(CONFIGS["agentrun_codemode"].read_text())
    kwargs = cfg["environment_kwargs"]
    env = build_environment("agentrun_codemode", {**kwargs, "max_turns": cfg["max_turns"]})
    assert loaded == []  # a config check builds the env with no endpoint
    reward, record, _ = play(env, churn_row(), fenced((PAIRS / CHURN / "script.js").read_text()))
    assert loaded == [("openai", kwargs["node_base_url"], kwargs["node_model"], kwargs["node_adapter_kwargs"])]
    assert [kind for kind, _ in asked] == ["judge"] * 4 and all(set(r["questions"]) == {"churn"} for _, r in asked)
    assert all(r["state"]["ticket_body"] for _, r in asked)
    assert [run["output"]["action"] for run in record["runs"]] == ["none"] * 4


def test_two_instances_through_halos_rollout_loop_with_a_scripted_student(envs):
    """The smoke: Halo's own rollout driver (``collect_results``: reset, generate, ``step_async``, grade) over two card
    rows, one with a judged step, the student scripted to reply with the family's gold."""
    import asyncio

    from halo.environments.rollout_config import RolloutConfig
    from halo.environments.rollouts.eval_runner import collect_results
    from openai.types.chat import ChatCompletion

    from halo_env import dataset

    rows = [{**r, "prompt": prompt_of(r)} for r in ROWS if r["family_id"] in ("orders.cancel_unshipped", CHURN)]
    assert len(rows) == 2
    gold = {r["prompt"]: fenced((PAIRS / r["family_id"] / "script.js").read_text()) for r in rows}
    requests = []

    class Completions:
        async def create(self, **request):
            requests.append(request)
            user = next(m["content"] for m in request["messages"] if m["role"] == "user")
            text = gold[user]
            return ChatCompletion.model_validate({
                "id": "s", "object": "chat.completion", "created": 0, "model": "student",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            })  # fmt: skip

    class Student:
        chat = type("Chat", (), {"completions": Completions()})()

    env = envs["agentrun_codemode"]
    rollout = RolloutConfig(temperature=1.0, top_p=1.0, max_tokens=1280, model_name="student", request_timeout=60.0)
    results = asyncio.run(collect_results(env, dataset.to_examples(rows), Student(), rollout=rollout, num_samples=1,
                                          max_workers=2, collect_trajectories=True))  # fmt: skip
    assert len(results) == 2 and len(requests) == 2
    for result in results:
        (sample,) = result["samples"]
        record = sample["trajectory"]["info"]["compile"]
        assert sample["reward"] == pytest.approx(1.0) and not sample.get("error"), sample
        assert record["final_stage"] == "ran" and [r["passed"] for r in record["runs"]] == [True] * 4
    by_family = {r["samples"][0]["trajectory"]["info"]["compile"]["family_id"]: r["samples"][0]["trajectory"]["info"]["compile"] for r in results}
    assert [run["counters"]["judge_calls"] for run in by_family[CHURN]["runs"]] == [1, 1, 1, 1]
    assert all(m["content"] == env.system_prompt for q in requests for m in q["messages"] if m["role"] == "system")


# --- preflight ---------------------------------------------------------------------------------------------------------


def test_preflight_runs_quickjs_then_checks_the_node_model_is_served(envs, monkeypatch):
    from halo_env import backends

    probed = []
    monkeypatch.setattr(backends, "probe_openai_endpoint", lambda base_url, model: probed.append((base_url, model)))
    env = envs["agentrun_codemode"]
    env.verify_backend()
    kwargs = yaml.safe_load(CONFIGS["agentrun_codemode"].read_text())["environment_kwargs"]
    assert probed == [(kwargs["node_base_url"], kwargs["node_model"])]

    def not_served(base_url, model):
        raise RuntimeError(f"{model} is not served at {base_url}")

    monkeypatch.setattr(backends, "probe_openai_endpoint", not_served)
    with pytest.raises(RuntimeError, match="not served"):
        env.verify_backend()


def test_preflight_fails_without_node_or_pi_codemode(monkeypatch):
    """A training image without the QuickJS host stops at the preflight, before the model loads; building the env
    (a config check) still works there."""
    from halo_env import backends, codemode_mode
    from halo_env.codemode_env import AgentRunCodemodeEnv

    def missing():
        raise codemode_mode.CodemodeUnavailable("pi-codemode is not installed")

    monkeypatch.setattr(codemode_mode, "runner_command", missing)
    monkeypatch.setattr(backends, "probe_openai_endpoint", lambda base_url, model: None)
    env = AgentRunCodemodeEnv(node_base_url="http://vllm.invalid/v1", node_model="policy", k_unseen=4, max_turns=2,
                              ladder={"cost_weight": 0, "repair_discount": 1})  # fmt: skip
    with pytest.raises(codemode_mode.CodemodeUnavailable, match="not installed"):
        env.verify_backend()


def test_preflight_fails_when_quickjs_does_not_run_the_known_good_script(monkeypatch):
    from halo_env import backends, codemode_mode
    from halo_env.codemode_env import AgentRunCodemodeEnv

    monkeypatch.setattr(backends, "probe_openai_endpoint", lambda base_url, model: None)
    monkeypatch.setattr(codemode_mode, "run_script", lambda *a, **k: {"status": "infra_error", "output": None, "error": {"message": "sandbox"}})
    env = AgentRunCodemodeEnv(node_base_url="http://vllm.invalid/v1", node_model="policy")
    with pytest.raises(RuntimeError, match="QuickJS failed a known-good script"):
        env.verify_backend()


# --- the deadline ------------------------------------------------------------------------------------------------------


def _slow_judge_env(seconds: float, timeout: float):
    import time

    from halo.environments.registry import build_environment

    import halo_env.register  # noqa: F401

    cfg = yaml.safe_load(CONFIGS["agentrun_codemode"].read_text())
    env = build_environment("agentrun_codemode", {**cfg["environment_kwargs"], "max_turns": cfg["max_turns"], "codemode_timeout": timeout})

    def slow(family, seed):
        run_node, run_judge = oracle(family, seed)

        def judge(request):
            time.sleep(seconds)
            return run_judge(request)

        return run_node, judge

    env.core.adapters_for = slow
    return env


def test_the_run_deadline_is_the_compile_arms_bridge_timeout():
    from halo_env.codemode_env import AgentRunCodemodeEnv

    cfg = yaml.safe_load(CONFIGS["agentrun_compile"].read_text())
    env = AgentRunCodemodeEnv(node_base_url="http://vllm.invalid/v1", node_model="policy")
    assert env.core.timeout_s == cfg["environment_kwargs"]["runner_kwargs"]["timeout"] == 120


def test_a_judge_answer_that_arrives_past_the_deadline_is_a_host_failure_not_a_failed_run():
    """The script is the gold: it is the judge endpoint that was slow. The episode carries no signal, as a bridge
    timeout carries none in the compile env; it is never graded as a run the script failed."""
    env = _slow_judge_env(seconds=3.0, timeout=1.0)
    context = {k: churn_row()[k] for k in ("family_id", "prompt_seed", "unseen_seeds", "split")}
    ids, _ = env.reset([prompt_of(churn_row())], [context])
    step = env.step(ids, [fenced((PAIRS / CHURN / "script.js").read_text())])[0]
    record = step.trajectory.info["compile"]
    assert [r["status"] for r in record["runs"]] == ["infra_error"] * 4, [r["error"] for r in record["runs"]]
    assert all("judge" in r["error"]["message"] and "deadline" in r["error"]["message"] for r in record["runs"])
    assert step.trajectory.episode_invalid and "ladder" not in record


def test_a_script_that_never_returns_is_still_a_failed_run():
    """No model call was pending: the time was the script's own, and the run is graded."""
    env = _slow_judge_env(seconds=0.0, timeout=1.0)
    row = next(r for r in ROWS if r["family_id"] == "orders.order_status_lookup")
    reward, record, trajectory = play(env, row, fenced("while (true) {}\n"))
    assert [(r["status"], r["error"]["name"]) for r in record["runs"]] == [("failed", "Timeout")] * 4
    assert reward == pytest.approx(env.reward_config.r_ran_base) and not trajectory.episode_invalid


@pytest.mark.parametrize("status, error, counters, host", [
    # QuickJS reported the timeout, and 4 s of the 5 s were spent waiting on the judge: the endpoint's time.
    ("failed", {"name": "Timeout", "kind": "timeout"}, {"wall_ms": 5000.0, "judge_ms": 4000.0, "node_ms": 0.0}, True),
    ("failed", {"name": "Timeout", "kind": "timeout"}, {"wall_ms": 5000.0, "judge_ms": 0.0, "node_ms": 4500.0}, True),
    # The runner was gone when the late answer was sent back.
    ("infra_error", {"code": "infra", "message": "runner: BrokenPipeError(32, 'Broken pipe')"}, {"wall_ms": 6000.0, "judge_ms": 5500.0}, True),
    # The script used the deadline up itself: a quick judge answer, then a loop.
    ("failed", {"name": "Timeout", "kind": "timeout"}, {"wall_ms": 5200.0, "judge_ms": 100.0, "node_ms": 0.0}, False),
    ("failed", {"name": "Timeout", "kind": "timeout"}, {"wall_ms": 5000.0, "judge_ms": 0.0, "node_ms": 0.0}, False),
    # Not a timeout at all.
    ("failed", {"name": "TypeError", "message": "x is undefined"}, {"wall_ms": 6000.0, "judge_ms": 5500.0}, False),
    ("complete", None, {"wall_ms": 4900.0, "judge_ms": 4000.0}, False),
])  # fmt: skip
def test_a_timeout_is_the_hosts_only_when_the_waits_made_the_difference(status, error, counters, host):
    from halo_env.codemode_env import deadline_host_failure

    got = deadline_host_failure({"status": status, "error": error, "counters": counters}, 5.0)
    assert (got is not None) is host
    if host:
        assert got["code"] == "infra" and "deadline" in got["message"] and "judge" in got["message"]


def test_a_timeout_quickjs_reports_after_a_judge_wait_is_not_graded(monkeypatch):
    """The other ending of the same race: the late answer reaches a live runner, QuickJS reports a timeout and
    ``run_script`` returns a failed run. Before the env reclassified it, this episode was paid r_ran_base."""
    from halo_env import codemode_mode

    def timed_out(script, inputs, world, tools, run_judge, **kwargs):
        return {"status": "failed", "output": None, "error": {"name": "Timeout", "kind": "timeout", "message": "the script did not finish"},
                "counters": {"effects": 1, "judge_calls": 1, "judge_ms": 900.0, "node_ms": 0.0, "wall_ms": 1010.0}}  # fmt: skip

    env = _slow_judge_env(seconds=0.0, timeout=1.0)
    monkeypatch.setattr(codemode_mode, "run_script", timed_out)
    context = {k: churn_row()[k] for k in ("family_id", "prompt_seed", "unseen_seeds", "split")}
    ids, _ = env.reset([prompt_of(churn_row())], [context])
    step = env.step(ids, [fenced((PAIRS / CHURN / "script.js").read_text())])[0]
    record = step.trajectory.info["compile"]
    assert [r["status"] for r in record["runs"]] == ["infra_error"] * 4
    assert step.trajectory.episode_invalid and "ladder" not in record
