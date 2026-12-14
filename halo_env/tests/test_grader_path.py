"""The grader path runs workflow mode (decided 12-02): the submitted eval command scores the model's script
compiled by the pinned AgentRun compiler and run on the AgentRun interpreter. On the real compiler and interpreter,
the argv eval_command builds gives a trace that shows it: meta mode emit, format js and the compiler pin, the compile
facts and dry run in the record, and the interpreter called once per run. A script QuickJS accepts but the compiler
declines fails as invalid on that path; it is never run as plain JavaScript."""
from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from conftest import has_module
from halo_env import eval_command as ec

FID = "orders.refund_all_returns"
SCRIPT = Path(__file__).resolve().parents[2] / "compiler" / "pairs" / FID / "script.js"


def _node() -> str | None:
    if not has_module("agentrun_bridge") or not has_module("halo_worlds"):
        return None
    from agentrun_bridge import NodeNotFound, find_node

    try:
        return find_node(download=False)
    except NodeNotFound:
        return None


needs_stack = pytest.mark.skipif(_node() is None or not SCRIPT.exists(),
                                 reason="needs agentrun_bridge, halo_worlds, a local Node the bridge accepts and the pair script")  # fmt: skip


class _Client:
    def __init__(self, reply):
        self.reply, self.requests = reply, []

    def create(self, **body):
        self.requests.append(body)
        return {"choices": [{"message": {"role": "assistant", "content": self.reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}  # fmt: skip


def _grader_run(tmp_path, script: str):
    """The argv eval_command builds for the submitted eval (curated here: the held-out families have no pair script),
    narrowed to one item of one family, run in process with a model that replies ``script``. QuickJS is wired to fail."""
    from agentrun_bridge import Runner

    from halo_env import codemode_mode, lite_eval
    from halo_env import eval as halo_eval

    spec = ec.load_spec()
    name = ec.spec_eval(spec, "curated", ec.HEADLINE_EXECUTOR)
    facts = tmp_path / "serving.json"
    facts.write_text(json.dumps({**ec.pinned_facts(spec), "weights": "w@1"}))
    argv = ec.eval_argv(spec, name, base_url="http://offline.invalid/v1", sampling_seed=0, serving=facts, out=tmp_path)
    args = halo_eval.parse_args([*argv, "--families", FID, "--n", "1", "--ambiguous_n", "0"])
    real_run, calls = Runner.run, []

    def run(self, workflow, inputs, **kw):
        calls.append(workflow)
        return real_run(self, workflow, inputs, **kw)

    def quickjs(*_a, **_k):
        raise AssertionError("the grader path ran the script in QuickJS")

    with mock.patch.object(Runner, "run", run), mock.patch.object(codemode_mode, "check_script", quickjs), \
            mock.patch.object(codemode_mode, "run_script", quickjs), mock.patch.object(halo_eval, "node_adapter_kwargs", lambda a: None):  # fmt: skip
        report = lite_eval.run(args, client=_Client(f"```js\n{script}\n```"))
    (ep,) = report["episodes"]
    (traj,) = [t for t in report["_trajectories"] if "id" in t]
    return name, report["meta"], ep, traj["record"], calls


def test_the_submitted_eval_is_the_workflow_mode_one():
    spec = ec.load_spec()
    assert ec.HEADLINE_EXECUTOR == "workflow" and ec.parse_args(["--weights", "w"]).executor == "workflow"
    for base in ("heldout", "dev", "curated"):
        name = ec.spec_eval(spec, base, "workflow")
        assert name != base and spec["evals"][name]["executor"] == "workflow"
        assert ec.spec_eval(spec, base, "code") == base  # the comparison arm stays a named spec eval
    with pytest.raises(ec.EvalCommandError, match="runs on the code executor, not workflow"):
        ec.spec_eval({"evals": {"heldout_wf": {}}}, "heldout", "workflow")


@needs_stack
def test_a_grader_run_shows_the_compiler_and_the_interpreter(tmp_path):
    """Positive fixture: the gold pair script, through the grader's argv, compiled and run on the interpreter."""
    spec = ec.load_spec()
    name, meta, ep, record, calls = _grader_run(tmp_path, SCRIPT.read_text())
    assert name == "curated_wf"
    assert (meta["mode"], meta["format"], meta["engine"]) == ("emit", "js", "lite")
    assert meta["compiler"] == spec["evals"][name]["meta_fixed"]["compiler"]
    assert meta["compiler"]["sha256"] == "a7af9f3e75a5f0f88b9f2a5830477c62b9a2e3fed2902176c1d2a630a058d281"
    assert record["final_stage"] == "ran" and record["dry_run"] is True
    assert record["compile_facts"] and record["attempts"][0]["facts"]  # the compiler's facts about the script
    runs = record["runs"]
    assert len(runs) == 5 and all(r["status"] == "complete" for r in runs)  # the target and 4 unseen instances
    assert len(calls) == len(runs) and all(isinstance(w, dict) and w.get("root") for w in calls)  # compiled graphs
    assert ep["solved"] is True


@needs_stack
def test_a_script_the_compiler_declines_fails_and_never_runs_in_quickjs(tmp_path):
    """Fallback catcher: a class is legal JavaScript (Pi's QuickJS checker accepts it) and outside the workflow
    dialect. On the grader path it is invalid, nothing runs, and the item fails."""
    from halo_env import codemode_mode

    declined = "class Box { constructor(v) { this.v = v; } }\n" + SCRIPT.read_text()
    assert codemode_mode.check_script(declined, {"order_id": "o-1"}) == []  # legal in QuickJS
    _name, _meta, ep, record, calls = _grader_run(tmp_path, declined)
    assert record["final_stage"] == "invalid" and not record.get("runs") and calls == []
    assert any("Classes are not supported" in e for a in record["attempts"] for e in a["errors"])
    assert ep["solved"] is False and not ep.get("invalid")
