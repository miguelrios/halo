"""The lite engine (standard library only) and the python baseline, on the fake families with a scripted client."""

from __future__ import annotations

import json

import pytest

from halo_env import eval as halo_eval, lite_eval
from halo_env.fake_openai import FakeChatClient

FAKE_ARGS = [
    "--base_url", "http://fake.invalid/v1", "--model", "scripted", "--engine", "lite",
    "--splits", "train", "dev", "--n", "3", "--worlds", "halo_env.fakes",
    "--runner", "halo_env.fakes:FakeRunner", "--node_adapters", "halo_env.fakes:scripted_adapters",
]  # fmt: skip


def run(tmp_path, mode: str, picks=None, extra=()):
    args = halo_eval.parse_args([*FAKE_ARGS, "--mode", mode, "--out", str(tmp_path), *extra])
    client = FakeChatClient(picks)
    report = lite_eval.run(args, client=client)
    paths = lite_eval.write_outputs(report, str(tmp_path), halo_eval.default_tag(args))
    return report, paths, client


def test_lite_emit_matches_the_halo_engine_contract(tmp_path):
    report, paths, client = run(tmp_path, "emit")
    body = json.loads(paths["json"].read_text())
    assert body["meta"]["engine"] == "lite" and len(body["episodes"]) == 6
    assert body["summary"]["train"]["all"]["success_rate"] == 1.0
    assert body["summary"]["dev"]["all"]["success_rate"] == 1.0
    for ep in body["episodes"]:
        assert ep["policy"]["calls"] == 1 and ep["policy"]["prompt_tokens"] > 0
        assert ep["compile"]["stage"] == "ran" and ep["mode"] == "emit"
    assert body["summary"]["dev"]["all"]["run_only"]["model_calls"] == 1.0
    lines = paths["trajectories"].read_text().splitlines()
    assert "meta" in json.loads(lines[0]) and len(lines) == 7
    assert "| dev | **all** |" in paths["md"].read_text()


def test_lite_emit_hack_scores_lower(tmp_path):
    report, _, _ = run(tmp_path, "emit", picks={"shop.refund_if_eligible": "refund-hardcoded"})
    train = report["summary"]["train"]["all"]
    assert train["success_rate"] == 0.0 and train["compile"]["pass_rate"] == 0.0


def test_lite_constrained_and_extra_body_reach_the_request(tmp_path):
    _, _, client = run(tmp_path, "emit", extra=["--constrained", "--chat_template_kwargs", '{"enable_thinking": false}'])
    req = client.requests[0]
    assert req["response_format"] == {"type": "json_object"}
    assert req["chat_template_kwargs"] == {"enable_thinking": False}


def test_lite_repair_turn_answers_a_validation_error(tmp_path):
    from halo_env import fakes

    fakes.WORKFLOWS["refund-invalid"] = fakes.INVALID_WORKFLOW
    try:
        report, _, client = run(tmp_path, "emit", picks={"shop.refund_if_eligible": "refund-invalid"}, extra=["--max_turns", "2"])
    finally:
        del fakes.WORKFLOWS["refund-invalid"]
    refunds = [e for e in report["episodes"] if e["family_id"] == "shop.refund_if_eligible"]
    assert all(e["policy"]["calls"] == 2 and e["compile"]["stage"] == "invalid" for e in refunds)
    second = [r for r in client.requests if len(r["messages"]) == 4]
    assert second and "rejected" in second[0]["messages"][-1]["content"]


def test_lite_react_on_the_same_instances(tmp_path):
    emit, _, _ = run(tmp_path, "emit")
    react, _, client = run(tmp_path, "react", extra=["--react_instances", "target"])
    assert sorted(e["id"] for e in emit["episodes"]) == sorted(e["id"] for e in react["episodes"])
    assert react["summary"]["train"]["all"]["success_rate"] == 1.0
    assert react["summary"]["dev"]["all"]["success_rate"] == 1.0
    calls = [ep["policy"]["calls"] for ep in react["episodes"] if ep["family_id"] == "shop.tag_damage_tickets"]
    assert calls == [3, 3, 3]
    assert all(req.get("tools") for req in client.requests)


def test_a_generation_error_is_left_out_of_the_rates(tmp_path):
    from halo_env.lite import ChatError

    class Down:
        def create(self, **body):
            raise ChatError("endpoint down")

    args = halo_eval.parse_args([*FAKE_ARGS, "--mode", "emit", "--out", str(tmp_path)])
    report = lite_eval.run(args, client=Down())
    assert all(e["solved"] is None for e in report["episodes"])
    assert report["summary"]["train"]["all"]["scored"] == 0


# --- python mode ---------------------------------------------------------------------------------------------------


def test_python_mode_solves_with_tools_and_judge(tmp_path):
    report, paths, client = run(tmp_path, "python")
    assert report["summary"]["train"]["all"]["success_rate"] == 1.0
    assert report["summary"]["dev"]["all"]["success_rate"] == 1.0
    # The damage program asks the judge once per run: a model call priced like a workflow's judge node.
    assert report["summary"]["dev"]["all"]["run_only"]["model_calls"] == 1.0
    assert report["summary"]["train"]["all"]["run_only"]["model_calls"] == 0.0
    assert client.requests[0]["messages"][0]["content"].startswith("You write one Python function")
    assert "each run passes its own input as inputs" in client.requests[0]["messages"][1]["content"]


@pytest.mark.parametrize("program", ["reads-a-file", "imports-socket"])
def test_python_mode_program_has_no_files_or_network(tmp_path, program):
    report, paths, _ = run(tmp_path, "python", picks={"python:shop.refund_if_eligible": program})
    train = [e for e in report["episodes"] if e["family_id"] == "shop.refund_if_eligible"]
    assert all(not e["solved"] and e["compile"]["pass_rate"] == 0.0 for e in train)
    record = json.loads(paths["trajectories"].read_text().splitlines()[1])["record"]
    assert record["runs"][0]["error"]["name"] in ("NameError", "ImportError")


def test_python_mode_timeout_fails_the_run(tmp_path):
    report, _, _ = run(
        tmp_path, "python", picks={"python:shop.refund_if_eligible": "never-returns"},
        extra=["--python_timeout", "1", "--families", "shop.refund_if_eligible", "--n", "1", "--k_unseen", "1"],
    )
    (ep,) = report["episodes"]
    assert ep["solved"] is False and ep["reward"] == pytest.approx(0.1)


def test_python_mode_syntax_error_is_the_invalid_rung(tmp_path):
    report, _, _ = run(
        tmp_path, "python", picks={"python:shop.refund_if_eligible": "syntax-error"},
        extra=["--families", "shop.refund_if_eligible", "--n", "1"],
    )
    (ep,) = report["episodes"]
    assert ep["compile"]["stage"] == "invalid" and ep["reward"] == pytest.approx(0.05)


# --- effects on the target world (the failure columns) -------------------------------------------------------------


def test_a_hardcoded_order_id_fails_after_a_refused_call_and_writes_nothing(tmp_path):
    report, _, _ = run(tmp_path, "emit", picks={"shop.refund_if_eligible": "refund-hardcoded"},
                       extra=["--families", "shop.refund_if_eligible"])  # fmt: skip
    # The prompt's order id is not in the other instances' worlds: get_order is refused and the run stops there.
    for ep in report["episodes"]:
        assert ep["effects"]["stage"] == "ran" and ep["effects"]["tool_calls"] == 1 and ep["effects"]["changed"] is False
        assert ep["effects"]["ambiguous"] is None  # the fake has no labels
    f = report["summary"]["train"]["all"]["failures"]
    assert (f["failed"], f["no_writes"], f["wrong_writes"], f["after_tool_call"], f["before_tool_call"]) == (3, 3, 0, 3, 0)


def test_a_syntax_error_is_caught_before_any_tool_call(tmp_path):
    report, _, _ = run(tmp_path, "python", picks={"python:shop.refund_if_eligible": "syntax-error"},
                       extra=["--families", "shop.refund_if_eligible", "--n", "1"])  # fmt: skip
    (ep,) = report["episodes"]
    assert ep["effects"] == {"stage": "invalid", "tool_calls": 0, "changed": False, "state_correct": None, "ambiguous": None}
    assert report["summary"]["train"]["all"]["failures"]["before_tool_call_by_stage"] == {"invalid": 1}


def test_react_and_python_record_effects_on_the_target_world(tmp_path):
    for mode in ("react", "python"):
        target = ["--react_instances", "target"] if mode == "react" else []
        report, _, _ = run(tmp_path, mode, extra=["--families", "shop.refund_if_eligible", *target])
        for ep in report["episodes"]:
            e = ep["effects"]
            assert ep["solved"] and e["tool_calls"] >= 1 and e["state_correct"] is True, (mode, e)


def test_a_reply_cut_at_the_token_cap_is_its_own_stage_before_any_tool_call(tmp_path):
    class Capped:
        def create(self, **body):
            msg = {"role": "assistant", "content": '{"version": 1, "steps": ['}
            return {"choices": [{"index": 0, "finish_reason": "length", "message": msg}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": body["max_tokens"]}}  # fmt: skip

    args = halo_eval.parse_args([*FAKE_ARGS, "--mode", "emit", "--out", str(tmp_path), "--families", "shop.refund_if_eligible", "--n", "1"])
    assert args.max_tokens == 4096  # the GRPO rollout cap, for the one-pass modes
    report = lite_eval.run(args, client=Capped())
    (ep,) = report["episodes"]
    assert ep["solved"] is False and ep["effects"]["stage"] == "cut_off" and ep["effects"]["tool_calls"] == 0
    assert report["summary"]["train"]["all"]["failures"]["before_tool_call_by_stage"] == {"cut_off": 1}
    assert halo_eval.parse_args([*FAKE_ARGS, "--mode", "react"]).max_tokens == 8192


class _NoWorld:
    def call(self, name, args):
        raise AssertionError("no tool calls expected")


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ('import datetime\n    return datetime.datetime.strptime("2026-01-02", "%Y-%m-%d").day', 2),  # imports _strptime itself
        ('from datetime import date\n    return date(2026, 1, 2).strftime("%Y/%m/%d %A")', "2026/01/02 Friday"),  # imports time
    ],
)
def test_the_python_sandbox_runs_datetime_parsing_and_formatting(body, expected):
    from halo_env import python_mode

    code = "def run(inputs, call, judge):\n    " + body + "\n"
    result = python_mode.run_program(code, {}, _NoWorld(), [], lambda *a: None)
    assert (result["status"], result["output"]) == ("complete", expected), result


def test_the_python_sandbox_still_refuses_other_imports():
    from halo_env import python_mode

    result = python_mode.run_program("def run(inputs, call, judge):\n    import os\n    return 1\n", {}, _NoWorld(), [], lambda *a: None)
    assert result["status"] == "failed" and "import of 'os' is not allowed" in str(result["error"])
