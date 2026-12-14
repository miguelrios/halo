"""Judge capture (halo_env.judge_capture) is log only: each judge call's answers land in the run's trajectory, and the
scored output is byte for byte what it is with capture off."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from conftest import has_module, needs_halo

FAKE_ARGS = [
    "--base_url", "http://fake.invalid/v1", "--model", "scripted", "--engine", "lite",
    "--splits", "train", "dev", "--n", "3", "--worlds", "halo_env.fakes",
    "--runner", "halo_env.fakes:FakeRunner", "--node_adapters", "halo_env.fakes:scripted_adapters",
]  # fmt: skip
TIMING = re.compile(r'"(wall_s|latency_s|wall_ms|ms)": [0-9.e+-]+')  # wall-clock fields differ between any two runs


def _eval(tmp_path, monkeypatch, capture: bool):
    from halo_env import eval as halo_eval, lite_eval
    from halo_env.fake_openai import FakeChatClient

    monkeypatch.setenv("HALO_CAPTURE_JUDGE", "1" if capture else "0")
    out = tmp_path / ("on" if capture else "off")
    args = halo_eval.parse_args([*FAKE_ARGS, "--mode", "emit", "--out", str(out)])
    report = lite_eval.run(args, client=FakeChatClient(None))
    return lite_eval.write_outputs(report, str(out), halo_eval.default_tag(args))


def _runs(path: Path) -> list[dict]:
    lines = path.read_text().splitlines()[1:]
    return [run for line in lines for run in json.loads(line)["record"].get("runs", [])]


def test_capture_leaves_the_scored_output_byte_identical(tmp_path, monkeypatch):
    off, on = _eval(tmp_path, monkeypatch, False), _eval(tmp_path, monkeypatch, True)
    assert on["md"].read_bytes() == off["md"].read_bytes()
    assert TIMING.sub(r'"\1": 0', on["json"].read_text()) == TIMING.sub(r'"\1": 0', off["json"].read_text())
    # The trajectories differ by the captured calls alone.
    runs_on, runs_off = _runs(on["trajectories"]), _runs(off["trajectories"])
    assert runs_on and all(run["judge_calls"] == [] for run in runs_off)
    assert sum(len(run["judge_calls"]) for run in runs_on) == sum(run["counters"].get("judge_calls", 0) for run in runs_on) > 0
    strip = lambda runs: TIMING.sub(r'"\1": 0', json.dumps([{**r, "judge_calls": []} for r in runs], sort_keys=True))  # noqa: E731
    assert strip(runs_on) == strip(runs_off)


def test_a_captured_call_keeps_the_instance_and_the_adapters_answers(tmp_path, monkeypatch):
    on = _eval(tmp_path, monkeypatch, True)
    lines = on["trajectories"].read_text().splitlines()[1:]
    seen = 0
    for line in lines:
        record = json.loads(line)["record"]
        for run in record.get("runs", []):
            for call in run["judge_calls"]:
                assert call["family_id"] == record["family_id"] and call["seed"] == run["seed"]
                assert call["answers"] == {"damaged": call["answers"]["damaged"]}  # the fake judge's reply, as returned
                seen += 1
    assert seen > 0


# --- the real interpreter ---------------------------------------------------------------------------------------------


def _node() -> str | None:
    if not has_module("agentrun_bridge"):
        return None
    from agentrun_bridge import NodeNotFound, find_node

    try:
        return find_node(download=False)
    except NodeNotFound:
        return None


NODE = _node()
real = pytest.mark.skipif(NODE is None or not has_module("halo_worlds"),
                          reason="needs agentrun_bridge, halo_worlds and a local Node >= 24.22.3")
GOLD = Path(__file__).resolve().parents[2] / "worlds" / "gold"


@pytest.fixture(scope="module")
def runner():
    from agentrun_bridge import Runner

    r = Runner(node=NODE)
    yield r
    r.close()


def typed_answer(question: dict) -> dict:
    """An answer in openai_run_judge's shape: a noul probability, or a choice/score distribution over the options."""
    kind = question.get("type")
    if kind == "noul":
        return {"type": "noul", "noul": 0.83}
    options = list(question.get("criteria") or {})
    probabilities = {option: (0.7 if i == 0 else 0.3 / max(1, len(options) - 1)) for i, option in enumerate(options)}
    if kind == "score":
        return {"type": "score", "score": 0, "probabilities": probabilities, "confidence": 0.5}
    return {"type": "choice", "choice": options[0], "probabilities": probabilities, "confidence": 0.6}


def _run(runner, monkeypatch, capture: bool, run_judge):
    from halo_env import backends

    monkeypatch.setenv("HALO_CAPTURE_JUDGE", "1" if capture else "0")
    family = next(f for f in backends.load_worlds().families() if f.id == "orders.complaint_triage")
    workflow = json.loads((GOLD / "orders.complaint_triage.json").read_text())

    def run_node(request):
        raise AssertionError("this workflow has no generative node")
    return family, backends.run_on_instance(runner, workflow, family, 7, role="unseen", run_node=run_node, run_judge=run_judge)


@real
def test_the_real_bridge_run_carries_each_judge_call(runner, monkeypatch):
    asked = []

    def run_judge(request):
        reply = {"answers": {qid: typed_answer(q) for qid, q in request["questions"].items()},
                 "calibrated": True, "usage": {"input_tokens": 10, "output_tokens": 1}}
        asked.append((request, reply))
        return reply
    family, on = _run(runner, monkeypatch, True, run_judge)
    _, off = _run(runner, monkeypatch, False, run_judge)
    assert asked and len(on.judge_calls) == len(asked) // 2 and off.judge_calls == []
    for call, (request, reply) in zip(on.judge_calls, asked):
        assert (call["family_id"], call["seed"], call["label"]) == (family.id, 7, request.get("label"))
        assert list(call["questions"]) == list(request["questions"]) and call["answers"] == reply["answers"]
        assert call["calibrated"] is True and "error" not in call
        # JUDGEREC: the request as asked (without the bridge's cancellation Event), its judged hash, the server's usage
        assert "cancelled" in request and "cancelled" not in call["request"]
        assert call["request"]["state"] == request["state"] and call["request"]["questions"] == request["questions"]
        assert call["usage"] == reply["usage"] and len(call["judged_sha256"]) == 64
    # The same input asked in the second run: another run counter, the same judged hash.
    second = [r for r, _ in asked[len(asked) // 2:]]
    assert second and second[0]["run"] != on.judge_calls[0]["request"]["run"]
    from halo_env import judge_capture

    assert judge_capture.sha256_of({"state": second[0]["state"], "questions": second[0]["questions"]}) == on.judge_calls[0]["judged_sha256"]
    scored = lambda run: (run.status, run.passed, run.tests, run.output, run.error, run.effects)  # noqa: E731
    assert scored(on) == scored(off)
    assert json.dumps(on.to_record()["judge_calls"])  # serializable into the trajectory


@real
def test_a_judge_that_raises_is_captured_and_the_run_is_classified_as_before(runner, monkeypatch):
    def run_judge(request):
        raise ValueError("reply matches none of the answers")
    _, on = _run(runner, monkeypatch, True, run_judge)
    _, off = _run(runner, monkeypatch, False, run_judge)
    assert (on.status, on.passed, on.error) == (off.status, off.passed, off.error)
    assert on.judge_calls and on.judge_calls[0]["error"] == "ValueError: reply matches none of the answers"
    assert "answers" not in on.judge_calls[0]
