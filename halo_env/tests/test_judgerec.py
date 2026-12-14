"""JUDGEREC (lead 12-02): each captured judge call (halo_env.judge_capture) also keeps the request it answered, a hash of
the content the judge is shown, and the token counts the judge server returned, in workflow mode and in code mode.
Recording never changes what is sent: the bytes the judge adapter POSTs are the same with recording on and off."""

from __future__ import annotations

import copy
import io
import json
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

from conftest import has_module
from halo_env import codemode_mode, judge_capture

HERE = Path(__file__).resolve().parent
FAKE_RUNNER = [sys.executable, str(HERE / "fake_codemode_runner.py")]
needs_bridge = pytest.mark.skipif(not has_module("agentrun_bridge"), reason="needs agentrun_bridge")

STATE = {"ticket": {"id": "T-1", "body": "The parcel arrived crushed — box torn, contents broken."}}
NOUL = {"type": "noul", "instructions": "Is the item damaged?", "criteria": {"true": "it arrived broken", "false": "otherwise"}}
CHOICE = {"type": "choice", "instructions": "Which queue?", "criteria": {"billing": "money", "shipping": "delivery", "unclear": "can't tell"}}


def request(question: dict, *, run: int = 1) -> dict:
    """A request in the bridge's shape, the cancellation Event included (it is never sent to the judge)."""
    return {"run": run, "label": "read the ticket", "kind": "judge", "executionPath": "/root/steps/2",
            "state": copy.deepcopy(STATE), "questions": {"q": copy.deepcopy(question)}, "decisionId": "d" * 64,
            "cancelled": threading.Event()}  # fmt: skip  (fresh copies: one test's request can't leak into another's)


def _server(monkeypatch, sent: list, *, usage=(431, 1)):
    """urlopen as the judge server: record each POST's (url, bytes) and answer with first-token logprobs and usage."""

    def fake_urlopen(req, timeout=None):
        sent.append((req.full_url, req.data))
        body = json.loads(req.data)
        labels = ["yes", "no"] if "yes, no" in body["messages"][-1]["content"] else ["A", "B", "C"]
        top = [{"token": t, "logprob": -0.2 if i == 0 else -2.5} for i, t in enumerate(labels)]
        reply = {"choices": [{"message": {"content": labels[0]}, "logprobs": {"content": [{"token": labels[0], "logprob": -0.2, "top_logprobs": top}]}}],
                 "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}}  # fmt: skip
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)


def _adapter():
    from agentrun_bridge import openai_run_judge

    return openai_run_judge("http://judge.invalid/v1", "Qwen/Qwen3.8-27B", workers=1)  # fresh per arm: closure state


@needs_bridge
@pytest.mark.parametrize("question", [NOUL, CHOICE], ids=["noul", "choice"])
def test_recording_sends_the_same_bytes_to_the_judge(monkeypatch, question):
    off_sent, on_sent = [], []
    _server(monkeypatch, off_sent)
    off_req = request(question)
    off_reply = _adapter()(off_req)
    _server(monkeypatch, on_sent)
    calls: list = []
    on_req = request(question)
    on_reply = judge_capture.recording(_adapter(), calls, family_id="f", seed=7)(on_req)
    assert on_sent and on_sent == off_sent  # url and body bytes, call for call
    assert on_reply == off_reply
    assert on_req["cancelled"] is not None and {k: v for k, v in on_req.items() if k != "cancelled"} == {
        k: v for k, v in request(question).items() if k != "cancelled"}  # the request object is not changed
    (entry,) = calls
    assert entry["usage"] == {"input_tokens": 431, "output_tokens": 1} == on_reply["usage"]  # the server's counts
    assert entry["model"] == "Qwen/Qwen3.8-27B"


def test_an_entry_keeps_the_request_and_a_hash_of_what_the_judge_is_shown():
    calls: list = []
    reply = {"answers": {"q": {"type": "noul", "noul": 0.9}}, "model": "m", "usage": {"input_tokens": 50, "output_tokens": 1}}
    judge = judge_capture.recording(lambda r: reply, calls, family_id="f", seed=3)
    judge(request(NOUL, run=1))
    judge(request(NOUL, run=2))  # same input, another run of the runner
    judge(request(CHOICE, run=3))
    a, b, c = calls
    assert a["request"] == {k: v for k, v in request(NOUL).items() if k != "cancelled"}
    assert json.loads(json.dumps(a["request"])) == a["request"]  # JSON as written into the trajectory
    assert a["request"]["run"] == 1 and b["request"]["run"] == 2
    assert a["judged_sha256"] == b["judged_sha256"] != c["judged_sha256"]  # pairs the same question across runs/judges
    want = judge_capture.sha256_of({"state": STATE, "questions": {"q": NOUL}})
    assert a["judged_sha256"] == want and len(want) == 64
    assert a["usage"] == {"input_tokens": 50, "output_tokens": 1} and a["model"] == "m"


def test_a_reply_without_usage_records_none_rather_than_zero():
    calls: list = []
    judge_capture.recording(lambda r: {"answers": {"q": {"type": "noul", "noul": 0.2}}}, calls, family_id="f", seed=1)(request(NOUL))
    assert "usage" not in calls[0] and "model" not in calls[0]


def test_a_failed_call_still_keeps_its_request():
    calls: list = []

    def down(r):
        raise ValueError("no label had mass")
    with pytest.raises(ValueError):
        judge_capture.recording(down, calls, family_id="f", seed=1)(request(CHOICE))
    assert calls[0]["error"].startswith("ValueError") and calls[0]["judged_sha256"] and calls[0]["request"]["questions"]


def test_a_request_the_adapter_mutates_is_recorded_as_it_was_asked():
    calls: list = []

    def rude(r):
        r["state"]["ticket"]["body"] = "changed"
        return {"answers": {}}
    req = request(NOUL)
    req["state"] = json.loads(json.dumps(STATE))
    judge_capture.recording(rude, calls, family_id="f", seed=1)(req)
    assert calls[0]["request"]["state"] == STATE


# --- code mode ---------------------------------------------------------------------------------------------------------

REFUND = "shop.refund_if_eligible"
RECORD = {"family_id": REFUND, "prompt_seed": 7, "unseen_seeds": [100, 200]}
CONTEXT = {"state": {"t": "x"}, "questions": {"b": {"type": "bool", "instructions": "?", "criteria": {"true": "y", "false": "n"}}}}
SCRIPT = json.dumps({"calls": [["classify", "models.classify", [{"provider": "p", "id": "m"}, CONTEXT]]]}) + "\n"


def _codemode(monkeypatch, capture: bool, run_judge):
    monkeypatch.setenv("HALO_CAPTURE_JUDGE", "1" if capture else "0")
    core = codemode_mode.CodemodeCore("halo_env.fakes", run_judge=run_judge, command=FAKE_RUNNER)
    return core.run_all(SCRIPT, RECORD)


def test_code_mode_runs_carry_each_judge_call(monkeypatch):
    asked = []

    def judge(r):
        asked.append(json.dumps(r, sort_keys=True))
        return {"answers": {"b": {"type": "noul", "noul": 0.9}}, "model": "m", "usage": {"input_tokens": 12, "output_tokens": 1}}
    on = _codemode(monkeypatch, True, judge)
    off = _codemode(monkeypatch, False, judge)
    assert asked[: len(asked) // 2] == asked[len(asked) // 2:]  # what the judge was asked is the same either way
    assert all(r.judge_calls == [] for r in off)
    assert [len(r.judge_calls) for r in on] == [r.counters["judge_calls"] for r in on] == [1, 1, 1]
    for run in on:
        (call,) = run.judge_calls
        assert (call["family_id"], call["seed"]) == (REFUND, run.seed)
        assert call["answers"] == {"b": {"type": "noul", "noul": 0.9}} and call["usage"] == {"input_tokens": 12, "output_tokens": 1}
        assert call["request"]["state"] == {"t": "x"} and call["judged_sha256"]
    scored = lambda runs: [(r.seed, r.status, r.passed, r.tests, r.output, r.error, r.effects) for r in runs]  # noqa: E731
    assert scored(on) == scored(off)
    assert json.dumps([r.to_record() for r in on])


@pytest.mark.parametrize("exc_name", ["ChatError", "ValueError"])
def test_code_mode_classifies_a_judge_failure_the_same_with_recording(monkeypatch, exc_name):
    """An endpoint failure stays the host's (infra_error) and a judge error stays the script's, recording on or off."""
    cls = type(exc_name, (RuntimeError,) if exc_name == "ChatError" else (ValueError,), {})

    def down(r):
        raise cls("503" if exc_name == "ChatError" else "no label")
    on, off = _codemode(monkeypatch, True, down), _codemode(monkeypatch, False, down)
    assert [(r.status, r.passed, r.error, r.output) for r in on] == [(r.status, r.passed, r.error, r.output) for r in off]
    assert all(r.judge_calls and r.judge_calls[0]["error"].startswith(exc_name) for r in on)
