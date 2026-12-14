"""The text-match judge: labels read from the reply text, uncalibrated, against a scripted transport."""

from __future__ import annotations

import pytest

from conftest import has_module
from halo_env import aggregate, backends
from halo_env.text_match import match_label, text_match_run_judge


@pytest.mark.parametrize(
    ("reply", "labels", "expected"),
    [
        ("yes", ["yes", "no"], "yes"),
        ("  **No.**", ["yes", "no"], "no"),
        ('"damaged"', ["damaged", "fine"], "damaged"),
        ("<think>could be yes</think>no", ["yes", "no"], "no"),  # reasoning left in the content is ignored
        ("The answer is billing.", ["billing", "shipping", "other"], "billing"),
        ("2", ["0", "1", "2"], "2"),
        ("Level 1 fits best", ["0", "1", "2"], "1"),
        ("re-ship", ["ship", "re-ship"], "re-ship"),  # a hyphenated label is not the shorter one inside it
    ],
)
def test_match_label_exact_then_one_whole_word(reply, labels, expected):
    assert match_label(reply, labels) == expected


@pytest.mark.parametrize(
    ("reply", "labels"),
    [
        ("", ["yes", "no"]),
        ("maybe", ["yes", "no"]),
        ("yes or no, hard to say", ["yes", "no"]),  # two labels: no answer
        ("shipping-ish", ["shipping", "billing"]),
    ],
)
def test_match_label_refuses_no_label_or_several(reply, labels):
    with pytest.raises(ValueError):
        match_label(reply, labels)


class Scripted:
    """A transport that answers each request from a reply list in order and keeps the bodies."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.bodies: list[dict] = []

    def __call__(self, base_url, body, api_key, timeout):
        self.bodies.append(body)
        return {"choices": [{"message": {"content": self.replies.pop(0)}}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}


def test_noul_choice_and_score_answers_are_hard_and_marked_uncalibrated():
    post = Scripted("yes", "shipping", "1")
    judge = text_match_run_judge("http://x.invalid/v1", "m", post=post, workers=1)
    result = judge({
        "state": {"ticket": "Box crushed."},
        "questions": {
            "damaged": {"type": "noul", "instructions": "Is the item damaged?", "criteria": {"true": "broken"}},
            "topic": {"type": "choice", "instructions": "Topic?", "criteria": {"billing": "", "shipping": "transit", "other": ""}},
            "severity": {"type": "score", "instructions": "How bad?", "criteria": ["none", "some", "severe"]},
        },
    })  # fmt: skip
    a = result["answers"]
    assert a["damaged"] == {"type": "noul", "noul": 1.0}
    assert a["topic"]["choice"] == "shipping" and a["topic"]["confidence"] == 1.0
    assert a["topic"]["probabilities"] == {"billing": 0.0, "shipping": 1.0, "other": 0.0}
    assert a["severity"]["score"] == 1.0 and a["severity"]["confidence"] == 1.0
    assert result["calibrated"] is False and set(result["confidence_source"].values()) == {"uncalibrated"}
    assert result["usage"] == {"input_tokens": 21, "output_tokens": 9}
    # The answer set is listed in the question and the reply is not cut to one token.
    choice_body = post.bodies[1]
    assert "Allowed answers: billing | shipping | other" in choice_body["messages"][1]["content"]
    assert choice_body["max_tokens"] > 1 and "logprobs" not in choice_body


def test_an_empty_reply_is_asked_once_more():
    post = Scripted("", "no")
    judge = text_match_run_judge("http://x.invalid/v1", "m", post=post, workers=1)
    result = judge({"state": {}, "questions": {"q": {"type": "noul", "instructions": "?"}}})
    assert result["answers"]["q"]["noul"] == 0.0 and len(post.bodies) == 2 and result["usage"]["input_tokens"] == 14
    with pytest.raises(ValueError):  # twice empty: no answer
        text_match_run_judge("http://x.invalid/v1", "m", post=Scripted("", ""), workers=1)(
            {"state": {}, "questions": {"q": {"type": "noul", "instructions": "?"}}})


def test_an_unmatched_reply_raises_so_the_host_records_an_adapter_error():
    judge = text_match_run_judge("http://x.invalid/v1", "m", post=Scripted("I cannot tell."), workers=1)
    with pytest.raises(ValueError):
        judge({"state": {}, "questions": {"q": {"type": "noul", "instructions": "?"}}})


def test_the_meta_and_caption_name_the_judge_adapter():
    assert backends.judge_adapter_name("text-match") == "text-match"
    assert backends.judge_adapter_name("openai") == "logprobs"
    assert backends.judge_adapter_name("openai", "python") == "text-match"
    records = [{"family_id": "f", "split": "dev", "solved": False, "effects": {"stage": "ran", "tool_calls": 1, "changed": False,
                "state_correct": False, "ambiguous": True}}]  # fmt: skip
    groups = aggregate.group_summaries(records)
    assert "gate never fires" in aggregate.markdown_table(groups, title="t", judge_adapter="text-match")
    assert "gate never fires" not in aggregate.markdown_table(groups, title="t", judge_adapter="logprobs")


@pytest.mark.skipif(not has_module("agentrun_bridge"), reason="agentrun_bridge not importable")
def test_text_match_loads_as_a_node_adapter_pair():
    run_node, run_judge = backends.load_node_adapters("text-match", base_url="http://x.invalid/v1", model="m")
    assert callable(run_node) and callable(run_judge)
    with pytest.raises(ValueError):
        backends.load_node_adapters("text-match", base_url=None, model="m")


def _reasoning_cut_off(body):
    """The shape 1017 returned on orders.written_policy_return/1000566 (C-EMPTY, 12-02): reasoning ran to the cap, so
    finish_reason "length", 2,048 completion tokens of which 2,020 reasoning, and empty content."""
    return {"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "",
                                                                  "reasoning_content": "x" * 9284}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": body["max_tokens"],
                      "completion_tokens_details": {"reasoning_tokens": body["max_tokens"] - 28}}}  # fmt: skip


def test_a_reply_cut_off_in_reasoning_is_asked_again_with_room_to_finish():
    bodies = []

    def post(base_url, body, api_key, timeout):
        bodies.append(dict(body))
        if body["max_tokens"] <= 2048:  # the same cap again cuts off the same way: retries alone never close it
            return _reasoning_cut_off(body)
        return {"choices": [{"finish_reason": "stop", "message": {"content": "no"}}], "usage": {"completion_tokens": 3000}}

    judge = text_match_run_judge("http://x.invalid/v1", "m", post=post, workers=1)
    result = judge({"state": {}, "questions": {"q": {"type": "noul", "instructions": "?"}}})
    assert result["answers"]["q"]["noul"] == 0.0
    assert [b["max_tokens"] for b in bodies] == [2048, 8192]


def test_a_reply_cut_off_even_with_the_larger_cap_still_raises():
    judge = text_match_run_judge("http://x.invalid/v1", "m", post=lambda u, b, k, t: _reasoning_cut_off(b), workers=1)
    with pytest.raises(ValueError, match="cut off"):
        judge({"state": {}, "questions": {"q": {"type": "noul", "instructions": "?"}}})
