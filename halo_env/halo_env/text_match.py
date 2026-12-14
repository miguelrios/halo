"""A ``run_judge`` adapter that reads the judge's answer from its reply text, for a served model whose first token
carries no label (a reasoning model, or one that returns no content at ``max_tokens: 1``).

Each typed question is asked once with its answer set listed; the reply (reasoning stripped) is matched exactly, then
as one whole word, against the labels. The answer is uncalibrated: the matched label gets probability 1.0 and every
other label 0, so ``confidence`` is 1.0 and a workflow's confidence gate (``< 0.7``) never fires under this adapter.
That is a property of a confidence gate on an uncalibrated judge, recorded as ``calibrated: false`` and
``confidence_source: uncalibrated`` in every result. An empty reply is asked once more (a judge question is a
read); a reply that names no label, or several, raises, and the host records an adapter error.

    run_node, run_judge = backends.load_node_adapters("text-match", base_url=..., model=...)
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

JUDGE_ADAPTER = "text-match"
SYSTEM_PROMPT = "You answer one question about a record. Reply with exactly one of the allowed answers and nothing else."
_THINK = re.compile(r"<think>.*?</think>", re.S)


def match_label(reply: str, labels: Sequence[str]) -> str:
    """The label ``reply`` states: the whole reply equal to one label (case, quotes, markup and end punctuation
    ignored), else exactly one label present as a whole word. Raises ``ValueError`` otherwise."""
    text = _THINK.sub("", reply or "").strip()
    bare = text.strip(" \t\n`\"'*_.:!").lower()
    for label in labels:
        if bare == label.lower():
            return label
    found = [label for label in labels if re.search(rf"(?<![\w-]){re.escape(label.lower())}(?![\w-])", text.lower())]
    if len(found) == 1:
        return found[0]
    why = "several answers" if found else "no allowed answer"
    raise ValueError(f"the judge answered {text[:80]!r}: {why} of {list(labels)}")


def _post(base_url: str, body: dict, api_key: str | None, timeout: float) -> dict:
    from agentrun_bridge.openai import _post as post  # retries 429, 5xx and connection errors; keys from the env

    return post(base_url, body, api_key, timeout)


def text_match_run_judge(base_url: str, model: str, *, api_key: str | None = None, max_tokens: int = 2048,
                         retry_max_tokens: int = 8192, timeout: float = 120.0, extra_body: dict | None = None,
                         workers: int = 8, post: Callable[..., dict] | None = None) -> Callable[[dict], dict]:  # fmt: skip
    """``run_judge`` over an OpenAI-compatible endpoint. ``post(base_url, body, api_key, timeout)`` is the transport
    (tests pass a scripted one). An empty reply is asked once more; when it was cut off at the cap
    (``finish_reason: length``, a reasoning model that reasoned to ``max_tokens`` and said nothing), the second ask
    gets ``retry_max_tokens``, since the same cap cuts it off the same way."""
    send = post or _post

    def ask(state: Any, instructions: str, lines: list[str], labels: list[str]) -> tuple[str, dict]:
        prompt = (f"Record:\n{json.dumps(state, ensure_ascii=False, indent=1)}\n\nQuestion: {instructions}\n"
                  + "".join(f"{line}\n" for line in lines) + f"Allowed answers: {' | '.join(labels)}")  # fmt: skip
        body = {"model": model, "temperature": 0.0, "max_tokens": max_tokens, **(extra_body or {}),
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]}  # fmt: skip
        tokens = {"prompt_tokens": 0, "completion_tokens": 0}
        cut_off = False
        for _ in range(2):  # an empty reply (reasoning ran past the cap, or nothing said) is asked once more
            response = send(base_url, body, api_key, timeout)
            usage = response.get("usage") or {}
            tokens["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            tokens["completion_tokens"] += int(usage.get("completion_tokens") or 0)
            choice = (response.get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content") or ""
            if _THINK.sub("", content).strip():
                break
            cut_off = choice.get("finish_reason") == "length"
            if cut_off:
                body = {**body, "max_tokens": max(body["max_tokens"], retry_max_tokens)}
        if cut_off and not _THINK.sub("", content).strip():
            raise ValueError(f"the judge answered '': cut off at max_tokens {body['max_tokens']} with no answer of {list(labels)}")
        return match_label(content, labels), tokens

    def answer(state: Any, question: dict) -> tuple[dict, dict]:
        kind = question["type"]
        instructions = question.get("instructions", "")
        if kind == "noul":
            criteria = question.get("criteria") or {}
            lines = [f"Answer yes when: {criteria['true']}"] if criteria.get("true") else []
            lines += [f"Answer no when: {criteria['false']}"] if criteria.get("false") else []
            chosen, usage = ask(state, instructions, lines, ["yes", "no"])
            return {"type": "noul", "noul": 1.0 if chosen == "yes" else 0.0}, usage
        if kind == "choice":
            criteria = question["criteria"]
            options = list(criteria)
            lines = ["Options:"] + [f"- {o}" + (f": {criteria[o]}" if criteria[o] else "") for o in options]
            chosen, usage = ask(state, instructions, lines, options)
            probabilities = {o: 1.0 if o == chosen else 0.0 for o in options}
            return {"type": "choice", "choice": chosen, "probabilities": probabilities, "confidence": 1.0}, usage
        if kind == "score":
            levels = question["criteria"]
            labels = [str(i) for i in range(len(levels))]
            lines = ["Levels:"] + [f"{i}. {text}" for i, text in enumerate(levels)]
            chosen, usage = ask(state, instructions, lines, labels)
            probabilities = {label: 1.0 if label == chosen else 0.0 for label in labels}
            return {"type": "score", "score": float(int(chosen)), "legend": dict(zip(labels, levels)),
                    "probabilities": probabilities, "confidence": 1.0}, usage  # fmt: skip
        raise ValueError(f"question type {kind!r} is not supported by this judge")

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="text-match-judge")

    def run_judge(request: dict) -> dict:
        questions = request["questions"]
        state = request.get("state")
        results = dict(zip(questions, pool.map(lambda q: answer(state, q), questions.values())))
        return {
            "answers": {qid: r[0] for qid, r in results.items()},
            "model": model,
            "usage": {"input_tokens": sum(r[1]["prompt_tokens"] for r in results.values()),
                      "output_tokens": sum(r[1]["completion_tokens"] for r in results.values())},  # fmt: skip
            "confidence_source": {qid: "uncalibrated" for qid in results},
            "calibrated": False,
        }

    return run_judge
