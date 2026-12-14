"""A free-text `run_judge`: one unconstrained reply per question, read by a fixed parser.

This is the control arm of the typed-judgment ablation (experiments/e4). `openai_run_judge` reads the answer off the
first token's probabilities. This adapter instead asks the same model the same question on the same record, with the
options listed by name and meaning, lets it reply in its own words, and reads the option from the reply with
`parse_answer`. The answer is one-hot and marked `calibrated: false`. A reply naming no option, or several, is an
`InvalidAnswer`: the call fails, it is never retried, and no option is guessed.

The parser was frozen before any model output was seen (experiments/e4/PLAN.md); do not tune it on replies.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from .openai import _THINK, _post, _usage

FREETEXT_SYSTEM = "You answer one question about a record."
FREETEXT_PROMPT_END = "Answer the question."


class InvalidAnswer(ValueError):
    """The reply names no option, or more than one. `reply` is the raw text."""

    def __init__(self, message: str, reply: str):
        super().__init__(message)
        self.reply = reply


def _norm(text: str) -> str:
    """Lowercase; markdown, quotes and underscores to spaces; runs of spaces and tabs to one space (newlines kept)."""
    text = re.sub(r"[*`#>\"'_~|]", " ", text.lower())
    return "\n".join(re.sub(r"[ \t ]+", " ", line).strip() for line in text.split("\n"))


def _starts_with(text: str, option: str) -> bool:
    return re.match(rf"{re.escape(option)}(?![a-z0-9])", text) is not None


def parse_answer(reply: str, options: list[str]) -> tuple[str | None, str]:
    """`(option, rule)` for a free reply, or `(None, "invalid")`. Rules, first match wins:

    a. the whole reply is one option (trailing punctuation ignored);
    b. the first line that begins "answer:" or "final answer:" (also "answer is", "-" for ":", and either one after
       "the " or "my ") goes on with an option; only that first answer line is read;
    c. the reply begins with an option, followed by a non-alphanumeric character or the end;
    d. exactly one distinct option appears anywhere as a whole word.
    Anything else is invalid: no option, two or more options, or a synonym ("ambiguous" is not "unclear").
    Options are compared after the same normalization as the reply; longer options are tried first in b and c.
    """
    text = _norm(_THINK.sub("", reply or "")).strip()
    if not text:
        return None, "invalid"
    names = {_norm(option).strip(): option for option in options}
    by_length = sorted(names, key=len, reverse=True)
    bare = text.strip(" \n.!,;:")
    if bare in names:
        return names[bare], "a"
    for line in text.split("\n"):
        found = re.match(r"(?:(?:the|my) )?(?:final answer|answer)(?: is)?\s*[:\-]\s*(.*)$|(?:(?:the|my) )?(?:final answer|answer) is\s+(.*)$", line)
        if found:  # only the first answer line counts; if it names no option, rules c and d still apply
            rest = (found.group(1) if found.group(1) is not None else found.group(2)).strip()
            for name in by_length:
                if _starts_with(rest, name):
                    return names[name], "b"
            break
    for name in by_length:
        if _starts_with(text, name):
            return names[name], "c"
    present = [name for name in names if re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", text)]
    if len(present) == 1:
        return names[present[0]], "d"
    return None, "invalid"


def freetext_prompt(state: Any, instructions: str, options: list[str], criteria: dict) -> str:
    lines = [f"- {option}" + (f": {criteria[option]}" if criteria.get(option) else "") for option in options]
    return (f"Record:\n{json.dumps(state, ensure_ascii=False, indent=1)}\n\nQuestion: {instructions}\nOptions:\n"
            + "\n".join(lines) + f"\n\n{FREETEXT_PROMPT_END}")


def openai_run_judge_freetext(base_url: str, model: str, *, api_key: str | None = None, max_tokens: int = 512,
                              timeout: float = 120.0, extra_body: dict | None = None, workers: int = 8) -> Callable[[dict], dict]:
    """A `run_judge` adapter for choice and yes/no questions: one reply per question at temperature 0, thinking off
    for Qwen3, `max_tokens` 512. The result carries each reply and the parser rule that read it under `freetext`."""
    extra = dict(extra_body or {})
    if "qwen3" in model.lower():
        extra["chat_template_kwargs"] = {"enable_thinking": False, **(extra.get("chat_template_kwargs") or {})}

    def ask(state: Any, instructions: str, options: list[str], criteria: dict) -> tuple[str, str, str, dict]:
        body = {"model": model, "temperature": 0.0, "max_tokens": max_tokens, **extra,
                "messages": [{"role": "system", "content": FREETEXT_SYSTEM},
                             {"role": "user", "content": freetext_prompt(state, instructions, options, criteria)}]}
        response = _post(base_url, body, api_key, timeout)
        reply = response["choices"][0]["message"].get("content") or ""
        chosen, rule = parse_answer(reply, options)
        if chosen is None:
            raise InvalidAnswer(f"the free reply names {'no option' if rule == 'invalid' else rule} of {options}: {reply[:120]!r}", reply)
        return chosen, rule, reply, _usage(response)

    def answer(state: Any, question: dict) -> tuple[dict, dict, dict]:
        kind = question["type"]
        instructions = question.get("instructions", "")
        if kind == "choice":
            criteria = question["criteria"]
            options = list(criteria)
            chosen, rule, reply, usage = ask(state, instructions, options, criteria)
            return ({"type": "choice", "choice": chosen, "probabilities": {o: 1.0 if o == chosen else 0.0 for o in options}, "confidence": 1.0},
                    {"reply": reply, "rule": rule}, usage)
        if kind == "noul":
            criteria = question.get("criteria") or {}
            meanings = {"yes": criteria.get("true", ""), "no": criteria.get("false", "")}
            chosen, rule, reply, usage = ask(state, instructions, ["yes", "no"], meanings)
            return {"type": "noul", "noul": 1.0 if chosen == "yes" else 0.0}, {"reply": reply, "rule": rule}, usage
        raise ValueError(f"question type {kind!r} is not supported by the free-text judge")

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="agentrun-judge-freetext")

    def run_judge(request: dict) -> dict:
        questions = request["questions"]
        state = request.get("state")
        results = dict(zip(questions, pool.map(lambda q: answer(state, q), questions.values())))
        usage = {"input_tokens": sum(r[2]["prompt_tokens"] for r in results.values()),
                 "output_tokens": sum(r[2]["completion_tokens"] for r in results.values())}
        return {"answers": {qid: r[0] for qid, r in results.items()}, "model": model, "usage": usage,
                "confidence_source": {qid: "uncalibrated" for qid in results}, "calibrated": False,
                "freetext": {qid: r[1] for qid, r in results.items()}}

    return run_judge
