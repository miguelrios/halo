"""Adapters that answer AgentRun's generative nodes and typed questions from any OpenAI-compatible chat server
(vLLM, SGLang, a hosted API), with nothing but the standard library.

`openai_run_judge` answers each typed question with one short completion. A yes/no question's yes-probability, a
choice's distribution and a score's distribution come from the next-token probabilities of the answer labels (a
gpt-oss judge is asked through vLLM's completions API with its final channel prefilled, so its next token is the
answer). Without log-probabilities the label is read from a short reply, and the answer is marked uncalibrated.
"""

from __future__ import annotations

import json
import math
import os
import re
import string
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from .runner import Reply

LETTERS = string.ascii_uppercase


class ChatError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _post(base_url: str, body: dict, api_key: str | None, timeout: float, retries: int = 2,
          path: str = "/chat/completions") -> dict:
    url = base_url.rstrip("/") + path
    headers = {"Content-Type": "application/json"}
    key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(body).encode()
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:500]
            if error.code < 500 and error.code != 429 or attempt == retries:
                raise ChatError(f"{url} answered {error.code}: {detail}", error.code) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt == retries:
                raise ChatError(f"{url}: {error}") from None
        time.sleep(0.5 * (attempt + 1))
    raise AssertionError("unreachable")


def _usage(response: dict) -> dict:
    usage = response.get("usage") or {}
    return {"prompt_tokens": int(usage.get("prompt_tokens") or 0), "completion_tokens": int(usage.get("completion_tokens") or 0)}


def _json_from_text(text: str) -> Any:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except ValueError:
        start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
        if start < 0:
            raise
        return json.JSONDecoder().raw_decode(text[start:])[0]


def openai_run_node(base_url: str, model: str, *, api_key: str | None = None, temperature: float = 0.0,
                    max_tokens: int = 2048, timeout: float = 120.0, structured: bool = True,
                    extra_body: dict | None = None) -> Callable[[dict], Reply]:
    """A `run_node` adapter: one chat completion per generative node, its answer a JSON value of the node's schema.

    With `structured`, the request carries `response_format: json_schema` (vLLM's guided decoding); a server that
    refuses it is asked again without, and the JSON is read from the text. Tools are not offered: a node that names
    tools gets none (open question for agent nodes). The interpreter validates the answer against the schema.
    """
    use_schema = [structured]

    def run_node(request: dict) -> Reply:
        system = "\n\n".join(request.get("system") or [])
        schema = request.get("schema") or {}
        user = (f"{request.get('user', '')}\n\nAnswer with one JSON value that satisfies this JSON Schema, and nothing else:\n"
                f"{json.dumps(schema)}")
        body: dict = {"model": model, "messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}],
                      "temperature": temperature, "max_tokens": max_tokens, **(extra_body or {})}
        if use_schema[0]:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "submission", "schema": schema}}
        try:
            response = _post(base_url, body, api_key, timeout)
        except ChatError as error:
            if not use_schema[0] or error.status != 400:
                raise
            use_schema[0] = False
            body.pop("response_format")
            response = _post(base_url, body, api_key, timeout)
        text = response["choices"][0]["message"].get("content") or ""
        return Reply(_json_from_text(text), _usage(response))

    return run_node




# -- typed questions ---------------------------------------------------------------------------------------------------

HARMONY_FINAL = "<|channel|>final<|message|>"
"""The harmony final-channel header a gpt-oss judge's prompt is prefilled with, so its next token is the answer."""
INKLING_HEADER = ("<|message_model|>", "<|content_text|>")
"""Inkling's assistant header for a direct text answer, without a thinking channel."""
JUDGE_SYSTEM = "You answer one question about a record. Reply with the answer label alone."
TEXT_SYSTEM = "You answer one question about a record. Reply with exactly one of the allowed answers and nothing else."
_THINK = re.compile(r"<think>.*?</think>", re.S)


def _label_of(token: str, labels: list[str]) -> str | None:
    """The label a candidate first token stands for: the label itself (case, spacing and end punctuation ignored), or,
    for a token of two or more characters, the one label it begins ("unc" for "unclear": a tokenizer splits a long
    label, and its first piece carries the mass)."""
    key = token.strip().strip(".:)\"'*`").lower()
    if not key:
        return None
    for label in labels:
        if key == label.lower():
            return label
    if len(key) >= 2:
        found = [label for label in labels if label.lower().startswith(key)]
        if len(found) == 1:
            return found[0]
    return None


def _label_distribution(candidates: list[tuple[Any, Any]], labels: list[str]) -> dict[str, float] | None:
    """Each label's share of the first token's probability mass, renormalized over the labels; None when no candidate
    token stands for a label (no logprobs, or tokens sent as "token_id:N")."""
    mass = {label: 0.0 for label in labels}
    seen: set[str] = set()
    for token, logprob in candidates:
        if not isinstance(token, str) or logprob is None or token in seen:
            continue
        seen.add(token)
        label = _label_of(token, labels)
        if label is not None:
            mass[label] += math.exp(logprob)
    total = sum(mass.values())
    return None if total <= 0 else {label: value / total for label, value in mass.items()}


def _chat_candidates(response: dict) -> list[tuple[Any, Any]]:
    try:
        first = response["choices"][0]["logprobs"]["content"][0]
    except (KeyError, IndexError, TypeError):
        return []
    top = [(c.get("token"), c.get("logprob")) for c in first.get("top_logprobs") or []]
    return top + [(first.get("token"), first.get("logprob"))]


def _completion_candidates(response: dict) -> list[tuple[Any, Any]]:
    """vLLM's /v1/completions logprobs: `top_logprobs[0]` is a token -> logprob dict for the first position."""
    try:
        logprobs = response["choices"][0]["logprobs"] or {}
    except (KeyError, IndexError, TypeError):
        return []
    top = list(((logprobs.get("top_logprobs") or [None])[0] or {}).items())
    tokens, values = logprobs.get("tokens") or [], logprobs.get("token_logprobs") or []
    return top + ([(tokens[0], values[0])] if tokens and values else [])


def match_label(reply: str, labels: list[str]) -> str:
    """The label a reply states: the whole reply equal to one label (case, quotes, markup and end punctuation
    ignored), else exactly one label present as a whole word. Raises ValueError otherwise."""
    text = _THINK.sub("", reply or "").strip()
    bare = text.strip(" \t\n`\"'*_.:!").lower()
    for label in labels:
        if bare == label.lower():
            return label
    found = [label for label in labels if re.search(rf"(?<![\w-]){re.escape(label.lower())}(?![\w-])", text.lower())]
    if len(found) == 1:
        return found[0]
    raise ValueError(f"the judge answered {text[:80]!r}: {'several answers' if found else 'no allowed answer'} of {labels}")


def _choice_confidence(probabilities: dict[str, float], chosen: str) -> float:
    n = len(probabilities)
    return min(1.0, max(0.0, (probabilities[chosen] - 1 / n) / (1 - 1 / n)))


def _score_confidence(p: list[float]) -> float:
    n = len(p)
    mode = p.index(max(p))
    spread = sum(pi * abs(i - mode) for i, pi in enumerate(p))
    even = sum(abs(i - (n - 1) / 2) for i in range(n)) / n
    return min(1.0, max(0.0, 1 - spread / even))


def openai_run_judge(base_url: str, model: str, *, api_key: str | None = None, logprobs: bool = True,
                     top_logprobs: int = 20, timeout: float = 60.0, max_tokens: int = 1,
                     extra_body: dict | None = None, workers: int = 8, harmony: bool | None = None,
                     fallback: str = "text", text_max_tokens: int = 1024,
                     tokenizer_specials: dict[str, int] | None = None) -> Callable[[dict], dict]:
    """A `run_judge` adapter: one short completion per question, asked in parallel.

    yes/no (noul): labels "yes"/"no"; choice: letters A..Z, one per option (more than 26 options are asked as a JSON
    enum); score: digits 0..9, one per level, and the score is the distribution's mean, as AgentRun requires.

    Probabilities come from the answer's first token: each label's mass (summed over case and spacing variants, and
    over a long label's first piece) renormalized over the labels.
    - A chat model is asked with `max_tokens` 1 and `return_tokens_as_token_ids: false`, so a vLLM server started with
      `--return-tokens-as-token-ids` (GRPO) still names its tokens; a server that rejects the key is asked without it
      from then on. A Qwen3 model gets `chat_template_kwargs.enable_thinking: false` unless `extra_body` sets it.
    - A harmony model (gpt-oss; `harmony=None` decides by the model name) spends its first tokens on a channel
      header, so it is asked through vLLM's /tokenize and /v1/completions: the chat prompt rendered with reasoning
      effort low, then the final-channel header appended, so the next token is the answer.

    - If the served tokenizer declares the two Inkling assistant-text specials, a probability query
      appends those IDs after the rendered chat and asks for one completion token. The tokenizer
      endpoint must agree with the declared IDs. Text-only queries keep the original chat path.

    When no label has any mass (the server returned no logprobs, or none of its tokens is a label), `fallback="text"`
    asks once for a short reply and reads the label from it (exact, then one whole word). That answer has no
    probability behind it: it is one-hot, and the result says so with `confidence_source: "uncalibrated"` for that
    question and `calibrated: false`. `fallback="error"` raises instead, for a run whose confidence gates must see real
    probabilities.
    """
    extra = dict(extra_body or {})
    if "qwen3" in model.lower():
        extra["chat_template_kwargs"] = {"enable_thinking": False, **(extra.get("chat_template_kwargs") or {})}
    specials = dict(tokenizer_specials or {})
    use_inkling = logprobs and all(t in specials for t in INKLING_HEADER)
    use_harmony = not use_inkling and (("gpt-oss" in model.lower()) if harmony is None else harmony)
    if fallback not in ("text", "error"):
        raise ValueError(f"fallback must be 'text' or 'error', not {fallback!r}")
    v1 = base_url.rstrip("/")
    root = v1[: -len("/v1")] if v1.endswith("/v1") else v1
    v1 = v1 if v1.endswith("/v1") else v1 + "/v1"
    token_names = [True]  # send return_tokens_as_token_ids: false until a server refuses the key
    prefill: list[list[int]] = []
    prefill_lock = threading.Lock()

    def messages(system: str, user: str) -> list[dict]:
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def chat_first_token(user: str) -> dict:
        body: dict = {"model": model, "temperature": 0.0, "max_tokens": max_tokens, "messages": messages(JUDGE_SYSTEM, user),
                      **extra, "logprobs": True, "top_logprobs": top_logprobs}
        if token_names[0]:
            body["return_tokens_as_token_ids"] = False
        try:
            return _post(base_url, body, api_key, timeout)
        except ChatError as error:
            if not (token_names[0] and error.status == 400 and "return_tokens_as_token_ids" in str(error)):
                raise
            token_names[0] = False
            body.pop("return_tokens_as_token_ids")
            return _post(base_url, body, api_key, timeout)

    def prefill_ids() -> list[int]:
        with prefill_lock:
            if not prefill:
                header = "".join(INKLING_HEADER) if use_inkling else HARMONY_FINAL
                tokens = _post(root, {"model": model, "prompt": header, "add_special_tokens": False},
                               api_key, timeout, path="/tokenize")["tokens"]
                ids = [int(t) for t in tokens]
                if use_inkling and ids != [specials[t] for t in INKLING_HEADER]:
                    raise ValueError("Inkling assistant-text header differs from the served tokenizer")
                prefill.append(ids)
            return prefill[0]

    def prefilled_first_token(user: str) -> dict:
        template = {"reasoning_effort": "low", **(extra.get("chat_template_kwargs") or {})}
        if use_inkling:
            template["reasoning_effort"] = "none"
        rendered = _post(root, {"model": model, "messages": messages(JUDGE_SYSTEM, user), "add_generation_prompt": True,
                                "chat_template_kwargs": template}, api_key, timeout, path="/tokenize")
        body = {"model": model, "prompt": [int(t) for t in rendered["tokens"]] + prefill_ids(), "max_tokens": 1,
                "temperature": 0.0, "logprobs": top_logprobs, "return_tokens_as_token_ids": False}
        return _post(v1, body, api_key, timeout, path="/completions")

    def text_answer(question: str, labels: list[str], usage: dict) -> str:
        user = question + f"\nAllowed answers: {' | '.join(labels)}"
        body: dict = {"model": model, "temperature": 0.0, "max_tokens": text_max_tokens, **extra, "messages": messages(TEXT_SYSTEM, user)}
        if use_harmony:
            body.setdefault("reasoning_effort", "low")
        content = ""
        for _ in range(2):  # an empty reply (reasoning ran past the cap) is asked once more: a question is a read
            response = _post(base_url, body, api_key, timeout)
            for key, value in _usage(response).items():
                usage[key] += value
            content = response["choices"][0]["message"].get("content") or ""
            if _THINK.sub("", content).strip():
                break
        return match_label(content, labels)

    def ask(state: Any, instructions: str, lines: list[str], labels: list[str]) -> tuple[dict[str, float], str]:
        question = f"Record:\n{json.dumps(state, ensure_ascii=False, indent=1)}\n\nQuestion: {instructions}\n" + "".join(f"{line}\n" for line in lines)
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        reply = None
        if logprobs:
            if use_inkling or use_harmony:
                response = prefilled_first_token(question + f"Answer with exactly one of: {', '.join(labels)}.")
                probabilities = _label_distribution(_completion_candidates(response), labels)
                reply = (response.get("choices") or [{}])[0].get("text")
            else:
                response = chat_first_token(question + f"Answer with exactly one of: {', '.join(labels)}.")
                probabilities = _label_distribution(_chat_candidates(response), labels)
                reply = response["choices"][0]["message"].get("content")
            for key, value in _usage(response).items():
                usage[key] += value
            if probabilities is not None:
                return probabilities, "logprobs", usage
        if fallback == "error":
            raise ValueError(f"the judge gave no probability for any of {labels} (reply {reply!r}); fallback='error' refuses an uncalibrated answer")
        try:
            chosen = match_label(reply or "", labels) if not use_harmony else None
        except ValueError:
            chosen = None
        if chosen is None:
            chosen = text_answer(question, labels, usage)
        return {label: 1.0 if label == chosen else 0.0 for label in labels}, "uncalibrated", usage

    def ask_enum(state: Any, instructions: str, options: list[str], criteria: dict) -> tuple[str, dict]:
        lines = [f"- {option}" + (f": {criteria[option]}" if criteria.get(option) else "") for option in options]
        prompt = f"Record:\n{json.dumps(state, ensure_ascii=False, indent=1)}\n\nQuestion: {instructions}\nOptions:\n" + "\n".join(lines)
        schema = {"type": "object", "required": ["answer"], "additionalProperties": False, "properties": {"answer": {"type": "string", "enum": options}}}
        body = {"model": model, "temperature": 0.0, "max_tokens": text_max_tokens, **extra,
                "messages": [{"role": "user", "content": prompt + '\nReply as JSON: {"answer": <option>}.'}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}}
        response = _post(base_url, body, api_key, timeout)
        answer = _json_from_text(response["choices"][0]["message"].get("content") or "")["answer"]
        if answer not in options:
            raise ValueError(f"the judge chose {answer!r}, not an option")
        return answer, _usage(response)

    def answer(state: Any, question: dict) -> tuple[dict, str | None, dict]:
        kind = question["type"]
        instructions = question.get("instructions", "")
        if kind == "noul":
            criteria = question.get("criteria") or {}
            lines = []
            if criteria.get("true"):
                lines.append(f"Answer yes when: {criteria['true']}")
            if criteria.get("false"):
                lines.append(f"Answer no when: {criteria['false']}")
            p, source, usage = ask(state, instructions, lines, ["yes", "no"])
            return {"type": "noul", "noul": p["yes"]}, ("uncalibrated" if source == "uncalibrated" else None), usage
        if kind == "choice":
            criteria = question["criteria"]
            options = list(criteria)
            if len(options) > len(LETTERS):
                chosen, usage = ask_enum(state, instructions, options, criteria)
                probabilities = {option: 1.0 if option == chosen else 0.0 for option in options}
                source = "uncalibrated"
            else:
                labels = list(LETTERS[: len(options)])
                lines = ["Options:"] + [f"{label}. {option}" + (f": {criteria[option]}" if criteria[option] else "") for label, option in zip(labels, options)]
                p, source, usage = ask(state, instructions, lines, labels)
                probabilities = {option: p[label] for label, option in zip(labels, options)}
                chosen = max(options, key=lambda option: probabilities[option])
            return ({"type": "choice", "choice": chosen, "probabilities": probabilities, "confidence": _choice_confidence(probabilities, chosen)},
                    "uncalibrated" if source == "uncalibrated" else "derived", usage)
        if kind == "score":
            levels = question["criteria"]
            labels = [str(i) for i in range(len(levels))]
            lines = ["Levels:"] + [f"{i}. {text}" for i, text in enumerate(levels)]
            p, source, usage = ask(state, instructions, lines, labels)
            ordered = [p[label] for label in labels]
            return ({"type": "score", "score": sum(i * pi for i, pi in enumerate(ordered)), "legend": dict(zip(labels, levels)),
                     "probabilities": dict(zip(labels, ordered)), "confidence": _score_confidence(ordered)},
                    "uncalibrated" if source == "uncalibrated" else "derived", usage)
        raise ValueError(f"question type {kind!r} is not supported by this judge")

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="agentrun-judge")

    def run_judge(request: dict) -> dict:
        questions = request["questions"]
        state = request.get("state")
        results = dict(zip(questions, pool.map(lambda q: answer(state, q), questions.values())))
        answers = {qid: result[0] for qid, result in results.items()}
        sources = {qid: result[1] for qid, result in results.items() if result[1]}
        usage = {"input_tokens": sum(r[2]["prompt_tokens"] for r in results.values()),
                 "output_tokens": sum(r[2]["completion_tokens"] for r in results.values())}
        return {"answers": answers, "model": model, "usage": usage, **({"confidence_source": sources} if sources else {}),
                "calibrated": "uncalibrated" not in sources.values()}

    return run_judge
