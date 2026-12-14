"""FS-DEMO-P's judge request with history (results/demo-p/RULE.md, pinned there by this file's sha256).

The body is the bridge helper's single-turn chat body (``agentrun_bridge.openai.openai_run_judge``, its
``chat_first_token``), with stored user/assistant exchanges between the system message and the question. With no
exchanges it is the helper's body key for key (``tests/test_demo_p.py``'s parity tests). The answer is read with the
helper's own first-token functions and its rule for a choice: the label distribution over the letters, then ``max`` in
letter order, so a tie goes to the earlier letter.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from agentrun_bridge.openai import ChatError, _chat_candidates, _label_distribution, _post

LETTERS = ("A", "B", "C")


def body(model: str, system: str, exchanges: Sequence[tuple[str, str]], user: str, extra_body: dict | None, *,
         top_logprobs: int = 20, token_names: bool = True) -> dict:
    """The chat body: ``[system, (user, assistant) per exchange, user]`` and the helper's parameters, in its order."""
    extra = dict(extra_body or {})
    if "qwen3" in model.lower():
        extra["chat_template_kwargs"] = {"enable_thinking": False, **(extra.get("chat_template_kwargs") or {})}
    messages = [{"role": "system", "content": system}]
    for question, answer in exchanges:
        messages += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    messages.append({"role": "user", "content": user})
    out: dict = {"model": model, "temperature": 0.0, "max_tokens": 1, "messages": messages, **extra, "logprobs": True,
                 "top_logprobs": top_logprobs}
    if token_names:
        out["return_tokens_as_token_ids"] = False
    return out


def asker(base_url: str, model: str, extra_body: dict | None, *, api_key: str | None = None, timeout: float = 60.0,
          post: Callable[..., dict] = _post) -> Callable[[str, Sequence[tuple[str, str]], str], dict]:
    """``ask(system, exchanges, user)`` -> the server's response. As the helper: ``return_tokens_as_token_ids: false``
    is sent until a server refuses the key with a 400, and from then on it is left out."""
    token_names = [True]

    def ask(system: str, exchanges: Sequence[tuple[str, str]], user: str) -> dict:
        sent = body(model, system, exchanges, user, extra_body, token_names=token_names[0])
        try:
            return post(base_url, sent, api_key, timeout)
        except ChatError as error:
            if not (token_names[0] and error.status == 400 and "return_tokens_as_token_ids" in str(error)):
                raise
            token_names[0] = False
            sent.pop("return_tokens_as_token_ids")
            return post(base_url, sent, api_key, timeout)

    return ask


def decode(response: dict) -> tuple[str, dict[str, float]]:
    """(letter, probabilities). ValueError when no first-token candidate is a letter or a probability is not finite."""
    p = _label_distribution(_chat_candidates(response), list(LETTERS))
    if p is None:
        raise ValueError("no first-token mass on A, B or C")
    if not all(math.isfinite(v) for v in p.values()):
        raise ValueError("a first-token probability is not finite")
    return max(LETTERS, key=lambda letter: p[letter]), p
