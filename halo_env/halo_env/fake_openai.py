"""A scripted stand-in for the policy endpoint, so the eval command runs end to end with no model and no network: it
answers the compile prompt with a fixture workflow, the python prompt with a fixture program, and plays the ReAct
baseline over the fake families. ``FakeOpenAI`` stands in for an ``AsyncOpenAI`` client (Halo engine);
``FakeChatClient`` for :class:`halo_env.lite.ChatClient` (lite engine, standard library only). Tests and the offline
demo (``python -m halo_env.fake_openai``) use them."""

from __future__ import annotations

import json
import re
from typing import Any

from halo_env import fakes

COMPILE_PICKS = {"shop.refund_if_eligible": "refund-correct", "shop.tag_damage_tickets": "damage-judge"}
_INPUT_LINE = re.compile(r"^(?:Input for this run|This run's input[^:]*): (\{.*\})$", re.MULTILINE)


def _family_of(text: str) -> str:
    return "shop.tag_damage_tickets" if "ticket" in text.lower() else "shop.refund_if_eligible"


def _completion(content: str | None, tool_calls: list[dict] | None, prompt_tokens: int, completion_tokens: int) -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "fake",
        "object": "chat.completion",
        "created": 0,
        "model": "fake",
        "choices": [{"index": 0, "finish_reason": "tool_calls" if tool_calls else "stop", "message": message}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _call(i: int, name: str, args: dict) -> dict:
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class _Script:
    def __init__(self, picks: dict[str, str]):
        self.picks = picks
        self.requests: list[dict[str, Any]] = []

    def answer(self, request: dict[str, Any]) -> dict:
        self.requests.append(request)
        messages = request["messages"]
        prompt_tokens = sum(len(str(m.get("content") or "")) for m in messages) // 4
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = next(m["content"] for m in messages if m["role"] == "user")
        if system.startswith(fakes.JUDGE_SYSTEM_MARK):
            return _completion(fakes.judge_reply(user), None, prompt_tokens, 1)
        family = _family_of(user)
        if system.startswith("You are an AgentRun workflow compiler"):
            text = json.dumps(fakes.WORKFLOWS[self.picks[family]])
            return _completion(text, None, prompt_tokens, len(text) // 4)
        if system.startswith("You write one Python function"):
            text = fakes.PYTHON_PROGRAMS[self.picks.get("python:" + family, family)]
            return _completion(text, None, prompt_tokens, len(text) // 4)
        return self._react(messages, user, family, prompt_tokens)

    def _react(self, messages: list[dict], user: str, family: str, prompt_tokens: int) -> dict:
        inputs = json.loads(_INPUT_LINE.search(user).group(1))
        results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        step = len(results)
        if family == "shop.refund_if_eligible":
            if step == 0:
                return _completion(None, [_call(1, "get_order", {"order_id": inputs["order_id"]})], prompt_tokens, 20)
            order = results[0]
            if step == 1 and fakes._eligible(order):
                args = {"order_id": order["order_id"], "amount": order["total"]}
                return _completion(None, [_call(2, "refund_order", args)], prompt_tokens, 25)
            eligible = fakes._eligible(order)
            answer = {"refunded": eligible, "amount": order["total"] if eligible else 0}
            return _completion(json.dumps(answer), None, prompt_tokens, 15)
        if step == 0:
            return _completion(None, [_call(1, "get_ticket", {"ticket_id": inputs["ticket_id"]})], prompt_tokens, 20)
        damaged = fakes.TRUTH[results[0]["body"]]
        if step == 1:
            args = {"ticket_id": inputs["ticket_id"], "tag": "damage" if damaged else "other"}
            return _completion(None, [_call(2, "add_tag", args)], prompt_tokens, 20)
        return _completion(json.dumps({"damaged": damaged}), None, prompt_tokens, 10)


class _Completions:
    def __init__(self, script: _Script):
        self._script = script

    @property
    def requests(self) -> list[dict[str, Any]]:
        return self._script.requests

    async def create(self, **request: Any):
        from openai.types.chat import ChatCompletion

        return ChatCompletion.model_validate(self._script.answer(request))


class _Chat:
    def __init__(self, script: _Script):
        self.completions = _Completions(script)


class FakeOpenAI:
    """An ``AsyncOpenAI`` stand-in (needs the ``openai`` package, which the Halo image has)."""

    def __init__(self, picks: dict[str, str] | None = None):
        self.chat = _Chat(_Script({**COMPILE_PICKS, **(picks or {})}))


class FakeChatClient:
    """A :class:`halo_env.lite.ChatClient` stand-in: ``create(**body)`` returns the response as a dict."""

    def __init__(self, picks: dict[str, str] | None = None):
        self._script = _Script({**COMPILE_PICKS, **(picks or {})})
        self.requests = self._script.requests

    def create(self, **request: Any) -> dict:
        return self._script.answer(request)


def main() -> None:
    """Offline demo of the eval command: every mode over the fake families, tables printed. Runs on the Halo engine
    when Halo imports, else on the lite engine (python mode always on lite)."""
    import asyncio
    import tempfile

    from halo_env import eval as halo_eval

    out = tempfile.mkdtemp(prefix="halo-env-demo-")
    for mode in ("emit", "react", "python"):
        args = halo_eval.parse_args(
            [
                "--base_url", "http://fake.invalid/v1", "--model", "scripted", "--mode", mode,
                "--splits", "train", "dev", "--n", "4", "--worlds", "halo_env.fakes",
                "--runner", "halo_env.fakes:FakeRunner", "--node_adapters", "halo_env.fakes:scripted_adapters",
                "--out", out,
            ]
        )  # fmt: skip
        if halo_eval.resolve_engine(args) == "halo":
            report = asyncio.run(halo_eval.run_eval(args, FakeOpenAI()))
            paths = halo_eval.write_outputs(report, out, halo_eval.default_tag(args))
        else:
            from halo_env import lite_eval

            report = lite_eval.run(args, client=FakeChatClient())
            paths = lite_eval.write_outputs(report, out, halo_eval.default_tag(args))
        print(paths["md"].read_text())
    print(f"outputs in {out}")


if __name__ == "__main__":
    main()
