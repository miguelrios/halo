"""Run the refund workflow against an OpenAI-compatible server: here a fake one on localhost that returns
logprobs, so the judge's probability comes from the first answer token's distribution. Offline.

    python examples/fake_openai_judge.py

Against a real local server (vLLM, llama.cpp, ...), pass its base URL and model name instead:
    openai_run_judge("http://127.0.0.1:8000/v1", "Qwen/Qwen3-8B", extra_body={"chat_template_kwargs": {"enable_thinking": False}})
"""

import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "tests")]

from agentrun_bridge import Runner, openai_run_judge, openai_run_node  # noqa: E402
from agentrun_bridge.testing import FakeOpenAI  # noqa: E402
from workflows import INPUT, REFUND, ToyOrders  # noqa: E402


def model(body):
    """The fake server's brain: a yes/no question gets 'yes' with these first-token probabilities; anything else
    gets the note as JSON."""
    if body.get("logprobs"):
        return {"content": "yes", "logprobs": {"yes": 0.72, " yes": 0.06, "no": 0.2, "No": 0.02}}
    return json.dumps({"note": "Sorry about the broken mug; we have refunded you."})


orders = ToyOrders()
with FakeOpenAI(model) as server, Runner() as runner:
    result = runner.run(REFUND, INPUT, run_node=openai_run_node(server.base_url, "fake"),
                        run_judge=openai_run_judge(server.base_url, "fake"), run_effect=orders.run_effect)
    judge_request = next(body for body in server.requests if body.get("logprobs"))
print("ok:", result["ok"], "output:", json.dumps(result["output"]))
print("P(damaged) from logprobs:", result["state"]["damage$answers"]["answers"]["damaged"]["noul"])
print("judge request: max_tokens", judge_request["max_tokens"], "top_logprobs", judge_request["top_logprobs"])
print("counters:", json.dumps(result["counters"]))
