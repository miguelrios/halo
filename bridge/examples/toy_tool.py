"""Run the five-node refund workflow with a Python tool backend and canned model answers. Offline.

    python examples/toy_tool.py
"""

import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "tests")]

from agentrun_bridge import Reply, Runner  # noqa: E402
from workflows import INPUT, REFUND, ToyOrders  # noqa: E402


def run_judge(request):
    # A typed question: one yes-probability per question id. A real host asks a model (see openai_run_judge).
    return {"answers": {qid: {"type": "noul", "noul": 0.93} for qid in request["questions"]}}


def run_node(request):
    # A generative node: answer with a value matching request["schema"]. Reply carries token usage.
    return Reply({"note": "We are sorry your mug arrived broken; a refund is on its way."}, {"prompt_tokens": 120, "completion_tokens": 18})


orders = ToyOrders()
with Runner() as runner:
    print("validate:", runner.validate(REFUND, INPUT))
    result = runner.run(REFUND, INPUT, run_node=run_node, run_judge=run_judge, run_effect=orders.run_effect)
print("ok:", result["ok"])
print("output:", json.dumps(result["output"]))
print("counters:", json.dumps(result["counters"]))
print("tool calls:", orders.calls)
for entry in result["trace"]:
    if entry["kind"] == "call":
        print(f"  {entry['method']:<10} {entry['label']:<14} {entry['ms']:.2f} ms")
