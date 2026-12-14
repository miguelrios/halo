"""Run a workflow against halo_worlds items through the AgentRun bridge, with a perfect judge.

Effects go to `World.call`. Typed questions (judge, route) and extract nodes are answered from the item's labels:
a question or an `out` property whose name is a key of `family.questions` gets that question's ground truth.
A text labeled unsure is answered the way a calibrated judge would: a yes-probability of 0.5, or a choice split
evenly over the two options it is torn between.
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT.parent / "bridge")]

import halo_worlds  # noqa: E402
from halo_worlds import UNSURE, ToolError  # noqa: E402

GOLD = pathlib.Path(__file__).resolve().parent


def load(family_id: str) -> dict:
    return json.loads((GOLD / f"{family_id}.json").read_text(encoding="utf-8"))


def _label(item, key: str, seen: str) -> dict:
    question = item.family.questions[key]["question"]
    rows = [r for r in item.labels if r["question"] == question]
    if len(rows) > 1:  # several texts carry this question: take the one the node was shown
        rows = [r for r in rows if r["text"] in seen] or rows
    if not rows:
        raise KeyError(f"{item.family_id} seed {item.seed}: no label for {key!r}")
    return rows[0]


def _truth(item, key: str, seen: str):
    answer = _label(item, key, seen)["answer"]
    if answer == UNSURE:
        raise ValueError(f"{item.family_id} seed {item.seed}: an extract node cannot say that {key!r} is unclear; ask it as a typed question")
    return answer


def adapters(item, world):
    def run_effect(request):
        try:
            return world.call(request["node"]["tool"], request["input"])
        except ToolError as error:
            raise RuntimeError(f"{error.code}: {error.message}") from None

    def run_judge(request):
        answers = {}
        known = item.family.questions
        for qid, question in request["questions"].items():
            key = qid if qid in known else next(iter(known)) if len(known) == 1 else qid  # a route asks its one question under its own id
            row = _label(item, key, _flat(request.get("state")))
            truth = row["answer"]
            if question["type"] == "noul":
                answers[qid] = {"type": "noul", "noul": 0.5 if truth == UNSURE else 0.97 if truth else 0.03}
                continue
            options = list(known[key]["options"])
            if truth == UNSURE:  # torn between two options: a calibrated judge splits its mass over them
                first, second = row["between"]
                share = {o: 0.47 if o in (first, second) else 0.06 / max(1, len(options) - 2) for o in options}
                answers[qid] = {"type": "choice", "choice": first, "confidence": 0.47, "probabilities": share}
            else:
                answers[qid] = {"type": "choice", "choice": truth, "confidence": 0.96,
                                "probabilities": {o: 0.96 if o == truth else 0.04 / (len(options) - 1) for o in options}}
        return {"answers": answers}

    def run_node(request):
        props = request["schema"].get("properties", {})
        return {name: _truth(item, name, _flat(request.get("user"))) for name in props}

    return {"run_effect": run_effect, "run_judge": run_judge, "run_node": run_node}


def _flat(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return "\n".join(_flat(v) for v in value.values())
    if isinstance(value, list):
        return "\n".join(_flat(v) for v in value)
    return json.dumps(value)


def run_item(runner, workflow: dict, item, **limits):
    world = item.fresh_world()
    result = runner.run(workflow, item.inputs, limits={"timeout_s": 30, "events": False, **limits}, **adapters(item, world))
    return world, result, item.check(world, result.get("output"))
