#!/usr/bin/env python
"""The eval command end to end on the real worlds and the real interpreter, with a client that answers every compile
prompt with that family's gold workflow (as the model would write it). No model, no network: it proves the pipeline
(prompt -> parse -> attach -> validate -> K unseen runs + the target run -> aggregation; the dry run is logged) and gives the
upper bound the compile mode can reach on those families.

    python halo_env/scripts/replay_gold_eval.py --n 3 --out results

Only families whose gold asks no model are replayed by default (the replay has no judge); pass --families to choose.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for path in (HERE.parent, HERE.parent.parent / "worlds", HERE.parent.parent / "bridge"):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

from halo_env.reward import iter_nodes  # noqa: E402

MODEL_NODES = {"judge", "extract", "decide", "agent"}


def asks_model(workflow: dict) -> bool:
    return any(
        n.get("node") in MODEL_NODES or (n.get("node") == "route" and "valuePath" not in n) for n in iter_nodes(workflow["root"])
    )


class GoldClient:
    """Answers a compile prompt with the gold of the family whose task opens it. ``create(**body)`` returns a dict (the
    lite engine's client); ``chat.completions.create`` is the async ``AsyncOpenAI`` shape (the Halo engine's)."""

    def __init__(self, targets: dict[str, str], tasks: dict[str, str]):
        self.targets, self.tasks = targets, tasks
        self.chat = self
        self.completions = _AsyncCompletions(self)

    def create(self, **request) -> dict:
        user = next(m["content"] for m in request["messages"] if m["role"] == "user")
        family = next(fid for fid, task in self.tasks.items() if user.startswith(f"Task: {task.strip()}"))
        text = self.targets[family]
        prompt_tokens = sum(len(str(m.get("content") or "")) for m in request["messages"]) // 4
        return {
            "id": "gold", "object": "chat.completion", "created": 0, "model": "gold",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(text) // 4,
                      "total_tokens": prompt_tokens + len(text) // 4},
        }  # fmt: skip


class _AsyncCompletions:
    def __init__(self, client: GoldClient):
        self._client = client

    async def create(self, **request):
        from openai.types.chat import ChatCompletion

        return ChatCompletion.model_validate(self._client.create(**request))


def main(argv: list[str] | None = None) -> dict:
    import halo_worlds

    from halo_env import eval as halo_eval
    from halo_env.prompt import compact_json
    from halo_env.sft_data import compact_target, default_gold_dir

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--splits", nargs="+", default=["train", "dev"])
    p.add_argument("--families", nargs="*", default=None)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--k_unseen", type=int, default=4)
    p.add_argument("--engine", choices=("auto", "halo", "lite"), default="auto")
    p.add_argument("--out", default="results")
    args = p.parse_args(argv)

    gold_dir = default_gold_dir(halo_worlds)
    targets, tasks = {}, {}
    for family in halo_worlds.families():
        path = gold_dir / f"{family.id}.json"
        if family.split not in args.splits or not path.exists():
            continue
        target = compact_target(family, json.loads(path.read_text()))
        if args.families is None and asks_model(target):
            continue
        if args.families is not None and family.id not in args.families:
            continue
        targets[family.id], tasks[family.id] = compact_json(target), family.task
    eval_args = halo_eval.parse_args(
        ["--base_url", "http://replay.invalid/v1", "--model", "gold-replay", "--mode", "emit",
         "--splits", *args.splits, "--families", *sorted(targets), "--n", str(args.n), "--k_unseen", str(args.k_unseen),
         "--node_adapters", "halo_env.fakes:scripted_adapters", "--engine", args.engine, "--out", args.out]
    )  # fmt: skip
    client = GoldClient(targets, tasks)
    if halo_eval.resolve_engine(eval_args) == "halo":
        report = asyncio.run(halo_eval.run_eval(eval_args, client))
        paths = halo_eval.write_outputs(report, args.out, "emit__gold-replay")
    else:
        from halo_env import lite_eval

        report = lite_eval.run(eval_args, client=client)
        paths = lite_eval.write_outputs(report, args.out, "emit__gold-replay")
    print(paths["md"].read_text())
    return report


if __name__ == "__main__":
    main()
