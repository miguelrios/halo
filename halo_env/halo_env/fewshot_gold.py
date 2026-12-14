"""Few-shot examples from the gold workflows (``worlds/gold/<family_id>.json``, train and dev families only).

Each example is one instance of a gold family at a fixed training seed, rendered as the compile prompt renders it,
answered with the gold written the way the model writes it (result schemas stripped, as in the SFT targets).
:func:`halo_env.prompt.select_fewshot` then keeps only examples of another family and another app than the
episode's, so an example never shows the task being compiled; held-out families have no gold at all.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from halo_env import backends
from halo_env.prompt import FewShotExample, load_fewshot
from halo_env.sft_data import compact_target, default_gold_dir

GOLD_SPLITS = ("train", "dev")
# A training seed outside the SFT and default GRPO blocks: the example's input values come from no eval instance.
EXAMPLE_SEED = 9_999


def gold_examples(worlds: Any, gold_dir: Path | None = None, *, seed: int = EXAMPLE_SEED) -> list[FewShotExample]:
    gold_dir = Path(gold_dir) if gold_dir else default_gold_dir(worlds)
    examples = []
    for split in GOLD_SPLITS:
        for family in worlds.families(split):
            path = gold_dir / f"{family.id}.json"
            if not path.exists():
                continue
            compact = compact_target(family, json.loads(path.read_text(encoding="utf-8")))
            examples.append(FewShotExample(task=backends.task_spec(family, family.sample(seed)), workflow=compact))
    # Small examples first: the prompt budget goes further, and select_fewshot takes the first n that qualify.
    return sorted(examples, key=lambda ex: len(json.dumps(ex.workflow)))


def composed_examples(composed: Iterable[Any], *, seed: int = EXAMPLE_SEED) -> list[FewShotExample]:
    """One example per composed procedure (the family id up to ``__``; its smallest variant), ordered round-robin over
    the apps, smallest first within each, so the first ``n`` examples span apps. Program-emitted workflows: the only
    few-shot source a data-generation prompt may use (gold and the hand-written library were written with a closed
    model)."""
    best: dict[str, tuple[int, FewShotExample]] = {}
    for family in composed:
        returns = {t.name: getattr(t, "returns", None) for t in family.tools}
        compact = backends.strip_result_schemas(family.workflow(), returns)
        size = len(json.dumps(compact))
        procedure = str(family.id).split("__", 1)[0]
        if procedure not in best or size < best[procedure][0]:
            best[procedure] = (size, FewShotExample(task=backends.task_spec(family, family.sample(seed)), workflow=compact))
    by_app: dict[str, list[tuple[int, FewShotExample]]] = {}
    for size, example in best.values():
        by_app.setdefault(str(example.task.app), []).append((size, example))
    queues = [sorted(items, key=lambda item: item[0]) for _, items in sorted(by_app.items())]
    out: list[FewShotExample] = []
    while any(queues):
        for queue in queues:
            if queue:
                out.append(queue.pop(0)[1])
    return out


def load_library(worlds_spec: str = "halo_worlds", *, source: str = "gold") -> list[FewShotExample]:
    """``gold``: the gold examples (the hand-written library when no gold is on disk); ``library``: the hand-written
    examples in ``halo_env/prompts/fewshot``; ``composed``: :func:`composed_examples` over ``halo_worlds.compose`` (or
    the worlds module's own ``composed()``, as the fakes provide)."""
    if source == "library":
        return load_fewshot()
    if source == "composed":
        worlds = backends.load_worlds(worlds_spec)
        if hasattr(worlds, "composed"):
            return composed_examples(worlds.composed())
        from halo_worlds import compose

        return composed_examples(compose.composed())
    if source != "gold":
        raise ValueError(f"few-shot source must be gold, library or composed, got {source!r}")
    worlds = backends.load_worlds(worlds_spec)
    return gold_examples(worlds) or load_fewshot()
