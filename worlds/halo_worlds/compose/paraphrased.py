"""The composed families with each task text swapped for its paraphrase: a worlds backend for checking the rewordings.

    --worlds halo_worlds.compose.paraphrased

Only families that have a current paraphrase are served. Everything but the task text (tools, generator, solver,
checks) is the family's own, so a model that solves a family from the template and fails it from the paraphrase points
at a rewording that changed the meaning.
"""
from __future__ import annotations

import dataclasses
import os

from .. import bank
from . import composed, paraphrase
from .engine import ComposedFamily


def families(split: str | None = None) -> list[ComposedFamily]:
    """The paraphrased families. Composed families are training families, so a paraphrase whose writer may not train a
    released model (``bank.WRITERS``; an unregistered model too) is refused, as the text banks are, unless
    HALO_REPRODUCE_RECORD=1 says the run only reproduces a recorded one."""
    if split not in (None, "train"):
        return []
    out = [f for f in composed() if f.task_paraphrase]
    if os.environ.get(bank.REPRODUCE) != "1":
        trainable = {w["model"] for w in bank.WRITERS.values() if w["train"]}
        bad = sorted({paraphrase.writer_of(f.id) for f in out} - trainable, key=str)
        if bad:
            raise bank.Untrainable(f"paraphrased families: task paraphrases written by {bad} may not train a released "
                                   f"model; rewrite them with a trainable writer ({sorted(trainable)})")
    return [dataclasses.replace(f, task=f.task_paraphrase) for f in out]


def get(family_id: str) -> ComposedFamily:
    return next(f for f in families() if f.id == family_id)
