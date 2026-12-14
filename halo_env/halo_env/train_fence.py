"""The training fence (lead 12-05, FRESH-BLOCK): training block 8 is the shared candidate pre-screen
(bench/freshblock/RULE.md), so no training row may use it. A row is refused when a seed key (its own or its
``provenance``'s, the keys r4bank_worlds reads) holds a block-8 prompt seed (8,000 to 8,999) or a seed of one of their
unseen pools (``backends.unseen_seed_pool``: 89 seeds from 100,000 + 90 x prompt seed + 1), or when its id ends in
``<family id>/<block-8 prompt seed>`` (``#<k>`` allowed after it), the id shape halo_env's row builders write.

Where it runs: at the entry of each rung-4/5 training data path (train_manifest, bmin_select, contrast_screen,
recipe/r4dose, recipe/token_mix, sft_gate, and bake_train's rows checks), each with a test that it refuses block 8.
Not in r4bank_worlds (frozen: test_r5bank pins its blob) and not in r5bank_worlds.training_conflicts or r5bank_guard,
which sft_build also calls: sft_build is retired unchanged (lead 12-05), its TEACHER_BLOCK is 8 by design, and the
fence doesn't cover it. Its output (train6h included) is banned as input to any new fit, and every fenced path refuses
it; a model whose lineage includes train6h is the ship gate's train6h roster rule's (lane-pf).
"""

from __future__ import annotations

import os
import re
from typing import Any, Iterable, Mapping

from halo_env import backends, dataset, r4bank_guard, r4bank_worlds

FENCED_TRAIN_BLOCKS: tuple[int, ...] = (8,)
_ID_SEED_RE = re.compile(r"(?:^|/)[a-z_]+(?:\.[a-z_]+)+(?:__[A-Za-z0-9_\-]+)?/(\d+)(?:#\d+)?$")


class Fenced(r4bank_guard.Refused):
    """A training input that uses a fenced training block. A :class:`r4bank_guard.Refused`, so every path that
    already stops on the r4bank guard's refusal stops on this one the same way."""


def fenced_seed(seed: Any) -> bool:
    """A prompt seed of a fenced block, or a seed of one of their unseen pools."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        return False
    blocks = set(FENCED_TRAIN_BLOCKS)
    if 0 <= seed < backends.TRAIN_PROMPT_SEED_LIMIT:
        return seed // dataset.SEED_BLOCK in blocks
    off = seed - 100_000
    if 0 < off and seed < backends.TRAIN_SEED_LIMIT:
        prompt, j = divmod(off, backends._TRAIN_STRIDE)
        return 1 <= j < backends._TRAIN_STRIDE and prompt // dataset.SEED_BLOCK in blocks \
            and seed in backends.unseen_seed_pool(prompt)  # fmt: skip
    return False


def conflicts(rows: Iterable[Mapping[str, Any]], path: str | os.PathLike | None = None) -> list[str]:
    """Why ``rows`` may not be trained on under the fence; empty when clean. ``path`` only names the rows."""
    out = []
    for n, row in enumerate(rows):
        if not isinstance(row, Mapping):
            continue
        where = str(row.get("id", f"row {n}"))
        seeds = r4bank_worlds._seeds(row.get("provenance")) + r4bank_worlds._seeds(row)
        tail = _ID_SEED_RE.search(row["id"]) if isinstance(row.get("id"), str) else None
        bad = sorted({s for s in seeds + ([int(tail.group(1))] if tail else []) if fenced_seed(s)})
        if bad:
            out.append(f"{where}: seed {bad[0]} is in fenced training block {FENCED_TRAIN_BLOCKS} (the FRESH-BLOCK "
                       f"pre-screen) or its unseen pool" + (f" ({os.fspath(path)})" if path is not None else ""))
    return out


def refuse(rows: Iterable[Mapping[str, Any]], path: str | os.PathLike | None = None) -> None:
    """Raise :class:`Fenced` when :func:`conflicts` finds anything."""
    found = conflicts(rows, path)
    if found:
        more = f" (and {len(found) - 5} more)" if len(found) > 5 else ""
        raise Fenced("refused by the training fence: " + "; ".join(found[:5]) + more)
