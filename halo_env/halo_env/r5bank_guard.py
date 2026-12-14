"""R5GUARD-WIRE (lead 12-03 09:01Z; the R5-BANK candidate's order rule 4): R5-BANK's refusals
on the training side, fail-closed, keyed to the committed bank.

The bank is ``results/r5bank/manifest.json`` as committed at 203d1c2: blob sha256 :data:`MANIFEST_SHA256`, canon
:data:`CANON_SHA256` (``dataset.canon_sha256`` of each item's family, prompt seed, unseen seeds and prompt sha256, as
the builder writes it). :class:`Guard` reads that file and refuses to start when it is missing, unreadable, or not
those bytes and that canon: no training input is admitted without the bank to check it against.

What it refuses is ``halo_env.r5bank_worlds``'s, called as is (read only):

- ``training_conflicts``: everything ``r4bank_worlds.training_conflicts`` refuses (one of the 18 family ids, a path
  under a conflicting source, a seed of blocks 430 to 433), plus a seed of blocks 440 to 443 or their unseen pools;
- ``text_conflicts`` at the gate's rule (the frozen matcher's sentences and eight-word runs) against the bank's judged
  texts: the label texts of each item's prompt world and unseen worlds, as the bank serves them.

These are the two checks ``refuse_training`` (with the bank's items) and ``refuse_shared_text`` raise on. The guard
calls them with one judged-text index per process (building it samples the bank's 1,440 worlds, about ten seconds),
so a gate that checks several files pays once. The six-word count ``refuse_training`` reports beside its refusal is
reported here too (:meth:`Guard.six_word_rows`), never refused.

Where it runs: ``sft_build`` (every input file with its path and ``--out`` before any verification, then the built
rows; a conflict stops the build) and ``sft_gate`` (``eval_overlap.r5bank_guard``: the judge rows, each part, the
replay rows and the combined file; a conflict, or a bank that cannot be read, fails the section)."""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

WORK = Path(__file__).resolve().parents[2]
MANIFEST = WORK / "results" / "r5bank" / "manifest.json"
MANIFEST_SHA256 = "f81b984e71e201f315dcc2964fb1873445bd145c88ec3e6d6534f9588edff065"  # 203d1c2:results/r5bank/manifest.json
CANON_SHA256 = "7dac23a609879d4949078fd44614a94d20d47db6dc8db478615021b77a5b1fef"

_INDEXES: dict[tuple[str, bool], dict[str, set[str]]] = {}  # (manifest sha256, six-word rule) -> judged-text index


def refusal(why: str) -> SystemExit:
    return SystemExit(f"R5BANK guard: {why}, so no training input is admitted")


def load_items(path: str | os.PathLike | None = None) -> list[dict[str, Any]]:
    """The bank's items from its manifest, refused (:class:`SystemExit`) unless the file is the committed blob and its
    items give the committed canon."""
    from halo_env import dataset

    path = Path(MANIFEST if path is None else path)
    try:
        data = path.read_bytes()
    except OSError as e:
        raise refusal(f"the bank manifest {path.name} cannot be read ({type(e).__name__})") from None
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA256:
        raise refusal(f"the bank manifest {path.name} is not the committed blob (sha256 {MANIFEST_SHA256[:12]})")
    try:
        man = json.loads(data)
        items = list(man["items"])
        canon = dataset.canon_sha256([[i["family_id"], i["prompt_seed"], i["unseen_seeds"], i["user_prompt_sha256"]] for i in items])
    except (ValueError, KeyError, TypeError) as e:
        raise refusal(f"the bank manifest {path.name} has no readable items ({type(e).__name__})") from None
    if not items or canon != CANON_SHA256 or man.get("canon_sha256") != CANON_SHA256:
        raise refusal(f"the bank manifest's items do not give the committed canon ({CANON_SHA256[:12]})")
    return items


def _clean(rows: Iterable[Any]) -> list[Any]:
    """Rows as written: keys starting with ``_`` are a builder's own bookkeeping, as r4bank's guard drops them."""
    return [{k: v for k, v in r.items() if not str(k).startswith("_")} if isinstance(r, Mapping) else r for r in rows]


class Guard:
    """The bank, loaded and checked (fails closed in the constructor), and its two refusals."""

    def __init__(self, path: str | os.PathLike | None = None) -> None:
        self.items = load_items(path)
        self.manifest_sha256 = MANIFEST_SHA256
        self.canon_sha256 = CANON_SHA256

    def _index(self, six: bool) -> dict[str, set[str]]:
        from halo_env import r5bank_worlds

        key = (self.manifest_sha256, six)
        if key not in _INDEXES:
            _INDEXES[key] = r5bank_worlds.judged_index(self.items, bank_rule=six)
        return _INDEXES[key]

    def conflicts(self, rows: Iterable[Any], path: str | os.PathLike | None = None) -> list[str]:
        """Why ``rows`` (from ``path`` if given) may not be trained on: ``training_conflicts`` then ``text_conflicts``
        at the gate's rule. Empty when clean."""
        from halo_env import r5bank_worlds

        rows = _clean(rows)
        return r5bank_worlds.training_conflicts(rows, path) + r5bank_worlds.text_conflicts(rows, index=self._index(False))

    def six_word_rows(self, rows: Iterable[Any]) -> int:
        """Rows sharing a six-word run with the bank's judged texts (the matcher's bank rule): reported, never refused."""
        from halo_env import r5bank_worlds

        return len(r5bank_worlds.text_conflicts(_clean(rows), index=self._index(True), bank_rule=True))

    def record(self) -> dict[str, Any]:
        return {"bank_manifest": "results/r5bank/manifest.json", "manifest_sha256": self.manifest_sha256,
                "canon_sha256": self.canon_sha256, "bank_items": len(self.items),
                "checks": "halo_env.r5bank_worlds.training_conflicts and text_conflicts (frozen matcher, gate's eight-word "
                          "rule, bank texts as served): what refuse_training and refuse_shared_text raise on"}  # fmt: skip


def refuse(found: Sequence[str]) -> None:
    """Stop with the first conflicts, if any."""
    if found:
        more = f" (and {len(found) - 5} more)" if len(found) > 5 else ""
        raise SystemExit(f"R5BANK guard: {len(found)} conflicts while r5bank is live: " + "; ".join(found[:5]) + more)
