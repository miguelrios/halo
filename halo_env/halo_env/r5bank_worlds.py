"""The R5-BANK candidate's worlds: the 18 r4bank families on a fresh draw, eval blocks 440 to 443 (eval only).

    --worlds halo_env.r5bank_worlds:bank --splits dev --k_unseen 4 --items_manifest <the r5bank manifest>

The families are the ones ``halo_env.r4bank_worlds`` fixed (its ids, procedures and draw, imported, never retyped):
the fourth structural variant of three judged procedures per composed app, which no training backend serves. That
module is frozen and serves them on eval blocks 430 to 433 only, so it refuses every seed of this bank. This module
is a second view of the same 18 families: split ``dev`` and nowhere else, sampling only the seeds of eval blocks
:data:`BLOCKS` (prompt seeds and the span of their unseen pools) and ``backends.CONSTANT_SEEDS`` (seeds 0 to 19, which
every eval episode's do-nothing report samples). Every other seed is refused, r4bank's blocks included, so the two
banks cannot share a world. ``dataset.eval_rows`` refuses ``gen.*`` ids at eval seeds, so the only way to run the bank
is a checked item manifest (``--items_manifest``). Drawing that manifest is the builder's step, not this module's.

Training side, while the bank is live:

- :func:`training_conflicts` / :func:`refuse_training`: everything ``r4bank_worlds.training_conflicts`` refuses (one
  of the 18 family ids, a path under a conflicting source, a seed of blocks 430 to 433), called as is, plus a
  provenance seed in blocks 440 to 443 or their unseen pools. The procedure rule (variants 1 to 3 of the same
  procedures) stays where it is, in ``halo_env.r4bank_guard``.
- :func:`text_conflicts` / :func:`refuse_shared_text`: a training row that shares a judged-text fragment with a bank
  item is refused. The bank's judged texts are the label texts of each item's prompt world and unseen worlds, read
  through this view as the eval serves them; fragments are cut by the frozen matcher
  (``worlds/tools/judged_text_check.py``) at the gate's eight-word rule, or its six-word bank rule on request. The
  check needs the bank's items and fails closed without them.

  Limit of the text check (lead's ruling, 12-03: keep the served view): bank texts are taken as served, so the
  generator's typo pass is on and a family's filler lines are kept. A typo inside a shared sentence can hide an
  eight-word hit, and a shared filler line counts as a hit. The count of refused rows is therefore neither a strict
  lower nor upper bound on rows that share judged content. The six-word rule is the second net: a shorter run
  survives a typo more often, and :func:`refuse_training` records how many rows it finds beside the refusal. The
  matcher's typo-free sampler patches the text generator and walks only the catalog's families; it is not used here.
- :func:`refuse_training` fails closed: without the bank's items it raises, unless the caller passes
  ``ids_only=True``, and the record it returns says which checks ran.

Nothing calls these refusals yet: ``sft_build``, ``sft_gate`` and the rung-4 loaders call r4bank's guard only."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from halo_env import r4bank_worlds

BLOCKS = (440, 441, 442, 443)  # eval seed blocks: prompt seeds 1,000,000 + 1,000 * block + offset
PROCEDURES = r4bank_worlds.PROCEDURES
FAMILY_IDS = r4bank_worlds.FAMILY_IDS
"""The 18 bank families, r4bank's, in its order."""

WORK = Path(__file__).resolve().parents[2]
MATCHER = WORK / "worlds" / "tools" / "judged_text_check.py"


def block_ranges() -> tuple[range, ...]:
    """Each block's prompt seeds and the span of their unseen pools."""
    from halo_env import dataset

    return tuple(r for block in BLOCKS for r in dataset._eval_block_ranges(block))


def allowed_seeds() -> tuple[range, ...]:
    """The seed ranges a bank family samples: :func:`block_ranges` and the null audit's ``backends.CONSTANT_SEEDS``."""
    from halo_env import backends

    return (*block_ranges(), backends.CONSTANT_SEEDS)


def _eval_only_class() -> type:
    from halo_worlds.compose.engine import ComposedFamily

    ranges = allowed_seeds()

    @dataclasses.dataclass
    class EvalOnlyFamily(ComposedFamily):
        """A composed family that samples only this bank's eval blocks."""

        def sample(self, seed: int) -> Any:
            if not (isinstance(seed, int) and not isinstance(seed, bool) and any(seed in r for r in ranges)):
                raise ValueError(f"{self.id} is an eval-only bank family (r5bank): seed {seed!r} is outside eval blocks "
                                 f"{BLOCKS[0]}-{BLOCKS[-1]}, their unseen pools and the null audit's seeds")  # fmt: skip
            return super().sample(seed)

    return EvalOnlyFamily


class Bank:
    """``families``/``get`` over the 18 bank families, split ``dev``. Built once, on first use."""

    def __init__(self) -> None:
        self._by_id: dict[str, Any] | None = None

    def _families(self) -> dict[str, Any]:
        if self._by_id is None:
            from halo_worlds.compose.engine import family

            drawn = r4bank_worlds.draw()
            got = tuple((app, name) for app, name, _ in drawn)
            if got != PROCEDURES:
                raise RuntimeError(f"the r4bank draw moved: the engine now draws {got}, the bank is {PROCEDURES}")
            cls = _eval_only_class()
            by_id = {}
            for (_, _, plan), want in zip(drawn, FAMILY_IDS, strict=True):
                fam = family(plan)
                if fam.id != want:
                    raise RuntimeError(f"the r4bank family moved: the engine now builds {fam.id}, the bank is {want}")
                fields = {f.name: getattr(fam, f.name) for f in dataclasses.fields(fam) if f.init}
                by_id[fam.id] = cls(**{**fields, "split": "dev", "_cases": {}})
            self._by_id = by_id
        return self._by_id

    def families(self, split: str | None = None) -> list[Any]:
        return list(self._families().values()) if split in (None, "dev") else []

    def get(self, family_id: str) -> Any:
        try:
            return self._families()[family_id]
        except KeyError:
            raise KeyError(f"{family_id!r} is not an r5bank family") from None


bank = Bank()


# --- training-side refusal: ids, sources and seeds -------------------------------------------------------------------


class BankConflict(ValueError):
    """A training input that names a bank family, uses a bank block's seed, comes from a conflicting source or shares
    judged text with a bank item; or a text check asked for without the bank's items."""


def _bank_seed(seed: Any) -> bool:
    """A seed of a bank block or its unseen pool. The null audit's seeds (0 to 19) are ordinary training seeds."""
    return isinstance(seed, int) and not isinstance(seed, bool) and any(seed in r for r in block_ranges())


def _where(row: Any, n: int) -> str:
    return str(row.get("id", f"row {n}")) if isinstance(row, Mapping) else f"row {n}"


def training_conflicts(rows: Iterable[Mapping[str, Any]], path: str | os.PathLike | None = None) -> list[str]:
    """Why ``rows`` (training rows as dicts, from ``path`` if given) may not be trained on while the bank is live:
    whatever ``r4bank_worlds.training_conflicts`` finds (a bank family id, a conflicting source path, a seed of blocks
    430 to 433), then a provenance seed in blocks 440 to 443 or their unseen pools. Empty when clean."""
    rows = list(rows)
    out = r4bank_worlds.training_conflicts(rows, path)
    for n, row in enumerate(rows):
        if not isinstance(row, Mapping):
            continue
        seeds = r4bank_worlds._seeds(row.get("provenance")) + r4bank_worlds._seeds(row)
        bad = sorted({s for s in seeds if _bank_seed(s)})
        if bad:
            out.append(f"{_where(row, n)}: seed {bad[0]} is in an r5bank eval block ({BLOCKS[0]}-{BLOCKS[-1]}) or its unseen pool")
    return out


# --- training-side refusal: shared judged text -----------------------------------------------------------------------


def _matcher() -> Any:
    """The frozen matcher, loaded from its file once."""
    name = "judged_text_check"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, MATCHER)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


def judged_texts(items: Sequence[Mapping[str, Any]]) -> list[tuple[str, str]]:
    """``(family id, judged text)`` for every label of every item's prompt world and unseen worlds, as this view
    serves them. The one place bank text is sampled. :class:`BankConflict` without items or for an item that is not
    this bank's."""
    if not items:
        raise BankConflict("no r5bank items to check text against, so no training input is admitted")
    out = []
    for item in items:
        if item.get("family_id") not in FAMILY_IDS:
            raise BankConflict(f"{item.get('id')!r} is not an item of an r5bank family")
        seeds = [item["prompt_seed"], *item["unseen_seeds"]]
        if not all(_bank_seed(s) for s in seeds):
            raise BankConflict(f"{item.get('id')!r} has a seed outside r5bank's blocks and pools")
        family = bank.get(item["family_id"])
        out += [(family.id, label["text"]) for seed in seeds for label in family.sample(seed).labels]
    return out


def judged_index(items: Sequence[Mapping[str, Any]], *, bank_rule: bool = False) -> dict[str, set[str]]:
    """fragment -> the bank family ids whose judged text holds it. The gate's rule (sentences and eight-word runs) by
    default; ``bank_rule`` for the matcher's six-word rule."""
    matcher = _matcher()
    cut = (frozenset(), matcher.BANK_RUN_WORDS, matcher.BANK_RUN_REAL_WORDS) if bank_rule else ()
    index: dict[str, set[str]] = {}
    for family_id, text in judged_texts(items):
        for fragment in matcher.fragments(text, *cut):
            index.setdefault(fragment, set()).add(family_id)
    if not index:
        raise BankConflict("the r5bank items carry no judged text, so no training input is admitted")
    return index


def text_conflicts(rows: Iterable[Mapping[str, Any]], items: Sequence[Mapping[str, Any]] | None = None, *,
                   index: Mapping[str, set[str]] | None = None, bank_rule: bool = False) -> list[str]:  # fmt: skip
    """One line per row that shares a judged-text fragment with a bank item: the row and the bank families, never the
    text. Every string in a row is read. ``index`` (from :func:`judged_index`, same ``bank_rule``) saves rebuilding
    it across files. Empty when clean."""
    matcher = _matcher()
    index = index if index is not None else judged_index(items or (), bank_rule=bank_rule)
    cut = (frozenset(), matcher.BANK_RUN_WORDS, matcher.BANK_RUN_REAL_WORDS) if bank_rule else ()
    out = []
    for n, row in enumerate(rows):
        hit: set[str] = set()
        for _, text in matcher.strings(row):
            for fragment in matcher.fragments(text, *cut) & index.keys():
                hit |= index[fragment]
        if hit:
            names = sorted(hit)
            more = f" and {len(names) - 1} more" if len(names) > 1 else ""
            out.append(f"{_where(row, n)}: shares judged text with r5bank family {names[0]}{more}")
    return out


def refuse_shared_text(rows: Iterable[Mapping[str, Any]], items: Sequence[Mapping[str, Any]] | None = None, *,
                       index: Mapping[str, set[str]] | None = None) -> None:  # fmt: skip
    """Raise :class:`BankConflict` when :func:`text_conflicts` finds anything at the gate's rule, or when there are no
    items to check against."""
    _raise(text_conflicts(rows, items, index=index))


def refuse_training(rows: Iterable[Mapping[str, Any]], path: str | os.PathLike | None = None, *,
                    items: Sequence[Mapping[str, Any]] | None = None, ids_only: bool = False) -> dict[str, Any]:  # fmt: skip
    """Raise :class:`BankConflict` when :func:`training_conflicts` finds anything or a row shares judged text with one
    of the bank's ``items`` at the gate's rule. Fails closed: without ``items`` it raises, whatever the rows hold,
    unless the caller passes ``ids_only=True`` (for use before the bank's manifest exists), and then no text is
    compared. Passing both is refused. Returns the record of what was checked, for the caller's gate file."""
    rows = list(rows)
    if ids_only and items is not None:
        raise BankConflict("ids_only and the bank's items were both given: say which check is meant")
    record: dict[str, Any] = {"check": "halo_env.r5bank_worlds.refuse_training", "rows": len(rows), "ids_only": bool(ids_only),
                              "ids_sources_seeds": "r4bank_worlds.training_conflicts and a seed of blocks 440-443 or their unseen pools"}  # fmt: skip
    found = training_conflicts(rows, path)
    if ids_only:
        record["judged_text"] = "not compared (ids_only)"
    else:
        index = judged_index(items or ())  # no items: refused here
        found += text_conflicts(rows, index=index)
        six = text_conflicts(rows, index=judged_index(items, bank_rule=True), bank_rule=True)
        record["judged_text"] = {"bank_items": len(items), "rule": "frozen matcher, eight-word rule, bank texts as served",
                                 "rows_sharing_six_words": len(six), "six_words": "reported, does not refuse"}  # fmt: skip
    _raise(found)
    return record


def refuse_training_file(path: str | os.PathLike, *, items: Sequence[Mapping[str, Any]] | None = None, ids_only: bool = False) -> dict[str, Any]:
    """:func:`refuse_training` on a JSONL training file, read row by row (newline only, as r4bank reads one)."""
    text = Path(path).read_text(encoding="utf-8")
    return refuse_training([json.loads(line) for line in text.split("\n") if line.strip()], path, items=items, ids_only=ids_only)


def _raise(found: list[str]) -> None:
    if found:
        more = f" (and {len(found) - 5} more)" if len(found) > 5 else ""
        raise BankConflict("refused while r5bank is live: " + "; ".join(found[:5]) + more)
