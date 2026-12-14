"""R4GUARD-B (lead 12-02): the procedure rule for training input while R4BANK is live.

R4BANK measures transfer to 18 held-out *procedures* (``results/r4bank/manifest.json`` ``procedures``, written
``gen.<app>.<procedure>``); its 18 families are the fourth structural variant of each. Training on variants 1 to 3 of
the same procedures contaminates it, so this module refuses a row that names any of the 18 procedures:

- the bare procedure (``gen.claims.holder_message``) or any variant of it (``gen.claims.holder_message__<variant>``),
  matched on the row's JSON text with a token boundary, so a different procedure whose name extends one of the 18
  doesn't count. Checked against ``harvest_verify.procedure_of``: the rule matches exactly the 72 families of the 18
  procedures (54 composed train variants plus the 18 bank families) and none of the other 234 composed families;
- everything ``r4bank_worlds.training_conflicts`` refuses (the 18 family ids, a seed of blocks 430 to 433 or
  their unseen pool, a path under a conflicting source such as ``halo_env/data/sft-v1/``), which this calls as is.

The 18 procedures are read from the frozen manifest, never retyped. A missing manifest, a manifest with no
procedures, or a list that doesn't cover each of R4BANK's 18 family ids is :class:`Refused`: the guard fails closed.

Where it runs (lead 12-02, ruling (C)); the manifest names the mode as ``gate.r4bank_guard.mode``:

- REFUSE (``refuse``) on the rung-4 training paths: the GRPO card's ``eval_overlap``
  (``cards/grpo-env-q3b/build_card.py``), bmin_select when it writes ``targets.jsonl`` and the R4LOADER
  on every input (b-min's targets and the replay rows). Each calls :func:`refuse` or :func:`conflicts`.
- REPORT ONLY (``report``, :func:`report`) in ``sft_build`` (no rung-4 child trains on its output) and ``sft_gate``
  (rung 3, judge_sft): the family-id rule keeps refusing there; this rule's count is recorded beside it, with
  no ``pass``, and never changes the gate. Rung 3's frozen J3 rows name siblings (500 of the 1000 choice rows, 0 of
  the 834 yes/no rows) and stay as they are; rung 3 is read on v3_wf, which this doesn't touch.

Consequence (lead's rule, narrowed 12-02): an r4_wf PAIR is invalid when exactly one side has seen the J3 choice
rows (an R3-lineage child against stock P, say); a pair whose two sides share that lineage stays valid.

``halo_env/data/sft-q3b-js`` (rung 1) carries 162 sibling rows of 1440. The parent P is stock, so nothing descends
from it; noted, not acted on.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

WORK = Path(__file__).resolve().parents[2]
MANIFEST = WORK / "results" / "r4bank" / "manifest.json"


class Refused(ValueError):
    """A training input that names one of R4BANK's held-out procedures, or that the family-id guard refuses; or no usable
    manifest to check against."""


def procedures(path: str | os.PathLike = MANIFEST) -> tuple[str, ...]:
    """The 18 held-out procedures, ``gen.<app>.<procedure>``, from R4BANK's manifest. :class:`Refused` when the
    manifest is missing or unreadable, lists none, or doesn't cover each of ``r4bank_worlds.FAMILY_IDS``."""
    return _procedures(str(Path(path).resolve()))


@lru_cache(maxsize=4)
def _procedures(path: str) -> tuple[str, ...]:
    from halo_env import r4bank_worlds

    try:
        listed = json.loads(Path(path).read_text(encoding="utf-8"))["procedures"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Refused(f"no R4BANK procedure list at {path} ({type(e).__name__}), so no training input is admitted") from e
    if not isinstance(listed, list) or not listed or not all(isinstance(p, str) and p.startswith("gen.") for p in listed):
        raise Refused(f"{path}: 'procedures' is not a non-empty list of gen.<app>.<procedure> names")
    procs = tuple(listed)
    uncovered = [f for f in r4bank_worlds.FAMILY_IDS if not _pattern(procs).fullmatch(f)]
    if uncovered:
        raise Refused(f"{path}: the procedure list leaves out {len(uncovered)} of R4BANK's families ({uncovered[0]})")
    return procs


@lru_cache(maxsize=4)
def _pattern(procs: tuple[str, ...]) -> re.Pattern[str]:
    names = "|".join(map(re.escape, sorted(procs, key=len, reverse=True)))
    return re.compile(r"(?<![A-Za-z0-9_.\-])(" + names + r")(__[A-Za-z0-9_\-]*|(?![A-Za-z0-9_\-]))")


def named_procedure(row: Any, *, manifest: str | os.PathLike = MANIFEST) -> tuple[str, str] | None:
    """``(procedure, as written)`` for the first held-out procedure ``row`` names, bare or as a variant id; else None."""
    hit = _pattern(procedures(manifest)).search(json.dumps(row, ensure_ascii=False))
    return (hit.group(1), hit.group(0)) if hit else None


def procedure_hits(rows: Iterable[Mapping[str, Any]], *, manifest: str | os.PathLike = MANIFEST) -> list[str]:
    """One line per row that names a held-out procedure, bare or as any variant id. Empty when clean."""
    out = []
    for n, row in enumerate(rows):
        where = row.get("id", f"row {n}") if isinstance(row, Mapping) else f"row {n}"
        hit = named_procedure(row, manifest=manifest)
        if hit:
            out.append(f"{where}: names held-out procedure {hit[0]} (as {hit[1]})")
    return out


def report(named_rows: Mapping[str, Sequence[Any]], trained: Sequence[Any] = (), *,
           manifest: str | os.PathLike = MANIFEST) -> dict[str, Any]:  # fmt: skip
    """REPORT mode: per name in ``named_rows``, how many rows name a held-out procedure, and per procedure how many of
    ``trained`` do. No ``pass``: a report never changes a gate. A missing manifest is recorded as ``not_computed``."""
    try:
        rows_naming = {name: sum(1 for r in rows if named_procedure(r, manifest=manifest)) for name, rows in named_rows.items()}
        by_procedure = Counter(hit[0] for r in trained if (hit := named_procedure(r, manifest=manifest)))
    except Refused as e:
        return {"mode": "report", "not_computed": str(e)[:200]}
    return {"mode": "report",
            "checks": "halo_env.r4bank_guard.named_procedure (R4BANK manifest's 18 procedures, bare or any variant)",
            "rows_naming": rows_naming, "procedures": dict(sorted(by_procedure.items()))}  # fmt: skip


def conflicts(rows: Iterable[Mapping[str, Any]], path: str | os.PathLike | None = None, *,
              manifest: str | os.PathLike = MANIFEST) -> list[str]:  # fmt: skip
    """``r4bank_worlds.training_conflicts`` (family ids, bank seeds, conflicting source paths) plus :func:`procedure_hits`."""
    from halo_env import r4bank_worlds

    rows = list(rows)
    procedures(manifest)  # fail closed before reading any row
    return r4bank_worlds.training_conflicts(rows, path) + procedure_hits(rows, manifest=manifest)


def refuse(rows: Iterable[Mapping[str, Any]], path: str | os.PathLike | None = None, *,
           manifest: str | os.PathLike = MANIFEST) -> None:  # fmt: skip
    """Raise :class:`Refused` when :func:`conflicts` finds anything."""
    found = conflicts(rows, path, manifest=manifest)
    if found:
        more = f" (and {len(found) - 5} more)" if len(found) > 5 else ""
        raise Refused("refused while r4bank is live: " + "; ".join(found[:5]) + more)
