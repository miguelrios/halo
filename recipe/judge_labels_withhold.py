"""The shipped judge-labels: the original source with the rows our test-bank guards flag withheld.

    python3 recipe/judge_labels_withhold.py --source <the original judge-labels.jsonl> --out <file>

The original (``brier_rows_repro.ORIGINAL_SOURCE``, sha256 e353aadf..., 1,200 rows) is read by sha256 and refused
otherwise. Withheld: every row whose id is one of the committed Brier manifest's ``left_out.guard_ids`` (the 588 items
the original build dropped because r4bank's, r5bank's or the train fence's guard flagged them) and the yes/no rows in
``brier_rows_repro.WITHHELD_YES_NO`` (flagged by the same guards; a yes/no row never becomes an item). Every other line
is copied unchanged and in order, so the output is ``brier_rows_repro.SHIPPED_SOURCE`` (sha256 fb538f65..., 611 rows),
and the Brier rows rebuild from it byte for byte (``recipe/ba4.py rows``)."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

RECIPE = Path(__file__).resolve().parent


def repro():
    spec = importlib.util.spec_from_file_location("brier_rows_repro", RECIPE / "brier_rows_repro.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, mod)
    spec.loader.exec_module(mod)
    return sys.modules[spec.name]


def withhold(original: bytes) -> bytes:
    rr = repro()
    if hashlib.sha256(original).hexdigest() != rr.ORIGINAL_SOURCE["sha256"]:
        raise SystemExit(f"the source is not sha256 {rr.ORIGINAL_SOURCE['sha256'][:8]}")
    ids = set(rr.committed_manifest()["left_out"]["guard_ids"]) | set(rr.WITHHELD_YES_NO)
    lines = original.splitlines(keepends=True)
    kept = [line for line in lines if json.loads(line)["id"] not in ids]
    if len(lines) - len(kept) != len(ids):
        raise SystemExit(f"{len(ids)} ids to withhold, {len(lines) - len(kept)} rows matched")
    out = b"".join(kept)
    if hashlib.sha256(out).hexdigest() != rr.SHIPPED_SOURCE["sha256"] or len(kept) != rr.SHIPPED_SOURCE["rows"]:
        raise SystemExit(f"the result is not the shipped source {rr.SHIPPED_SOURCE['sha256'][:8]}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    Path(a.out).write_bytes(withhold(Path(a.source).read_bytes()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
