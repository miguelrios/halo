"""A lint for training scripts: dead filter loops.

A ``for ... of`` loop whose whole body is ``if (cond) continue;`` filters nothing. The ``continue`` skips to the next
element of that inner loop, not of the outer loop the author meant. The dev-set bookings scripts show the shape:

    for (const f of requiredFeatures) {
      if (!room.features.includes(f)) continue;
    }

Here the room-feature requirement is never applied. The fix is ``requiredFeatures.every(f => room.features.includes(f))``
or a labelled ``continue``. A script with such a loop is not trained on: ``r4dose build --lint`` leaves its row out and
records it.

    python3 recipe/script_lint.py <rows.jsonl>     # counts of rows whose assistant script holds a dead filter loop
"""
from __future__ import annotations

import json
import re
import sys

# for (const|let|var x of <expr>) {  if (<cond>) continue;  }   with nothing else in the body; a label on the
# continue (continue outer;) is a real filter and is not matched.
DEAD_FILTER = re.compile(
    r"for\s*\(\s*(?:const|let|var)\s+[\w$]+\s+of\s+[^)]*\)\s*\{\s*"
    r"if\s*\((?:[^()]|\([^()]*\))*\)\s*continue\s*;?\s*\}"
)


def dead_filter_loops(script: str) -> list[str]:
    """The dead filter loops in ``script``, as written (whitespace collapsed)."""
    return [re.sub(r"\s+", " ", m.group(0)) for m in DEAD_FILTER.finditer(script)]


def script_of(row: dict) -> str:
    """A training row's script: its last assistant message."""
    asst = [m.get("content") or "" for m in row.get("messages", []) if m.get("role") == "assistant"]
    return asst[-1] if asst else ""


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    for path in argv:
        rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
        hit = [r["id"] for r in rows if dead_filter_loops(script_of(r))]
        print(json.dumps({"file": path, "rows": len(rows), "dead_filter_rows": len(hit), "ids": hit}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
