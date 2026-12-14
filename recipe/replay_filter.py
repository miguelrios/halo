"""The clean DOSE3 replay filter (clean-rebuild prereg, step 3 part B, amendments 3 and 4).

Two rules, applied to the REPLAY-280 rows. A dropped row is never refilled.
1. REVIEW_IDS: the 22 replay rows a quality read-through flagged. Source: its REPLAY-FLAGS.md, read from DOSE3
   messages.jsonl at 51a0e3b45, sha256 3372c052.... The ids are 8 instruction_following rows over their word limits
   and 14 tool_use/abstention rows that call a tool.
2. Abstention with a tool call: every row in the tool_use/abstention category whose assistant target makes any
   tool call.

    python3 recipe/replay_filter.py --replay recipe/qwen3.8-27b/data/replay-280.messages.jsonl \\
        --out recipe/qwen3.8-27b/data/replay-filtered.messages.jsonl --record recipe/qwen3.8-27b/data/replay-filtered.json

Kept rows are written byte for byte, in their original order. The record lists every dropped id with its rules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REVIEW_IDS = (
    "replay320/instruction_following/008", "replay320/instruction_following/018",
    "replay320/instruction_following/036", "replay320/instruction_following/038",
    "replay320/instruction_following/078", "replay320/instruction_following/079",
    "replay320/instruction_following/081", "replay320/instruction_following/116",
    "replay320/tool_use/abstention/001", "replay320/tool_use/abstention/002",
    "replay320/tool_use/abstention/004", "replay320/tool_use/abstention/005",
    "replay320/tool_use/abstention/008", "replay320/tool_use/abstention/010",
    "replay320/tool_use/abstention/023", "replay320/tool_use/abstention/028",
    "replay320/tool_use/abstention/030", "replay320/tool_use/abstention/035",
    "replay320/tool_use/abstention/036", "replay320/tool_use/abstention/037",
    "replay320/tool_use/abstention/038", "replay320/tool_use/abstention/039",
)
ABSTENTION = ("tool_use", "abstention")
V2_PATH = Path(__file__).resolve().parent / "qwen3.8-27b/data/replay-flags-v2.json"  # the full replay read-through's flags


def load_v2_ids(path: Path = V2_PATH) -> tuple[str, ...]:
    """v2 (part-B amendment 5): the replay ids the full read-through flags (replay-flags-v2.json: {"source":
    {...}, "ids": [...]}). An absent file means no v2 list: v1 only."""
    if not Path(path).is_file():
        return ()
    return tuple(json.loads(Path(path).read_text())["ids"])


def check_v2_ids(v2: list[str] | tuple[str, ...], replay_ids: set[str]) -> None:
    missing = sorted(set(v2) - set(replay_ids))
    if missing:
        raise SystemExit(f"v2 ids not in the replay file: {missing}")


def abstention_with_tool_call(row: dict) -> bool:
    """A tool_use/abstention row whose assistant target makes any tool call."""
    if tuple(row["id"].split("/")[1:3]) != ABSTENTION:
        return False
    return any(m.get("role") == "assistant" and m.get("tool_calls") for m in row["messages"])


def reasons(row: dict, v2: tuple[str, ...] = ()) -> list[str]:
    out = []
    if row["id"] in REVIEW_IDS:
        out.append("review_flag")
    if row["id"] in v2:
        out.append("review_flag_v2")
    if abstention_with_tool_call(row):
        out.append("abstention_with_tool_call")
    return out


def filter_lines(lines: list[bytes], v2: tuple[str, ...] = ()) -> tuple[list[bytes], dict[str, list[str]]]:
    kept, dropped = [], {}
    for line in lines:
        if not line.strip():
            continue
        why = reasons(json.loads(line), tuple(v2))
        if why:
            dropped[json.loads(line)["id"]] = why
        else:
            kept.append(line)
    return kept, dropped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--replay", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--record", required=True, type=Path)
    ap.add_argument("--v2", type=Path, help="replay-flags-v2.json (part-B amendment 5); absent: v1 only")
    a = ap.parse_args()
    src = a.replay.read_bytes()
    lines = src.splitlines(keepends=True)
    v2 = load_v2_ids(a.v2) if a.v2 else ()
    check_v2_ids(v2, {json.loads(x)["id"] for x in lines if x.strip()})
    kept, dropped = filter_lines(lines, v2)
    missing = sorted(set(REVIEW_IDS) - set(dropped))
    if missing:
        raise SystemExit(f"review ids not found in {a.replay}: {missing}")
    body = b"".join(kept)
    a.out.write_bytes(body)
    rec = {"kind": "replay-filter", "version": 1, "rules": ["review_flag", "abstention_with_tool_call"] + (["review_flag_v2"] if v2 else []),
           "v2": ({"path": a.v2.as_posix(), "sha256": hashlib.sha256(a.v2.read_bytes()).hexdigest(), "ids": len(v2)}
                  if v2 else None),
           "source": {"path": a.replay.as_posix(), "sha256": hashlib.sha256(src).hexdigest(),
                      "rows": sum(1 for x in lines if x.strip())},
           "out": {"path": a.out.as_posix(), "sha256": hashlib.sha256(body).hexdigest(), "rows": len(kept)},
           "dropped": dict(sorted(dropped.items())),
           "dropped_by_rule": {r: sum(r in v for v in dropped.values()) for r in ("review_flag", "abstention_with_tool_call", "review_flag_v2")}}
    a.record.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("source", "out", "dropped_by_rule")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
