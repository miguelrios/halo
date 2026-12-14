"""J3-LABELS step 1: which abstention label P writes in its own TRAIN-side choice questions, and whether it describes it.

Source: the base composed-family screen (e10e06d), train block 0, Qwen/Qwen3.8-27B (P, the stock base). One unit is one
choice question at one call site of a trajectory's final script, read from the questions its runs sent the judge
(runs[].judge_calls, deduplicated by call label and question id). A question's abstention option is the option whose
name is in ABSTENTION_LABELS (a list read off every option name P wrote, see census()["option_names_seen"]); its
description is the criteria string the script attaches to it (the judge renders "<letter>. <option>: <description>").
The prompt's own wording is counted too: every train prompt words the can't-decide case in prose, never as an option name.

Counts only: no prompt, script or description text is written. Dev text is never read.

Run: python halo_env/scripts/j3_label_census.py --out results/j3labels/census.json
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

WORK = Path(__file__).resolve().parents[2]
SCREEN = WORK / "results" / "bakeoff" / "Qwen-Qwen3.8-27B" / "wf-composed-screen"
TRAJECTORIES = SCREEN / "emit-js_composed-judged__Qwen-Qwen3.8-27B__train0.trajectories.jsonl"
SOURCE_COMMIT = "e10e06d"
ABSTENTION_LABELS = ("unclear", "ambiguous", "unsure", "unknown", "needs_review", "uncertain", "open")
PROSE_WORDS = ("unclear", "ambiguous", "unsure", "unknown", "uncertain", "not sure", "cannot tell", "can't tell")


def _questions(trajectory: dict) -> list[dict]:
    seen: dict = {}
    for run in trajectory["record"].get("runs") or []:
        for call in run.get("judge_calls") or []:
            for qid, question in call["questions"].items():
                seen[(call["label"], qid)] = question
    return [q for q in seen.values() if q["type"] == "choice"]


def _description(script: str, label: str) -> str:
    """'described', 'empty' or 'not found': the criteria string the script gives ``label``."""
    match = re.search(r"""["']?\b%s\b["']?\s*:\s*(["'`])(.*?)\1""" % re.escape(label), script, re.S)
    return "not found" if match is None else ("described" if match.group(2).strip() else "empty")


def census(path: Path = TRAJECTORIES) -> dict:
    lines = path.read_text().splitlines()
    trajectories = [json.loads(line) for line in lines if line.strip() and "meta" not in json.loads(line)]
    splits = collections.Counter(t.get("split") for t in trajectories)
    if set(splits) != {"train"}:
        raise SystemExit(f"the census reads train trajectories only, found {dict(splits)}")
    labels: collections.Counter = collections.Counter()
    described: dict = collections.defaultdict(collections.Counter)
    by_prose: dict = collections.defaultdict(collections.Counter)
    names: collections.Counter = collections.Counter()
    prose: collections.Counter = collections.Counter()
    questions = 0
    for t in trajectories:
        user = next(m["content"] for m in t["messages"] if m["role"] == "user")
        words = [w for w in PROSE_WORDS if re.search(r"\b" + re.escape(w) + r"\b", user, re.I)]
        for w in words:
            prose[w] += 1
        for q in _questions(t):
            questions += 1
            names.update(q["options"])
            found = [o for o in q["options"] if o in ABSTENTION_LABELS]
            label = found[0] if len(found) == 1 else ("(none)" if not found else "(several)")
            labels[label] += 1
            if len(found) == 1:
                described[label][_description(t["record"].get("script") or "", label)] += 1
                by_prose[label]["prompt prose says ambiguous" if "ambiguous" in words else "prompt prose never says ambiguous"] += 1
    abstaining = sum(n for k, n in labels.items() if k in ABSTENTION_LABELS)
    return {
        "source": {"commit": SOURCE_COMMIT, "file": str(path.relative_to(WORK)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "split": dict(splits), "model": "Qwen/Qwen3.8-27B (P, stock base)", "train_block": 0},
        "unit": "one choice question per call site of a trajectory's final script (runs[].judge_calls, deduplicated)",
        "choice_questions": questions,
        "abstention_label": {k: labels.get(k, 0) for k in ABSTENTION_LABELS} | {k: v for k, v in labels.items() if k not in ABSTENTION_LABELS},
        "abstention_share": {k: round(labels[k] / abstaining, 4) for k in ABSTENTION_LABELS if labels[k]},
        "abstention_description": {k: dict(v) for k, v in sorted(described.items())},
        "abstention_label_by_prompt_prose": {k: dict(v) for k, v in sorted(by_prose.items())},
        "prompts": len(trajectories),
        "prompts_whose_prose_uses": dict(sorted(prose.items())),
        "option_names_seen": len(names),
    }  # fmt: skip


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    Path(args.out).write_text(json.dumps(census(), indent=1) + "\n")
    print(Path(args.out).read_text())
