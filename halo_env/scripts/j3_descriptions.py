"""J3-LABELS check 2: how many distinct descriptions the abstention option carries in J3 versus in P's own scripts.

J3: the "<letter>. unclear: <description>" option line of every results/j3rows/judge-rows.jsonl row, and the
criteria["unclear"] string of every results/j3rows/yesno-probe.jsonl question. P: the string each final script of the
composed TRAIN screen (e10e06d, the census source) attaches to an abstention-label key ('unclear': "...", in the
script's criteria object), whitespace-normalised. P's text is counted, never written; J3's own strings are ours and
are written when there are at most MAX_LISTED of them.

Run: python halo_env/scripts/j3_descriptions.py --out results/j3labels/descriptions.json
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import statistics
from pathlib import Path

WORK = Path(__file__).resolve().parents[2]
ROWS = WORK / "results" / "j3rows" / "judge-rows.jsonl"
PROBE = WORK / "results" / "j3rows" / "yesno-probe.jsonl"
TRAJECTORIES = WORK / "results" / "bakeoff" / "Qwen-Qwen3.8-27B" / "wf-composed-screen" / \
    "emit-js_composed-judged__Qwen-Qwen3.8-27B__train0.trajectories.jsonl"
P_LABELS = ("unclear", "ambiguous", "open")  # the labels the census found P writing
OPTION_LINE = re.compile(r"^[A-Z]\. unclear(?:: (.*))?$", re.M)
MAX_LISTED = 5


def _norm(text: str) -> str:
    return " ".join(text.split())


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summary(counter: collections.Counter, listed: bool) -> dict:
    total = sum(counter.values())
    out = {"occurrences": total, "distinct": len(counter), "most_repeated": counter.most_common(1)[0][1] if counter else 0,
           "top10_cover": round(sum(n for _, n in counter.most_common(10)) / total, 4) if total else 0.0}  # fmt: skip
    if listed and len(counter) <= MAX_LISTED:
        out["strings"] = dict(counter.most_common())
    return out


def j3_rows(path: Path = ROWS) -> collections.Counter:
    seen: collections.Counter = collections.Counter()
    for line in path.read_text().splitlines():
        user = next(m["content"] for m in json.loads(line)["messages"] if m["role"] == "user")
        (description,) = OPTION_LINE.findall(user)
        seen[_norm(description)] += 1
    return seen


def j3_probe(path: Path = PROBE) -> collections.Counter:
    seen: collections.Counter = collections.Counter()
    for line in path.read_text().splitlines():
        for question in json.loads(line)["request"]["questions"].values():
            criteria = question.get("criteria") or {}
            if "unclear" in criteria:
                seen[_norm(criteria["unclear"] or "")] += 1
    return seen


def p_scripts(path: Path = TRAJECTORIES) -> dict[str, collections.Counter]:
    seen = {label: collections.Counter() for label in P_LABELS}
    for line in path.read_text().splitlines():
        t = json.loads(line)
        if "meta" in t:
            continue
        if t.get("split") != "train":
            raise SystemExit("P's descriptions are read from train trajectories only")
        script = t["record"].get("script") or ""
        for label in P_LABELS:
            for m in re.finditer(r"""["']?\b%s\b["']?\s*:\s*(["'`])(.*?)\1""" % label, script, re.S):
                seen[label][_norm(m.group(2))] += 1
    return seen


def measure() -> dict:
    p = p_scripts()
    every = sum(p.values(), collections.Counter())
    lengths = list(every.elements())
    return {
        "sources": {str(x.relative_to(WORK)): _sha(x) for x in (ROWS, PROBE, TRAJECTORIES)},
        "j3_rows": _summary(j3_rows(), listed=True),
        "j3_probe": _summary(j3_probe(), listed=True),
        "p_train": {"by_label": {k: _summary(v, listed=False) for k, v in p.items()}, "all": _summary(every, listed=False),
                    "median_chars": statistics.median(len(s) for s in lengths) if lengths else 0,
                    "containing_word": {w: sum(n for s, n in every.items() if re.search(r"\b%s\b" % w, s, re.I))
                                        for w in ("ambiguous", "unclear")}},
    }  # fmt: skip


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    Path(args.out).write_text(json.dumps(measure(), indent=1) + "\n")
    print(Path(args.out).read_text())
