"""The eight-word overlap check between a trainable writer's text bank and the 1017 banks, and the drop rule (lead
ruling, 2026-12-09). Counts and shared runs only; it never prints a bank text whole.

    python3 recipe/bank_overlap.py apply   # drop the rule's rows from the active writer's bank, write the report
    python3 recipe/bank_overlap.py check   # the committed bank and report agree with the rule (exit 1 otherwise)
    python3 recipe/bank_overlap.py list    # every kept row sharing a run: question, label, text sha256, share, runs

The guarantee that the Qwen bank holds no DeepSeek text is provenance: an empty start, ``--examples 0``,
``write_train_texts.own_rows``, and a writer that never saw a 1017 text. This check is a copy detector over the result.
Two independent writers share stock phrases ("sorry for the delay in getting back to"), so the rule drops only what
looks like a copy:

- a text identical to a 1017 text after ``bank.norm`` (whitespace collapsed), or
- a text more than half of whose eight-word runs (``clean_rows.RUN``, after ``bank.norm``, placeholders dropped) occur in
  1017 texts.

Every other shared run is accepted and listed in the report (``banks/overlap-<writer>-vs-1017.json``): the distinct runs,
the share of each kept text's runs, and each dropped row by its question, label and text sha256. Dropping changes no
other row; the per-label counts after the drop are in the report, with every label below the writer's target flagged.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
for _p in (WORK / "worlds", WORK / "recipe"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from halo_worlds import bank  # noqa: E402

RUN = 8
SHARE = 0.5
TARGET = 60  # write_train_texts' --target: a label below it after the drop is flagged


def _norm(t: str) -> str:
    return " ".join(bank.norm(t).split())


def _runs(t: str) -> list[str]:
    w = bank.norm(re.sub(r"\{[a-z_]+\}", " ", t)).split()  # a template's placeholders are not words (as clean_rows reads them)
    return [" ".join(w[i:i + RUN]) for i in range(len(w) - RUN + 1)]


def reference() -> tuple[set[str], set[str]]:
    """(1017 texts after norm, their eight-word runs), from every 1017 bank file (main and hard)."""
    texts = [json.loads(x)["text"] for f in sorted(glob.glob(str(bank.ROOT / "*" / "train_texts_1017*.jsonl")))
             for x in Path(f).read_text(encoding="utf-8").splitlines() if x.strip()]
    return {_norm(t) for t in texts}, {r for t in texts for r in _runs(t)}


def judge(text: str, same: set[str], runs: set[str]) -> tuple[bool, float, list[str]]:
    """(dropped, share of the text's runs found in 1017 texts, those runs)."""
    rs = _runs(text)
    shared = [r for r in rs if r in runs]
    share = len(shared) / len(rs) if rs else 0.0
    return _norm(text) in same or share > SHARE, share, shared


def apply(writer: str) -> dict:
    if not bank.WRITERS[writer]["train"]:
        raise SystemExit(f"{writer} is not a trainable writer")
    same, runs = reference()
    report = {"rule": {"identical_after_norm": True, "share_over": SHARE, "run_words": RUN}, "writer": writer,
              "reference_1017": {"texts": len(same), "runs": len(runs)}, "files": {}, "dropped": [], "kept_with_shared_runs": 0,
              "shared_runs": collections.Counter(), "kept_shares": []}
    counts = collections.Counter()
    for f in sorted(bank.ROOT.glob(f"*/{bank.file_name(writer)}")):
        raw = f.read_bytes()
        lines = [x for x in raw.decode("utf-8").splitlines() if x.strip()]
        keep = []
        for line in lines:
            row = json.loads(line)
            drop, share, shared = judge(row["text"], same, runs)
            if drop:
                report["dropped"].append({"question": row["question"], "intended": row["intended"], "share": round(share, 3),
                                          "identical": _norm(row["text"]) in same,
                                          "text_sha256": hashlib.sha256(row["text"].encode()).hexdigest()})
                continue
            keep.append(line)
            counts[(row["question"], row["intended"])] += 1
            if shared:
                report["kept_with_shared_runs"] += 1
                report["kept_shares"].append(share)
                report["shared_runs"].update(shared)
        new = ("\n".join(keep) + "\n").encode("utf-8")
        f.write_bytes(new)
        report["files"][f.parent.name] = {"before": {"rows": len(lines), "sha256": hashlib.sha256(raw).hexdigest()},
                                          "after": {"rows": len(keep), "sha256": hashlib.sha256(new).hexdigest()}}
    shares = sorted(report.pop("kept_shares"))
    runs_seen = report.pop("shared_runs")
    report["kept_share_median"] = round(shares[len(shares) // 2], 3) if shares else 0.0
    report["distinct_shared_runs_kept"] = len(runs_seen)
    report["top_shared_runs"] = runs_seen.most_common(20)
    report["per_label_after"] = {f"{q}|{lab}": n for (q, lab), n in sorted(counts.items())}
    report["below_target"] = {k: n for k, n in report["per_label_after"].items() if n < TARGET}
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("apply", "check", "list"))
    a = ap.parse_args(argv)
    writer = bank.writer()
    out = bank.ROOT / f"overlap-{writer}-vs-1017.json"
    if a.cmd == "list":
        same, runs = reference()
        rows = []
        for f in sorted(bank.ROOT.glob(f"*/{bank.file_name(writer)}")):
            for x in f.read_text(encoding="utf-8").splitlines():
                if not x.strip():
                    continue
                row = json.loads(x)
                drop, share, shared = judge(row["text"], same, runs)
                if shared or drop:
                    rows.append({"question": row["question"], "intended": row["intended"], "share": round(share, 3),
                                 "text_sha256": hashlib.sha256(row["text"].encode()).hexdigest(), "shared_runs": shared})
        listing = bank.ROOT / f"overlap-{writer}-vs-1017.rows.json"
        listing.write_text(json.dumps({"writer": writer, "rule": "kept rows only (the dropped are in the report)",
                                       "rows": len(rows), "list": rows}, indent=1, sort_keys=True) + "\n")
        print(json.dumps({"rows": len(rows)}))
        return 0
    if a.cmd == "apply":
        if out.exists():
            raise SystemExit(f"{out.name} exists: the rule is applied once")
        report = apply(writer)
        out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
        print(json.dumps({k: report[k] for k in ("dropped", "kept_with_shared_runs", "kept_share_median",
                                                 "distinct_shared_runs_kept", "below_target")}, default=str)[:3000])
        return 0
    report = json.loads(out.read_text())
    same, runs = reference()
    bad = [f.parent.name for f in sorted(bank.ROOT.glob(f"*/{bank.file_name(writer)}"))
           if any(judge(json.loads(x)["text"], same, runs)[0] for x in f.read_text(encoding="utf-8").splitlines() if x.strip())
           or hashlib.sha256(f.read_bytes()).hexdigest() != report["files"][f.parent.name]["after"]["sha256"]]
    print(json.dumps({"files": len(report["files"]), "dropped": len(report["dropped"]), "bad": bad}))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
