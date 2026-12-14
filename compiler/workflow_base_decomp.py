"""Base workflow mode against base code mode, split into what the first reply gets and what the repair turn adds.

    python compiler/workflow_base_decomp.py --out results/workflow_mode/wf-base-decomp \
        <label>=<workflow report stem>,<code-mode report stem> ...

The same pairs as compiler/workflow_base_census.py (5e8ae15). Units are the keep rule's: unseen = round(pass_rate * 4),
slice rows out. Each executor's item score is read twice from its report:
  - first reply: the report's `first_reply.pass_rate`, the score the episode would have had with no second turn (a
    refused or unrunnable first reply scores 0);
  - final: `compile.pass_rate`, what the eval scored (the census's number).
Per pair, workflow-minus-code is given at the first reply and at the final script, as items better / worse / net and as
unseen runs. Unseen runs add up exactly:
    final delta = first-reply delta + workflow's repair gain - code mode's repair gain.
Item nets don't add the same way, so the repair turn's item contribution is final net minus first-reply net.
Per family: better / worse / net at the first reply and at the final script, for every family in the pair.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

K = 4


def load(stem: str) -> dict:
    meta = json.loads(Path(stem + ".trajectories.jsonl").read_text().split("\n", 1)[0])["meta"]
    eps = {e["id"]: e for e in json.loads(Path(stem + ".json").read_text())["episodes"] if e.get("slice") is None}
    return {"meta": meta, "eps": eps}


def unseen(ep: dict, which: str) -> int:
    return round(((ep.get(which) or {}).get("pass_rate") or 0.0) * K)


def compare(pairs: list[tuple[int, int]]) -> dict:
    better = sum(w > c for w, c in pairs)
    worse = sum(w < c for w, c in pairs)
    return {"better": better, "worse": worse, "net": better - worse, "wf_unseen": sum(w for w, _ in pairs),
            "cm_unseen": sum(c for _, c in pairs)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("pairs", nargs="+", help="<label>=<workflow stem>,<code-mode stem>")
    args = ap.parse_args(argv)
    out: dict = {"what": __doc__.split("\n\n")[0], "pairs": {}}
    for spec in args.pairs:
        label, stems = spec.split("=", 1)
        wf, cm = (load(s) for s in stems.split(","))
        assert wf["meta"]["mode"] == "emit" and cm["meta"]["mode"] == "codemode"
        assert wf["meta"].get("sampling_seed") == cm["meta"].get("sampling_seed")
        assert set(wf["eps"]) == set(cm["eps"])
        rows = []
        for i, w in sorted(wf["eps"].items()):
            c = cm["eps"][i]
            rows.append({"id": i, "family": w["family_id"], "wf_first": unseen(w, "first_reply"), "wf_final": unseen(w, "compile"),
                         "cm_first": unseen(c, "first_reply"), "cm_final": unseen(c, "compile"),
                         "wf_repaired": bool(w.get("repair_turns")), "cm_repaired": bool(c.get("repair_turns") or c.get("nudges"))})
        first = compare([(r["wf_first"], r["cm_first"]) for r in rows])
        final = compare([(r["wf_final"], r["cm_final"]) for r in rows])
        wf_gain = sum(r["wf_final"] - r["wf_first"] for r in rows)
        cm_gain = sum(r["cm_final"] - r["cm_first"] for r in rows)
        assert final["wf_unseen"] - final["cm_unseen"] == first["wf_unseen"] - first["cm_unseen"] + wf_gain - cm_gain
        fam = collections.defaultdict(list)
        for r in rows:
            fam[r["family"]].append(r)
        out["pairs"][label] = {
            "items": len(rows), "first_reply": first, "final": final,
            "repair_turn_item_net": final["net"] - first["net"],
            "unseen_delta": {"first_reply": first["wf_unseen"] - first["cm_unseen"], "wf_repair_gain": wf_gain,
                             "cm_repair_gain": cm_gain, "final": final["wf_unseen"] - final["cm_unseen"]},
            "items_repaired": {"wf": sum(r["wf_repaired"] for r in rows), "cm": sum(r["cm_repaired"] for r in rows)},
            "by_family": {f: {"items": len(rs), "first_reply": compare([(r["wf_first"], r["cm_first"]) for r in rs]),
                              "final": compare([(r["wf_final"], r["cm_final"]) for r in rs])}
                          for f, rs in sorted(fam.items())},
        }
        p = out["pairs"][label]
        print(label, json.dumps({"first_net": first["net"], "final_net": final["net"], "repair": p["repair_turn_item_net"],
                                 "unseen": p["unseen_delta"]}))
    Path(args.out + ".json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
