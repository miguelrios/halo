"""Base workflow-mode evals against base code-mode evals, item by item, in the keep rule's units.

    python compiler/workflow_base_census.py --replay results/replay/codemode-scripts-through-compiler.json \
        --out results/workflow_mode/wf-base-census <label>=<workflow report stem>,<code-mode report stem> ...

A stem is the report path without `.json` (its `.trajectories.jsonl` sits beside it). Both evals of a pair share items,
prompts and sampling seed; the replies are sampled separately, so the comparison is per item, not per script.

Per pair:
  - items: unseen = round(pass_rate * 4) of the final script, slice rows out (evalspec.cells); workflow better / worse /
    tied against code mode, overall and per family, read next to the code-mode band (13.71) and family veto (t = 10);
  - first replies: stage, and the workflow refusal causes;
  - repair turns in workflow mode: what a refused first reply became (compiled and passed all unseen runs, passed some,
    passed none without damage, left damage, still refused);
  - damage per executor (results/q4/q4_damage.classify_run on the final script's failed unseen runs);
  - the replay check: where workflow mode's first reply is the very script code mode got, the stage the replay predicted
    for it against the stage workflow mode recorded;
  - support.churn_risk item by item: did the first reply read the {ticket} wrapper's fields, and how did it end.
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import re
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WORK / "worlds")]
K = 4
WRAPPER_READ = re.compile(r"\bticket\.(subject|body|account_id|id)\b")
WRAPPER_OK = re.compile(r"\.ticket\.(subject|body|account_id)\b")
CAUSES = (  # report labels only
    ("reads a field the value lacks", "This value has no field"),
    ("non-literal question", "must be a literal"),
    ("effect inside a helper function", "inside a helper function"),
    ("effect not awaited where made", "must be awaited where it is made"),
    ("async callback outside Promise.all(map)", "An async function can only be"),
    ("does not parse", "does not parse"),
    ("undefined name", "is not defined"),
)


def q4():
    spec = importlib.util.spec_from_file_location("q4_damage", WORK / "results" / "q4" / "q4_damage.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load(stem: str) -> tuple[dict, dict, dict]:
    lines = Path(stem + ".trajectories.jsonl").read_text().splitlines()
    rows = {r["id"]: r for r in map(json.loads, lines[1:])}
    report = {e["id"]: e for e in json.loads(Path(stem + ".json").read_text())["episodes"]}
    return json.loads(lines[0])["meta"], rows, report


def cause(stage: str, errors: list[str]) -> str:
    errs = " | ".join(errors or [])
    if stage == "unparseable" and not errs:
        return "no script in the reply"
    return next((label for label, needle in CAUSES if needle in errs), "other: " + errs[:80])


def replies(row: dict) -> list[str]:
    return [m["content"] for m in row["messages"] if m["role"] == "assistant"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--replay", required=True, help="codemode-scripts-through-compiler.json")
    ap.add_argument("pairs", nargs="+", help="<label>=<workflow stem>,<code-mode stem>; the label matches the replay's")
    args = ap.parse_args(argv)
    dmg = q4()
    replay = {(e["split"], e["id"]): e for e in json.loads(Path(args.replay).read_text())["episodes"]}

    def damage(rec: dict) -> bool:
        return any(dmg.classify_run(rec["family_id"], r["seed"], r.get("tests") or [])["damage"]
                   for r in rec.get("runs") or [] if r.get("role") == "unseen" and not r.get("passed"))

    out: dict = {"what": __doc__.split("\n\n")[0], "pairs": {}, "churn_risk": []}
    for spec in args.pairs:
        label, stems = spec.split("=", 1)
        wf_stem, cm_stem = stems.split(",")
        wmeta, wrows, wrep = load(wf_stem)
        cmeta, crows, crep = load(cm_stem)
        assert wmeta["mode"] == "emit" and cmeta["mode"] == "codemode", (wmeta["mode"], cmeta["mode"])
        assert wmeta.get("sampling_seed") == cmeta.get("sampling_seed")
        items = [i for i in wrep if wrep[i].get("slice") is None]
        assert set(items) == {i for i in crep if crep[i].get("slice") is None}
        fam = collections.defaultdict(collections.Counter)
        t = collections.Counter()
        first = collections.Counter()
        wf_causes = collections.Counter()
        repair = collections.Counter()
        replay_check = collections.Counter()
        for i in items:
            wrec, crec = wrows[i]["record"], crows[i]["record"]
            wu = round(((wrep[i].get("compile") or {}).get("pass_rate") or 0.0) * K)
            cu = round(((crep[i].get("compile") or {}).get("pass_rate") or 0.0) * K)
            d = "better" if wu > cu else "worse" if wu < cu else "tied"
            for c in (t, fam[wrec["family_id"]]):
                c[d] += 1
                c["wf_unseen"] += wu
                c["cm_unseen"] += cu
                c["wf_damage"] += damage(wrec)
                c["cm_damage"] += damage(crec)
                c["wf_infra"] += wrec.get("final_stage") == "infra_error"
            wf_first = (wrec.get("attempts") or [{}])[0]
            ws = wf_first.get("stage")
            first[("wf", ws)] += 1
            first[("cm", (crec.get("first_reply") or {}).get("stage"))] += 1
            if ws != "ran":
                wf_causes[cause(ws, wf_first.get("errors"))] += 1
                if len(wrec.get("attempts") or []) > 1:
                    fs = wrec.get("final_stage")
                    end = ("still refused" if fs != "ran" else f"compiled, {wu}/{K} unseen" if wu in (0, K) and not damage(wrec)
                           else "compiled, left damage" if damage(wrec) else f"compiled, {wu}/{K} unseen")
                    repair[end] += 1
                else:
                    repair["no repair turn"] += 1
            wr, cr = replies(wrows[i]), replies(crows[i])
            if wr[:1] == cr[:1] and (label, i) in replay:
                predicted = replay[(label, i)]["wf_first_stage"]
                replay_check["agree" if predicted == ws else f"predicted {predicted}, recorded {ws}"] += 1
            if wrec["family_id"] == "support.churn_risk":
                wscript = wf_first.get("script") or ""
                out["churn_risk"].append({
                    "eval": label, "id": i, "cm_unseen": cu, "wf_unseen": wu,
                    "cm_first_wrapper_read": bool(replay.get((label, i), {}).get("wf_first_cause") == "reads a field the value lacks"),
                    "wf_first_stage": ws, "wf_first_cause": cause(ws, wf_first.get("errors")) if ws != "ran" else None,
                    "wf_first_reads_wrapper_correctly": bool(WRAPPER_OK.search(wscript)),
                    "wf_repaired": len(wrec.get("attempts") or []) > 1, "wf_final_stage": wrec.get("final_stage"),
                    "wf_damage": damage(wrec), "cm_damage": damage(crec)})
        out["pairs"][label] = {
            "items": len(items), **{k: t[k] for k in ("better", "worse", "tied", "wf_unseen", "cm_unseen", "wf_damage",
                                                       "cm_damage", "wf_infra")},
            "net_wf_minus_cm": t["better"] - t["worse"],
            "first_reply_stage": {f"{m}:{s}": n for (m, s), n in sorted(first.items(), key=str)},
            "wf_first_refusal_causes": dict(wf_causes.most_common()),
            "wf_repair_outcomes": dict(repair.most_common()),
            "replay_check_on_identical_first_replies": dict(replay_check),
            "by_family": {f: {k: c[k] for k in ("better", "worse", "tied", "wf_unseen", "cm_unseen", "wf_damage", "cm_damage")}
                          for f, c in sorted(fam.items())},
        }
        p = out["pairs"][label]
        print(label, json.dumps({k: p[k] for k in ("items", "better", "worse", "net_wf_minus_cm", "wf_unseen", "cm_unseen",
                                                   "wf_damage", "cm_damage", "wf_infra")}))
    Path(args.out + ".json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
