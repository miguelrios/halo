"""Classify every failed CW run on r4_wf by mechanism, from the committed trajectory bytes.

    python3 -B results/sop2x2-v2/analysis/cw_fail.py --repo <work checkout> [--json out.json]

Reads, with ``git show <commit>:<exact path>`` (no glob), the trajectories HEADLINE-JOIN.md joined:
- CW: results/bakeoff/Qwen-Qwen3.8-27B/rung4-child/r4/ss{0,1,2}/r4__Qwen-Qwen3.8-27B__seed0.trajectories.jsonl
- stock: results/bakeoff/Qwen-Qwen3.8-27B/r4base/ss{0,1,2}/r4__Qwen-Qwen3.8-27B__seed0.trajectories.jsonl
both at f6ad609; and the rung-4 bank (recipe/qwen3.8-27b/data/r4-dose/messages.jsonl at 98f7324, sha256 checked) for
its procedure ids and what its script rows do. No gold_probe, spec.json or session file is opened.

A run is one world of one prompt in one session (one scored ``record.runs[]`` entry). Every failed CW run gets
exactly one mechanism, decided only from fields the run itself records:
- ``effects.ambiguous``: the world's message is one the task says to treat as unclear (the run's own effects record);
- the run's single ``models.classify`` choice question: its options and the judge's choice and confidence;
- the names of the run's failing tests and its ``output``. A failing ``output.<f>`` whose value is the judge's choice
  is "the judged field". The test ``detail`` (which spells the expected value) is not read.

Mechanisms:
- ambiguity_miss: an ambiguous world, and the judge chose a definite label over the question's unclear label;
- unclear_path_output: an ambiguous world, the judge chose unclear, and the run still failed (the script's unclear path);
- over_unclear: a clear world, and the judge chose unclear;
- judged_field_wrong: a clear world, a definite label, and the failing tests include the judged field;
- wrong_answer_reason_unknown: anything else (explaining it would need the gold).

Recoverable runs: an ambiguity miss is recoverable by a confidence gate (choice confidence below t counts as unclear),
at the cost of the clear-world passes whose definite choice is below t. t is picked on ss0, the keep session, by the
largest net, and applied unchanged to ss1+ss2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

COMMIT = "f6ad609"
R4 = "results/bakeoff/Qwen-Qwen3.8-27B"
ARMS = {"cw": f"{R4}/rung4-child/r4", "stock": f"{R4}/r4base"}
TRAJ = "r4__Qwen-Qwen3.8-27B__seed0.trajectories.jsonl"
BANK = ("98f7324", "recipe/qwen3.8-27b/data/r4-dose/messages.jsonl",
        "5d4a6701cca81e1b18d46a1ebc3b699008e8d05485ed52c4186f789b298553b0")
UNCLEAR = ("unclear", "ambiguous")
MECHS = ("ambiguity_miss", "unclear_path_output", "over_unclear", "judged_field_wrong", "wrong_answer_reason_unknown")
GRID = [round(0.05 * i, 2) for i in range(1, 19)]


def show(repo: Path, commit: str, path: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{path}"], capture_output=True, check=True).stdout


def procedure(family_id: str) -> str:
    return family_id.split("__")[0]


def load(repo: Path, arm: str) -> tuple[list[dict], dict]:
    runs, requests = [], {}
    for s in (0, 1, 2):
        for line in show(repo, COMMIT, f"{ARMS[arm]}/ss{s}/{TRAJ}").decode().splitlines():
            d = json.loads(line)
            if "record" not in d:
                continue
            rec = d["record"]
            for x in rec.get("runs") or []:
                if x.get("role") != "unseen":
                    continue
                qs = []
                for j in x.get("judge_calls") or []:
                    rq = j.get("request") or {}
                    requests[json.dumps([rq.get("state"), rq.get("questions")], sort_keys=True)] = j.get("answers")
                    for qid, a in (j.get("answers") or {}).items():
                        q = (j.get("questions") or {}).get(qid) or {}
                        if q.get("type") == "choice":
                            qs.append({"qid": qid, "options": q.get("options") or [], "choice": a.get("choice"),
                                       "confidence": a.get("confidence")})
                if len(qs) > 1:
                    raise SystemExit(f"{d['id']} ss{s}: {len(qs)} choice questions in one run; the rule assumes one")
                runs.append({"id": d["id"], "procedure": procedure(d["family_id"]), "session": f"ss{s}",
                             "seed": x["seed"], "passed": bool(x.get("passed")),
                             "ambiguous": bool((x.get("effects") or {}).get("ambiguous")), "q": qs[0] if qs else None,
                             "failing": [t["name"] for t in x.get("tests") or [] if not t.get("passed")],
                             "output": x.get("output") or {}, "script": rec.get("script") or ""})
    return runs, requests


def unclear_label(q: dict | None) -> str | None:
    if not q:
        return None
    return next((o for o in UNCLEAR if o in q["options"]), None)


def mechanism(r: dict) -> str:
    q, unc = r["q"], unclear_label(r["q"])
    if q is None or unc is None:
        return "wrong_answer_reason_unknown"
    chose_unclear = q["choice"] == unc
    if r["ambiguous"]:
        return "unclear_path_output" if chose_unclear else "ambiguity_miss"
    if chose_unclear:
        return "over_unclear"
    judged = [n for n in r["failing"] if n.startswith("output.") and r["output"].get(n.split(".", 1)[1]) == q["choice"]]
    return "judged_field_wrong" if judged else "wrong_answer_reason_unknown"


def gate(runs: list[dict], t: float) -> tuple[int, int]:
    """(ambiguity misses whose choice confidence is below t, clear-world passes with a definite choice below t)."""
    rec = sum(1 for r in runs if not r["passed"] and r["mech"] == "ambiguity_miss" and r["q"]["confidence"] < t)
    brk = sum(1 for r in runs if r["passed"] and not r["ambiguous"] and r["q"] and r["q"]["choice"] != unclear_label(r["q"])
              and r["q"]["confidence"] < t)
    return rec, brk


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)

    bank_body = show(a.repo, BANK[0], BANK[1])
    if hashlib.sha256(bank_body).hexdigest() != BANK[2]:
        raise SystemExit("the bank's sha256 is not the one rung 4 trained on")
    bank = [json.loads(line) for line in bank_body.decode().splitlines()]
    bank_scripts = [r for r in bank if r["source"] == "bmin-self"]
    bank_procs = {procedure(r["id"].split("/", 1)[1].split("#")[0]) for r in bank_scripts}
    bank_facts = {
        "script_rows": len(bank_scripts), "procedures": len(bank_procs),
        "rows_with_unclear_label_in_gold": sum("unclear" in r["messages"][2]["content"] for r in bank_scripts),
        "rows_whose_gold_reads_confidence": sum(("confidence" in r["messages"][2]["content"]
                                                 or "probabilities" in r["messages"][2]["content"]) for r in bank_scripts),
    }

    cw, cw_req = load(a.repo, "cw")
    st, st_req = load(a.repo, "stock")
    st_pass = {(r["id"], r["session"], r["seed"]): r["passed"] for r in st}
    held_out = sorted({r["procedure"] for r in cw})
    for r in cw:
        r["mech"] = mechanism(r) if not r["passed"] else None
        r["stock_passed"] = st_pass.get((r["id"], r["session"], r["seed"]), False)
    failed = [r for r in cw if not r["passed"]]
    a_n = sum(r["stock_passed"] for r in failed)
    print(f"CW runs {len(cw)}, failed {len(failed)}: (A) stock passed {a_n}, (B) both failed {len(failed) - a_n}")
    print(f"r4_wf procedures {len(held_out)}; bank procedures {len(bank_procs)}; overlap {sorted(bank_procs & set(held_out))}")
    print(f"bank script rows: {bank_facts}")

    table = {}
    for m in MECHS:
        rs = [r for r in failed if r["mech"] == m]
        procs = {r["procedure"] for r in rs}
        table[m] = {"runs": len(rs), "A": sum(r["stock_passed"] for r in rs), "B": sum(not r["stock_passed"] for r in rs),
                    "ss0": sum(r["session"] == "ss0" for r in rs), "ss1+2": sum(r["session"] != "ss0" for r in rs),
                    "prompts": len({r["id"] for r in rs}), "prompt_sessions": len({(r["id"], r["session"]) for r in rs}),
                    "held_out_procedures": len(procs & set(held_out)), "bank_procedures": len(procs & bank_procs),
                    "failing_tests": dict(Counter(n.split("[")[0] for r in rs for n in r["failing"]).most_common(6))}
        t = table[m]
        print(f"{m}: {t['runs']} (A {t['A']} / B {t['B']}; ss0 {t['ss0']}, ss1+2 {t['ss1+2']}); prompts {t['prompts']}; "
              f"eval-only procedures {t['held_out_procedures']}/18, bank procedures {t['bank_procedures']}/17")

    def conf_median(rs):
        xs = sorted(r["q"]["confidence"] for r in rs)
        return xs[len(xs) // 2] if xs else None
    amb = [r for r in cw if r["ambiguous"]]
    clear_def_pass = [r for r in cw if r["passed"] and not r["ambiguous"] and r["q"] and r["q"]["choice"] != unclear_label(r["q"])]
    print(f"ambiguous worlds {len(amb)}: CW failed {sum(not r['passed'] for r in amb)}; "
          f"stock failed {sum(1 for r in st if r['ambiguous'] and not r['passed'])} of {sum(r['ambiguous'] for r in st)}")
    unc_amb = [r for r in amb if r["q"] and r["q"]["choice"] == unclear_label(r["q"])]
    clear = [r for r in cw if not r["ambiguous"]]
    print(f"CW ambiguous-world failures by session: "
          f"{[sum(1 for r in amb if r['session'] == f'ss{s}' and not r['passed']) for s in (0, 1, 2)]}; "
          f"unclear chosen on an ambiguous world: {len(unc_amb)}, passed {sum(r['passed'] for r in unc_amb)}; "
          f"clear worlds {len(clear)}, CW failed {sum(not r['passed'] for r in clear)}; "
          f"clear-world definite passes {len(clear_def_pass)}")
    print(f"choice confidence median: ambiguity misses {conf_median([r for r in failed if r['mech'] == 'ambiguity_miss']):.3f}, "
          f"clear-world definite passes {conf_median(clear_def_pass):.3f}")
    print(f"scripts reading confidence: CW {len({(r['id'], r['session']) for r in cw if 'confidence' in r['script'] or 'probabilities' in r['script']})}"
          f" of {len({(r['id'], r['session']) for r in cw})}, stock "
          f"{len({(r['id'], r['session']) for r in st if 'confidence' in r['script'] or 'probabilities' in r['script']})}"
          f" of {len({(r['id'], r['session']) for r in st})}; stock runs with no unclear option "
          f"{sum(1 for r in st if r['q'] is not None and unclear_label(r['q']) is None)}, CW "
          f"{sum(1 for r in cw if r['q'] is not None and unclear_label(r['q']) is None)}")

    ss0 = [r for r in cw if r["session"] == "ss0"]
    clean = [r for r in cw if r["session"] != "ss0"]
    sweep = {t: {"ss0": gate(ss0, t), "ss1+2": gate(clean, t), "all": gate(cw, t)} for t in GRID}
    best = max(GRID, key=lambda t: (sweep[t]["ss0"][0] - sweep[t]["ss0"][1], -t))
    rec, brk = sweep[best]["ss1+2"]
    rec_all, brk_all = sweep[best]["all"]
    print(f"confidence gate picked on ss0: t={best} (ss0 net {sweep[best]['ss0'][0] - sweep[best]['ss0'][1]}); "
          f"ss1+2 recovers {rec}, breaks {brk}, net {rec - brk}; all sessions recovers {rec_all}, breaks {brk_all}, "
          f"net {rec_all - brk_all}")

    common = set(cw_req) & set(st_req)
    diffs = sorted(max(abs(p - (st_req[k][q].get("probabilities") or {}).get(lab, 0.0))
                       for lab, p in (cw_req[k][q].get("probabilities") or {}).items())
                   for k in common for q in cw_req[k] if (cw_req[k][q] or {}).get("probabilities")
                   and (st_req[k].get(q) or {}).get("probabilities"))
    print(f"identical judge requests in both arms: {len(common)}; largest per-label probability difference: "
          f"median {diffs[len(diffs) // 2]:.4f}, max {diffs[-1]:.4f}" if diffs else "no identical judge requests")

    if a.json:
        a.json.write_text(json.dumps({"table": table, "bank": bank_facts, "gate_t": best,
                                      "sweep": {str(t): v for t, v in sweep.items()}}, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
