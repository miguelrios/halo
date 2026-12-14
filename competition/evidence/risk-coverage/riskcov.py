"""Risk-coverage of the judge's typed answers on the internal development eval (seed 0, 288 prompts x 4 worlds).
Reads committed run records with `git show <sha>:<path>` (fence-checked paths). Per run: the one judge question, the
judge's choice, its recorded confidence, and the expected label for that question from the run's own test
`output.<question id>` ("expected \"X\""). Counts only; prints no item text."""
import json, re, subprocess, sys, collections
REPO = sys.argv[1]
B = "results/bakeoff/Qwen-Qwen3.8-27B/"
FENCE = ("sealed", "heldout", "fresh", "gold", "session__", "r5_wf")
REC = {"stock": ("4c6c8078", B + "r4base/ss0/r4__Qwen-Qwen3.8-27B__seed0.trajectories.jsonl"),
       "CW": ("fb0987bb", B + "rung4-child/r4/ss0/r4__Qwen-Qwen3.8-27B__seed0.trajectories.jsonl"),
       "BA4": ("02c9279a", B + "brier-anchor-4-read-child/r4/ss0/r4__Qwen-Qwen3.8-27B__seed0.trajectories.jsonl")}
THRESH = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
EXP = re.compile(r'^expected "([^"]*)"')


def show(sha, p):
    assert not any(t in p for t in FENCE), p
    return subprocess.run(["git", "-C", REPO, "show", f"{sha}:{p}"], check=True, capture_output=True, text=True).stdout


def items(sha, p):
    out, cov = [], collections.Counter()
    for line in show(sha, p).splitlines():
        d = json.loads(line)
        if "record" not in d:
            continue
        if not d["record"].get("runs"):
            cov["prompts_without_runs"] += 1
        for run in d["record"].get("runs") or []:
            if run.get("role") != "unseen":
                continue
            cov["runs"] += 1
            jcs = run.get("judge_calls") or []
            if len(jcs) != 1 or len(jcs[0].get("answers") or {}) != 1:
                cov["not_one_question"] += 1
                continue
            (qid, a), = jcs[0]["answers"].items()
            exp = None
            for t in run.get("tests") or []:
                if t.get("name") == "output." + qid:
                    m = EXP.match(t.get("detail") or "")
                    if m:
                        exp = m.group(1)
            amb = bool((run.get("effects") or {}).get("ambiguous"))
            if exp is None:
                cov["no_expected_" + ("amb" if amb else "clear")] += 1
                continue
            cov["expected_unclear_on_amb" if (amb and exp == "unclear") else
                ("expected_definite_on_amb" if amb else ("expected_unclear_on_clear" if exp == "unclear" else "clear_ok"))] += 1
            out.append({"amb": amb, "exp": exp, "choice": a.get("choice"), "conf": a.get("confidence"),
                        "passed": bool(run.get("passed"))})
    return out, dict(cov)


def sweep(its):
    rows = []
    n = len(its); clear = [i for i in its if i["exp"] != "unclear"]; amb = [i for i in its if i["exp"] == "unclear"]
    for t in THRESH:
        def ho(i):
            return i["choice"] == "unclear" or (i["conf"] is not None and i["conf"] < t)
        kept = [i for i in its if not ho(i)]
        wrong = [i for i in kept if i["choice"] != i["exp"]]
        rows.append({"t": t, "n": n, "handed_over": n - len(kept), "answered": len(kept), "answered_wrong": len(wrong),
                     "amb_missed": sum(1 for i in amb if not ho(i)), "amb_n": len(amb),
                     "clear_needless_handover": sum(1 for i in clear if ho(i)), "clear_n": len(clear),
                     "clear_answered_wrong": sum(1 for i in clear if not ho(i) and i["choice"] != i["exp"]),
                     "clear_handover_top_label_right": sum(1 for i in clear if ho(i) and i["choice"] == i["exp"])})
    return rows


res = {}
for name, (sha, p) in REC.items():
    its, cov = items(sha, p)
    res[name] = {"sha": sha, "coverage": cov, "sweep": sweep(its)}
json.dump(res, sys.stdout, indent=1)
