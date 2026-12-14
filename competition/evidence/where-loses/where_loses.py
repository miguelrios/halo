"""Recount Peer's section-1 suite numbers from committed records only.

Reads each record with `git show <sha>:<path>` in the work checkout. Every path below was taken from
`git show --name-only` with the fence exclude pathspecs; no other path is opened.
Prints counts only (no item text).
"""
import json, re, subprocess, sys, collections

REPO = sys.argv[1]
B = "results/bakeoff/Qwen-Qwen3.8-27B/"
FENCE = ("sealed", "heldout", "fresh", "gold", "session__", "r5_wf")

REC = {
    ("r4", "BA4"): ("02c9279a", B + "brier-anchor-4-read-child/r4/ss0/r4__Qwen-Qwen3.8-27B__seed0"),
    ("v3", "stock"): ("256d3720", B + "v3cal-base/ss0/v3__Qwen-Qwen3.8-27B__seed0"),
    ("v3", "CW"): ("f0084fd8", B + "rung4-child/v3/ss0/v3__Qwen-Qwen3.8-27B__seed0"),
    ("v3", "BA4"): ("02c9279a", B + "brier-anchor-4-read-child/v3/ss0/v3__Qwen-Qwen3.8-27B__seed0"),
    ("v3", "E3"): ("a0ed4a05", B + "brier-anchor-4-e3-read-child/v3/ss0/v3__Qwen-Qwen3.8-27B__seed0"),
    ("dev400", "stock"): ("393aba46", B + "wf-dev400-base/emit-js_dev400_ss0__Qwen-Qwen3.8-27B__seed0"),
    ("dev400", "CW"): ("20889116", B + "rung4-child/dev-ss0/emit-js_dev400_ss0__Qwen-Qwen3.8-27B__seed0"),
    ("dev400", "BA4"): ("02c9279a", B + "brier-anchor-4-read-child/dev-ss0/emit-js_dev400_ss0__Qwen-Qwen3.8-27B__seed0"),
    ("curated", "stock"): ("393aba46", B + "wf-seeded-base/emit-js_ss0__Qwen-Qwen3.8-27B__seed0"),
    ("curated", "CW"): ("1f17ba90", B + "rung4-child/cur-ss0/emit-js_ss0__Qwen-Qwen3.8-27B__seed0"),
    ("curated", "BA4"): ("02c9279a", B + "brier-anchor-4-read-child/cur-ss0/emit-js_ss0__Qwen-Qwen3.8-27B__seed0"),
}

# The nested-loop no-op: a `continue` inside an inner for-of over required features, whose only effect is to
# skip the rest of the inner loop, so the outer candidate is never rejected.
NESTED = re.compile(r"for\s*\(\s*const\s+(\w+)\s+of\s+[\w.]*(?:required|features)\w*\s*\)\s*\{\s*if\s*\(\s*!\s*[\w.]+\.includes\(\s*\1\s*\)\s*\)\s*\{?\s*continue\s*;?", re.I)


def show(sha, path):
    assert not any(t in path for t in FENCE), path
    return subprocess.run(["git", "-C", REPO, "show", f"{sha}:{path}"], check=True, capture_output=True).stdout


def checks(sha, stem):
    """Per-run checks used in the writeup: judged-field rule on clear failures, branch hand-overs, compile errors."""
    c = collections.Counter()
    for line in show(sha, stem + ".trajectories.jsonl").splitlines():
        d = json.loads(line)
        if "record" not in d:
            continue
        r = d["record"]; fam = d["family_id"]
        a0 = (r.get("attempts") or [{}])[0]
        if fam == "support.churn_risk" and a0.get("stage") != "ran":
            c["churn_attempt0_not_ran"] += 1
            if any("ticket" in str(e) for e in a0.get("errors") or []):
                c["churn_attempt0_error_names_ticket"] += 1
        for run in r.get("runs") or []:
            if run.get("role") != "unseen" or run.get("passed"):
                continue
            amb = bool((run.get("effects") or {}).get("ambiguous"))
            k = "amb" if amb else "clear"
            c[k + "_fail"] += 1
            if run.get("status") == "complete" and not run.get("error"):
                c[k + "_fail_ran_no_error"] += 1
            jcs = run.get("judge_calls") or []
            c[k + "_fail_judge_calls_%d" % len(jcs)] += 1
            if not jcs:
                continue
            ans = jcs[0].get("answers") or {}
            choices = {q: a.get("choice") for q, a in ans.items()}
            confs = [a.get("confidence") for a in ans.values() if a.get("confidence") is not None]
            if amb:
                if all(v != "unclear" for v in choices.values()):
                    c["amb_fail_definite"] += 1
                    if confs and min(confs) >= 0.5:
                        c["amb_fail_definite_conf_ge_0.5"] += 1
                    c["amb_fail_definite_" + fam] += 1
                continue
            out = run.get("output") or {}
            failing = {t.get("name") for t in run.get("tests") or [] if not t.get("passed")}
            judged = [f for f, v in out.items()
                      if (v in choices.values() or v == "unclear") and ("output." + f) in failing]
            c["clear_fail_judged_field_fails" if judged else "clear_fail_judged_field_ok"] += 1
            c["clear_fail_" + fam] += 1
            if out and any(v == "unclear" for v in out.values()) and confs and min(confs) < 0.5 \
                    and all(v != "unclear" for v in choices.values()):
                c["clear_fail_handed_over_by_branch"] += 1
                c["clear_fail_handed_over_by_branch_" + fam] += 1
    return dict(sorted(c.items()))


def main():
    out = {}
    for (suite, model), (sha, stem) in REC.items():
        summ = json.loads(show(sha, stem + ".json"))["summary"]["dev"]
        allc = summ["all"]["compile"]["excl_null"]
        row = {"sha": sha, "passed": allc["passed"], "items": allc["items"], "episodes": allc["episodes"],
               "repair_turns_total": summ["all"]["turns"]["repair_turns_total"], "fam": {}}
        fams = collections.defaultdict(lambda: collections.Counter())
        for line in show(sha, stem + ".trajectories.jsonl").splitlines():
            d = json.loads(line)
            if "record" not in d:
                continue
            r = d["record"]; f = d["family_id"]; c = fams[f]
            c["prompts"] += 1
            atts = r.get("attempts") or []
            if len(atts) > 1:
                c["prompts_repaired"] += 1
            if atts and atts[0].get("stage") != "ran":
                c["attempt0_not_ran"] += 1
            if NESTED.search(r.get("script") or ""):
                c["scripts_nested_continue"] += 1
            for run in r.get("runs") or []:
                if run.get("role") != "unseen":
                    continue
                amb = bool((run.get("effects") or {}).get("ambiguous"))
                k = "amb" if amb else "clear"
                c[k + "_runs"] += 1
                if not run.get("passed"):
                    c[k + "_fail"] += 1
                    err = run.get("error") or ""
                    if "is not iterable" in str(err):
                        c["fail_not_iterable"] += 1
                    if run.get("status") != "complete":
                        c["fail_status_" + str(run.get("status"))] += 1
        row["fam"] = {f: dict(c) for f, c in sorted(fams.items())}
        row["checks"] = checks(sha, stem)
        out[f"{suite}/{model}"] = row
    json.dump(out, sys.stdout, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
