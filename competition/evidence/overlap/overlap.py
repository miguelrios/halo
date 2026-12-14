"""Procedure, family and seed overlap between the published training rows and the internal development eval.
Reads `git show <sha>:<path>` on exact fence-checked paths. Prints counts and procedure names only."""
import json, re, subprocess, sys, collections
REPO = sys.argv[1]
FENCE = ("sealed", "heldout", "fresh", "gold", "session__", "r5_wf")
def show(sha, p):
    assert not any(t in p for t in FENCE), p
    return subprocess.run(["git", "-C", REPO, "show", f"{sha}:{p}"], check=True, capture_output=True, text=True).stdout
proc = lambda fid: fid.split("__")[0]
# eval: BA4 dev-eval seed-0 records
ev_fam, ev_seeds = set(), []
for line in show("02c9279a", "results/bakeoff/Qwen-Qwen3.8-27B/brier-anchor-4-read-child/r4/ss0/r4__Qwen-Qwen3.8-27B__seed0.trajectories.jsonl").splitlines():
    d = json.loads(line)
    if "record" in d:
        ev_fam.add(d["family_id"])
        for r in d["record"].get("runs") or []:
            if r.get("role") == "unseen": ev_seeds.append(r["seed"])
# brier items
br_fam, br_seeds = set(), []
for line in show("aa6b8b4f", "recipe/qwen3.8-27b/brier/v1.rows.jsonl").splitlines():
    d = json.loads(line)
    if d.get("kind") == "item":
        br_fam.add(d["family_id"]); m = re.search(r"/(\d+)/[^/]+$", d["id"]); br_seeds.append(int(m.group(1)) if m else None)
# dose3 script rows: family from id
d3_fam, d3_src = set(), collections.Counter()
for line in show("aa6b8b4f", "recipe/qwen3.8-27b/data/dose3/messages.jsonl").splitlines():
    d = json.loads(line); d3_src[d.get("source")] += 1
    if d.get("source") != "self-replay":
        d3_fam.add(d["id"])
# judge labels
jl_fam, jl_seeds = set(), []
for line in show("aa6b8b4f", "worlds/judge_rows/judge-labels.jsonl").splitlines():
    d = json.loads(line); jl_fam.add(d["family_id"]); m = re.search(r"/(\d+)/[^/]+$", d["id"]); jl_seeds.append(int(m.group(1)) if m else None)
P = lambda s: {proc(x) for x in s}
out = {
 "eval": {"families": len(ev_fam), "procedures": sorted(P(ev_fam)), "runs": len(ev_seeds), "seed_min": min(ev_seeds), "seed_max": max(ev_seeds)},
 "brier": {"families": len(br_fam), "procedures": len(P(br_fam)), "seed_min": min(s for s in br_seeds if s is not None), "seed_max": max(s for s in br_seeds if s is not None),
           "shared_families_with_eval": len(br_fam & ev_fam), "shared_procedures_with_eval": sorted(P(br_fam) & P(ev_fam))},
 "judge_labels": {"rows": len(jl_seeds), "families": len(jl_fam), "procedures": len(P(jl_fam)), "seed_min": min(s for s in jl_seeds if s is not None), "seed_max": max(s for s in jl_seeds if s is not None),
           "shared_families_with_eval": len(jl_fam & ev_fam), "shared_procedures_with_eval": sorted(P(jl_fam) & P(ev_fam))},
 "dose3": {"sources": dict(d3_src), "scripts": len(d3_fam),
           "families": len({x.split("/")[1] for x in d3_fam}), "procedures": len(P({x.split("/")[1] for x in d3_fam})),
           "seed_max": max(int(x.split("/")[2].split("#")[0]) for x in d3_fam),
           "shared_families_with_eval": len({x.split("/")[1] for x in d3_fam} & ev_fam),
           "shared_procedures_with_eval": sorted(P({x.split("/")[1] for x in d3_fam}) & P(ev_fam))},
}
json.dump(out, sys.stdout, indent=1)
