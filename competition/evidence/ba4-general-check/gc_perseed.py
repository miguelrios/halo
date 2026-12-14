"""Per-seed general-check accuracy from committed items.jsonl records (stock E3, BA4 E4/E-record). Prints counts only."""
import json, subprocess, sys, collections
REPO = sys.argv[1]
SRC = {"stock": ("1b0dbdf", "results/bakeoff/Qwen-Qwen3.8-27B/gencheck-base-s123/general_check__Qwen-Qwen3.8-27B/items.jsonl"),
       "BA4": ("02c9279a", "results/bakeoff/Qwen-Qwen3.8-27B/brier-anchor-4-read-child/gencheck-s123/general_check__Qwen-Qwen3.8-27B/items.jsonl")}
out = {}
for arm, (sha, path) in SRC.items():
    raw = subprocess.run(["git", "-C", REPO, "show", f"{sha}:{path}"], check=True, capture_output=True, text=True).stdout
    full = subprocess.run(["git", "-C", REPO, "rev-parse", f"{sha}^{{commit}}"], check=True, capture_output=True, text=True).stdout.strip()
    acc = collections.defaultdict(lambda: [0.0, 0])
    for line in raw.splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        for key in ((d["category"], d["seed"]), (d["category"], "pooled")):
            acc[key][0] += float(d["score"]); acc[key][1] += 1
    out[arm] = {"commit": full[:12], "path": path,
                "acc": {f"{c}|{s}": [round(v[0] / v[1], 4), v[1]] for (c, s), v in sorted(acc.items(), key=str)}}
json.dump(out, sys.stdout, indent=1)
