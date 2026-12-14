"""python3.12 gold/try.py <family_id> [seeds]  -- validate, dry-run and run one gold workflow."""
import collections, json, sys
from harness import load, run_item, halo_worlds
from agentrun_bridge import Runner
from halo_worlds.__main__ import parse_seeds

fams = [a for a in sys.argv[1:] if "." in a] or [p.stem for p in sorted(__import__("pathlib").Path(__file__).parent.glob("*.json"))]
seeds = parse_seeds(next((a for a in sys.argv[1:] if "." not in a), "0-99"))
with Runner() as runner:
    for fid in fams:
        wf, fam = load(fid), halo_worlds.get(fid)
        v = runner.validate(wf, fam.sample(0).inputs)
        if not v["ok"] or v.get("warnings"):
            print(fid, "VALIDATE", json.dumps(v)[:1500])
        if not v["ok"]:
            continue
        d = runner.dry_run(wf, fam.sample(0).inputs)
        if not d["ok"]:
            print(fid, "DRYRUN", json.dumps(d["errors"])[:800])
        bad, counters = [], collections.Counter()
        for seed in seeds:
            item = fam.sample(seed)
            world, result, check = run_item(runner, wf, item)
            for k in ("model_calls", "judge_calls", "effects"):
                counters[k] += result["counters"][k]
            if not check.passed:
                bad.append((seed, item.case, result.get("error"), result.get("output"), check.failures()[:2]))
        print(f"{fid:<34} {len(seeds) - len(bad)}/{len(seeds)}  per run: " + ", ".join(f"{k} {v / len(seeds):.1f}" for k, v in counters.items()))
        for row in bad[:2]:
            print("   FAIL", json.dumps(row, default=str)[:900])
