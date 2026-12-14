"""BA4 - stock general check, IFEval (instruction_following) and MMLU (knowledge): per seed, per seed set and pooled
over seeds 1-6, with the lower limit of peer-push-1755a (D - 2.2414 x t / 1.96, t = general_check.paired's threshold).
usage: pool.py <work tree> <s456 stock dir> <s456 ba4 dir> [--noise <old stock s456 items.jsonl git spec>]"""
import json, subprocess, sys
from pathlib import Path

work = Path(sys.argv[1]); sys.path.insert(0, str(work / "halo_env"))
from halo_env import general_check as gc  # noqa: E402

CATS = ("instruction_following", "knowledge")
Z = 2.2414


def git_run(spec):
    c, p = spec.split(":", 1)
    d = str(Path(p).parent)
    get = lambda n: subprocess.run(["git", "-C", str(work), "show", f"{c}:{d}/{n}"], check=True, capture_output=True, text=True).stdout
    return {"meta": json.loads(get("summary.json"))["meta"], "records": [json.loads(l) for l in get("items.jsonl").splitlines() if l.strip()]}


def disk_run(d):
    d = Path(d)
    return {"meta": json.loads((d / "summary.json").read_text())["meta"],
            "records": [json.loads(l) for l in (d / "items.jsonl").read_text().splitlines() if l.strip()]}


def only(run):
    return {"meta": run["meta"], "records": [r for r in run["records"] if r["category"] in CATS]}


def merge(a, b):
    return {"meta": {**a["meta"], "seeds": a["meta"]["seeds"] + b["meta"]["seeds"]}, "records": a["records"] + b["records"]}


def ll(row):
    return row["D"] - Z * row["threshold"] / 1.96


Q = "results/bakeoff/Qwen-Qwen3.8-27B"
s123 = {"stock": only(git_run(f"1b0dbdfa:{Q}/gencheck-base-s123/general_check__Qwen-Qwen3.8-27B/items.jsonl")),
        "ba4": only(git_run(f"001f8ead:{Q}/brier-anchor-4-read-child/gencheck-s123/general_check__Qwen-Qwen3.8-27B/items.jsonl"))}
s456 = {"stock": only(disk_run(sys.argv[2])), "ba4": only(disk_run(sys.argv[3]))}
noise_old = only(git_run(f"e3557eb6:{Q}/gencheck-base-s456/general_check__Qwen-Qwen3.8-27B__s456/items.jsonl"))

out = {"method": "per seed: accuracy(BA4) - accuracy(stock) on that seed, points; per set and pooled: general_check.paired "
                 "D (mean over items of BA4 - stock pass rate), SE, threshold t = max(band, 1.96 SE); lower limit "
                 "D - 2.2414 x t / 1.96 (peer-push-1755a: four-area one-sided simultaneous normal approximation)",
       "rows": {}}
for cat in CATS:
    r = {}
    for name, runs in (("s123", s123), ("s456", s456)):
        b, c = runs["stock"], runs["ba4"]
        for s in b["meta"]["seeds"]:
            acc = lambda run: gc._rate(x["score"] for x in run["records"] if x["category"] == cat and x["seed"] == s and x["score"] is not None)
            r[f"seed{s}"] = round(100 * (acc(c) - acc(b)), 2)
    p123n = gc.paired(s123["stock"], s123["ba4"], noise=noise_old)[cat]
    p456 = gc.paired(s456["stock"], s456["ba4"], noise=s123["stock"])[cat]
    pool = dict(gc.paired(merge(s123["stock"], s456["stock"]), merge(s123["ba4"], s456["ba4"]))[cat])
    poolc = dict(pool, threshold=max(pool["threshold"], p123n["band"], p456["band"]))
    rep = gc.paired(noise_old, s456["stock"])[cat]
    r["stock_s456_fresh_minus_12_02"] = {"D_pts": round(100 * rep["D"], 2), "SE_pts": round(100 * rep["SE"], 2),
                                         "same_items": rep["same"], "n": rep["n"]}
    for k, row in (("s123_band_old_stock_s456 (peer)", p123n), ("s456_band_stock_s123", p456),
                   ("pooled_s1_6 (t = 1.96 SE)", pool), ("pooled_s1_6_conservative (t = max(1.96 SE, both bands))", poolc)):
        r[k] = {"n": row["n"], "stock": row["base"], "ba4": row["cand"], "D_pts": round(100 * row["D"], 2),
                "SE_pts": round(100 * row["SE"], 2), "t_pts": round(100 * row["threshold"], 2),
                "lower_pts": round(100 * ll(row), 2), "clears_minus_2": ll(row) > -0.02,
                "worse": row["worse"], "better": row["better"], "same": row["same"],
                "infra_records": row["infra_records"], "band_pts": None if row.get("band") is None else round(100 * row["band"], 2)}
    out["rows"][cat] = r
print(json.dumps(out, indent=1))
