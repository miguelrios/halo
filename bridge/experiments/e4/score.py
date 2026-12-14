"""Score E4 (PLAN.md): the plain runs of arms T and F, paired, and any downstream rows.

    python experiments/e4/score.py --plain_t T.json --plain_f F.json [--downstream ROW.json ...] [--json OUT]

Refuses a run with infra errors left (rerun those items once first) or one not on the preregistered item set.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys

UNCLEAR = "unclear"
DEV_SHA256 = "7b510756cb29cb3d1f274634be66c1bd468f8516e020cd87754db19eff31b891"
BARS = {"recall_min": 40, "recall_n": 66, "false_review_max": 13, "false_review_n": 135, "clear_loss_max_pp": 3.0}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p on the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load(path: str, kind: str) -> dict:
    run = json.load(open(path, encoding="utf-8"))
    if run.get("kind") != kind or run.get("dev_sha256") != DEV_SHA256 or run.get("items") != 201:
        raise SystemExit(f"NOT COMPARABLE: {path} is not a full {kind} run on the preregistered 201 dev items")
    if run.get("infra"):
        raise SystemExit(f"NOT COMPLETE: {path} has {len(run['infra'])} infra errors; rerun those items once")
    return run


def flagged(row: dict) -> bool:
    return row["status"] == "ok" and row["choice"] == UNCLEAR


def right(row: dict) -> bool:
    return row["status"] == "ok" and row["choice"] == row["truth"]


def rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)]}


def plain_numbers(rows: list[dict]) -> dict:
    amb = [r for r in rows if r["truth"] == UNCLEAR]
    clear = [r for r in rows if r["truth"] != UNCLEAR]
    out = {"review_recall": rate(sum(map(flagged, amb)), len(amb)),
           "false_review": rate(sum(map(flagged, clear)), len(clear)),
           "clear_resolution": rate(sum(map(right, clear)), len(clear)),
           "invalid": {"ambiguous": sum(r["status"] == "invalid" for r in amb), "clear": sum(r["status"] == "invalid" for r in clear)},
           "by_family": {}}
    for family in sorted({r["family_id"] for r in rows}):
        fam = [r for r in rows if r["family_id"] == family]
        fa, fc = [r for r in fam if r["truth"] == UNCLEAR], [r for r in fam if r["truth"] != UNCLEAR]
        out["by_family"][family] = {"review_recall": rate(sum(map(flagged, fa)), len(fa)), "false_review": rate(sum(map(flagged, fc)), len(fc)),
                                    "clear_resolution": rate(sum(map(right, fc)), len(fc)),
                                    "invalid": sum(r["status"] == "invalid" for r in fam)}
    return out


def bar_read(k: int, n: int, limit: int, at_least: bool) -> str:
    lo, hi = wilson(k, n)
    point = k >= limit if at_least else k <= limit
    bound = limit / n
    straddles = lo < bound < hi
    return ("PASS" if point else "FAIL") + (" (interval straddles the bar)" if straddles else "")


def calibration(rows: list[dict]) -> dict:
    """T only: Brier for review with P(review) = the mass on `unclear`, 5 equal-width bins, error vs coverage."""
    ok = [r for r in rows if r["status"] == "ok"]
    pairs = [(r["probabilities"].get(UNCLEAR, 0.0), 1.0 if r["truth"] == UNCLEAR else 0.0) for r in ok]
    brier = sum((p - y) ** 2 for p, y in pairs) / len(pairs)
    bins = []
    for i in range(5):
        lo, hi = i / 5, (i + 1) / 5
        inside = [(p, y) for p, y in pairs if lo <= p < hi or (i == 4 and p == 1.0)]
        bins.append({"bin": f"[{lo:.1f},{hi:.1f}{']' if i == 4 else ')'}", "n": len(inside),
                     "mean_p": round(sum(p for p, _ in inside) / len(inside), 4) if inside else None,
                     "observed": round(sum(y for _, y in inside) / len(inside), 4) if inside else None})
    ranked = sorted(ok, key=lambda r: max(r["probabilities"].values()), reverse=True)
    coverage = []
    for share in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        kept = ranked[: max(1, round(share * len(ranked)))]
        coverage.append({"coverage": share, "n": len(kept), "error": round(sum(not right(r) for r in kept) / len(kept), 4),
                         "min_confidence": round(max(kept[-1]["probabilities"].values()), 4)})
    return {"brier_review": round(brier, 4), "n": len(pairs), "bins": bins, "error_vs_coverage": coverage}


def onehot_brier(rows: list[dict]) -> dict:
    pairs = [(1.0 if flagged(r) else 0.0, 1.0 if r["truth"] == UNCLEAR else 0.0) for r in rows]
    return {"brier_review": round(sum((p - y) ** 2 for p, y in pairs) / len(pairs), 4), "n": len(pairs), "note": "UNCALIBRATED (one-hot)"}


def paired(t_rows: list[dict], f_rows: list[dict]) -> dict:
    f_by = {r["id"]: r for r in f_rows}
    if set(f_by) != {r["id"] for r in t_rows}:
        raise SystemExit("NOT COMPARABLE: the two arms answered different items")
    out = {}
    for name, group, test in (("review_recall", lambda r: r["truth"] == UNCLEAR, flagged),
                              ("false_review", lambda r: r["truth"] != UNCLEAR, flagged),
                              ("clear_resolution", lambda r: r["truth"] != UNCLEAR, right)):
        both = only_t = only_f = neither = 0
        for t in t_rows:
            if not group(t):
                continue
            a, b = test(t), test(f_by[t["id"]])
            both += a and b
            only_t += a and not b
            only_f += b and not a
            neither += not a and not b
        out[name] = {"both": both, "only_T": only_t, "only_F": only_f, "neither": neither, "mcnemar_p": round(mcnemar_exact(only_t, only_f), 4)}
    return out


def downstream_numbers(run: dict) -> dict:
    rows = run["rows"]
    amb = [r for r in rows if r["truth"] == UNCLEAR]
    clear = [r for r in rows if r["truth"] != UNCLEAR]
    matrix = collections.Counter(f"{r['expected_action']}->{r['action']}" for r in rows)
    return {"row": run["row"], "checker_pass": rate(sum(r["passed"] for r in rows), len(rows)),
            "pass_ambiguous": rate(sum(r["passed"] for r in amb), len(amb)), "pass_clear": rate(sum(r["passed"] for r in clear), len(clear)),
            "review_on_ambiguous": rate(sum(r["action"] == "review" for r in amb), len(amb)),
            "review_on_clear": rate(sum(r["action"] == "review" for r in clear), len(clear)),
            "wrong_writes": sum("state.no_unexpected_writes" in r["failures"] for r in rows),
            "missed_effects": sum(any(f.startswith(("state.insert", "state.update")) for f in r["failures"]) for r in rows),
            "invalid": sum(r["status"] == "invalid" for r in rows), "failed_runs": sum(r["action"] == "failed" for r in rows),
            "actions": dict(sorted(matrix.items())),
            "by_family": {fam: rate(sum(r["passed"] for r in rows if r["family_id"] == fam), sum(r["family_id"] == fam for r in rows))
                          for fam in sorted({r["family_id"] for r in rows})}}


def fmt(x: dict) -> str:
    return f"{x['k']}/{x['n']} ({100 * x['rate']:.1f}%, 95% CI {100 * x['ci95'][0]:.1f}-{100 * x['ci95'][1]:.1f})"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plain_t", required=True)
    parser.add_argument("--plain_f", required=True)
    parser.add_argument("--downstream", nargs="*", default=[])
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    t, f = load(args.plain_t, "plain"), load(args.plain_f, "plain")
    if (t.get("arm"), f.get("arm")) != ("T", "F"):
        raise SystemExit("NOT COMPARABLE: --plain_t must be arm T and --plain_f arm F")
    report = {"T": plain_numbers(t["rows"]), "F": plain_numbers(f["rows"]), "paired": paired(t["rows"], f["rows"]),
              "T_calibration": calibration(t["rows"]), "F_brier": onehot_brier(f["rows"])}
    loss = 100 * (report["T"]["clear_resolution"]["rate"] - report["F"]["clear_resolution"]["rate"])
    report["bars"] = {arm: {"review_recall": bar_read(report[arm]["review_recall"]["k"], 66, BARS["recall_min"], True),
                            "false_review": bar_read(report[arm]["false_review"]["k"], 135, BARS["false_review_max"], False)} for arm in ("T", "F")}
    report["bars"]["F_clear_loss_pp"] = {"loss_pp": round(loss, 2), "read": "PASS" if loss <= BARS["clear_loss_max_pp"] else "FAIL"}
    report["downstream"] = [downstream_numbers(load(path, "downstream")) for path in args.downstream]

    for arm in ("T", "F"):
        n = report[arm]
        print(f"{arm}: review recall {fmt(n['review_recall'])} [{report['bars'][arm]['review_recall']}]; "
              f"false review {fmt(n['false_review'])} [{report['bars'][arm]['false_review']}]; "
              f"clear resolution {fmt(n['clear_resolution'])}; invalid {n['invalid']}")
    print(f"F clear-resolution loss vs T: {report['bars']['F_clear_loss_pp']['loss_pp']} pp [{report['bars']['F_clear_loss_pp']['read']}]")
    for name, p in report["paired"].items():
        print(f"paired {name}: both {p['both']}, only T {p['only_T']}, only F {p['only_F']}, neither {p['neither']}, exact McNemar p {p['mcnemar_p']}")
    c = report["T_calibration"]
    print(f"T Brier (review) {c['brier_review']} on {c['n']}; F one-hot Brier {report['F_brier']['brier_review']} (UNCALIBRATED)")
    print("T reliability: " + "; ".join(f"{b['bin']} n={b['n']} p={b['mean_p']} obs={b['observed']}" for b in c["bins"]))
    print("T error vs coverage: " + "; ".join(f"{e['coverage']:.0%} err {e['error']:.3f}" for e in c["error_vs_coverage"]))
    for d in report["downstream"]:
        print(f"downstream {d['row']}: checker pass {fmt(d['checker_pass'])}; review on ambiguous {fmt(d['review_on_ambiguous'])}; "
              f"review on clear {fmt(d['review_on_clear'])}; wrong writes {d['wrong_writes']}; missed effects {d['missed_effects']}; "
              f"invalid {d['invalid']}; actions {d['actions']}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as out:
            json.dump(report, out, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
