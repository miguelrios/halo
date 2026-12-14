#!/usr/bin/env python3
"""Can a script that does nothing pass? Three null scripts against every family, scored by the usual `check`.

    python tools/null_audit.py [--quickjs] [--out audit/null_scripts.json]

    empty   no tool call, `return {};`
    zero    no tool call, returns the output schema's zero value per field (0, [], "", false, {})
    constant  no tool call, returns the family's most common expected output over seeds 0 to 19

Items: seeds 0 to 19 of every family (curated, held-out and composed), plus one item of every case, which includes
the ambiguous ones. No model is called and no family is changed. A pass means the item cannot tell a lazy script from
a correct one; the report says for each such item whether its expected result really is "write nothing".

By default the null result is scored directly (an untouched world and the returned object). `--quickjs` runs the two
scripts in Pi codemode through the compiler lane's runner instead, to show the outcome is the same there.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import halo_worlds  # noqa: E402
from halo_worlds import compose  # noqa: E402

ZERO = {"integer": 0, "number": 0, "array": [], "string": "", "boolean": False, "object": {}, "null": None}
SEEDS = range(20)


def zero_value(schema: dict) -> dict:
    out = {}
    for key, prop in schema.get("properties", {}).items():
        kinds = prop.get("type", "string")
        kind = next((k for k in ([kinds] if isinstance(kinds, str) else kinds) if k != "null"), "null")
        out[key] = ZERO[kind]
    return out


def source(value: dict) -> str:
    return f"return {json.dumps(value)};"


def audit(family, runner=None) -> dict:
    zero = zero_value(family.output_schema)
    items = [("seed", family.sample(seed)) for seed in SEEDS] + [("case", family.sample_case(case, 0)) for case in family.cases()]
    row = {"split": family.split, "seeds": len(SEEDS), "cases": len(items) - len(SEEDS), "zero_output": zero,
           "empty": {"seeds_passed": 0, "cases_passed": 0}, "zero": {"seeds_passed": 0, "cases_passed": 0},
           "constant": {"seeds_passed": 0, "cases_passed": 0}, "passes": []}
    common = collections.Counter(json.dumps(item.expected()["output"], sort_keys=True) for kind, item in items if kind == "seed").most_common(1)[0]
    constant = json.loads(common[0])
    row["constant_output"], row["constant_output_seeds"] = constant, common[1]
    for kind, item in items:
        expected = item.expected()
        for name, value in (("empty", {}), ("zero", zero), ("constant", constant)):
            world = item.fresh_world()
            output = runner.run(source(value), item, world).get("value") if runner else value
            if item.check(world, output).passed:
                row[name][f"{kind}s_passed"] += 1
                row["passes"].append({"script": name, "item": kind, "seed": item.seed, "case": item.case, "ambiguous": any(l.get("between") for l in item.labels),
                                      "expected_writes": len(expected["writes"]), "expected_output": expected["output"]})
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quickjs", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    runner = None
    if args.quickjs:
        sys.path[:0] = [str(ROOT.parent / "compiler" / "pairs")]
        import check  # the compiler lane's QuickJS runner
        runner = check.Codemode()
    families = [f for f in list(halo_worlds.families()) + list(compose.composed()) if args.only in f.id]
    report = {f.id: audit(f, runner) for f in families}
    if runner:
        runner.close()
    hit = {fid: r for fid, r in report.items() if r["passes"]}
    kinds = collections.Counter("composed" if fid.startswith("gen.") else r["split"] for fid, r in report.items())
    summary = {"families": len(report), "by_kind": dict(kinds), "items": sum(r["seeds"] + r["cases"] for r in report.values()),
               "executor": "quickjs" if runner else "direct", "families_a_null_script_passes": len(hit),
               "empty_passes": sum(r["empty"]["seeds_passed"] + r["empty"]["cases_passed"] for r in report.values()),
               "zero_passes": sum(r["zero"]["seeds_passed"] + r["zero"]["cases_passed"] for r in report.values()),
               "constant_passes": sum(r["constant"]["seeds_passed"] + r["constant"]["cases_passed"] for r in report.values())}
    print(json.dumps(summary))
    for fid, r in sorted(hit.items()):
        cases = collections.Counter(p["case"] for p in r["passes"])
        print(f"{fid}: seeds of {r['seeds']}: empty {r['empty']['seeds_passed']}, zero {r['zero']['seeds_passed']}, constant {r['constant']['seeds_passed']}; "
              f"cases of {r['cases']}: empty {r['empty']['cases_passed']}, zero {r['zero']['cases_passed']}, constant {r['constant']['cases_passed']}; {dict(cases)}")
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "families": report}, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
