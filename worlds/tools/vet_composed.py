"""Vet composed families: reference solver on 50 seeds, at least 3 cases, every declared outcome reached, and the emitted
workflow through the interpreter on 20 seeds plus two items of every case.

    python tools/vet_composed.py [--app repairs] [--only substring] [--jobs 8] [--write]

--write stores the ids that passed in halo_worlds/compose/catalog.json; `compose.composed()` serves only those.
Exit status 1 when any family fails.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "gold")]

import harness  # noqa: E402
from agentrun_bridge import Runner  # noqa: E402
from halo_worlds import compose  # noqa: E402

CATALOG = ROOT / "halo_worlds" / "compose" / "catalog.json"
SOLVER_SEEDS = range(50)
RUN_SEEDS = range(3000000, 3000020)
MIN_CASES, MIN_SHARE = 3, 0.03


def vet(runner, family) -> list[str]:
    """Why this family fails, or [] when it passes."""
    problems = []
    for seed in SOLVER_SEEDS:
        item = family.sample(seed)
        again = family.sample(seed)
        if item.fingerprint != again.fingerprint:
            return [f"seed {seed}: not deterministic"]
        world = item.fresh_world()
        result = item.check(world, family.solve(world, item.inputs, item.oracle_judge))
        if not result.passed:
            return [f"solver seed {seed}: {result.failures()[0]}"]
    cases = family.cases()
    common = {c: share for c, share in cases.items() if share >= MIN_SHARE}
    if len(common) < MIN_CASES:
        problems.append(f"cases: {({c: round(s, 3) for c, s in cases.items()})}")
    reached = {"needs_review" if case == "unclear" else label for case in cases for label, _ in family.plan.outcomes()
               if case in (label, "unclear") or case.startswith(label + "_")}
    missing = [label for label, _ in family.plan.outcomes() if label not in reached] if family.plan.gates else []
    if missing:
        problems.append(f"outcomes never reached in {len(SOLVER_SEEDS)}+300 items: {missing}")
    workflow = family.workflow()
    item = family.sample(RUN_SEEDS[0])
    checked = runner.validate(workflow, item.inputs, tools=[t.name for t in family.tools])
    if not checked.get("ok"):
        return problems + [f"validate: {json.dumps(checked)[:400]}"]
    for seed in RUN_SEEDS:
        item = family.sample(seed)
        _, result, check = harness.run_item(runner, workflow, item)
        if not check.passed:
            return problems + [f"workflow seed {seed} ({item.case}): {result.get('error') or check.failures()[0]}"]
    for case in cases:  # every branch the generator produces is executed, however rare
        for k in range(2):
            item = family.sample_case(case, k)
            _, result, check = harness.run_item(runner, workflow, item)
            if not check.passed:
                return problems + [f"workflow case {case} seed {item.seed}: {result.get('error') or check.failures()[0]}"]
    return problems


def vet_many(ids: list[str]) -> list[tuple[str, list[str]]]:
    runner = Runner()
    try:
        return [(i, vet(runner, compose.get(i))) for i in ids]
    finally:
        runner.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--app")
    parser.add_argument("--only", default="")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    ids = [f.id for f in compose.composed(args.app, vetted=False) if args.only in f.id]
    jobs = max(1, min(args.jobs, len(ids)))
    with concurrent.futures.ProcessPoolExecutor(jobs) as pool:
        results = [r for chunk in pool.map(vet_many, [ids[i::jobs] for i in range(jobs)]) for r in chunk]
    good = sorted(i for i, problems in results if not problems)
    bad = len(results) - len(good)
    for family_id, problems in sorted(results):
        if problems:
            print(f"FAIL {family_id}\n     " + "\n     ".join(problems))
    print(f"{len(good)} passed, {bad} failed", file=sys.stderr)
    if args.write:
        kept = [] if not (args.app or args.only) or not CATALOG.exists() else [i for i in json.loads(CATALOG.read_text(encoding="utf-8")) if i not in good]
        CATALOG.write_text(json.dumps(sorted(set(kept + good)), indent=1) + "\n", encoding="utf-8")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
