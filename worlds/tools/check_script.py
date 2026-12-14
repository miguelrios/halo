"""Check one hand-written workflow-mode script against a family: compile it, then run the compiled workflow.

    AGENTRUN_DSL_CLI=/path/to/cli.js python tools/check_script.py FAMILY_ID SCRIPT.js [--seeds 20] [--handover tool,tool]

Items: `--seeds` evaluation seeds from 1,000,000 plus two items of every case the family generates. Judge answers
come from the gold harness's oracle; a choice question that offers "unclear" (or yes / no / unclear over a yes-or-no
question) gets "unclear" for an ambiguous text. Prints the compiler's diagnostics and facts, then each failing item.
Exit status 0 only when the script compiles and every item passes.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "gold"), str(ROOT / "tools")]

import halo_worlds  # noqa: E402
import vet_scripts  # noqa: E402

HANDOVER = {"escalate", "escalate_ticket", "request_review", "refer_to_hr"}


def check(runner, family, source: str, seeds: int, hands_over: set[str]) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        compiled = vet_scripts.compile_script(family, source, pathlib.Path(tmp), hands_over)
    report = {"family": family.id, "compiled": bool(compiled.get("ok") and compiled.get("workflow")), "diagnostics": compiled.get("diagnostics", []),
              "facts": compiled.get("facts"), "items": 0, "passed": 0, "failures": []}
    if not report["compiled"]:
        return report
    workflow = compiled["workflow"]
    items = [family.sample(1_000_000 + i) for i in range(seeds)] + [family.sample_case(case, k) for case in family.cases() for k in range(2)]
    for item in items:
        world = item.fresh_world()
        result = runner.run(workflow, item.inputs, limits={"timeout_s": 30, "events": False}, **vet_scripts.adapters(item, world))
        verdict = item.check(world, result.get("output"))
        report["items"] += 1
        report["passed"] += verdict.passed
        if not verdict.passed and len(report["failures"]) < 5:
            report["failures"].append({"seed": item.seed, "case": item.case, "error": result.get("error"), "failed": verdict.failures()[:3]})
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("family")
    parser.add_argument("script")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--handover", default=",".join(sorted(HANDOVER)))
    args = parser.parse_args()
    if not vet_scripts.CLI or not pathlib.Path(vet_scripts.CLI).exists():
        sys.exit("set AGENTRUN_DSL_CLI to the compiler's cli.js")
    family = halo_worlds.get(args.family)
    runner = vet_scripts.Runner()
    try:
        report = check(runner, family, pathlib.Path(args.script).read_text(encoding="utf-8"), args.seeds, set(args.handover.split(",")))
    finally:
        runner.close()
    print(json.dumps({k: v for k, v in report.items() if k != "facts"}, indent=1, default=str))
    sys.exit(0 if report["compiled"] and report["passed"] == report["items"] else 1)


if __name__ == "__main__":
    main()
