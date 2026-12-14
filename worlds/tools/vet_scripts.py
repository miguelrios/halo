"""Vet the scripts of composed families: each compiles with the workflow-mode compiler, and the compiled workflow
passes the same checks as the family's emitted workflow (20 seeds plus two items of every case).

    AGENTRUN_DSL_CLI=/path/to/packages/dsl/dist/cli.js python tools/vet_scripts.py [--app repairs] [--only substring] [--jobs 8]
        [--gate unclear|confidence|both] [--per_procedure] [--keep DIR]

The compiler is not vendored here: AGENTRUN_DSL_CLI names its command-line entry (LANEF_DSL is read as a fallback).
Judge answers come from the gold harness's oracle. A script written with an "unclear" label gets that label for an
ambiguous text; a script written with a confidence gate gets the harness's split answer (confidence 0.47).
Exit status 1 when any script fails; the first diagnostic of each failure is printed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "gold")]

import harness  # noqa: E402
from agentrun_bridge import Runner  # noqa: E402
from halo_worlds import UNSURE, compose  # noqa: E402
from halo_worlds.compose.script import script  # noqa: E402

CLI = os.environ.get("AGENTRUN_DSL_CLI") or os.environ.get("LANEF_DSL") or ""
RUN_SEEDS = range(3000000, 3000020)


def handover(spec) -> set[str]:
    """The tools that hand a case to a person: whatever a procedure of this app calls for an unclear text."""
    return {f.plan.topic["unclear_call"][0] for f in compose.composed(spec.name, vetted=False) if f.plan.topic}


def compile_script(family, source: str, folder: pathlib.Path, hands_over: set[str] | None = None) -> dict:
    hands_over = handover(family.plan.spec) if hands_over is None else hands_over
    tools = [{"name": t.name, "description": t.description, "parameters": t.parameters, "returns": t.returns, "effect": t.effect,
              "handover": t.name in hands_over} for t in family.tools]
    for name, value in (("script.js", source), ("tools.json", json.dumps(tools)), ("input.json", json.dumps(family.input_schema)),
                        ("output.json", json.dumps(family.output_schema))):
        (folder / name).write_text(value, encoding="utf-8")
    proc = subprocess.run(["node", CLI, "compile-script", str(folder / "script.js"), "--tools", str(folder / "tools.json"), "--input-schema",
                           str(folder / "input.json"), "--output-schema", str(folder / "output.json"), "--name", family.id.replace(".", "-").replace("_", "-")],
                          capture_output=True, text=True)
    if not proc.stdout.strip():
        return {"ok": False, "diagnostics": [{"message": proc.stderr.strip()[:400]}]}
    return json.loads(proc.stdout)


def adapters(item, world) -> dict:
    """The gold harness's adapters; a choice question that offers "unclear" gets it for an ambiguous text."""
    base = harness.adapters(item, world)

    def run_judge(request):
        plain = {qid: q for qid, q in request["questions"].items() if "unclear" not in (q.get("options") or list(q.get("criteria") or []))}
        answers = base["run_judge"]({**request, "questions": plain})["answers"] if plain else {}
        seen = harness._flat(request.get("state"))
        known = item.family.questions
        for qid, question in request["questions"].items():
            offered = question.get("options") or list(question.get("criteria") or [])
            key = qid if qid in known or len(known) != 1 else next(iter(known))  # as the harness: only a lone question is matched by position
            if "unclear" in offered:
                truth = harness._label(item, key, seen)["answer"]
                named = {True: "yes", False: "no"}.get(truth, truth) if isinstance(truth, bool) else truth
                choice, sure = ("unclear", 0.9) if truth == UNSURE else (named, 0.96)
                answers[qid] = {"type": "choice", "choice": choice, "confidence": sure,
                                "probabilities": {o: sure if o == choice else (1 - sure) / (len(offered) - 1) for o in offered}}
        return {"answers": answers}

    return {**base, "run_judge": run_judge}


def vet(runner, family, gate: str, keep: pathlib.Path | None) -> list[str]:
    source = script(family.plan, gate=gate)
    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(tmp)
        if keep:
            folder = keep / f"{family.id}.{gate}"
            folder.mkdir(parents=True, exist_ok=True)
        compiled = compile_script(family, source, folder)
        if keep:
            (folder / "result.json").write_text(json.dumps(compiled, indent=1), encoding="utf-8")
    if not compiled.get("ok") or not compiled.get("workflow"):
        first = (compiled.get("diagnostics") or [{}])[0]
        return [f"compile: {json.dumps(first)[:400]}"]
    workflow = compiled["workflow"]
    item = family.sample(RUN_SEEDS[0])
    checked = runner.validate(workflow, item.inputs, tools=[t.name for t in family.tools])
    if not checked.get("ok"):
        return [f"validate: {json.dumps(checked)[:400]}"]
    items = [family.sample(seed) for seed in RUN_SEEDS] + [family.sample_case(case, k) for case in family.cases() for k in range(2)]
    for item in items:
        world = item.fresh_world()
        result = runner.run(workflow, item.inputs, limits={"timeout_s": 30, "events": False}, **adapters(item, world))
        check = item.check(world, result.get("output"))
        if not check.passed:
            return [f"run seed {item.seed} ({item.case}): {result.get('error') or check.failures()[0]}"]
    return []


def vet_many(job: tuple) -> list[tuple[str, str, list[str]]]:
    ids, gates, keep = job
    runner = Runner()
    try:
        out = []
        for i in ids:
            family = compose.get(i)
            for gate in gates if family.plan.topic else gates[:1]:
                try:
                    out.append((i, gate, vet(runner, family, gate, pathlib.Path(keep) if keep else None)))
                except Exception as error:  # one broken script must not hide the rest
                    out.append((i, gate, [f"{type(error).__name__}: {str(error)[:300]}"]))
        return out
    finally:
        runner.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--app")
    parser.add_argument("--only", default="")
    parser.add_argument("--gate", choices=("unclear", "confidence", "both"), default="both")
    parser.add_argument("--per_procedure", action="store_true", help="one family per procedure")
    parser.add_argument("--keep", help="write each script and its compile result under this folder")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if not CLI or not pathlib.Path(CLI).exists():
        sys.exit("set AGENTRUN_DSL_CLI to the compiler's cli.js")
    ids = [f.id for f in compose.composed(args.app, vetted=False) if args.only in f.id]
    if args.per_procedure:
        first: dict[str, str] = {}
        for i in ids:
            first.setdefault(i.split("__")[0], i)
        ids = list(first.values())
    gates = ["unclear", "confidence"] if args.gate == "both" else [args.gate]
    jobs = max(1, min(args.jobs, len(ids)))
    with concurrent.futures.ProcessPoolExecutor(jobs) as pool:
        results = [r for chunk in pool.map(vet_many, [(ids[i::jobs], gates, args.keep) for i in range(jobs)]) for r in chunk]
    bad = [(i, gate, problems) for i, gate, problems in sorted(results) if problems]
    for family_id, gate, problems in bad:
        print(f"FAIL {family_id} [{gate}]\n     " + "\n     ".join(problems))
    print(f"{len(results) - len(bad)} passed, {len(bad)} failed", file=sys.stderr)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
