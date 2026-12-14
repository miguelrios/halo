"""Command line: list families, generate fresh items, self-check with the reference solvers."""

from __future__ import annotations

import argparse
import json
import sys
import time

from . import families, get


def parse_seeds(text: str) -> list[int]:
    """'0-99', '5', '0-9,100-109'."""
    seeds: list[int] = []
    for part in text.split(","):
        lo, _, hi = part.strip().partition("-")
        seeds.extend(range(int(lo), int(hi or lo) + 1))
    return seeds


def pick(args) -> list:
    if args.family:
        return [get(f) for f in args.family]
    return families(args.split)


def cmd_list(args) -> None:
    rows = pick(args)
    if args.json:
        print(json.dumps([{"id": f.id, "app": f.app, "split": f.split, "title": f.title, "skills": f.skills, "hard": f.hard,
                           "tools": [t.name for t in f.tools]} for f in rows], indent=2))
        return
    for f in rows:
        print(f"{f.id:<44} {f.split:<15} {','.join(f.skills)}")
    print(f"{len(rows)} families", file=sys.stderr)


def cmd_describe(args) -> None:
    for f in pick(args):
        print(json.dumps({
            "id": f.id, "app": f.app, "split": f.split, "title": f.title, "task": f.describe(), "input_schema": f.input_schema,
            "output_schema": f.output_schema, "questions": f.questions, "tools": [t.schema() for t in f.tools],
        }, indent=2, ensure_ascii=False))


def cmd_sample(args) -> None:
    out = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout
    count = 0
    for f in pick(args):
        for seed in parse_seeds(args.seeds):
            out.write(json.dumps(f.sample(seed).to_json(with_expected=args.with_expected), ensure_ascii=False) + "\n")
            count += 1
    if args.out:
        out.close()
    print(f"wrote {count} items", file=sys.stderr)


def cmd_traces(args) -> None:
    """Reference-solver runs as OpenAI chat transcripts with tool calls, one JSON object per line."""
    out = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout
    count = bad = 0
    for f in pick(args):
        for seed in parse_seeds(args.seeds):
            row = f.sample(seed).trace()
            bad += not row["passed"]
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    if args.out:
        out.close()
    print(f"wrote {count} traces" + (f", {bad} from a failing reference run" if bad else ""), file=sys.stderr)
    sys.exit(1 if bad else 0)


def cmd_selfcheck(args) -> None:
    """Run the reference solver with the oracle judge on every item; all must pass."""
    seeds = parse_seeds(args.seeds)
    bad = 0
    start = time.perf_counter()
    for f in pick(args):
        failed = []
        for seed in seeds:
            item = f.sample(seed)
            world = item.fresh_world()
            result = item.check(world, f.solve(world, item.inputs, item.oracle_judge))
            if not result.passed:
                failed.append((seed, result.failures()[0]))
        bad += len(failed)
        print(f"{f.id:<44} {len(seeds) - len(failed)}/{len(seeds)}" + (f"  first failure: seed {failed[0][0]} {failed[0][1]}" if failed else ""))
    took = time.perf_counter() - start
    total = len(pick(args)) * len(seeds)
    print(f"{total - bad}/{total} passed in {took:.1f}s ({total / took:.0f} items/s)", file=sys.stderr)
    sys.exit(1 if bad else 0)


def cmd_check(args) -> None:
    """Grade one run from files: the world snapshot after the run and the output."""
    item = get(args.family[0]).sample(args.seed)
    after = json.load(open(args.world, encoding="utf-8"))
    output = json.load(open(args.output, encoding="utf-8")) if args.output else None
    result = item.check(after, output)
    print(json.dumps({"passed": result.passed, "tests": result.tests}, indent=2))
    sys.exit(0 if result.passed else 1)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="halo_worlds", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p, seeds=None):
        p.add_argument("--family", action="append", help="family id (repeatable); default: all")
        p.add_argument("--split", choices=("train", "dev", "heldout_family"))
        if seeds:
            p.add_argument("--seeds", default=seeds, help="e.g. 0-99 or 3,7,100-110")

    p = sub.add_parser("list", help="list families")
    common(p)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_list)
    p = sub.add_parser("describe", help="print a family's task text, schemas and tools")
    common(p)
    p.set_defaults(fn=cmd_describe)
    p = sub.add_parser("sample", help="generate items as JSONL")
    common(p, "0-9")
    p.add_argument("--out", help="output file (default: stdout)")
    p.add_argument("--with-expected", action="store_true", help="include the hidden expectation and judgment labels")
    p.set_defaults(fn=cmd_sample)
    p = sub.add_parser("traces", help="reference-solver runs as OpenAI chat transcripts with tool calls (JSONL)")
    common(p, "0-4")
    p.add_argument("--out", help="output file (default: stdout)")
    p.set_defaults(fn=cmd_traces)
    p = sub.add_parser("selfcheck", help="reference solver + oracle judge must pass every item")
    common(p, "0-199")
    p.set_defaults(fn=cmd_selfcheck)
    p = sub.add_parser("check", help="grade one run from a world snapshot file and an output file")
    common(p)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--world", required=True, help="JSON file: World.snapshot() after the run")
    p.add_argument("--output", help="JSON file: the run's output")
    p.set_defaults(fn=cmd_check)
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
