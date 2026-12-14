"""The final results table's named rows (Astra R76, HEADLINE-1): how each row is reproduced, and how a base run and a
candidate run of it become its line.

    python halo_env/scripts/named_rows.py commands --row published --weights <model@revision>
    python halo_env/scripts/named_rows.py score-final --block 900 --weights <id> --stems <dir>/heldout_wf_b900__ss0 ...
    python halo_env/scripts/named_rows.py table --row published --base base/score.json --cand cand/score.json

The rows. Each is scored at sampling seeds 0, 1 and 2, the base and the candidate on the same items:

- ``published``: the published held-out items (eval block 0, ``eval_data``). ``eval_command.py --weights W``, its
  default.
- ``fresh``: the held-out families drawn at one designated fresh block, 700-898 (899 is spent).
  ``eval_command.py --weights W --fresh_block B``.
- ``reserved``: the final-number set, block 900, run once after climbing stops. eval_command never runs it. Serve W as
  eval_command serves it, run ``python -m halo_env.eval <the spec's held-out argv> --seed 900 --final_number_set`` once
  per sampling seed, then ``named_rows.py score-final``. That reads the files inside the guard (eval_command.score_final).

``--executor code`` gives each row's code-mode comparison line, with the same commands.

A row's line, per sampling seed, gives the headline (eval_command.headline): the ``all|<split>|judged`` and
``all|<split>|plumbing`` cells summed once, each world once (120 + 180 = 300 worlds on the held-out eval). It also
gives the base's and candidate's counts, their difference (the paired delta), the three-seed means, and the delta's
spread (min, max). The breakouts are:

- judged
- plumbing
- writes: the two ``|writes`` cells
- unambiguous
- ambiguous: the ``all`` cells minus the ``unambiguous`` ones, the main items an ambiguous draw made

The ambiguity slice is in no cell (evalspec.cells), so it is in no line.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from halo_env import eval_command as ec

ROWS = ("published", "fresh", "reserved")
SPLIT = "heldout_family"
SEEDS = (0, 1, 2)
EVAL_NAMES = {"workflow": "heldout_wf", "code": "heldout"}


class RowError(ValueError):
    pass


def _cell(cells: Mapping[str, Any], key: str) -> tuple[int, int]:
    c = cells.get(key) or {}
    return int(c.get("unseen", 0)), int(c.get("unseen_n", 0))


def _add(*xs: tuple[int, int]) -> tuple[int, int]:
    return sum(x[0] for x in xs), sum(x[1] for x in xs)


def breakout(cells: Mapping[str, Any], split: str = SPLIT) -> dict[str, tuple[int, int]]:
    """One run's (unseen, unseen_n) by breakout, from its cells. ``headline`` is eval_command.headline's."""
    judged, plumbing = _cell(cells, f"all|{split}|judged"), _cell(cells, f"all|{split}|plumbing")
    unamb = _add(_cell(cells, f"unambiguous|{split}|judged"), _cell(cells, f"unambiguous|{split}|plumbing"))
    both = _add(judged, plumbing)
    return {"headline": ec.headline(cells), "judged": judged, "plumbing": plumbing,
            "writes": _add(_cell(cells, f"all|{split}|judged|writes"), _cell(cells, f"all|{split}|plumbing|writes")),
            "unambiguous": unamb, "ambiguous": (both[0] - unamb[0], both[1] - unamb[1])}


def row_problems(row: str, score: Mapping[str, Any]) -> list[str]:
    """Why a score record can't stand for ``row``. An empty list means it can."""
    out = []
    if row not in ROWS:
        return [f"row {row!r} is not one of {ROWS}"]
    executor = score.get("executor")
    if score.get("eval") != EVAL_NAMES.get(executor):
        out.append(f"eval {score.get('eval')!r} on executor {executor!r} is not the held-out eval")
    if score.get("ok") is not True or not score.get("runs") or not all(r.get("ok") is True for r in score["runs"]):
        out.append("not every run passed its check")
    if list(score.get("sampling_seeds") or []) != list(SEEDS) or len(score.get("runs") or []) != len(SEEDS):
        out.append(f"sampling seeds {score.get('sampling_seeds')!r}, not {list(SEEDS)} with one run each")
    block = score.get("block")
    if row == "published" and block is not None:
        out.append(f"block {block}: the published row is the spec's items (block 0), no block")
    if row == "fresh":
        spent = ec.SPENT_BLOCKS.get(block)
        if block not in ec.FRESH_BLOCKS or (spent is not None and spent["run"] is not None):
            out.append(f"block {block!r} is not an unspent fresh block ({ec.FRESH_BLOCKS.start}-{ec.FRESH_BLOCKS.stop - 1})")
    if row == "reserved" and (block not in ec.FINAL_BLOCKS or score.get("final_number_set") is not True):
        out.append(f"block {block!r} is not a final-number block read by score_final")
    return out


def line(row: str, base: Mapping[str, Any], cand: Mapping[str, Any]) -> dict[str, Any]:
    """The row's line from the base's and the candidate's score records (eval_command's score.json, or
    named_rows.py score-final's). Refused unless both stand for the row, on the same eval, executor and block, at the
    same seeds, with the same headline world count at each seed."""
    bad = [f"base: {p}" for p in row_problems(row, base)] + [f"cand: {p}" for p in row_problems(row, cand)]
    for k in ("eval", "executor", "block", "sampling_seeds"):
        if base.get(k) != cand.get(k):
            bad.append(f"{k} differs: base {base.get(k)!r}, cand {cand.get(k)!r}")
    if bad:
        raise RowError("; ".join(bad))
    seeds = []
    for s, rb, rc in zip(SEEDS, base["runs"], cand["runs"]):
        b, c = breakout(rb["cells"]), breakout(rc["cells"])
        if (rb["unseen"], rb["unseen_n"]) != b["headline"] or (rc["unseen"], rc["unseen_n"]) != c["headline"]:
            raise RowError(f"seed {s}: a run's recorded unseen-pass is not its cells' headline (an old scorer's sum?)")
        if b["headline"][1] != c["headline"][1]:
            raise RowError(f"seed {s}: base scores {b['headline'][1]} worlds, cand {c['headline'][1]}: not the same items")
        seeds.append({"sampling_seed": s, "base": b, "cand": c,
                      "delta": {k: c[k][0] - b[k][0] for k in b}})  # fmt: skip
    deltas = [x["delta"]["headline"] for x in seeds]
    n = seeds[0]["base"]["headline"][1]
    return {"row": row, "eval": base["eval"], "executor": base["executor"], "block": base.get("block"),
            "base_weights": base.get("weights"), "cand_weights": cand.get("weights"), "worlds": n, "seeds": seeds,
            "base_mean": sum(x["base"]["headline"][0] for x in seeds) / len(seeds),
            "cand_mean": sum(x["cand"]["headline"][0] for x in seeds) / len(seeds),
            "delta_mean": sum(deltas) / len(deltas), "delta_spread": [min(deltas), max(deltas)]}  # fmt: skip


def markdown(ln: Mapping[str, Any]) -> str:
    """One table row: per-seed base/cand counts out of the world count, means, paired delta mean and spread."""
    per = " / ".join(str(x["base"]["headline"][0]) for x in ln["seeds"])
    cper = " / ".join(str(x["cand"]["headline"][0]) for x in ln["seeds"])
    lo, hi = ln["delta_spread"]
    return (f"| {ln['row']} ({ln['executor']}{'' if ln['block'] is None else f', block {ln['block']}'}) | {per} of {ln['worlds']} "
            f"| {cper} of {ln['worlds']} | {ln['base_mean']:.2f} | {ln['cand_mean']:.2f} | {ln['delta_mean']:+.2f} [{lo:+d}, {hi:+d}] |")  # fmt: skip


def commands(row: str, weights: str, *, executor: str = "workflow", block: int | None = None,
             base_url: str = "http://127.0.0.1:8000/v1", out: str = "results/final-number",
             spec: Mapping[str, Any] | None = None) -> list[list[str]]:  # fmt: skip
    """The commands that reproduce ``row`` for ``weights``. The reserved row's eval commands expect a server already
    up at ``base_url`` serving ``weights`` as eval_command serves them, and ``<out>/serving.json`` written from it
    (eval_command.serving_facts). Every command runs from the tree's root."""
    ex = [] if executor == ec.HEADLINE_EXECUTOR else ["--executor", executor]
    if row == "published":
        return [["python", "halo_env/scripts/eval_command.py", "--weights", weights, *ex]]
    if row == "fresh":
        if block not in ec.FRESH_BLOCKS or (ec.SPENT_BLOCKS.get(block) or {}).get("run") is not None:
            raise RowError(f"fresh block {block!r}: name an unspent block {ec.FRESH_BLOCKS.start}-{ec.FRESH_BLOCKS.stop - 1}")
        return [["python", "halo_env/scripts/eval_command.py", "--weights", weights, *ex, "--fresh_block", str(block)]]
    if row == "reserved":
        if block not in ec.FINAL_BLOCKS:
            raise RowError(f"reserved block {block!r}: the final-number set is {ec.FINAL_BLOCKS.start}-{ec.FINAL_BLOCKS.stop - 1}")
        spec = spec or ec.load_spec()
        name = EVAL_NAMES[executor]
        runs = [["env", "PYTHONPATH=halo_env:worlds:bridge", "python", "-m", "halo_env.eval",
                 *ec.eval_argv(spec, name, base_url=base_url, sampling_seed=s, serving=Path(out) / "serving.json",
                               out=Path(out), block=block), "--final_number_set"] for s in SEEDS]  # fmt: skip
        stems = [str(Path(out) / ec.run_tag(name, s, block)) for s in SEEDS]
        return [*runs, ["python", "halo_env/scripts/named_rows.py", "score-final", "--block", str(block), "--weights", weights,
                        "--executor", executor, "--stems", *stems, "--out", str(Path(out) / "score.json")]]  # fmt: skip
    raise RowError(f"row {row!r} is not one of {ROWS}")


def score_final_record(block: int, weights: str, executor: str, stems: Sequence[str], *, evalspec: Any = None) -> dict[str, Any]:
    """eval_command.score_final over a final-number run's files, in eval_command's score.json shape."""
    res = ec.score_final(ec.load_spec(), block, [Path(s) for s in stems], evalspec=evalspec, name=EVAL_NAMES[executor])
    return {"weights": weights, "executor": executor, "sampling_seeds": list(SEEDS), **res}


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("commands")
    c.add_argument("--row", required=True, choices=ROWS)
    c.add_argument("--weights", required=True)
    c.add_argument("--executor", default="workflow", choices=tuple(EVAL_NAMES))
    c.add_argument("--block", type=int, default=None)
    c.add_argument("--base_url", default="http://127.0.0.1:8000/v1", help="the reserved row's server, already up")
    c.add_argument("--out", default="results/final-number", help="where the reserved row's runs and score.json go")
    f = sub.add_parser("score-final")
    f.add_argument("--block", type=int, required=True)
    f.add_argument("--weights", required=True)
    f.add_argument("--executor", default="workflow", choices=tuple(EVAL_NAMES))
    f.add_argument("--stems", nargs=len(SEEDS), required=True)
    f.add_argument("--out", required=True)
    t = sub.add_parser("table")
    t.add_argument("--row", required=True, choices=ROWS)
    t.add_argument("--base", required=True)
    t.add_argument("--cand", required=True)
    a = p.parse_args(argv)
    if a.cmd == "commands":
        for cmd in commands(a.row, a.weights, executor=a.executor, block=a.block, base_url=a.base_url, out=a.out):
            print(shlex.join(cmd))
        return 0
    if a.cmd == "score-final":
        if a.block not in ec.FINAL_BLOCKS:
            p.error(f"--block {a.block}: the final-number set is {ec.FINAL_BLOCKS.start}-{ec.FINAL_BLOCKS.stop - 1}")
        rec = score_final_record(a.block, a.weights, a.executor, a.stems)
        Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({"block": a.block, "ok": rec["ok"], "unseen_pass": [[r["unseen"], r["unseen_n"]] for r in rec["runs"]]}))
        return 0 if rec["ok"] else 1
    ln = line(a.row, json.loads(Path(a.base).read_text()), json.loads(Path(a.cand).read_text()))
    print(markdown(ln))
    print(json.dumps(ln))
    return 0
