"""Judge drift: the 2x2 of stored scripts {base, ckpt} by judge {base, ckpt}, from four replays (``halo_env.replay``).

    python -m halo_env.judge_drift --stored_base <base trajectory files> --stored_ckpt <ckpt trajectory files> \\
        --cell base/base=<out>/<tag> --cell base/ckpt=... --cell ckpt/base=... --cell ckpt/ckpt=... \\
        [--declare_judge CELL=WEIGHTS] [--arm js] --out <prefix>

A checkpoint judges itself (the logprobs judge is the model under test), so its eval moves with both its scripts and
its judge. A replay runs one script set's stored final scripts against one judge with no policy model in the loop;
the four replays split the change: the judge at fixed scripts (base/base vs base/ckpt, ckpt/base vs ckpt/ckpt) and the
scripts at a fixed judge (base/base vs ckpt/base, base/ckpt vs ckpt/ckpt). Cells are named scripts/judge.

What identifies a side is the weights, not a name (a checkpoint is served under the base's model name):
- scripts: every stored file of a side carries one ``serving.weights``, the two sides differ, and both sides hold the
  same item ids (``<stem>/<episode id>``). Each cell must have replayed exactly that side's scripted items, with the
  stored script byte for byte.
- judge: the cell's ``meta.judge_serving.weights`` (``replay --judge_from_meta``), or a ``--declare_judge`` for a
  replay that predates it, printed as declared, not recorded. A declaration that contradicts a recorded value, or a
  cell with neither, is refused. The cell's judge adapter must equal the stored evals'.

Counts are unseen runs passed per cell, split by what the script called (judge only, extract only, both, none) and by
slice. An item with no script counts as failed under every cell. Each own-judge cell is also compared with its stored
eval (the noise floor), with the bridge's counting script (``bridge/experiments/judge_replay/summarize.py``) for js.

Exit 2: not comparable (a missing cell, a refused cell, differing item ids, mixed weights). Exit 1: a fault, a script
with no model call under one of the two judges whose runs differ between them, which the judge cannot explain.
Exit 0 otherwise. No keep call.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from halo_env.census import _lines
from halo_env.replay import stored_script

CELLS = ("base/base", "base/ckpt", "ckpt/base", "ckpt/ckpt")  # scripts/judge
SIDES = ("base", "ckpt")
JUDGE_KEYS = ("node_adapters", "judge_adapter")  # recorded by every replay; node_extra_body only by --judge_from_meta
SUMMARIZE = Path(__file__).resolve().parents[2] / "bridge/experiments/judge_replay/summarize.py"


class NotComparable(Exception):
    pass


# --- inputs ----------------------------------------------------------------------------------------------------------


def load_side(paths: Sequence[str | Path]) -> dict[str, Any]:
    """One script set's stored evals: ``{weights, files, judge, items}``; ``items[rid]`` has the record, the script (None
    when the episode left none), the unseen seeds and the slice. Refuses a file without serving weights, two weights,
    a non-script run, and a repeated item id."""
    weights, judge, items, files = set(), {}, {}, []
    for path in map(Path, paths):
        lines = _lines(path)
        meta = (next(lines, None) or {}).get("meta") or {}
        if meta.get("mode") != "codemode" and meta.get("format") != "js":
            raise NotComparable(f"{path.name}: not a script run (mode {meta.get('mode')!r}, format {meta.get('format')!r})")
        w = (meta.get("serving") or {}).get("weights")
        if not w:
            raise NotComparable(f"{path.name}: no serving.weights in its meta")
        weights.add(w)
        for k in (*JUDGE_KEYS, "node_extra_body"):
            if k in judge and judge[k] != meta.get(k):
                raise NotComparable(f"{path.name}: {k} {meta.get(k)!r} differs from another file's {judge[k]!r}")
            judge[k] = meta.get(k)
        stem = path.name.removesuffix(".trajectories.jsonl")
        report = path.with_name(stem + ".json")
        slices = {e["id"]: e["slice"] for e in json.loads(report.read_text()).get("episodes", []) if e.get("slice")} if report.exists() else {}
        files.append(str(path))
        for line in lines:
            record = line.get("record") or {}
            rid = f"{stem}/{line['id']}"
            if rid in items:
                raise NotComparable(f"{rid}: twice in one side's files")
            script = stored_script(record)
            unseen = [int(s) for s in record.get("unseen_seeds") or []] or [None] * int(meta.get("k_unseen") or 0)
            items[rid] = {"record": record, "script": script if script and record.get("unseen_seeds") else None,
                          "unseen": len(unseen), "slice": slices.get(line["id"]), "family_id": line.get("family_id") or record.get("family_id")}  # fmt: skip
    if len(weights) != 1:
        raise NotComparable(f"one side's files carry {len(weights)} serving.weights: {sorted(weights)}")
    return {"weights": weights.pop(), "files": files, "judge": judge, "items": items}


def load_cell(prefix: str | Path, arm: str = "js") -> dict[str, Any]:
    """A replay's ``<prefix>.<arm>.json`` meta and episodes, and its trajectories by id."""
    report = json.loads(Path(f"{prefix}.{arm}.json").read_text())
    traj = list(_lines(Path(f"{prefix}.{arm}.trajectories.jsonl")))[1:]
    ids = [e["id"] for e in report["episodes"]]
    dupes = sorted(k for k, n in Counter(ids).items() if n > 1)
    if dupes:  # two script sets fed to one replay share stems: their ids collide
        raise NotComparable(f"{prefix}: {len(dupes)} episode ids twice (two script sets in one replay?), e.g. {dupes[0]}")
    return {"prefix": str(prefix), "meta": report["meta"], "episodes": {e["id"]: e for e in report["episodes"]},
            "records": {t["id"]: t.get("record") or {} for t in traj}}  # fmt: skip


def check_cell(name: str, cell: Mapping[str, Any], scripts: Mapping[str, Any], judge_weights: str, declared: str | None) -> list[str]:
    """Why a cell does not stand for ``name`` (scripts/judge); empty when it does. Episodes of stems outside the side's
    files are ignored (a replay of more sessions than the comparison uses)."""
    problems, meta = [], cell["meta"]
    stems = {rid.rsplit("/", 2)[0] for rid in scripts["items"]}
    if not str(meta.get("mode", "")).startswith("replay") or meta.get("oracle"):
        problems.append(f"mode {meta.get('mode')!r} oracle {meta.get('oracle')!r}: not a judge replay")
    want = {rid for rid, it in scripts["items"].items() if it["script"] is not None}
    have = {rid for rid in cell["episodes"] if rid.rsplit("/", 2)[0] in stems}
    if want != have:
        problems.append(f"items: {len(want - have)} scripted items not replayed, {len(have - want)} replayed items not scripted on this side")
    differ = sorted(rid for rid in want & have if stored_script(cell["records"].get(rid) or {}) != scripts["items"][rid]["script"])
    if differ:
        problems.append(f"{len(differ)} replayed scripts differ from this side's stored ones, e.g. {differ[0]}")
    invalid = sorted(rid for rid in want & have if cell["episodes"][rid].get("invalid"))
    if invalid:
        problems.append(f"{len(invalid)} replayed episodes invalid (host failure), e.g. {invalid[0]}")
    recorded = (meta.get("judge_serving") or {}).get("weights")
    if recorded and declared and recorded != declared:
        problems.append(f"declared judge {declared!r} contradicts the recorded {recorded!r}")
    got = recorded or declared
    if not got:
        problems.append("judge weights neither recorded (replay --judge_from_meta) nor declared (--declare_judge)")
    elif got != judge_weights:
        problems.append(f"judge weights {got!r}, not the {name.split('/')[1]} side's {judge_weights!r}")
    for k in JUDGE_KEYS:
        if meta.get(k) != scripts["judge"].get(k):
            problems.append(f"{k} {meta.get(k)!r}, not the stored evals' {scripts['judge'].get(k)!r}")
    if "node_extra_body" in meta and meta["node_extra_body"] != scripts["judge"].get("node_extra_body"):
        problems.append(f"node_extra_body {meta['node_extra_body']!r}, not the stored evals' {scripts['judge'].get('node_extra_body')!r}")
    return problems


# --- scores ----------------------------------------------------------------------------------------------------------


def calls_kind(record: Mapping[str, Any]) -> str:
    """What an episode's runs called: judge-only, extract-only, both, or none (no model in the loop)."""
    c = Counter()
    for run in record.get("runs") or []:
        for k in ("judge_calls", "model_calls"):
            c[k] += int((run.get("counters") or {}).get(k) or 0)
    return {(True, False): "judge-only", (False, True): "extract-only", (True, True): "both", (False, False): "none"}[(c["judge_calls"] > 0, c["model_calls"] > 0)]


def score(records: Mapping[str, Mapping[str, Any]], scripts: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Per item: unseen runs passed of the item's unseen seeds, what it called, its runs' passes by (seed, role)."""
    out = {}
    for rid, it in scripts["items"].items():
        if it["script"] is None:
            out[rid] = {"passed": 0, "of": it["unseen"], "kind": "scriptless", "runs": {}}
            continue
        rec = records.get(rid) or {}
        runs = rec.get("runs") or []
        out[rid] = {"passed": sum(bool(r.get("passed")) for r in runs if r.get("role") == "unseen"), "of": it["unseen"],
                    "kind": calls_kind(rec), "runs": {f"{r.get('seed')}/{r.get('role')}": bool(r.get("passed")) for r in runs}}  # fmt: skip
    return out


def totals(scores: Mapping[str, Mapping[str, Any]], scripts: Mapping[str, Any]) -> dict[str, Any]:
    by_kind, by_slice = Counter(), Counter()
    for rid, s in scores.items():
        for key, bucket in ((s["kind"], by_kind), (scripts["items"][rid]["slice"] or "-", by_slice)):
            bucket[f"{key}:items"] += 1
            bucket[f"{key}:passed"] += s["passed"]
            bucket[f"{key}:of"] += s["of"]
    group = lambda c: {k.rsplit(":", 1)[0]: {f: c[f"{k.rsplit(':', 1)[0]}:{f}"] for f in ("items", "passed", "of")} for k in sorted(c)}  # noqa: E731
    judged = [s for s in scores.values() if s["kind"] in ("judge-only", "extract-only", "both")]
    return {"items": len(scores), "passed": sum(s["passed"] for s in scores.values()), "of": sum(s["of"] for s in scores.values()),
            "judged": {"items": len(judged), "passed": sum(s["passed"] for s in judged), "of": sum(s["of"] for s in judged)},
            "by_kind": group(by_kind), "by_slice": group(by_slice)}  # fmt: skip


def compare(a: Mapping[str, Mapping[str, Any]], b: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Item-level change from ``a`` to ``b`` in unseen runs passed."""
    better = sorted(rid for rid in a if b[rid]["passed"] > a[rid]["passed"])
    worse = sorted(rid for rid in a if b[rid]["passed"] < a[rid]["passed"])
    return {"better": len(better), "worse": len(worse), "same": len(a) - len(better) - len(worse),
            "net": sum(b[rid]["passed"] - a[rid]["passed"] for rid in a), "better_ids": better, "worse_ids": worse}  # fmt: skip


def faults(a: Mapping[str, Mapping[str, Any]], b: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Scripts with no model call under one judge whose runs differ under the other: nothing the judge answered can
    explain the difference."""
    out = []
    for rid in sorted(a):
        x, y = a[rid], b[rid]
        if "scriptless" in (x["kind"], y["kind"]) or "none" not in (x["kind"], y["kind"]):
            continue
        if x["runs"] != y["runs"] or x["kind"] != y["kind"]:
            out.append({"id": rid, "kinds": [x["kind"], y["kind"]], "passed": [x["passed"], y["passed"]],
                        "runs_differ": sorted(k for k in set(x["runs"]) | set(y["runs"]) if x["runs"].get(k) != y["runs"].get(k))})  # fmt: skip
    return out


def lane_b_summary(prefix: str, files: Sequence[str]) -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location("judge_replay_summarize", SUMMARIZE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    s = mod.summarize(prefix, list(files))
    return {"total": s["total"], "run_pass_differs": s["run_pass_differs"], "reward_differs_count": s["reward_differs_count"]}


# --- the table -------------------------------------------------------------------------------------------------------


def drift(stored: Mapping[str, Sequence[str]], cells: Mapping[str, str], declared: Mapping[str, str] | None = None, arm: str = "js") -> dict[str, Any]:
    declared = dict(declared or {})
    out: dict[str, Any] = {"problems": [], "cells": {}, "judge_at_fixed_scripts": {}, "scripts_at_fixed_judge": {}, "noise_floor": {}, "faults": {}}
    sides = {s: load_side(stored[s]) for s in SIDES}
    if sides["base"]["weights"] == sides["ckpt"]["weights"]:
        raise NotComparable(f"both sides carry the weights {sides['base']['weights']!r}")
    if set(sides["base"]["items"]) != set(sides["ckpt"]["items"]):
        only = lambda x, y: len(set(sides[x]["items"]) - set(sides[y]["items"]))  # noqa: E731
        raise NotComparable(f"item ids differ: {only('base', 'ckpt')} only in base, {only('ckpt', 'base')} only in ckpt")
    for s in SIDES:
        if sides[s]["judge"] != sides["base"]["judge"]:
            raise NotComparable(f"the stored evals' judges differ: base {sides['base']['judge']} vs {s} {sides[s]['judge']}")
    out["sides"] = {s: {"weights": v["weights"], "files": v["files"], "items": len(v["items"]),
                        "scripted": sum(it["script"] is not None for it in v["items"].values())} for s, v in sides.items()}  # fmt: skip
    scores: dict[str, dict] = {}
    for name in CELLS:
        if name not in cells:
            out["problems"].append(f"{name}: missing")
            continue
        script_side, judge_side = name.split("/")
        try:
            cell = load_cell(cells[name], arm)
        except (NotComparable, OSError) as exc:
            out["problems"].append(f"{name}: {exc}")
            continue
        problems = check_cell(name, cell, sides[script_side], sides[judge_side]["weights"], declared.get(name))
        recorded = (cell["meta"].get("judge_serving") or {}).get("weights")
        info = {"prefix": cells[name], "judge_weights": recorded or declared.get(name), "judge": "recorded" if recorded else "declared, not recorded",
                "problems": problems}  # fmt: skip
        out["cells"][name] = info
        if problems:
            out["problems"] += [f"{name}: {p}" for p in problems]
            continue
        scores[name] = score(cell["records"], sides[script_side])
        info["totals"] = totals(scores[name], sides[script_side])
    for side in SIDES:
        a, b = f"{side}/base", f"{side}/ckpt"
        if a in scores and b in scores:
            out["judge_at_fixed_scripts"][f"{side} scripts"] = compare(scores[a], scores[b])
            out["faults"][f"{side} scripts"] = faults(scores[a], scores[b])
        a, b = f"base/{side}", f"ckpt/{side}"
        if a in scores and b in scores:
            out["scripts_at_fixed_judge"][f"{side} judge"] = compare(scores[a], scores[b])
        own = f"{side}/{side}"
        if own in scores:
            stored_scores = score({rid: it["record"] for rid, it in sides[side]["items"].items()}, sides[side])
            floor = compare(stored_scores, scores[own])
            if arm == "js":
                floor["lane_b_summarize"] = lane_b_summary(cells[own], sides[side]["files"])
            out["noise_floor"][own] = floor
    n_faults = sum(len(v) for v in out["faults"].values())
    out["verdict"] = "NOT COMPARABLE" if out["problems"] else ("FAULT" if n_faults else "OK")
    return out


def render(d: Mapping[str, Any]) -> str:
    lines = ["# Judge drift (scripts/judge)", "", f"Verdict: {d['verdict']}", ""]
    for s, v in (d.get("sides") or {}).items():
        lines.append(f"- {s} scripts: {v['weights']} ({v['items']} items, {v['scripted']} with a script; {len(v['files'])} files)")
    lines += ["", "| cell | judge | unseen passed | judged items passed | judge-only | extract-only | both | none | scriptless |", "|---" * 9 + "|"]
    for name in CELLS:
        info = d["cells"].get(name)
        if not info or "totals" not in info:
            lines.append(f"| {name} | {(info or {}).get('judge', '-')} | not comparable | | | | | | |")
            continue
        t = info["totals"]
        kind = lambda k: f"{t['by_kind'][k]['passed']}/{t['by_kind'][k]['of']} ({t['by_kind'][k]['items']})" if k in t["by_kind"] else "-"  # noqa: E731
        lines.append(f"| {name} | {info['judge']} | {t['passed']}/{t['of']} | {t['judged']['passed']}/{t['judged']['of']} | "
                     + " | ".join(kind(k) for k in ("judge-only", "extract-only", "both", "none", "scriptless")) + " |")  # fmt: skip
    for title, key in (("Judge at fixed scripts (base judge -> ckpt judge)", "judge_at_fixed_scripts"),
                       ("Scripts at a fixed judge (base scripts -> ckpt scripts)", "scripts_at_fixed_judge"),
                       ("Noise floor (stored eval -> own-judge replay)", "noise_floor")):  # fmt: skip
        lines += ["", f"## {title}", "", "| pair | better | worse | same | net unseen passed |", "|---|---|---|---|---|"]
        lines += [f"| {k} | {v['better']} | {v['worse']} | {v['same']} | {v['net']:+d} |" for k, v in d[key].items()] or ["| - | | | | |"]
        for k, v in d[key].items():
            if "lane_b_summarize" in v:
                lines.append(f"\n{k}, summarize.py: runs whose pass differs {v['lane_b_summarize']['run_pass_differs'] or 0}; "
                             f"episodes whose reward differs {v['lane_b_summarize']['reward_differs_count']}")  # fmt: skip
    lines += ["", "## Slices", ""]
    for name, info in d["cells"].items():
        if "totals" in info:
            lines.append(f"- {name}: " + ", ".join(f"{k} {v['passed']}/{v['of']}" for k, v in info["totals"]["by_slice"].items()))
    lines += ["", "## Faults (no model call under one judge, runs differ)", ""]
    lines += [f"- {k}: {f['id']} kinds {f['kinds']} passed {f['passed']}" for k, v in d["faults"].items() for f in v] or ["none"]
    if d["problems"]:
        lines += ["", "## Not comparable", ""] + [f"- {p}" for p in d["problems"]]
    return "\n".join(lines) + "\n"


def _pairs(values: Sequence[str], flag: str) -> dict[str, str]:
    out = {}
    for v in values or []:
        name, sep, rest = v.partition("=")
        if not sep or name not in CELLS or name in out:
            raise SystemExit(f"{flag} takes CELL=VALUE once per cell, CELL one of {', '.join(CELLS)}: {v!r}")
        out[name] = rest
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stored_base", nargs="+", required=True, help="the base evals' trajectory files (the base scripts)")
    ap.add_argument("--stored_ckpt", nargs="+", required=True, help="the checkpoint evals' trajectory files")
    ap.add_argument("--cell", action="append", default=[], help="CELL=<out>/<tag> of a replay; CELL is scripts/judge")
    ap.add_argument("--declare_judge", action="append", default=[], help="CELL=WEIGHTS for a replay that predates judge_serving")
    ap.add_argument("--arm", default="js", choices=("js", "codemode"))
    ap.add_argument("--out", required=True, help="writes <out>.json and <out>.md")
    args = ap.parse_args(argv)
    try:
        d = drift({"base": args.stored_base, "ckpt": args.stored_ckpt}, _pairs(args.cell, "--cell"), _pairs(args.declare_judge, "--declare_judge"), args.arm)
    except NotComparable as exc:
        print(f"NOT COMPARABLE: {exc}")
        return 2
    Path(args.out + ".json").write_text(json.dumps(d, indent=1) + "\n")
    Path(args.out + ".md").write_text(render(d))
    print(render(d))
    return {"OK": 0, "FAULT": 1}.get(d["verdict"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
