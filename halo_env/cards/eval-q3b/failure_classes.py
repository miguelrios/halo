"""Failure classes of the unseen runs that flip between two evals of the same items, on one cell.

    PYTHONPATH=halo_env:worlds:bridge python halo_env/cards/eval-q3b/failure_classes.py <A stem> <B stem> \
        [--cell train|plumbing] [--out <file.json>]

For every main item in the cell (``<split>|judged`` or ``<split>|plumbing``; slice rows out), it takes the unseen runs
A passed and B failed (``lost``) and those B passed and A failed (``gained``), and classes each flip by what the
failing side did:

- ``episode_error``: the episode raised (server or HTTP error, client timeout); the eval stores it in ``error``
- ``truncated``: a reply hit max_tokens (a length nudge in the messages, or ``first_reply.cut_off``)
- ``empty_reply``: an assistant message with no content
- ``no_script_ran (stage S)``: the final script didn't parse or validate, so no run happened
- ``run_status S``: the script ran and the run ended other than ``complete`` (a runtime error, a timeout)
- ``wrong_answer``: every flipped run completed and failed its tests

It also counts, per eval over the cell, the infra classes above, repair turns (episodes that used a second call),
completion tokens and wall time. Offline: reads the two evals' files only. Written for the base-vs-base check of the
seeded baseline (lead 2026-12-02): whole items flip between sampling seeds, with no infra failure.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _evalspec():
    spec = importlib.util.spec_from_file_location("evalspec", HERE / "evalspec.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _unseen(traj) -> dict:
    return {r["seed"]: r for r in traj["record"].get("runs") or [] if r["role"] == "unseen"}


def episode_facts(ep, traj, nudge: str) -> dict:
    asst = [m for m in traj["messages"] if m["role"] == "assistant"]
    users = [m.get("content") or "" for m in traj["messages"] if m["role"] == "user"][1:]
    return {
        "error": ep.get("error"),
        "truncated": any(nudge in u for u in users) or bool((ep.get("first_reply") or {}).get("cut_off")),
        "empty_reply": any(not (m.get("content") or "").strip() for m in asst),
        "stage": (ep.get("compile") or {}).get("stage"),
        "calls": (ep.get("policy") or {}).get("calls"),
        "completion_tokens": (ep.get("policy") or {}).get("completion_tokens"),
        "wall_s": (ep.get("policy") or {}).get("wall_s"),
    }


def flip_class(facts: dict, runs: dict, seeds: list[int]) -> str:
    if facts["error"]:
        return "episode_error"
    if facts["truncated"]:
        return "truncated"
    if facts["empty_reply"]:
        return "empty_reply"
    if facts["stage"] != "ran":
        return f"no_script_ran (stage {facts['stage']})"
    statuses = sorted({str((runs.get(s) or {}).get("status")) for s in seeds} - {"complete"})
    if statuses:
        return f"run_status {','.join(statuses)}"
    return "wrong_answer"


def breakdown(a, b, worlds, cell: str, nudge: str) -> dict:
    """``a``, ``b``: ``(label, eps by id, trajectories by id)`` of two evals of the same items."""
    split, kind = cell.split("|")
    (la, ea, ta), (lb, eb, tb) = a, b
    if sorted(k for k, e in ea.items() if not e.get("slice")) != sorted(k for k, e in eb.items() if not e.get("slice")):
        raise SystemExit("the two evals hold different items")
    per_eval = {la: collections.Counter(), lb: collections.Counter()}
    tokens = {la: [], lb: []}
    walls = {la: [], lb: []}
    flips = {"lost": collections.defaultdict(list), "gained": collections.defaultdict(list)}
    items = 0
    for rid in sorted(ea):
        if ea[rid].get("slice") or ea[rid]["split"] != split:
            continue
        family = worlds.get(ta[rid]["record"]["family_id"])
        if ("judged" if getattr(family, "questions", None) else "plumbing") != kind:
            continue
        items += 1
        facts = {}
        for label, eps, trs in ((la, ea, ta), (lb, eb, tb)):
            f = facts[label] = episode_facts(eps[rid], trs[rid], nudge)
            c = per_eval[label]
            c["episodes"] += 1
            c["episode_error"] += bool(f["error"])
            c["truncated"] += f["truncated"]
            c["empty_reply"] += f["empty_reply"]
            c[f"stage {f['stage']}"] += 1
            c["used_second_call"] += (f["calls"] or 0) > 1
            runs = _unseen(trs[rid])
            for seed in trs[rid]["record"]["unseen_seeds"]:  # a script that never ran fails every unseen run
                r = runs.get(seed) or {}
                c["runs"] += 1
                c["runs_passed"] += bool(r.get("passed"))
                c[f"run_status {r.get('status', 'not run')}"] += 1
            tokens[label].append(f["completion_tokens"] or 0)
            walls[label].append(f["wall_s"] or 0.0)
        ra, rb = _unseen(ta[rid]), _unseen(tb[rid])
        seeds = ta[rid]["record"]["unseen_seeds"]
        lost = [s for s in seeds if (ra.get(s) or {}).get("passed") and not (rb.get(s) or {}).get("passed")]
        gained = [s for s in seeds if (rb.get(s) or {}).get("passed") and not (ra.get(s) or {}).get("passed")]
        for name, flipped, label, runs in (("lost", lost, lb, rb), ("gained", gained, la, ra)):
            if flipped:
                flips[name][flip_class(facts[label], runs, flipped)].append({"item": rid, "runs": len(flipped)})
    out = {"cell": cell, "items": items, "a": la, "b": lb, "per_eval": {}, "flips": {}}
    for label in (la, lb):
        out["per_eval"][label] = {**dict(sorted(per_eval[label].items())),
                                  "completion_tokens_median": statistics.median(tokens[label]) if tokens[label] else None,
                                  "completion_tokens_max": max(tokens[label], default=None),
                                  "wall_s_median": round(statistics.median(walls[label]), 1) if walls[label] else None}  # fmt: skip
    for name in ("lost", "gained"):
        out["flips"][name] = {
            "runs": sum(x["runs"] for xs in flips[name].values() for x in xs),
            "whole_items": sum(1 for xs in flips[name].values() for x in xs if x["runs"] == len(ta[x["item"]]["record"]["unseen_seeds"])),
            "by_class": {c: {"runs": sum(x["runs"] for x in xs), "items": xs}
                         for c, xs in sorted(flips[name].items(), key=lambda kv: -sum(x["runs"] for x in kv[1]))},
        }  # fmt: skip
    infra = ("episode_error", "truncated", "empty_reply")
    out["infra_failures"] = {label: {k: per_eval[label][k] for k in infra} for label in (la, lb)}
    return out


def render(out: dict) -> str:
    lines = [f"{out['b']} against {out['a']}, cell {out['cell']} ({out['items']} items)"]
    for label, c in out["per_eval"].items():
        lines.append(f"  {label}: runs passed {c['runs_passed']}/{c['runs']}; infra: episode errors {c['episode_error']}, "
                     f"truncated {c['truncated']}, empty replies {c['empty_reply']}; second call used {c['used_second_call']}"
                     f"/{c['episodes']}; completion tokens median {c['completion_tokens_median']}, max "
                     f"{c['completion_tokens_max']}; wall median {c['wall_s_median']} s")  # fmt: skip
    for name in ("lost", "gained"):
        f = out["flips"][name]
        lines.append(f"  {name}: {f['runs']} runs ({f['whole_items']} whole items)")
        for c, v in f["by_class"].items():
            lines.append(f"    {v['runs']:3d} {c}: " + ", ".join(f"{x['item']} ({x['runs']})" for x in v["items"]))
    return "\n".join(lines)


def main(argv=None) -> int:
    from halo_env import backends, js_surface

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--cell", default="train|plumbing")
    p.add_argument("--out", help="write the breakdown as json (stems as given, relative to the work tree)")
    args = p.parse_args(argv)
    card = _evalspec()
    worlds = backends.load_worlds("halo_worlds")
    sides = []
    for stem in (args.a, args.b):
        _meta, _argv, eps, traj = card.load(stem)
        sides.append((card.rel(stem), eps, traj))
    out = breakdown(sides[0], sides[1], worlds, args.cell, js_surface.LENGTH_NUDGE)
    print(render(out))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
