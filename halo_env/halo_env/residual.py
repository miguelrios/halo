"""RESIDUAL: how much a parent's failures could an answer-only (judge) stage repair at most? The pre-training gate for a
judge-answer stage (a reviewer's r13 design, lead R13 12-02). Tooling only: it runs on a stored run, no model calls.

Input: a parent's train-side natural composed run (the eval's trajectories file), 96 prompts with 4 unseen worlds
each, with the parent's final scripts and its judge's recorded choices and probabilities.

1. Parity. Every world of every prompt whose final script ran is re-run with the recorded judge answers replayed
   (by node label, in call order). The pass bit, the failed test names and the output must equal the run's own record,
   every recorded answer must be used and none may be missing, and the script extracted from the last assistant turn
   must be the record's script. Any mismatch, or an infra error anywhere (in the run's compile, its model calls, a
   crashed episode, or the replay), makes the result INCOMPLETE.
2. Repair. For each failed world:
   - no judge call: an answer cannot change it, not repairable;
   - exactly one recorded call holding one choice question: every option the script's own question offered is run,
     each under two answer profiles (one-hot, and barely the argmax). If any option's result differs between the two
     profiles, the world depends on the probabilities, and if an option run makes a judge call the record doesn't
     have (or asks a different question) the substitution can't settle it: both go to the optimistic bucket.
     Otherwise the world is repairable when some option passes;
   - anything else (several calls, several questions, a non-choice question): optimistic.
   A prompt is in X once if any of its failed worlds is repairable or optimistic; ``x_exact`` counts the prompts with
   a repairable world, ``x_optimistic`` the others. Unresolved cases are always counted as repairable, never as not.
3. Kill rule: KILL if Pr[Binomial(96, T/288) <= X] <= 1/20, in exact fractions. T is an input, never defaulted.

X is an upper bound on what answer substitution alone could repair (every repair credited, no clear regression
charged), not a score.

    python -m halo_env.residual --trajectories <stem>.trajectories.jsonl --report <stem>.json --T 19
        [--ids fixture.json | --manifest results/r4harvest/residual-manifest.json]
        [--worlds halo_env.composed_worlds:judged] [--json out.json]

--manifest must be the pinned blob (MANIFEST_SHA256). Exit 0 PASS, 1 KILL, 2 INCOMPLETE. A refusal or any other exception in the tool is INCOMPLETE, never exit 1.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from fractions import Fraction
from math import comb
from pathlib import Path
from typing import Any

from halo_env import harvest_verify as hv
from halo_env import js_surface

PROMPTS = 96  # peer review r13: 96 independent natural prompt draws
WORLDS_PER_PROMPT = 4
BANK = 288  # the composed bank T is stated on
ALPHA = Fraction(1, 20)
LOW_MARGIN = Fraction(1, 100)  # the barely-argmax profile: the chosen option at 1/k + 1/100
# results/r4harvest/residual-manifest.json at ab98b84 (results/residual/RULE.md): --manifest refuses any other bytes
MANIFEST_SHA256 = "4cca0609becbe3dfc8a95d4ca396922c16b9d217242ffed3e5ce5c5f74a717e7"


class Incomplete(Exception):
    pass


# --- the kill rule ----------------------------------------------------------------------------------------------------


def binom_cdf(x: int, n: int, p: Fraction) -> Fraction:
    return sum((comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(0, x + 1)), Fraction(0))


def kill_rule(x: int, t: int, n: int = PROMPTS) -> dict[str, Any]:
    if n != PROMPTS:
        raise Incomplete(f"the kill rule is stated on {PROMPTS} prompts, the run has {n}")
    if not 0 < t <= BANK:
        raise ValueError(f"T must be in 1..{BANK}, got {t}")
    p = binom_cdf(x, n, Fraction(t, BANK))
    return {"x": x, "T": t, "n": n, "pr_le_x": p, "pr_le_x_float": float(p), "kill": p <= ALPHA,
            "kill_at_or_below": max((k for k in range(n + 1) if binom_cdf(k, n, Fraction(t, BANK)) <= ALPHA), default=None)}  # fmt: skip


# --- the run ----------------------------------------------------------------------------------------------------------


def _last_reply(trajectory: dict) -> str | None:
    replies = [m.get("content") or "" for m in trajectory.get("messages") or [] if m.get("role") == "assistant"]
    return replies[-1] if replies else None


def load_prompts(trajectories: str | Path, report: str | Path | None = None, ids: Iterable[str] | None = None) -> list[dict]:
    """The run's main prompts (not the ambiguous slice, which the report marks), or exactly ``ids`` in that order."""
    lines = Path(trajectories).read_text(encoding="utf-8").split("\n")  # "\n" only: U+2028 sits raw in a reply
    rows = [json.loads(line) for line in lines[1:] if line.strip()]
    slice_of = {e["id"]: e.get("slice") for e in json.loads(Path(report).read_text())["episodes"]} if report else {}
    by_id, crashed = {}, {t["id"] for t in rows if "record" not in t}  # lite writes a crashed episode with no record
    for t in rows:
        if t["id"] in crashed:
            continue
        r = t["record"]
        by_id[t["id"]] = {"id": t["id"], "family_id": t["family_id"], "prompt_seed": r["prompt_seed"], "final_stage": r.get("final_stage"),
                          "script": r.get("script"), "reply": _last_reply(t), "unseen_seeds": list(r.get("unseen_seeds") or []),
                          "runs": [x for x in r.get("runs") or [] if x.get("role") == "unseen"], "slice": slice_of.get(t["id"])}  # fmt: skip
    wanted = list(ids) if ids is not None else [i for i in crashed if slice_of.get(i) is None]
    if any(i in crashed for i in wanted):
        raise Incomplete(f"{next(i for i in wanted if i in crashed)}: the run has no record for this prompt (the episode crashed)")
    if ids is not None:
        missing = [i for i in wanted if i not in by_id]
        if missing:
            raise Incomplete(f"the run has no prompt {missing[0]} ({len(missing)} of {len(wanted)} missing)")
        chosen = [by_id[i] for i in wanted]
    else:
        chosen = [p for p in by_id.values() if p["slice"] is None]
    if report:
        verdicts = {e["id"]: e for e in json.loads(Path(report).read_text())["episodes"]}
        for p in chosen:
            episode = verdicts.get(p["id"])
            if episode is None:
                raise Incomplete(f"{p['id']}: the report has no episode for this prompt")
            if episode.get("solved") is None:  # a model-call failure or a crash: the run never judged this prompt
                raise Incomplete(f"{p['id']}: the run recorded no verdict ({episode.get('error')})")
    return chosen


def manifest_ids(manifest: str | Path, trajectories: str | Path) -> list[str]:
    """The ids of an items manifest (R4HARVEST's residual set), in its order, once the run is shown to be that set: its
    header records the manifest's ids and spec-items hashes, as lite_eval recomputes them from the content, and its
    prompts are exactly those ids, none extra and none missing."""
    from halo_env import dataset

    m = dataset.load_manifest(str(manifest))
    ids = [i["id"] for i in m["items"]]
    spec = [{k: i.get(k) for k in dataset.MANIFEST_ITEM_FIELDS} for i in m["items"]]
    want = {"ids_sha256": dataset.canon_sha256(ids), "spec_items_sha256": dataset.canon_sha256(spec)}
    head = json.loads(Path(trajectories).read_text(encoding="utf-8").split("\n")[0]).get("meta") or {}
    got = {k: (head.get("items_manifest") or {}).get(k) for k in want}
    if got != want:
        raise Incomplete(f"the run's items manifest is not {manifest}: header {got}, manifest {want}")
    ran = [t["id"] for t in (json.loads(line) for line in Path(trajectories).read_text(encoding="utf-8").split("\n")[1:] if line.strip())]
    if sorted(ran) != sorted(ids):
        raise Incomplete(f"the run has {len(ran)} prompts, not exactly the manifest's {len(ids)}")
    return ids


def draw_fixture(prompts: Sequence[dict], seed: int, per_app: int = PROMPTS // 6) -> list[str]:
    """``per_app`` prompts of each app, random.Random(seed) over the sorted ids, without looking at outcomes."""
    apps: dict[str, list[str]] = defaultdict(list)
    for p in prompts:
        apps[p["family_id"].split(".")[1]].append(p["id"])
    rng = random.Random(seed)
    return [i for app in sorted(apps) for i in sorted(rng.sample(sorted(apps[app]), per_app))]


# --- judges -----------------------------------------------------------------------------------------------------------


class Replay:
    """The run's own recorded answers for one world, by node label in call order."""

    name = "replay"

    def __init__(self, calls: Sequence[dict]):
        self.queues: dict[str, list[dict]] = defaultdict(list)
        for call in calls:
            self.queues[call.get("label")].append(call)
        self.missed = 0

    def unused(self) -> int:
        return sum(len(q) for q in self.queues.values())

    def adapters(self, family, seed):
        def run_judge(request):
            queue = self.queues.get(request.get("label")) or []
            if not queue or set(queue[0].get("answers") or {}) != set(request.get("questions") or {}):
                self.missed += 1
                raise KeyError(f"no recorded answer for {request.get('label')!r}")
            call = queue.pop(0)
            return {"answers": copy.deepcopy(call["answers"]), "model": "replay", "calibrated": call.get("calibrated", True)}

        def run_node(request):
            self.missed += 1
            raise KeyError("model calls are not recorded")

        return run_node, run_judge


def answer(option: str, options: Sequence[str], profile: str) -> dict:
    k = len(options)
    if profile == "onehot":
        probs = {o: (1.0 if o == option else 0.0) for o in options}
        confidence = 1.0
    else:  # barely the argmax
        top = Fraction(1, k) + LOW_MARGIN
        rest = (1 - top) / (k - 1) if k > 1 else Fraction(0)
        probs = {o: float(top if o == option else rest) for o in options}
        confidence = float(top - rest)
    return {"type": "choice", "choice": option, "probabilities": probs, "confidence": confidence}


class Substitute:
    """Answers the one recorded question with ``option`` under ``profile``. A second call, or a question that isn't the
    recorded one, sets ``unsettled`` and raises."""

    name = "substitute"

    def __init__(self, qid: str, options: Sequence[str], option: str, profile: str):
        self.qid, self.options, self.option, self.profile = qid, list(options), option, profile
        self.calls, self.unsettled = 0, None

    def adapters(self, family, seed):
        def run_judge(request):
            self.calls += 1
            questions = request.get("questions") or {}
            offered = sorted((questions.get(self.qid) or {}).get("criteria") or {})
            if self.calls > 1:
                self.unsettled = "a judge call the record doesn't have"
            elif set(questions) != {self.qid} or offered != sorted(self.options):
                self.unsettled = f"a different question {sorted(questions)} / {offered}"
            if self.unsettled:
                raise KeyError(self.unsettled)
            return {"answers": {self.qid: answer(self.option, self.options, self.profile)}, "model": "substitute", "calibrated": True}

        def run_node(request):
            self.unsettled = "a model call"
            raise KeyError(self.unsettled)

        return run_node, run_judge


# --- the screen -------------------------------------------------------------------------------------------------------


def _fact(world: dict) -> tuple:
    return (bool(world["passed"]), sorted(world.get("failed_tests") or []), json.dumps(world.get("output"), sort_keys=True, default=str),
            json.dumps(world.get("writes"), sort_keys=True, default=str))  # fmt: skip


def _recorded(run: dict) -> tuple:
    return (bool(run["passed"]), sorted(t["name"] for t in run.get("tests") or [] if not t.get("passed")),
            json.dumps(run.get("output"), sort_keys=True, default=str))  # fmt: skip


def classify_world(core: Any, workflow: dict, family: Any, run: dict) -> dict[str, Any]:
    """A failed world's repair class: none (no judge call), repairable, not_repairable, or optimistic (with why)."""
    calls = run.get("judge_calls") or []
    if not calls:
        return {"class": "none", "why": "no judge call"}
    if len(calls) > 1 or len(calls[0].get("questions") or {}) != 1:
        return {"class": "optimistic", "why": f"{len(calls)} calls, {sum(len(c.get('questions') or {}) for c in calls)} questions"}
    (qid, question), = calls[0]["questions"].items()
    if question.get("type") != "choice" or not question.get("options"):
        return {"class": "optimistic", "why": f"a {question.get('type')} question"}
    options = list(question["options"])
    tried, unsettled, dependent = {}, [], []
    for option in options:
        facts = {}
        for profile in ("onehot", "barely"):
            judge = Substitute(qid, options, option, profile)
            world = hv.run_world(core, workflow, family, int(run["seed"]), judge)
            if judge.unsettled:
                unsettled.append(f"{option}/{profile}: {judge.unsettled}")
                break
            if world["status"] == hv.STAGE_INFRA:
                raise Incomplete(f"{family.id} seed {run['seed']} option {option}: infra error {world.get('error')}")
            facts[profile] = _fact(world)
        if len(facts) == 2:
            tried[option] = facts["onehot"][0]
            if facts["onehot"] != facts["barely"]:
                dependent.append(option)
    if unsettled:
        return {"class": "optimistic", "why": "unsettled: " + "; ".join(unsettled[:3]), "options": tried}
    if dependent:
        return {"class": "optimistic", "why": f"probability-dependent on {dependent}", "options": tried}
    return {"class": "repairable" if any(tried.values()) else "not_repairable", "options": tried}


def screen_prompt(core: Any, p: dict, heldout: Iterable[hv.Procedure] | None = None) -> tuple[dict, list[str]]:
    """One prompt: parity on each of its worlds, then the repair class of each failed one. Returns (row, mismatches)."""
    family = core.worlds.get(p["family_id"])
    row: dict[str, Any] = {"id": p["id"], "family_id": p["family_id"], "final_stage": p["final_stage"], "worlds": []}
    if p["final_stage"] == hv.STAGE_INFRA:
        raise Incomplete(f"{p['id']}: the run's compile hit an infra error")
    if p["final_stage"] != "ran":
        return row, ([f"{p['id']}: final stage {p['final_stage']} but {len(p['runs'])} recorded runs"] if p["runs"] else [])
    seeds = [int(r["seed"]) for r in p["runs"]]
    if len(seeds) != WORLDS_PER_PROMPT or seeds != [int(s) for s in p["unseen_seeds"]]:
        raise Incomplete(f"{p['id']}: {len(seeds)} unseen runs {seeds}, the screen needs {WORLDS_PER_PROMPT}")
    hv.check_train_only(family, p["prompt_seed"], seeds[:2], seeds[2:])
    hv.check_heldout(family, heldout)
    script, _ = js_surface.extract_script(p["reply"] or "")
    if script != p["script"]:
        return row, [f"{p['id']}: the last reply's script is not the record's"]
    compiled = core.check(p["reply"], {"family_id": p["family_id"], "prompt_seed": int(p["prompt_seed"])})
    if compiled["stage"] != "ran":
        return row, [f"{p['id']}: compiles to {compiled['stage']}, the record says ran"]
    mismatches = []
    for run in p["runs"]:
        judge = Replay(run.get("judge_calls") or [])
        world = hv.run_world(core, compiled["workflow"], family, int(run["seed"]), judge)
        if world["status"] == hv.STAGE_INFRA and not judge.missed:
            raise Incomplete(f"{p['id']} seed {run['seed']}: infra error in the replay {world.get('error')}")
        got = _fact(world)[:3]
        if judge.missed or judge.unused() or got != _recorded(run):
            mismatches.append(f"{p['id']} seed {run['seed']}: replay {got[:2]} vs record {_recorded(run)[:2]}, "
                              f"missed {judge.missed}, unused {judge.unused()}")  # fmt: skip
            continue
        entry = {"seed": int(run["seed"]), "passed": bool(run["passed"]), "judge_calls": len(run.get("judge_calls") or [])}
        if not run["passed"]:
            entry.update(classify_world(core, compiled["workflow"], family, run))
        row["worlds"].append(entry)
    return row, mismatches


def screen(prompts: Sequence[dict], *, core: Any, heldout: Iterable[hv.Procedure] | None = None) -> dict[str, Any]:
    """Parity, then the repair classes of every failed world. Raises Incomplete on any parity mismatch or infra error."""
    if len(prompts) != PROMPTS:
        raise Incomplete(f"{len(prompts)} prompts, the screen is stated on {PROMPTS}")
    rows, mismatches = [], []
    for p in prompts:
        row, bad = screen_prompt(core, p, heldout)
        rows.append(row)
        mismatches += bad
    if mismatches:
        raise Incomplete(f"replay parity failed on {len(mismatches)}: " + " | ".join(mismatches[:5]))
    return {**summarize(rows), "reference_only": isinstance(heldout, hv.ReferenceOnly)}


def summarize(rows: list[dict]) -> dict[str, Any]:
    exact = [r["id"] for r in rows if any(w.get("class") == "repairable" for w in r["worlds"])]
    optimistic = [r["id"] for r in rows if r["id"] not in exact and any(w.get("class") == "optimistic" for w in r["worlds"])]
    failed = [w for r in rows for w in r["worlds"] if not w["passed"]]
    classes = defaultdict(int)
    for w in failed:
        classes[w["class"]] += 1
    reached = [r["id"] for r in rows if any(not w["passed"] and w["judge_calls"] for w in r["worlds"])]
    return {"prompts": len(rows), "ran": sum(r["final_stage"] == "ran" for r in rows),
            "worlds": sum(len(r["worlds"]) for r in rows), "failed_worlds": len(failed), "failed_world_classes": dict(classes),
            "x": len(exact) + len(optimistic), "x_exact": len(exact), "x_optimistic": len(optimistic),
            "x_ids": {"exact": exact, "optimistic": optimistic}, "upper_bound_reached_judge": len(reached), "rows": rows}  # fmt: skip


def render(result: dict, rule: dict | None) -> str:
    lines = [f"RESIDUAL (upper bound on answer-only repair, not a score): {result['prompts']} prompts, {result['ran']} ran, "
             f"{result['worlds']} worlds replayed with parity, {result['failed_worlds']} failed {result['failed_world_classes']}",
             f"X = {result['x']} prompts (exact {result['x_exact']}, optimistic {result['x_optimistic']}); prompts with a failed "
             f"world that reached a judge: {result['upper_bound_reached_judge']}"]  # fmt: skip
    if result.get("reference_only"):
        lines.append("REFERENCE ONLY: run without the held-out list (REFERENCE_NO_HOLDOUT); not a gate on a harvest")
    if rule:
        lines.append(f"T={rule['T']}: Pr[Binomial({rule['n']}, {rule['T']}/{BANK}) <= {rule['x']}] = {rule['pr_le_x_float']:.4f}; "
                     f"kill at X <= {rule['kill_at_or_below']}")  # fmt: skip
        lines.append("KILL" if rule["kill"] else "PASS")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--trajectories", required=True)
    parser.add_argument("--report", required=True, help="the run's <stem>.json: marks the ambiguous slice")
    parser.add_argument("--T", type=int, required=True, help="the parent's calibrated threshold on the 288 bank")
    parser.add_argument("--ids", default=None, help="a fixture file: {\"ids\": [...]} selects these prompts in order")
    parser.add_argument("--manifest", default=None, help="an items manifest the run must be exactly (e.g. "
                        "results/r4harvest/residual-manifest.json): selects its ids in order; not with --ids")
    parser.add_argument("--worlds", default="halo_env.composed_worlds:judged")
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    if args.ids and args.manifest:
        parser.error("--ids and --manifest both select the prompts; give one")
    try:
        ids = json.loads(Path(args.ids).read_text())["ids"] if args.ids else None
        if args.manifest:
            got = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
            if got != MANIFEST_SHA256:
                raise Incomplete(f"the manifest {args.manifest} is sha256 {got[:12]}, not the pinned {MANIFEST_SHA256[:12]}")
            ids = manifest_ids(args.manifest, args.trajectories)
        prompts = load_prompts(args.trajectories, args.report, ids)
        result = screen(prompts, core=hv.make_core(worlds=args.worlds))
        rule = kill_rule(result["x"], args.T, result["prompts"])
    except Incomplete as error:
        print(f"INCOMPLETE: {error}")
        return 2
    except Exception as error:  # a refusal or a fault in the tool is never a verdict, and exit 1 is KILL's code
        print(f"INCOMPLETE: {type(error).__name__}: {error}")
        return 2
    print(render(result, rule))
    if args.json:
        source = {"trajectories": str(args.trajectories), "trajectories_sha256": hashlib.sha256(Path(args.trajectories).read_bytes()).hexdigest(),
                  **({"manifest": str(args.manifest), "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()} if args.manifest else {})}  # fmt: skip
        Path(args.json).write_text(json.dumps({"source": source, "result": result, "rule": rule}, indent=1, sort_keys=True, default=str) + "\n")
    return 1 if rule["kill"] else 0


if __name__ == "__main__":
    sys.exit(main())
