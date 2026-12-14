"""Code-mode scripts through the workflow-mode compiler: where can the two executors' first-reply outcome differ?

    python compiler/codemode_through_compiler.py --out results/replay/codemode-scripts-through-compiler \
        <split>=<trajectories.jsonl> [<split>=<trajectories.jsonl> ...]

Every assistant reply of every episode (the first reply, and the repair reply if any) goes through the path
`--mode emit --format js` takes: CompileCore.check with the js format, i.e. js_surface.extract_script, the compiler
(Runner.compile), the result schemas attached, Runner.validate, and an advisory dry run. The runner is the bridge's
stdio host as vendored; the record names its commit and sha. Nothing runs against a world.

A first-reply estimate. In real workflow mode the repair turn reads compiler diagnostics instead of QuickJS errors, so
outcomes after a repair can differ in either direction. Counted per item in the keep rule's units (one eval row, slice
rows out; unseen = round(pass_rate * 4)):
  (a) valid program refused: the first reply ran in code mode and passed all 4 unseen runs, and workflow mode refuses it
      (also reported with the report's `solved`, the shown instance's own run);
  (b) the complement of (a): first replies that did not pass all 4 unseen runs in code mode, and of those the ones
      workflow mode refuses before any effect; of those, the ones code mode ran, and the ones where code mode left damage (q4_damage.classify_run: a wrong or partial write on a
      failed unseen run), which workflow mode prevents;
  (c) items whose first-reply unseen count must differ: workflow mode refuses a script that passed at least one unseen
      run in code mode (code mode ahead), and items where it may differ: code mode could not run a reply that workflow
      mode compiles (unknown without a run). c_must_differ_on_write_runs keeps the items where code mode passed at least
      one unseen run that expects a write; the rest passed only no-write instances (doing nothing passes there).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WORK / "halo_env"), str(WORK / "worlds"), str(WORK / "bridge")]

K = 4
CAUSES = (  # report labels only: the diagnostic text decides nothing
    ("reads a field the value lacks", "This value has no field"),
    ("non-literal question", "must be a literal"),
    ("effect inside a helper function", "inside a helper function"),
    ("effect not awaited where made", "must be awaited where it is made"),
    ("async callback outside Promise.all(map)", "An async function can only be"),
    ("does not parse", "does not parse"),
    ("undefined name", "is not defined"),
)


def cause(check: dict) -> str:
    errs = " | ".join(check.get("errors") or [])
    if check["stage"] == "unparseable" and not errs:
        return "no script in the reply"
    return next((label for label, needle in CAUSES if needle in errs), "other: " + errs[:80])


def replies(row: dict) -> list[str]:
    return [m["content"] for m in row["messages"] if m["role"] == "assistant"]


def wf_check(core, reply: str, rec: dict) -> dict:
    res = core.check(reply, {"family_id": rec["family_id"], "prompt_seed": rec["prompt_seed"]})
    out = {"stage": res["stage"], "dry_run": res.get("dry_run")}
    if res["stage"] != "ran":
        out["errors"] = list(res.get("errors") or [])[:6]
        if res.get("compiler_fault"):
            out["compiler_fault"] = True
    return out


def load_q4_damage():
    spec = importlib.util.spec_from_file_location("q4_damage", WORK / "results" / "q4" / "q4_damage.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def code_damage(q4, rec: dict) -> dict:
    """q4_damage.classify_run over the stored unseen runs. Code mode repairs only an unrunnable reply, so when the
    first reply ran, these are its runs."""
    runs = [q4.classify_run(rec["family_id"], r["seed"], r.get("tests") or []) for r in rec.get("runs") or []
            if r.get("role") == "unseen"]
    return {"wrote": any(c["wrote"] for c in runs), "damage": any(c["damage"] for c in runs)}


def expects_writes(run: dict) -> bool:
    return any(t["name"].startswith(("state.insert.", "state.update.")) for t in run.get("tests") or [])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="path without suffix; writes .json")
    ap.add_argument("inputs", nargs="+", help="<split label>=<codemode trajectories.jsonl>")
    args = ap.parse_args(argv)

    from halo_env.compile_core import CompileCore  # noqa: PLC0415

    core = CompileCore(worlds="halo_worlds", runner="agentrun_bridge:Runner", format="js", k_unseen=4)
    core.require_compiler()
    vendor = WORK / "bridge" / "agentrun_bridge" / "vendor"
    host = {"commit": json.loads((vendor / "SOURCE.json").read_text())["commit"],
            "sha256": hashlib.sha256((vendor / "bin" / "agentrun-host.mjs").read_bytes()).hexdigest()}

    q4 = load_q4_damage()
    episodes = []
    cache: dict[tuple[str, int, str], dict] = {}
    for spec in args.inputs:
        label, path = spec.split("=", 1)
        lines = Path(path).read_text().splitlines()
        meta = json.loads(lines[0])["meta"]
        report = {e["id"]: e for e in json.loads(Path(path.replace(".trajectories.jsonl", ".json")).read_text())["episodes"]}
        for line in lines[1:]:
            row = json.loads(line)
            rec = row["record"]
            checks = []
            for i, reply in enumerate(replies(row)):
                key = (rec["family_id"], rec["prompt_seed"], hashlib.sha256(reply.encode()).hexdigest())
                if key not in cache:
                    cache[key] = wf_check(core, reply, rec)
                checks.append({"reply": i, **cache[key]})
            first = rec.get("first_reply") or {}
            ep = report[row["id"]]
            ran = first.get("stage") == "ran"
            dmg = code_damage(q4, rec) if ran else {"wrote": False, "damage": False}
            episodes.append({
                "split": label, "sampling_seed": meta.get("sampling_seed"), "id": row["id"], "family": rec["family_id"],
                "main": ep.get("slice") is None, "ambiguous": bool(rec.get("ambiguous")), "judged": bool(rec.get("judged")),
                "cm_first_stage": first.get("stage"), "cm_first_solved": bool(first.get("solved")),
                "cm_first_unseen": round((first.get("pass_rate") or 0.0) * K) if ran else 0,
                "cm_first_unseen_writes": sum(1 for r in rec.get("runs") or [] if ran and r.get("role") == "unseen"
                                              and r.get("passed") and expects_writes(r)),
                "cm_final_unseen": round(((ep.get("compile") or {}).get("pass_rate") or 0.0) * K),
                "cm_repairs": rec.get("repair_turns") or 0,
                "cm_first_wrote": dmg["wrote"], "cm_first_damage": dmg["damage"],
                "wf": checks})
        print(f"{label}: {sum(e['split'] == label for e in episodes)} episodes", file=sys.stderr)

    for e in episodes:
        e["wf_first_stage"] = e["wf"][0]["stage"] if e["wf"] else "unparseable"
        e["wf_first_cause"] = cause(e["wf"][0]) if e["wf"] and e["wf_first_stage"] != "ran" else None
        refused = e["wf_first_stage"] != "ran"
        e["a_valid_refused"] = refused and e["cm_first_unseen"] == K
        e["a_solved_refused"] = refused and e["cm_first_solved"]
        e["b_refused"] = refused and e["cm_first_unseen"] < K
        e["b_refused_codemode_ran"] = e["b_refused"] and e["cm_first_stage"] == "ran"
        e["b_damage_prevented"] = e["b_refused"] and e["cm_first_damage"]
        e["b_solved_ref_refused"] = refused and not e["cm_first_solved"]
        e["repair_compiled"] = e["wf"][-1]["stage"] == "ran" if len(e["wf"]) > 1 else None
        e["c_must_differ"] = refused and e["cm_first_unseen"] > 0
        e["c_must_differ_writes"] = refused and e["cm_first_unseen_writes"] > 0
        e["c_may_differ"] = e["cm_first_stage"] != "ran" and not refused

    def tally(eps):
        return {"items": len(eps), "cm_first_ran": sum(e["cm_first_stage"] == "ran" for e in eps),
                "cm_first_all_unseen": sum(e["cm_first_unseen"] == K for e in eps),
                "cm_first_solved": sum(e["cm_first_solved"] for e in eps),
                "wf_first_compiled": sum(e["wf_first_stage"] == "ran" for e in eps),
                "a_valid_refused": sum(e["a_valid_refused"] for e in eps),
                "a_solved_refused": sum(e["a_solved_refused"] for e in eps),
                "cm_first_fail": sum(e["cm_first_unseen"] < K for e in eps),
                "cm_first_fail_damage": sum(e["cm_first_damage"] for e in eps),
                "ref_cm_first_not_solved": sum(not e["cm_first_solved"] for e in eps),
                "ref_not_solved_refused": sum(e["b_solved_ref_refused"] for e in eps),
                "b_fail_refused_before_effects": sum(e["b_refused"] for e in eps),
                "b_of_which_codemode_ran": sum(e["b_refused_codemode_ran"] for e in eps),
                "b_damage_prevented": sum(e["b_damage_prevented"] for e in eps),
                "c_must_differ_items": sum(e["c_must_differ"] for e in eps),
                "c_unseen_runs_lost": sum(e["cm_first_unseen"] for e in eps if e["c_must_differ"]),
                "c_must_differ_on_write_runs": sum(e["c_must_differ_writes"] for e in eps),
                "c_may_differ_items": sum(e["c_may_differ"] for e in eps),
                "repair_replies": sum(e["repair_compiled"] is not None for e in eps),
                "repair_replies_compiled": sum(e["repair_compiled"] is True for e in eps),
                "cm_final_unseen_gt0_on_refused_repair": sum(e["repair_compiled"] is False and e["cm_final_unseen"] > 0 for e in eps),
                "cm_final_all_unseen_on_refused_repair": sum(e["repair_compiled"] is False and e["cm_final_unseen"] == K for e in eps),
                "compiler_faults": sum(any(c.get("compiler_fault") for c in e["wf"]) for e in eps)}

    main_eps = [e for e in episodes if e["main"]]
    by_seed = collections.defaultdict(list)
    for e in main_eps:
        by_seed[e["split"]].append(e)
    dev_families = collections.defaultdict(list)
    for e in main_eps:
        if e["split"].startswith("dev400"):
            dev_families[(e["split"], e["family"])].append(e)
    causes = collections.Counter((e["wf_first_cause"], "a" if e["a_valid_refused"] else "c" if e["c_must_differ"] else "b")
                                 for e in main_eps if e["wf_first_stage"] != "ran" and (e["c_must_differ"] or e["b_refused"]))
    record = {
        "what": __doc__.split("\n\n")[0],
        "caveat": "First-reply estimate. In real workflow mode the repair turn sees compiler diagnostics instead of QuickJS "
                  "errors, so after-repair outcomes can differ. A script that compiles is assumed to score the same in both "
                  "executors (gold scripts agree 100% across them); nothing here runs a workflow.",
        "path": "halo_env.compile_core.CompileCore(format=js).check: js_surface.extract_script, Runner.compile, "
                "attach_result_schemas, Runner.validate, advisory dry run",
        "units": {"item": "one (family, prompt seed) row of one eval, slice rows out (curated 120, dev block 400 80), as "
                          "evalspec.cells counts it", "unseen": f"round(pass_rate * {K}), the keep rule's per-item count",
                  "valid program": f"the first reply ran in code mode and passed all {K} unseen runs",
                  "solved": "the report's first_reply.solved: the target run (the shown instance) passed (compile_core.metrics "
                            "with run_target); kept as a reference column"},
        "host": host, "inputs": args.inputs,
        "by_eval": {k: tally(v) for k, v in sorted(by_seed.items())},
        "dev_by_family": {f"{s}|{f}": tally(v) for (s, f), v in sorted(dev_families.items())},
        "refusal_causes": [{"cause": c, "bucket": b, "items": n} for (c, b), n in causes.most_common()],
        "episodes": episodes,
    }
    Path(args.out + ".json").write_text(json.dumps(record, indent=1) + "\n")
    for k, v in record["by_eval"].items():
        print(k, json.dumps(v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
