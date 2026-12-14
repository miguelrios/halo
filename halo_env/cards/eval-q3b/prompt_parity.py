"""Prompt parity between the two executors of one script (HILLCLIMB.md 4ffe494: workflow mode decides, code mode is
the comparison arm). For each code-mode eval in spec.json (curated, heldout, dev), render what the model reads under
``--mode codemode`` and under ``--mode emit --format js`` on the same argv and items: the system prompt, every user
prompt, the length and empty nudges, and the repair turn's header and footer. Any difference is printed as a unified
diff. What the two executors do differently after the reply (who checks the script, which errors the repair turn
lists) is stated in ``EXECUTOR_DIFFERENCES``, each with the check that pins it.

    PYTHONPATH=halo_env:worlds:bridge python halo_env/cards/eval-q3b/prompt_parity.py [--write]

Offline: no model request. ``--write`` stores results/eval-q3b/prompt-parity.{json,txt}."""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2]
SPEC = HERE / "spec.json"
OUT = WORK / "results" / "eval-q3b" / "prompt-parity"
OFFLINE = ["--base_url", "http://offline.invalid/v1"]


def workflow_argv(argv: list[str]) -> list[str]:
    """evalspec.workflow_argv: the code-mode argv with only the mode (and the tag) swapped."""
    sys.path.insert(0, str(HERE))
    from evalspec import workflow_argv as swap

    return swap(argv)


def ids_sha256(ids) -> str:
    """evalspec.ids_sha256: sha256 of the sorted item ids joined by newlines, as spec.json's ``ids_sha256``."""
    sys.path.insert(0, str(HERE))
    from evalspec import ids_sha256 as ids_hash

    return ids_hash(ids)


def _rows(a, worlds) -> list[dict]:
    """The eval's rows, as both executors draw them (the format only for emit)."""
    from halo_env import dataset

    return dataset.eval_rows_for(a, worlds, mode="compile", format=a.format if a.mode == "emit" else None)[0]


def item_ids(argv: list[str]) -> list[str]:
    """The item ids the eval ``argv`` names, in row order, without a compiler, a core or a model: what a launch gate
    checks against spec.json's ``n_items`` and ``ids_sha256`` before serving."""
    from halo_env import backends
    from halo_env.eval import parse_args

    a = parse_args(OFFLINE + argv)
    return [r["id"] for r in _rows(a, backends.load_worlds(a.worlds))]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def render(argv: list[str]) -> dict:
    """What the model reads for each item of the eval ``argv`` names, under that argv's mode."""
    from halo_env import backends, codemode_mode, js_surface, lite_eval
    from halo_env.eval import parse_args

    a = parse_args(OFFLINE + argv)
    worlds = backends.load_worlds(a.worlds)
    js = a.mode == "emit"
    rows = _rows(a, worlds)
    if js:
        core = lite_eval.build_core(a, 0)
        core.require_compiler()
        user = {r["id"]: r["prompt"] for r in rows}  # lite.compile_episode sends row["prompt"]
        header, footer = core.format.repair_header, core.format.repair_footer
        extra = {"compiler": lite_eval.compiler_meta(core)}
    else:
        core = codemode_mode.CodemodeCore(worlds=a.worlds, run_judge=None, run_node=None, k_unseen=a.k_unseen)
        user = {r["id"]: core.user_prompt(r) for r in rows}  # codemode_episode swaps the prompt for this
        header, footer = js_surface.REPAIR_HEADER, js_surface.REPAIR_FOOTER
        extra = {}
    systems = set()
    for r in rows:
        _rec, examples = core.new_record(r["family_id"], r["prompt_seed"], r.get("unseen_seeds"))
        systems.add(core.system_prompt(examples))
    if len(systems) != 1:
        raise SystemExit(f"{a.mode}: {len(systems)} different system prompts over one eval")
    return {"mode": a.mode, "format": a.format, "prompt_version": lite_eval.run_prompt_version(a), "ids": [r["id"] for r in rows],
            "system": systems.pop(), "user": user, "length_nudge": core.LENGTH_NUDGE, "empty_nudge": core.EMPTY_NUDGE,
            "repair_header": header, "repair_footer": footer, **extra}  # fmt: skip


EXECUTOR_DIFFERENCES = [  # the first two are the same in both arms, pinned here; the rest differ by design
    {"what": "same in both: the reply is read by the same extractor",
     "check": "js_format.compile_reply and CodemodeCore.check both call js_surface.extract_script (checked in the source)"},
    {"what": "same in both: the turn loop and sampling, lite.compile_episode with per-request seeds "
             "request_seed(sampling_seed, item id, call index)",
     "check": "codemode_episode calls lite.compile_episode; lite_eval runs emit through it too"},
    {"what": "who accepts the script: code mode checks it with the QuickJS checker and runs it as JavaScript; workflow "
             "mode compiles it to a workflow (the AgentRun dialect) and runs that on the interpreter",
     "check": "executor, by design: a script outside the dialect is invalid in workflow mode only"},
    {"what": "the repair turn's error lines: code mode lists the QuickJS checker's errors, workflow mode the compiler's "
             "diagnostics (line:col: reason, plus the rewrite when given); same header, footer and cap (8)",
     "check": "executor, by design: the same render_repair_feedback with the same header and footer"},
    {"what": "a compiled workflow the validator refuses is a host failure (no signal) in workflow mode; code mode has no "
             "such stage",
     "check": "an invalid episode: check_eval refuses an eval with any, so a compiler fault blocks the read"},
    {"what": "same in both: which stages get a repair turn, unparseable and invalid",
     "check": "CompileCore.wants_repair and PythonCore.wants_repair"},
]


def compare(spec: dict) -> dict:
    from halo_env import codemode_mode, js_format, js_surface

    import inspect

    same_extractor = ("js_surface.extract_script(reply)" in inspect.getsource(js_format.compile_reply)
                      and "js_surface.extract_script(action)" in inspect.getsource(codemode_mode.CodemodeCore.check))  # fmt: skip
    report: dict = {"same_extractor": same_extractor, "executor_differences": EXECUTOR_DIFFERENCES, "evals": {}}
    for name in ("curated", "heldout", "dev"):
        cm_argv = spec["evals"][name]["argv"]
        wf_argv = workflow_argv(cm_argv)
        cm, wf = render(cm_argv), render(wf_argv)
        diffs = []
        for key in ("system", "length_nudge", "empty_nudge", "repair_header", "repair_footer", "prompt_version"):
            if cm[key] != wf[key]:
                diffs.append("".join(difflib.unified_diff(str(cm[key]).splitlines(True), str(wf[key]).splitlines(True),
                                                          f"codemode {key}", f"emit-js {key}")))  # fmt: skip
        user_same = 0
        for rid in cm["ids"]:
            if cm["user"][rid] == wf["user"].get(rid):
                user_same += 1
            else:
                diffs.append("".join(difflib.unified_diff(cm["user"][rid].splitlines(True), wf["user"].get(rid, "").splitlines(True),
                                                          f"codemode user {rid}", f"emit-js user {rid}")))  # fmt: skip
        report["evals"][name] = {
            "codemode_argv": cm_argv, "workflow_argv": wf_argv, "items": len(cm["ids"]), "ids_equal": cm["ids"] == wf["ids"],
            "system_sha256": {"codemode": _sha(cm["system"]), "emit_js": _sha(wf["system"])},
            "user_prompts_equal": f"{user_same}/{len(cm['ids'])}",
            "user_prompts_sha256": {"codemode": _sha(json.dumps(cm["user"], sort_keys=True)),
                                    "emit_js": _sha(json.dumps(wf["user"], sort_keys=True))},
            "prompt_version": {"codemode": cm["prompt_version"], "emit_js": wf["prompt_version"]},
            "compiler": wf["compiler"], "diff": "\n".join(diffs),
        }  # fmt: skip
    report["identical"] = same_extractor and all(e["ids_equal"] and not e["diff"] for e in report["evals"].values())
    return report


def text(report: dict) -> str:
    lines = [f"prompt parity, --mode codemode vs --mode emit --format js: {'IDENTICAL' if report['identical'] else 'DIFFERENT'}"]
    for name, e in report["evals"].items():
        lines.append(f"{name}: {e['items']} items, ids {'equal' if e['ids_equal'] else 'DIFFER'}, system "
                     f"{'equal' if len(set(e['system_sha256'].values())) == 1 else 'DIFFERS'} ({e['system_sha256']['codemode'][:12]}), "
                     f"user prompts equal {e['user_prompts_equal']}, prompt_version {e['prompt_version']}, compiler "
                     f"{e['compiler'].get('via')} {e['compiler'].get('commit', '')[:10]} sha256 {e['compiler'].get('sha256', '')[:12]}")  # fmt: skip
        if e["diff"]:
            lines.append(e["diff"])
    lines.append(f"same extractor: {report['same_extractor']}")
    lines.append("where the executors differ (after the reply):")
    lines += [f"- {d['what']} [{d['check']}]" for d in report["executor_differences"]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--write", action="store_true")
    args = p.parse_args(argv)
    report = compare(json.loads(SPEC.read_text()))
    out = text(report)
    print(out, end="")
    if args.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        Path(f"{OUT}.json").write_text(json.dumps(report, indent=1) + "\n")
        Path(f"{OUT}.txt").write_text(out)
    return 0 if report["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
