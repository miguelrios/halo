#!/usr/bin/env python3
"""Deterministic builder for JEV-3c (JEV-3b exact 72-step bundle + 36 dual-executor-verified pure-plumbing JS rows).

Why JEV-3c:
  JEV-1 v2 s42 gained +3.0/120 on workflow judged (peak 102/120) and +28pp pick none-recall,
  but dropped -13.7/180 on code-mode plumbing and -5.3/180 on workflow plumbing.
  Audit of DOSE3-v2 + J1 showed 0/102 pure-plumbing JS retention scripts (100% call models.classify).

What JEV-3c changes relative to JEV-3b (single-variable causal ablation):
  - IDENTICAL 594 judge items (300 BA4 + 114 pick + 100 noul + 80 score) -> EXACTLY 72 steps at ips=16, epochs=2.
  - IDENTICAL 303 base retention rows (201 DOSE3-v2 replay + 76 bmin-self-gated + 26 J1).
  - ADDS 36 deterministic, teacher-free, clean split=='train' pure-plumbing (qs==0) JS scripts from
    halo_worlds.compose (6 distinct templates x 6 apps: claims, fleet, grants, library, rentals, repairs).
  - EVERY added script is live-verified on BOTH executors:
      1) QuickJS codemode executor (halo_env.codemode_mode.run_script -> inst.check.passed == True on 3 train seeds)
      2) Workflow JS-to-DSL executor (CliCompileRunner.compile ok == True + backends.run_on_instance passed == True)
  - Verified clean_rows.BankText refused == 0, clean_rows.py --sft refused == 0, clean_rows.py --brier refused == 0,
    zero teacher / 1017 / heldout / eval / fenced paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

WT = Path(__file__).resolve().parents[2]
for _sub in ("", "modal_launch", "worlds", "bridge", "halo_env", "recipe"):
    _p = str(WT / _sub) if _sub else str(WT)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import brier_preflight as bp  # noqa: E402
import brier_train as btr  # noqa: E402
from halo_env import backends, codemode_mode, js_surface  # noqa: E402
from halo_env.cli_compiler import CliCompileRunner  # noqa: E402
from halo_env.prompt import TaskSpec, ToolSpec  # noqa: E402
from halo_worlds import compose  # noqa: E402
from recipe.jev_track import splits as jev_splits  # noqa: E402
from recipe.jev_track.prompts import make_sft_row  # noqa: E402

DEFAULT_CLI = os.environ.get("HALO_COMPILER_CLI", "")  # the AgentRun compiler CLI at 842ec2db70 (dist/cli.mjs)
DEFAULT_NODE = os.environ.get("HALO_NODE", "")  # Node 24.22.3


def _tool_specs(tools) -> tuple[ToolSpec, ...]:
    return tuple(
        ToolSpec(
            name=t.name,
            description=getattr(t, "description", "") or "",
            parameters=t.parameters,
            returns=getattr(t, "returns", None),
            effect=getattr(t, "effect", "write"),
        )
        for t in tools
    )


def _compile_tools_from_specs(tools: tuple[ToolSpec, ...]) -> list[dict[str, Any]]:
    return [
        {
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters,
            "returns": t.returns,
            "effect": "write" if t.effect != "read" else "read",
            "handover": False,
        }
        for t in tools
    ]


def build_pure_plumbing_js_rows(
    per_app: int = 6,
    *,
    prompt_seed_base: int = 101,
    verify_seeds: tuple[int, ...] = (101, 102, 103),
    cli: str = DEFAULT_CLI,
    node: str = DEFAULT_NODE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    os.environ["HALO_NODE"] = node
    os.environ["HALO_COMPILER_CLI"] = cli
    os.environ["HALO_COMPILER_NODE"] = node

    # Collect pure-plumbing split=='train' composed families grouped by (app, template)
    by_app_tpl: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
    for fam in compose.families():
        if getattr(fam, "split", None) != "train":
            continue
        if getattr(fam, "questions", None):
            continue
        tpl = fam.id.split("__", 1)[0]
        by_app_tpl[fam.app][tpl].append(fam)

    selected: list[Any] = []
    for app in sorted(by_app_tpl.keys()):
        tpls = sorted(by_app_tpl[app].keys())
        assert len(tpls) >= per_app, f"app {app} has only {len(tpls)} plumbing templates < {per_app}"
        # Evenly spread across templates for maximum structural diversity
        step = len(tpls) / per_app
        picked_tpls = [tpls[int(i * step)] for i in range(per_app)]
        for tpl in picked_tpls:
            cand = sorted(by_app_tpl[app][tpl], key=lambda f: f.id)[0]
            selected.append(cand)

    rows: list[dict[str, Any]] = []
    stats = {"apps": defaultdict(int), "wf_verified": 0, "codemode_verified": 0, "families": []}

    with CliCompileRunner() as runner:
        for idx, fam in enumerate(selected):
            assert fam.split == "train", f"non-train family: {fam.id}"
            assert not (getattr(fam, "questions", None) or []), f"non-plumbing family: {fam.id}"
            script = fam.script().strip() + "\n"
            assert "models.classify" not in script, f"plumbing script contains classify: {fam.id}"

            tools = _tool_specs(fam.tools)
            ctools = _compile_tools_from_specs(tools)
            comp = runner.compile(script, ctools)
            assert comp["ok"] is True, f"{fam.id} workflow compile failed: {comp}"
            wf = backends.attach_result_schemas(comp["workflow"], {t.name: t.returns for t in tools})

            # Dual-executor verification across 3 clean train seeds!
            for sd in verify_seeds:
                # 1. Workflow executor
                wf_res = backends.run_on_instance(
                    runner, wf, fam, sd, role="train_verify", run_node=lambda _: {}, run_judge=lambda _: {}
                )
                assert wf_res.passed is True, f"{fam.id} seed {sd} workflow failed: {wf_res}"
                stats["wf_verified"] += 1

                # 2. QuickJS codemode executor
                inst = fam.sample(sd)
                w = inst.fresh_world()
                cm = codemode_mode.run_script(
                    script, inst.inputs, w, [t.name for t in fam.tools], run_judge=lambda _: {}
                )
                assert cm.get("status") == "complete", f"{fam.id} seed {sd} codemode failed: {cm}"
                chk = inst.check(w, cm.get("output"))
                assert chk.passed is True, f"{fam.id} seed {sd} codemode check failed: {chk}"
                stats["codemode_verified"] += 1

            prompt_seed = prompt_seed_base + idx
            inst_p = fam.sample(prompt_seed)
            task = TaskSpec(
                family_id=fam.id,
                request=fam.task,
                inputs=inst_p.inputs,
                input_schema=fam.input_schema,
                output_schema=fam.output_schema,
                tools=tools,
                app=fam.app,
            )
            row = make_sft_row(
                f"jev/jev3c/plumbing-dual-js/{fam.id}/s{prompt_seed}",
                js_surface.JS_SYSTEM_PROMPT,
                js_surface.render_js_user_prompt(task),
                script,
                {
                    "track": "JEV-3c",
                    "surface": "js-v3-dual-codemode-workflow",
                    "family_id": fam.id,
                    "app": fam.app,
                    "prompt_seed": prompt_seed,
                    "verify_seeds": list(verify_seeds),
                    "plumbing_only": True,
                },
            )
            rows.append(row)
            stats["apps"][fam.app] += 1
            stats["families"].append(fam.id)

    stats["apps"] = dict(stats["apps"])
    stats["rows"] = len(rows)
    return rows, stats


def build_jev3c_bundle(
    jev3b_rows: Path,
    clean_rows_script: Path,
    out_path: Path,
    plumbing_sft_out: Path,
    *,
    per_app: int = 6,
    cli: str = DEFAULT_CLI,
    node: str = DEFAULT_NODE,
) -> dict[str, Any]:
    jev_splits.require_clean_bank("jev3c:build")

    raw_3b = [json.loads(ln) for ln in jev3b_rows.read_text(encoding="utf-8").splitlines() if ln.strip()]
    items_3b = [r for r in raw_3b if r.get("kind") != "retention"]
    ret_3b = [r for r in raw_3b if r.get("kind") == "retention"]
    assert len(items_3b) == 594, f"expected 594 judge items from JEV-3b, got {len(items_3b)}"
    assert len(ret_3b) == 303, f"expected 303 base retention rows from JEV-3b, got {len(ret_3b)}"

    plumbing_sft, p_stats = build_pure_plumbing_js_rows(per_app=per_app, cli=cli, node=node)
    plumbing_sft_out.parent.mkdir(parents=True, exist_ok=True)
    plumbing_sft_out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in plumbing_sft), encoding="utf-8"
    )
    plumbing_sft_sha = hashlib.sha256(plumbing_sft_out.read_bytes()).hexdigest()

    # Fail-closed clean_rows.py check --sft on the new plumbing JS rows
    cp_sft = subprocess.run(
        [sys.executable, "-B", str(clean_rows_script), "check", "--sft", str(plumbing_sft_out)],
        capture_output=True,
        text=True,
    )
    rep_sft = json.loads(cp_sft.stdout.strip()) if cp_sft.stdout.strip() else {}
    assert cp_sft.returncode == 0 and (rep_sft.get("sft") or {}).get("refused") == 0, (
        f"plumbing clean_rows --sft failed: rc={cp_sft.returncode} {rep_sft} {cp_sft.stderr}"
    )

    plumbing_ret = [{"kind": "retention", "id": r["id"], "messages": r["messages"]} for r in plumbing_sft]
    bt_check = jev_splits.clean_rows_banktext_check(plumbing_ret)
    assert bt_check["refused"] == 0, f"plumbing BankText refused: {bt_check}"

    combined_ret = list(ret_3b) + plumbing_ret
    assert len(combined_ret) == 303 + len(plumbing_ret)
    assert len({r["id"] for r in combined_ret}) == len(combined_ret), "duplicate retention ids!"

    probs = bp.item_problems(items_3b, allow_fixed_labels=True)
    assert not probs, f"item_problems: {probs[:5]}"

    trained, held = btr.split_holdout(items_3b)
    step_counts = {}
    for sd in (42, 43, 44):
        cfg = btr.cfg_for(
            trained,
            combined_ret,
            loss_over={"w_kl": 4.0, "w_rot": 0.25, "w_ret": 0.5, "allow_fixed_labels": True},
            learning_rate=6e-5,
            epochs=2,
            items_per_step=16,
            seed=sd,
        )
        plan = btr.schedule([it["id"] for it in trained], [r["id"] for r in combined_ret], cfg)
        step_counts[f"s{sd}"] = len(plan)
        assert len(plan) == 72, f"seed {sd}: expected EXACTLY 72 steps, got {len(plan)}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (items_3b + combined_ret)) + "\n",
        encoding="utf-8",
    )
    bundle_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()

    # Fail-closed clean_rows.py check --brier on the ENTIRE JEV-3c bundle:
    # Only the 114 J3 pick(allowNone) rows are non-generator question schemas; ZERO untrainable bank text / retention refusals allowed!
    cp_br = subprocess.run(
        [sys.executable, "-B", str(clean_rows_script), "check", "--brier", str(out_path)],
        capture_output=True,
        text=True,
    )
    rep_br = json.loads(cp_br.stdout.strip()) if cp_br.stdout.strip() else {}
    br_info = rep_br.get("brier") or {}
    br_reasons = br_info.get("by_reason") or {}
    unexpected_reasons = {k: v for k, v in br_reasons.items() if k != "question not the generator's"}
    assert not unexpected_reasons and br_info.get("rows") == len(items_3b) + len(combined_ret), (
        f"JEV-3c bundle clean_rows --brier unexpected refusals: {rep_br} {cp_br.stderr}"
    )
    assert br_reasons.get("question not the generator's", 0) == 114, (
        f"expected exactly 114 pick(allowNone) non-generator schema items, got {br_reasons}"
    )
    # Assert strict disjointness (family_id, app, prompt_seed, unseen_seeds, user_prompt_sha256)
    # against BOTH non-train halo_worlds families AND spec.json's published heldout_wf / heldout banks
    # (reading only halo_env/cards/eval-q3b/spec.json — zero fenced paths touched!).
    import halo_worlds  # noqa: E402
    from halo_env import eval_command as ec  # noqa: E402

    non_train = [f for f in halo_worlds.families() if getattr(f, "split", None) != "train"]
    non_train_ids = {f.id for f in non_train}
    non_train_apps = {f.app for f in non_train}
    plumb_ids = set(p_stats["families"])
    plumb_apps = set(p_stats["apps"].keys())
    assert plumb_ids.isdisjoint(non_train_ids), f"family_id overlap: {plumb_ids & non_train_ids}"
    assert plumb_apps.isdisjoint(non_train_apps), f"app overlap: {plumb_apps & non_train_apps}"

    spec = ec.load_spec()
    eval_fams: set[str] = set()
    eval_seeds: set[int] = set()
    eval_prompt_shas: set[str] = set()
    for ev_name in ("heldout_wf", "heldout"):
        for it in spec["evals"][ev_name]["items"]:
            eval_fams.add(str(it["family_id"]))
            eval_seeds.add(int(it["prompt_seed"]))
            for us in it.get("unseen_seeds") or []:
                eval_seeds.add(int(us))
            if it.get("user_prompt_sha256"):
                eval_prompt_shas.add(str(it["user_prompt_sha256"]))

    used_seeds = {int(r["meta"]["prompt_seed"]) for r in plumbing_sft} | {
        int(s) for r in plumbing_sft for s in r["meta"]["verify_seeds"]
    }
    plumb_prompt_shas = {
        hashlib.sha256(r["messages"][1]["content"].encode("utf-8")).hexdigest() for r in plumbing_sft
    }
    final_seeds = set(backends.FINAL_PROMPT_SEEDS) | set(backends.FINAL_UNSEEN_SEEDS)
    assert plumb_ids.isdisjoint(eval_fams), f"eval family overlap: {plumb_ids & eval_fams}"
    assert used_seeds.isdisjoint(eval_seeds), f"eval seed overlap: {used_seeds & eval_seeds}"
    assert used_seeds.isdisjoint(final_seeds), f"FINAL seed overlap: {used_seeds & final_seeds}"
    assert plumb_prompt_shas.isdisjoint(eval_prompt_shas), "eval user_prompt_sha256 overlap!"
    disjoint_proof = {
        "spec_path": str(ec.SPEC),
        "eval_banks_checked": ["heldout_wf", "heldout"],
        "eval_families_count": len(eval_fams),
        "eval_seeds_count": len(eval_seeds),
        "plumbing_families_count": len(plumb_ids),
        "plumbing_seeds_min_max": [min(used_seeds), max(used_seeds)],
        "family_id_overlap": 0,
        "app_overlap": 0,
        "seed_overlap": 0,
        "user_prompt_sha256_overlap": 0,
    }

    summary = {
        "arm": "JEV-3c",
        "out": str(out_path),
        "sha256": bundle_sha,
        "plumbing_sft_out": str(plumbing_sft_out),
        "plumbing_sft_sha256": plumbing_sft_sha,
        "base_jev3b_sha256": hashlib.sha256(jev3b_rows.read_bytes()).hexdigest(),
        "items_total": len(items_3b),
        "trained_items": len(trained),
        "holdout_items": len(held),
        "retention_total": len(combined_ret),
        "retention_breakdown": {
            "dose3_v2_replay": 201,
            "dose3_v2_bmin_judged_js": 76,
            "j1_judged_js": 26,
            "jev3c_dual_verified_plumbing_js": len(plumbing_ret),
        },
        "plumbing_stats": p_stats,
        "step_counts_ips16_ep2": step_counts,
        "clean_rows_sft": rep_sft["sft"],
        "clean_rows_brier": rep_br["brier"],
        "banktext_check": bt_check,
        "disjointness_proof": disjoint_proof,
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Build JEV-3c bundle (JEV-3b + 36 dual-executor-verified plumbing JS rows).")
    ap.add_argument("--jev3b-rows", type=Path, required=True)
    ap.add_argument("--clean-rows-script", type=Path, required=True)
    ap.add_argument("--plumbing-sft-out", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-app", type=int, default=6)
    ap.add_argument("--cli", default=DEFAULT_CLI)
    ap.add_argument("--node", default=DEFAULT_NODE)
    args = ap.parse_args()
    summary = build_jev3c_bundle(
        args.jev3b_rows,
        args.clean_rows_script,
        args.out,
        args.plumbing_sft_out,
        per_app=args.per_app,
        cli=args.cli,
        node=args.node,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
