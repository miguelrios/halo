from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DOSE3_WT = HERE
sys.path[:0] = [str(HERE / "worlds"), str(HERE / "recipe"), str(ROOT / "halo_env"), str(ROOT / "bridge")]
os.environ["HALO_TEXT_BANK"] = "qwen38"
os.environ["HALO_COMPILER_CLI"] = str(HERE / "842ec2db70/dist/cli.mjs")
from agentrun_bridge import find_node
os.environ["HALO_COMPILER_NODE"] = os.environ.get("AGENTRUN_NODE") or find_node()
os.environ["HALO_NODE"] = os.environ["HALO_COMPILER_NODE"]
RESERVED_EVAL_SEEDS = {703, 778, 786, 826}
BUILDER_COMMIT = "40aff9a3f45da37b6cdc5a4cbcde8b19fa7abc7d"

import filter_write_rows as fwr  # noqa: E402
import halo_worlds  # noqa: E402
import runtime_options as rtopts  # noqa: E402
from halo_env import backends, codemode_mode, equivalence, js_format  # noqa: E402
from halo_env.cli_compiler import CliCompileRunner  # noqa: E402
from halo_worlds import compose  # noqa: E402

RUN_LIMITS = {"max_steps": 80, "max_effect_calls": 40, "max_model_calls": 20, "max_wall_ms": 15000}

_W_RUNNER = None
_W_FAMILIES = None
_W_RTOPTS_BY_APP = None
_W_FWR_BY_APP = None
_W_N_WF_SEEDS = 2


def _init_worker(n_wf_seeds: int = 2):
    global _W_RUNNER, _W_FAMILIES, _W_RTOPTS_BY_APP, _W_FWR_BY_APP, _W_N_WF_SEEDS
    _W_N_WF_SEEDS = n_wf_seeds
    _W_RUNNER = CliCompileRunner()
    _W_RUNNER.__enter__()
    fams = {}
    for f in halo_worlds.families():
        if getattr(f, "split", None) == "train":
            fams[f.id] = f
    for f in compose.families():
        if getattr(f, "split", None) == "train":
            fams[f.id] = f
    _W_FAMILIES = fams
    _W_RTOPTS_BY_APP = {t[0]: t for t in rtopts.TEMPLATES}
    _W_FWR_BY_APP = {t[0]: t for t in fwr.TEMPLATES}


def _strip_code(reply: str) -> str:
    s = (reply or "").strip()
    m = re.match(r"^```(?:javascript|js)?\s*\n(.*?)\n```\s*$", s, re.S)
    return m.group(1).strip() if m else s


def _build_strict_oracle(inst, fam):
    fqs = getattr(fam, "questions", None) or {}
    if not fqs:
        return (lambda _: {}), (lambda _: {"answers": {}, "model": "oracle", "calibrated": True})

    def _make_qmap(request_qs: dict) -> dict[str, str | None]:
        qmap: dict[str, str | None] = {}
        for qid, q in request_qs.items():
            key = equivalence.procedure_key(fam, qid)
            if key is not None:
                qmap[qid] = key
                continue
            qtype = q.get("type")
            if len(fqs) == 1:
                only_k, only_spec = next(iter(fqs.items()))
                want_t = getattr(only_spec, "type", None) or (only_spec.get("type") if isinstance(only_spec, dict) else None)
                if (want_t in ("bool", "noul") and qtype in ("bool", "noul")) or (want_t == qtype):
                    qmap[qid] = only_k
                    continue
            else:
                cands = []
                for k, sp in fqs.items():
                    wt = getattr(sp, "type", None) or (sp.get("type") if isinstance(sp, dict) else None)
                    if (wt in ("bool", "noul") and qtype in ("bool", "noul")) or (wt == qtype):
                        cands.append(k)
                if len(cands) == 1:
                    qmap[qid] = cands[0]
                    continue
            qmap[qid] = None
        return qmap

    def run_node(req: dict):
        rn, _ = equivalence.oracle_adapters(inst, fam, [])
        return rn(req)

    def run_judge(req: dict) -> dict:
        rqs = req.get("questions") or {}
        qmap = _make_qmap(rqs)
        if any(v is None for v in qmap.values()):
            raise KeyError(f"unmatched question ids: {list(rqs.keys())} vs {list(fqs.keys())}")
        asked: list[dict] = []
        _, rj = equivalence.oracle_adapters(inst, fam, asked, question_map=qmap)
        out = rj(req)
        if any(a.get("crossed") or a.get("off_labels") or a.get("unverifiable") for a in asked):
            raise ValueError(f"crossed/off-label question: {asked}")
        return out

    return run_node, run_judge


def _verify_one(item: dict) -> dict:
    bucket = item["bucket"]
    fam_id = item["family_id"]
    seed = int(item["seed"])
    if seed in RESERVED_EVAL_SEEDS:
        return {"ok": False, "gate": "reserved_eval_seed", "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}
    reply = item.get("content") or ""
    if item.get("error") or not reply.strip():
        return {"ok": False, "gate": "empty_or_err", "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}

    rc = item.get("reasoning_content")
    base_meta = {
        "bucket": bucket,
        "task_id": item["task_id"],
        "family_id": fam_id,
        "app": item["app"],
        "seed": seed,
        "sample_idx": item["sample_idx"],
        "sampling_seed": item.get("sampling_seed"),
        "effort": item.get("reasoning_effort"),
        "reasoning_effort": item.get("reasoning_effort"),
        "model_repo": "thinkingmachines/Inkling-2-Mini",
        "model_revision": "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
        "judge_path": "oracle",
        "reasoning_content": rc,
        "finish_reason": item.get("finish_reason"),
        "usage": item.get("usage"),
    }

    if bucket in ("core_plumbing", "core_judged", "compose_plumbing", "compose_judged"):
        fam = _W_FAMILIES.get(fam_id)
        if fam is None:
            return {"ok": False, "gate": "missing_fam", "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}
        att = js_format.compile_reply(reply, {"runner": _W_RUNNER, "family": fam})
        if att.get("stage") != "ran":
            err0 = (att.get("errors") or [att.get("stage")])[0]
            return {"ok": False, "gate": "gate1_compile", "reason": str(err0)[:140], "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}
        wf = att["workflow"]
        script = _strip_code(reply)
        tool_names = [t.name for t in fam.tools]

        wf_seeds = [seed + 1000 * i for i in range(_W_N_WF_SEEDS)]
        assert not (set(wf_seeds) & RESERVED_EVAL_SEEDS), f"reserved eval seed in wf_seeds: {wf_seeds}"
        for v_seed in wf_seeds:
            try:
                inst = fam.sample(v_seed)
                rn, rj = _build_strict_oracle(inst, fam)
                res = backends.run_on_instance(_W_RUNNER, wf, fam, v_seed, role="train_verify", run_node=rn, run_judge=rj, limits=RUN_LIMITS)
                if not res.passed:
                    return {"ok": False, "gate": f"gate2_wf_s{v_seed}", "reason": str(res.error or res.status)[:140], "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}
            except Exception as e:
                return {"ok": False, "gate": f"gate2_wf_exc_s{v_seed}", "reason": repr(e)[:140], "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}

        try:
            inst = fam.sample(seed)
            w = inst.fresh_world()
            rn, rj = _build_strict_oracle(inst, fam)
            cm = codemode_mode.run_script(script, dict(inst.inputs), w, tool_names, rj, run_node=rn, timeout_s=15.0)
            if cm.get("status") != "complete":
                return {"ok": False, "gate": "gate3_code_status", "reason": str(cm.get("error") or cm.get("status"))[:140], "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}
            chk = inst.check(w, cm.get("output"))
            if not chk.passed:
                return {"ok": False, "gate": "gate3_code_check", "reason": str(getattr(chk, "reasons", chk))[:140], "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}
        except Exception as e:
            return {"ok": False, "gate": "gate3_code_exc", "reason": repr(e)[:140], "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}

        return {"ok": True, **base_meta, "script": script, "reply": reply}

    elif bucket in ("runtime_options", "filter_write"):
        mod = rtopts if bucket == "runtime_options" else fwr
        tpl_map = _W_RTOPTS_BY_APP if bucket == "runtime_options" else _W_FWR_BY_APP
        tpl = tpl_map.get(item["app"])
        if tpl is None:
            return {"ok": False, "gate": "missing_tpl", "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}
        task0 = mod.task_of(tpl, seed)
        stub = SimpleNamespace(id=task0["family_id"], app=task0["app"], split="train", tools=list(task0["tools"]), questions={})
        att = js_format.compile_reply(reply, {"runner": _W_RUNNER, "family": stub})
        if att.get("stage") != "ran":
            err0 = (att.get("errors") or [att.get("stage")])[0]
            return {"ok": False, "gate": "gate1_compile", "reason": str(err0)[:140], "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}
        wf = att["workflow"]
        script = _strip_code(reply)
        names = [x.name for x in task0["tools"]]

        verify_seeds = [seed + i for i in range(max(2, min(4, _W_N_WF_SEEDS)))]
        assert not (set(verify_seeds) & RESERVED_EVAL_SEEDS), f"reserved eval seed in verify_seeds: {verify_seeds}"
        for v_seed in verify_seeds:
            try:
                tk = mod.task_of(tpl, v_seed)
                world = mod.World(tk)
                rn, rj = mod.oracle_judge(tk)
                res = _W_RUNNER.run(wf, dict(tk["inputs"]), run_node=rn, run_judge=rj, run_effect=backends.make_run_effect(world, names), limits=RUN_LIMITS)
                status, output = backends._output_of(res)
                ok, why = world.check(output) if status == "complete" else (False, [f"status {status}: {str(res.get('error'))[:120]}"])
                if not ok:
                    return {"ok": False, "gate": f"gate2_wf_s{v_seed}", "reason": str(why)[:140], "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}
            except Exception as e:
                return {"ok": False, "gate": f"gate2_wf_exc_s{v_seed}", "reason": repr(e)[:140], "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}

        try:
            world = mod.World(task0)
            _, rj = mod.oracle_judge(task0)
            cm = codemode_mode.run_script(script, dict(task0["inputs"]), world, names, rj, timeout_s=15.0)
            ok, why = world.check(cm.get("output")) if cm.get("status") == "complete" else (False, [cm.get("status"), str(cm.get("error"))[:120]])
            if not ok:
                return {"ok": False, "gate": "gate3_code", "reason": str(why)[:140], "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}
        except Exception as e:
            return {"ok": False, "gate": "gate3_code_exc", "reason": repr(e)[:140], "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}

        return {"ok": True, **base_meta, "script": script, "reply": reply}

    return {"ok": False, "gate": "unknown_bucket", "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}


def _select_median_or_shortest(wins: list[dict], max_per_task: int, pick_mode: str) -> list[dict]:
    by_norm: dict[str, dict] = {}
    for w in wins:
        norm = re.sub(r"\s+", " ", w["script"]).strip()
        if norm not in by_norm or len(w["script"]) < len(by_norm[norm]["script"]):
            by_norm[norm] = w
    ordered = sorted(by_norm.values(), key=lambda w: (len(w["script"]), w["sample_idx"]))
    if pick_mode == "median" and ordered:
        mid = len(ordered) // 2
        picked = [ordered[mid]]
        if max_per_task > 1:
            rest = [x for i, x in enumerate(ordered) if i != mid]
            picked.extend(rest[: max_per_task - 1])
        return picked[:max_per_task]
    return ordered[:max_per_task]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, type=Path)
    ap.add_argument("--samples", required=True, nargs="+", type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-per-task", type=int, default=2)
    ap.add_argument("--pick-mode", choices=("shortest", "median"), default="median")
    ap.add_argument("--n-wf-seeds", type=int, default=2)
    args = ap.parse_args()

    t0 = time.monotonic()
    tasks_bytes = args.tasks.read_bytes()
    tasks_sha = hashlib.sha256(tasks_bytes).hexdigest()
    tasks_by_id = {}
    for l in tasks_bytes.decode("utf-8").splitlines():
        if l.strip():
            t = json.loads(l)
            assert int(t["seed"]) not in RESERVED_EVAL_SEEDS, f"reserved eval seed in tasks: {t['seed']}"
            tasks_by_id[t["task_id"]] = t

    raw_items = []
    seen = set()
    for sp in args.samples:
        for l in sp.open(encoding="utf-8"):
            if not l.strip():
                continue
            try:
                r = json.loads(l)
            except Exception:
                continue
            key = (r["task_id"], int(r["sample_idx"]), r.get("reasoning_effort"))
            if key in seen:
                continue
            seen.add(key)
            raw_items.append(r)

    print(f"[verify_mini] tag={args.tag} loaded {len(raw_items)} raw samples across {len(args.samples)} file(s); workers={args.workers}", flush=True)

    gate_counts = collections.Counter()
    by_bucket_total = collections.Counter()
    by_bucket_pass_samples = collections.Counter()
    by_bucket_gate = collections.defaultdict(collections.Counter)
    passed_by_task: dict[str, list[dict]] = collections.defaultdict(list)
    all_passing: list[dict] = []

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_worker, initargs=(args.n_wf_seeds,)
    ) as pool:
        for idx, res in enumerate(pool.map(_verify_one, raw_items, chunksize=8), 1):
            bk = res["bucket"]
            by_bucket_total[bk] += 1
            if res["ok"]:
                gate_counts["PASS_ALL_3_GATES"] += 1
                by_bucket_pass_samples[bk] += 1
                by_bucket_gate[bk]["PASS"] += 1
                passed_by_task[res["task_id"]].append(res)
                all_passing.append(res)
            else:
                g = res["gate"]
                gate_counts[g] += 1
                by_bucket_gate[bk][g] += 1
            if idx % 400 == 0 or idx == len(raw_items):
                print(f"[verify_mini] {idx}/{len(raw_items)} passed={gate_counts['PASS_ALL_3_GATES']} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    direct_rows = []
    think_rows = []
    by_bucket_tasks_solved = collections.Counter()
    by_bucket_direct = collections.Counter()
    by_bucket_think = collections.Counter()

    for tid, wins in sorted(passed_by_task.items()):
        t = tasks_by_id[tid]
        bk = t["bucket"]
        by_bucket_tasks_solved[bk] += 1
        ranked = _select_median_or_shortest(wins, args.max_per_task, args.pick_mode)
        for rank_i, w in enumerate(ranked):
            base_row = {
                "id": f"mini-{args.tag}/{tid}/k{w['sample_idx']}",
                "source": f"mini-{args.tag}-{bk}",
                "bucket": bk,
                "task_id": tid,
                "family_id": w["family_id"],
                "app": w["app"],
                "seed": w["seed"],
                "sample_idx": w["sample_idx"],
                "sampling_seed": w.get("sampling_seed"),
                "effort": w.get("reasoning_effort"),
                "reasoning_effort": w.get("reasoning_effort"),
                "model_repo": "thinkingmachines/Inkling-2-Mini",
                "model_revision": "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
                "judge_path": "oracle",
                "rank": rank_i,
                "tools": "null",
            }
            direct_rows.append({
                **base_row,
                "messages": [*t["messages"], {"role": "assistant", "content": w["script"] + "\n"}],
            })
            by_bucket_direct[bk] += 1
            rc = (w.get("reasoning_content") or "").strip()
            if rc:
                think_rows.append({
                    **base_row,
                    "messages": [
                        *t["messages"],
                        {"role": "assistant", "reasoning_content": rc, "content": w["script"] + "\n"},
                    ],
                })
                by_bucket_think[bk] += 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_p = args.out_dir / "verified_all_passing.jsonl"
    direct_p = args.out_dir / "sft_direct_nothink.jsonl"
    think_p = args.out_dir / "sft_with_thinking.jsonl"

    all_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_passing), encoding="utf-8")
    direct_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in direct_rows), encoding="utf-8")
    think_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in think_rows), encoding="utf-8")

    # Gate 4: clean_rows.py check --sft on direct_rows (and think_rows if non-empty)
    def _clean_check(path: Path) -> tuple[int, str, str]:
        p = subprocess.run(
            [sys.executable, str(DOSE3_WT / "recipe/clean_rows.py"), "check", "--sft", str(path)],
            capture_output=True, text=True, cwd=str(DOSE3_WT),
        )
        return p.returncode, p.stdout.strip(), p.stderr.strip()[:500]

    rc_dir, out_dir_chk, err_dir_chk = _clean_check(direct_p)
    rc_thk, out_thk_chk, err_thk_chk = _clean_check(think_p) if think_rows else (0, "empty", "")

    manifest = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tag": args.tag,
        "model_repo": "thinkingmachines/Inkling-2-Mini",
        "model_revision": "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
        "builder_commit": BUILDER_COMMIT,
        "tasks_path": str(args.tasks),
        "tasks_sha256": tasks_sha,
        "reserved_eval_seeds_checked": sorted(RESERVED_EVAL_SEEDS),
        "reserved_eval_seed_overlap": 0,
        "pick_mode": args.pick_mode,
        "max_per_task": args.max_per_task,
        "wall_s": round(time.monotonic() - t0, 1),
        "raw_samples": len(raw_items),
        "passed_samples_total": gate_counts["PASS_ALL_3_GATES"],
        "tasks_with_pass": len(passed_by_task),
        "distinct_families_solved": len({tasks_by_id[tid]["family_id"] for tid in passed_by_task}),
        "sft_direct_rows": len(direct_rows),
        "sft_with_thinking_rows": len(think_rows),
        "files": {
            "verified_all_passing": {
                "path": str(all_p),
                "rows": len(all_passing),
                "sha256": hashlib.sha256(all_p.read_bytes()).hexdigest(),
            },
            "sft_direct_nothink": {
                "path": str(direct_p),
                "rows": len(direct_rows),
                "sha256": hashlib.sha256(direct_p.read_bytes()).hexdigest(),
                "clean_rows_rc": rc_dir,
                "clean_rows_out": out_dir_chk,
                "clean_rows_err": err_dir_chk,
            },
            "sft_with_thinking": {
                "path": str(think_p),
                "rows": len(think_rows),
                "sha256": hashlib.sha256(think_p.read_bytes()).hexdigest(),
                "clean_rows_rc": rc_thk,
                "clean_rows_out": out_thk_chk,
                "clean_rows_err": err_thk_chk,
            },
        },
        "by_bucket_raw_samples": dict(by_bucket_total),
        "by_bucket_passed_samples": dict(by_bucket_pass_samples),
        "by_bucket_tasks_solved": dict(by_bucket_tasks_solved),
        "by_bucket_direct_rows": dict(by_bucket_direct),
        "by_bucket_think_rows": dict(by_bucket_think),
        "gate_counts": dict(gate_counts),
        "by_bucket_gate": {k: dict(v) for k, v in by_bucket_gate.items()},
    }
    man_p = args.out_dir / "manifest.json"
    man_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"MANIFEST_PATH={man_p} SHA256={hashlib.sha256(man_p.read_bytes()).hexdigest()}")
    print(json.dumps({k: v for k, v in manifest.items() if k != "by_bucket_gate"}, indent=2))
    return 0 if (rc_dir == 0 and rc_thk == 0) else 2


if __name__ == "__main__":
    raise SystemExit(main())
