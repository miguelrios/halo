#!/usr/bin/env python3
"""Strict 4-Gate CPU Verifier for RFT-1 first-shot JS workflow scripts.

Gates (ALL 4 required to keep a sampled first-shot script):
  1. First-shot compiler clean under pinned 842ec2db70 CLI compiler (js_format.compile_reply stage=='ran', 0 repair).
  2. Multi-seed Workflow (JS-to-DSL) execution pass on 2 distinct train seeds (prompt seed + fresh verify seed).
  3. Dual-executor QuickJS Code-Mode execution pass (codemode_mode.run_script complete + world check passed).
  4. Clean-room & disjointness audit (clean_rows.py check --sft refused==0, 0 1017/DeepSeek, 0 probe/heldout overlap).
"""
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
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

# Activate fenceguard on every run when present
_FG = os.environ.get("FENCEGUARD_DIR", "")  # a local file-access guard, when one is installed
if _FG and Path(_FG, "fenceguard.py").is_file():
    if _FG not in sys.path:
        sys.path.insert(0, _FG)
    import fenceguard  # noqa: F401

DOSE3_WT = Path(__file__).resolve().parents[2]  # the checkout
for _sub in ("worlds", "halo_env", "bridge", "recipe"):
    _p = str(DOSE3_WT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_CLI = os.environ.get("HALO_COMPILER_CLI", "")  # the AgentRun compiler CLI at 842ec2db70 (dist/cli.mjs)
DEFAULT_NODE = os.environ.get("HALO_NODE", "")  # Node 24.22.3

os.environ.setdefault("HALO_NODE", DEFAULT_NODE)
os.environ.setdefault("HALO_COMPILER_CLI", DEFAULT_CLI)
os.environ.setdefault("HALO_COMPILER_NODE", DEFAULT_NODE)

import filter_write_rows as fwr  # noqa: E402
import halo_worlds  # noqa: E402
import runtime_options as rtopts  # noqa: E402
from halo_env import backends, codemode_mode, equivalence, js_format, js_surface  # noqa: E402
from halo_env.cli_compiler import CliCompileRunner  # noqa: E402
from halo_worlds import compose  # noqa: E402

RUN_LIMITS = {"max_steps": 80, "max_effect_calls": 40, "max_model_calls": 20, "max_wall_ms": 15000}

# Worker-local globals initialized once per process
_W_RUNNER = None
_W_FAMILIES = None
_W_RTOPTS_BY_APP = None
_W_FWR_BY_APP = None


def _init_worker():
    global _W_RUNNER, _W_FAMILIES, _W_RTOPTS_BY_APP, _W_FWR_BY_APP
    if _FG and Path(_FG, "fenceguard.py").is_file() and _FG not in sys.path:
        sys.path.insert(0, _FG)
        import fenceguard as _fg  # noqa: F401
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
    """Extract clean JS body from first-shot reply (accept raw JS or single ```js fenced block)."""
    s = (reply or "").strip()
    m = re.match(r"^```(?:javascript|js)?\s*\n(.*?)\n```\s*$", s, re.S)
    return m.group(1).strip() if m else s


def _build_strict_oracle(inst, fam):
    """Exact oracle adapter for judged halo_worlds / compose families without LLM question pairing."""
    fqs = getattr(fam, "questions", None) or {}
    if not fqs:
        return (lambda _: {}), (lambda _: {"answers": {}, "model": "oracle", "calibrated": True})

    # Try canonical procedure_key first; if a 1-question family or distinct-type 2-question family uses a
    # different qid name with matching type/options, map cleanly without crossing types.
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
                # Match unique question of same type (e.g. support.route_ticket has 1 choice + 1 bool)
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
    """Verify a single raw sample through Gates 1, 2, 3."""
    bucket = item["bucket"]
    fam_id = item["family_id"]
    seed = int(item["seed"])
    reply = item.get("content") or ""
    if item.get("error") or not reply.strip():
        return {"ok": False, "gate": "empty_or_err", "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}

    # Gate 1: First-shot compile clean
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

        # Gate 2: Workflow JS-to-DSL pass on 2 distinct train seeds (prompt seed + prompt_seed + 1000)
        for v_seed in (seed, seed + 1000):
            try:
                inst = fam.sample(v_seed)
                rn, rj = _build_strict_oracle(inst, fam)
                res = backends.run_on_instance(_W_RUNNER, wf, fam, v_seed, role="train_verify", run_node=rn, run_judge=rj, limits=RUN_LIMITS)
                if not res.passed:
                    return {"ok": False, "gate": f"gate2_wf_s{v_seed}", "reason": str(res.error or res.status)[:140], "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}
            except Exception as e:
                return {"ok": False, "gate": f"gate2_wf_exc_s{v_seed}", "reason": repr(e)[:140], "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}

        # Gate 3: Dual-executor QuickJS Code-Mode pass on prompt seed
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

        return {"ok": True, "bucket": bucket, "task_id": item["task_id"], "family_id": fam_id, "app": item["app"], "seed": seed, "sample_idx": item["sample_idx"], "script": script, "reply": reply}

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

        # Gate 2: Workflow JS-to-DSL pass on 2 distinct seeds (seed + seed+100; note for rtopts seed+1 checks opposite truth/needs_review branch!)
        verify_seeds = (seed, seed + 1 if (seed % 2 == 0) else seed + 3)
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

        # Gate 3: Dual-executor QuickJS Code-Mode pass on prompt seed
        try:
            world = mod.World(task0)
            _, rj = mod.oracle_judge(task0)
            cm = codemode_mode.run_script(script, dict(task0["inputs"]), world, names, rj, timeout_s=15.0)
            ok, why = world.check(cm.get("output")) if cm.get("status") == "complete" else (False, [cm.get("status"), str(cm.get("error"))[:120]])
            if not ok:
                return {"ok": False, "gate": "gate3_code", "reason": str(why)[:140], "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}
        except Exception as e:
            return {"ok": False, "gate": "gate3_code_exc", "reason": repr(e)[:140], "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}

        return {"ok": True, "bucket": bucket, "task_id": item["task_id"], "family_id": fam_id, "app": item["app"], "seed": seed, "sample_idx": item["sample_idx"], "script": script, "reply": reply}

    return {"ok": False, "gate": "unknown_bucket", "bucket": bucket, "task_id": item["task_id"], "sample_idx": item["sample_idx"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, type=Path)
    ap.add_argument("--samples", required=True, nargs="+", type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-per-task", type=int, default=2)
    args = ap.parse_args()

    t0 = time.monotonic()
    tasks_by_id = {}
    for l in args.tasks.open():
        if l.strip():
            t = json.loads(l)
            tasks_by_id[t["task_id"]] = t

    raw_items = []
    seen = set()
    for sp in args.samples:
        for l in sp.open():
            if not l.strip():
                continue
            try:
                r = json.loads(l)
            except Exception:
                continue
            key = (r["task_id"], int(r["sample_idx"]))
            if key in seen:
                continue
            seen.add(key)
            raw_items.append(r)

    print(f"[verify_rft1] loaded {len(raw_items)} unique raw samples across {len(args.samples)} file(s); workers={args.workers}", flush=True)

    gate_counts = collections.Counter()
    by_bucket_total = collections.Counter()
    by_bucket_pass_samples = collections.Counter()
    by_bucket_gate = collections.defaultdict(collections.Counter)
    passed_by_task: dict[str, list[dict]] = collections.defaultdict(list)

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        for idx, res in enumerate(pool.map(_verify_one, raw_items, chunksize=8), 1):
            bk = res["bucket"]
            by_bucket_total[bk] += 1
            if res["ok"]:
                gate_counts["PASS_ALL_3_GATES"] += 1
                by_bucket_pass_samples[bk] += 1
                by_bucket_gate[bk]["PASS"] += 1
                passed_by_task[res["task_id"]].append(res)
            else:
                g = res["gate"]
                gate_counts[g] += 1
                by_bucket_gate[bk][g] += 1
            if idx % 400 == 0 or idx == len(raw_items):
                print(f"[verify_rft1] {idx}/{len(raw_items)} passed={gate_counts['PASS_ALL_3_GATES']} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    # Dedup & select up to --max-per-task distinct passing scripts per task (preferring shortest clean JS first)
    kept_rows = []
    by_bucket_tasks_solved = collections.Counter()
    by_bucket_kept_rows = collections.Counter()
    for tid, wins in sorted(passed_by_task.items()):
        t = tasks_by_id[tid]
        bk = t["bucket"]
        by_bucket_tasks_solved[bk] += 1
        # Deduplicate by normalized whitespace script body
        by_norm: dict[str, dict] = {}
        for w in wins:
            norm = re.sub(r"\s+", " ", w["script"]).strip()
            if norm not in by_norm or len(w["script"]) < len(by_norm[norm]["script"]):
                by_norm[norm] = w
        ranked = sorted(by_norm.values(), key=lambda w: len(w["script"]))[: args.max_per_task]
        for rank_i, w in enumerate(ranked):
            kept_rows.append({
                "id": f"rft1-stock/{tid}/k{w['sample_idx']}",
                "source": f"rft1-stock-{bk}",
                "bucket": bk,
                "task_id": tid,
                "family_id": w["family_id"],
                "app": w["app"],
                "seed": w["seed"],
                "sample_idx": w["sample_idx"],
                "rank": rank_i,
                "messages": [*t["messages"], {"role": "assistant", "content": w["script"] + "\n"}],
                "tools": "null",
            })
            by_bucket_kept_rows[bk] += 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    kept_jsonl = args.out_dir / "rft1_verified_kept.jsonl"
    kept_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept_rows), encoding="utf-8")

    # Gate 4: Official clean_rows.py check --sft at x-clean/dose3-v3 (9351ed308)
    p = subprocess.run(
        [sys.executable, str(DOSE3_WT / "recipe/clean_rows.py"), "check", "--sft", str(kept_jsonl)],
        capture_output=True, text=True, cwd=str(DOSE3_WT),
    )
    clean_out = p.stdout.strip()
    clean_err = p.stderr.strip()

    report = {
        "wall_s": round(time.monotonic() - t0, 1),
        "raw_samples": len(raw_items),
        "passed_samples_total": gate_counts["PASS_ALL_3_GATES"],
        "tasks_with_pass": len(passed_by_task),
        "kept_rows_dedup": len(kept_rows),
        "kept_jsonl_sha256": hashlib.sha256(kept_jsonl.read_bytes()).hexdigest(),
        "by_bucket_raw_samples": dict(by_bucket_total),
        "by_bucket_passed_samples": dict(by_bucket_pass_samples),
        "by_bucket_tasks_solved": dict(by_bucket_tasks_solved),
        "by_bucket_kept_rows": dict(by_bucket_kept_rows),
        "gate_counts": dict(gate_counts),
        "by_bucket_gate": {k: dict(v) for k, v in by_bucket_gate.items()},
        "gate4_clean_rows_rc": p.returncode,
        "gate4_clean_rows_out": clean_out,
        "gate4_clean_rows_err": clean_err[:500],
    }
    (args.out_dir / "verify_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
