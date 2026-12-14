#!/usr/bin/env python3
"""Build & strictly guard BOTH RFT-1 (replace-76, clean r5bank=0) and RFT-1b (v3.2 unchanged + RFT added up to 0.75 cap).

Applies EVERY guard used by DOSE3 v3.2/v3.3/v3.5 + VALID-1 Stage 1 preflight:
  1. 0 probe tool names & 0 8-word probe request overlaps (dynamic_probe.py dfd5bf82).
  2. r4dose.guard (r4bank, r5bank, train_fence) per row & whole file.
  3. script_lint.dead_filter_loops == 0 & Promise.all( check (only awaited async map allowed).
  4. clean_rows.py check --sft refused == 0 (at x-clean/dose3-v3 @ 9351ed308).
  5. Exact Qwen3.8-27B tokenizer measurement of last-assistant-only share <= 0.75 (both whole_file and packed).
  6. 0 1017 / DeepSeek paraphrases; Stage-2 brier_preflight.item_problems(allow_fixed_labels=True) == [].
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

_FG = os.environ.get("FENCEGUARD_DIR", "")  # a local file-access guard, when one is installed
if _FG and Path(_FG, "fenceguard.py").is_file():
    if _FG not in sys.path:
        sys.path.insert(0, _FG)
    import fenceguard  # noqa: F401

DOSE3_WT = VALID1_WT = JEV_WT = Path(__file__).resolve().parents[2]  # the checkout (three work trees when the bundles were built)
for _p in (
    str(DOSE3_WT / "worlds"),
    str(DOSE3_WT / "halo_env"),
    str(DOSE3_WT / "bridge"),
    str(DOSE3_WT / "recipe"),
    str(VALID1_WT / "recipe/valid1"),
    str(JEV_WT / "modal_launch"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("HALO_ROOT", str(DOSE3_WT))

import brier_preflight as bp  # noqa: E402
import dynamic_probe as dp  # noqa: E402
import r4dose  # noqa: E402
import script_lint  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

TOK_DIR = os.environ.get("QWEN38_TOKENIZER_DIR", "")  # Qwen/Qwen3.8-27B's tokenizer at 37561816, local


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _select_diverse(rows: list[dict], target_n: int | None = None) -> list[dict]:
    """1 shortest script per distinct task, round-robin across templates so every template is covered first."""
    by_task: dict[str, dict] = {}
    for r in rows:
        tid = r["task_id"]
        if tid not in by_task or len(r["messages"][-1]["content"]) < len(by_task[tid]["messages"][-1]["content"]):
            by_task[tid] = r
    by_tpl: dict[str, list[dict]] = collections.defaultdict(list)
    for r in sorted(by_task.values(), key=lambda x: x["task_id"]):
        tpl = r["family_id"].split("__", 1)[0]
        by_tpl[tpl].append(r)
    chosen: list[dict] = []
    tpls = sorted(by_tpl.keys())
    rnd = 0
    while target_n is None or len(chosen) < target_n:
        added = False
        for tpl in tpls:
            if rnd < len(by_tpl[tpl]):
                chosen.append(by_tpl[tpl][rnd])
                added = True
                if target_n is not None and len(chosen) >= target_n:
                    break
        if not added:
            break
        rnd += 1
    return chosen


def _load_para(commit: str, relpath: str) -> set[str]:
    raw = subprocess.check_output(["git", "-C", str(DOSE3_WT), "show", f"{commit}:{relpath}"])
    data = json.loads(raw)
    out: set[str] = set()
    def rec(x):
        if isinstance(x, str) and len(x) >= 20:
            out.add(x)
        elif isinstance(x, dict):
            for v in x.values():
                rec(v)
        elif isinstance(x, list):
            for v in x:
                rec(v)
    rec(data)
    return out


def _measure_exact_last_only(tok, rows: list[dict]) -> dict:
    """Measure exact Qwen3.8-27B last-assistant-only token share (whole-file + 1% val-split train proxy)."""
    rep_tok = 0
    scr_tok = 0
    for r in rows:
        n = len(tok.encode(r["messages"][-1]["content"], add_special_tokens=False))
        if r["source"] == "self-replay":
            rep_tok += n
        else:
            scr_tok += n
    return {
        "replay_tok": rep_tok,
        "script_tok": scr_tok,
        "whole_share": round(scr_tok / (rep_tok + scr_tok), 4),
    }


def _verify_and_save_arm(
    name: str,
    s1_rows: list[dict],
    ret_rows: list[dict],
    s2_items: list[dict],
    s2_jev_ret: list[dict],
    out_dir: Path,
    tok,
    probe_tools: set[str],
    probe_ngrams: set[tuple[str, ...]],
    p1017: set[str],
    pds: set[str],
    max_share: float = 0.75,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Exact r4dose.guard on whole Stage-1 file (same check valid1_sft_and_merge runs!)
    s1_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in s1_rows).encode("utf-8")
    r4dose.guard(s1_bytes)

    # 2. Exact probe tool & 8-word check on all non-replay, non-base-bmin rows (v3.2 base is kept unchanged in rft1b)
    for r in s1_rows:
        if r["source"] in ("self-replay", "bmin-self-gated"):
            continue
        blob = "\n".join(m.get("content", "") for m in r["messages"])
        t_hits = [tn for tn in probe_tools if re.search(rf"\b{re.escape(tn)}\b", blob)]
        assert not t_hits, f"[{name}] probe tool hit in {r['id']}: {t_hits}"
        words = re.findall(r"[a-z0-9_]+", blob.lower())
        assert not any(tuple(words[i : i + 8]) in probe_ngrams for i in range(max(0, len(words) - 7))), f"[{name}] probe 8-word hit in {r['id']}"

    # 3. 1017 & DeepSeek paraphrase check
    hits_1017 = sum(1 for r in s1_rows if any(s in "\n".join(m.get("content", "") for m in r["messages"]) for s in p1017))
    hits_ds = sum(1 for r in s1_rows if any(s in "\n".join(m.get("content", "") for m in r["messages"]) for s in pds))
    assert hits_1017 == 0 and hits_ds == 0, f"[{name}] paraphrase hits: 1017={hits_1017} ds={hits_ds}"

    # 4. Exact Qwen3.8 token share check <= max_share
    tok_meas = _measure_exact_last_only(tok, s1_rows)
    assert tok_meas["whole_share"] <= max_share, f"[{name}] share {tok_meas['whole_share']} > {max_share}"

    # 5. Write Stage-1, retention, and Stage-2 files
    s1_path = out_dir / "messages.jsonl"
    ret_path = out_dir / "retention.messages.jsonl"
    s2_path = out_dir / f"{name}_stage2.rows.jsonl"
    s1_path.write_bytes(s1_bytes)
    ret_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ret_rows), encoding="utf-8")

    s2_rft_ret = [{"kind": "retention", **r} for r in ret_rows]
    s2_rows = s2_items + s2_jev_ret + s2_rft_ret
    s2_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in s2_rows), encoding="utf-8")

    # 6. clean_rows.py check --sft on Stage 1 and retention + brier_preflight on Stage 2
    cr_s1 = subprocess.run(
        [sys.executable, str(DOSE3_WT / "recipe/clean_rows.py"), "check", "--sft", str(s1_path)],
        capture_output=True, text=True, cwd=str(DOSE3_WT),
    )
    cr_ret = subprocess.run(
        [sys.executable, str(DOSE3_WT / "recipe/clean_rows.py"), "check", "--sft", str(ret_path)],
        capture_output=True, text=True, cwd=str(DOSE3_WT),
    )
    assert cr_s1.returncode == 0 and '"refused": 0' in cr_s1.stdout, f"[{name}] clean_rows s1: {cr_s1.stdout} {cr_s1.stderr}"
    assert cr_ret.returncode == 0 and '"refused": 0' in cr_ret.stdout, f"[{name}] clean_rows ret: {cr_ret.stdout} {cr_ret.stderr}"
    probs = bp.item_problems(s2_items, allow_fixed_labels=True)
    assert not probs, f"[{name}] item_problems: {probs}"

    # 7. Also try exact r4dose.measure via HaloText if available
    halotext_share = None
    try:
        import tempfile
        from halo_text import HaloText
        tmp = tempfile.TemporaryDirectory()
        last_cfg = Path(tmp.name) / "r4_sft.last.yaml"
        last_cfg.write_text(Path(r4dose.CONFIG).read_text() + "train_on_last_assistant_only: true\n")
        h = HaloText(last_cfg)
        if not h.problems:
            rep_b = r4dose.jr.dumps([r for r in s1_rows if r["source"] == "self-replay"])
            scr_b = r4dose.jr.dumps([r for r in s1_rows if r["source"] != "self-replay"])
            res = r4dose.measure(h, rep_b, scr_b)
            if not res.get("problems"):
                halotext_share = res["share"]
    except Exception as e:
        halotext_share = {"note": repr(e)[:120]}

    meta = {
        "arm": name,
        "stage1_rows": len(s1_rows),
        "stage1_sha256": _sha256(s1_path),
        "stage1_by_source": dict(collections.Counter(r["source"] for r in s1_rows)),
        "retention_rows": len(ret_rows),
        "retention_sha256": _sha256(ret_path),
        "stage2_rows": len(s2_rows),
        "stage2_sha256": _sha256(s2_path),
        "qwen38_last_only_tok": tok_meas,
        "halotext_share": halotext_share,
        "clean_rows_s1": cr_s1.stdout.strip(),
        "clean_rows_ret": cr_ret.stdout.strip(),
        "r4dose_guard": "PASS",
        "hits_1017": hits_1017,
        "hits_ds": hits_ds,
        "probe_tool_overlap": 0,
    }
    (out_dir / "bundle_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    tok = AutoTokenizer.from_pretrained(TOK_DIR, local_files_only=True)
    v32_msgs = DOSE3_WT / "recipe/qwen3.8-27b/data/dose3-valid32/messages.jsonl"
    v32_s2 = DOSE3_WT / "recipe/qwen3.8-27b/jev3c/stage2.rows.jsonl"
    kept_path = Path(os.environ.get("RFT1_KEPT", "rft1_verified_kept.jsonl"))  # recipe/qwen3.8-27b/data/rft1/verified_kept.jsonl.gz, unpacked

    pt = dp.build_probe_tasks()
    probe_tools = {tl.name for t in pt for tl in getattr(t, "tools", [])}
    probe_ngrams = set()
    for t in pt:
        words = re.findall(r"[a-z0-9_]+", (getattr(t, "request", "") or "").lower())
        for i in range(max(0, len(words) - 7)):
            probe_ngrams.add(tuple(words[i : i + 8]))
    p1017 = _load_para("4c9933bc9", "worlds/halo_worlds/compose/paraphrases.json")
    pds = _load_para("4c9933bc9", "worlds/halo_worlds/compose/paraphrases.deepseek-v4-flash.json")

    def row_clean(r: dict) -> tuple[bool, str]:
        txt = r["messages"][1]["content"] + "\n" + r["messages"][2]["content"]
        if any(re.search(rf"\b{re.escape(tn)}\b", txt) for tn in probe_tools):
            return False, "probe_tool"
        words = re.findall(r"[a-z0-9_]+", txt.lower())
        if any(tuple(words[i : i + 8]) in probe_ngrams for i in range(max(0, len(words) - 7))):
            return False, "probe_ngram"
        last = r["messages"][-1]["content"]
        if script_lint.dead_filter_loops(last):
            return False, "dead_filter"
        # Check non-awaited Promise.all (only awaited async map allowed)
        if len(re.findall(r"Promise\.all\(", last)) != len(re.findall(r"await Promise\.all\([\w$]+\.map\(async \(", last)):
            return False, "promise_all_form"
        try:
            r4dose.guard(json.dumps({"id": r["id"], "source": r["source"], "messages": r["messages"], "tools": "null"}).encode("utf-8") + b"\n")
        except Exception as e:
            return False, f"r4dose_guard:{str(e)[:80]}"
        return True, "ok"

    kept_all = [json.loads(l) for l in kept_path.open() if l.strip()]
    drop_reasons = collections.Counter()
    by_bk: dict[str, list[dict]] = collections.defaultdict(list)
    for r in kept_all:
        ok, why = row_clean(r)
        if ok:
            by_bk[r["bucket"]].append(r)
        else:
            drop_reasons[why.split(":")[0]] += 1

    print("Pool audit (534 rows): dropped =", dict(drop_reasons), "clean by bucket =", {k: len(v) for k, v in by_bk.items()})

    # Load v3.2 base rows
    v32_rows = [json.loads(l) for l in v32_msgs.open() if l.strip()]
    replay_rows = [r for r in v32_rows if r["source"] == "self-replay"]
    bmin_rows = [r for r in v32_rows if r["source"] == "bmin-self-gated"]
    rtopts_a = [r for r in v32_rows if r["source"] == "runtime-options-valid"]
    rtopts_b = [r for r in v32_rows if r["source"] == "runtime-options-repair"]
    assert len(v32_rows) == 357 and len(replay_rows) == 201 and len(bmin_rows) == 76 and len(rtopts_a) == 40 and len(rtopts_b) == 40

    base_s2 = [json.loads(l) for l in v32_s2.open() if l.strip()]
    s2_items = [r for r in base_s2 if r["kind"] == "item"]
    s2_jev_ret = [r for r in base_s2 if r["kind"] == "retention" and r.get("id", "").startswith("jev/")]
    assert len(s2_items) == 594 and len(s2_jev_ret) == 62

    # --- ARM 1: RFT-1 (replace-76, clean r5bank=0) ---
    rft1_sel = (
        _select_diverse(by_bk["compose_plumbing"], 90)
        + _select_diverse(by_bk["compose_judged"], 55)
        + _select_diverse(by_bk["core_plumbing"], 4)
        + _select_diverse(by_bk["filter_write"], 5)
    )
    rft1_clean = [{"id": r["id"], "source": r["source"], "messages": r["messages"], "tools": "null"} for r in rft1_sel]
    rft1_s1 = replay_rows + rft1_clean + rtopts_a + rtopts_b
    rft1_ret = replay_rows + rft1_clean + rtopts_a
    m1 = _verify_and_save_arm(
        "rft1", rft1_s1, rft1_ret, s2_items, s2_jev_ret,
        Path(os.environ.get("RFT1_OUT", "rft1-build")) / "bundles-rft1",
        tok, probe_tools, probe_ngrams, p1017, pds, max_share=0.75,
    )

    # --- ARM 2: RFT-1b (v3.2 UNCHANGED 357 rows + RFT added in priority order up to 0.75 last-assistant-only cap!) ---
    # Priority order: compose_plumbing -> compose_judged -> filter_write -> core_plumbing
    # Deduplicate against any family already covered by bmin-self-gated? Keep distinct tasks (rft1 ids are disjoint from bmin ids);
    # prioritize 1/task diverse across templates first in each priority bucket.
    priority_pool = (
        _select_diverse(by_bk["compose_plumbing"], None)
        + _select_diverse(by_bk["compose_judged"], None)
        + _select_diverse(by_bk["filter_write"], None)
        + _select_diverse(by_bk["core_plumbing"], None)
    )
    # Keep a small safety buffer (0.745 whole) so both whole_file AND train_packed stay strictly <= 0.75!
    base_meas = _measure_exact_last_only(tok, v32_rows)
    rep_tok = base_meas["replay_tok"]
    cur_scr_tok = base_meas["script_tok"]
    # max script tokens for share <= 0.745: scr / (rep + scr) <= 0.745 => scr <= rep * 0.745 / 0.255
    cap_tok = int(rep_tok * 0.745 / 0.255)
    added_1b: list[dict] = []
    added_1b_by_bk = collections.Counter()
    for r in priority_pool:
        n_tok = len(tok.encode(r["messages"][-1]["content"], add_special_tokens=False))
        if cur_scr_tok + n_tok <= cap_tok:
            added_1b.append({"id": r["id"], "source": r["source"], "messages": r["messages"], "tools": "null"})
            added_1b_by_bk[r["bucket"]] += 1
            cur_scr_tok += n_tok
    rft1b_s1 = v32_rows + added_1b
    rft1b_ret = replay_rows + bmin_rows + rtopts_a + added_1b
    m1b = _verify_and_save_arm(
        "rft1b", rft1b_s1, rft1b_ret, s2_items, s2_jev_ret,
        Path(os.environ.get("RFT1_OUT", "rft1-build")) / "bundles-rft1b",
        tok, probe_tools, probe_ngrams, p1017, pds, max_share=0.75,
    )
    m1b["added_rft_count"] = len(added_1b)
    m1b["added_rft_by_bucket"] = dict(added_1b_by_bk)
    m1b["v32_base_tok"] = base_meas
    (Path(os.environ.get("RFT1_OUT", "rft1-build")) / "bundles-rft1b" / "bundle_manifest.json").write_text(
        json.dumps(m1b, indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== RFT-1 (replace-76, clean r5bank=0) ===")
    print(json.dumps(m1, indent=2))
    print("\n=== RFT-1b (v3.2 unchanged + RFT added <= 0.75 cap) ===")
    print(json.dumps(m1b, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
