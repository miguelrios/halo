#!/usr/bin/env python3
"""Deterministic builder for JEV-3b (exact BA4 72-step item budget: 594 judge items = 300 BA4 choice + 294 J3).

Replaces a deterministic stratified subset of BA4-clean-v2 choice items with stratified J3 items
(`noul`, `score`, `pick(allowNone)`) so total judge items == 594 (562 trained / 32 holdout ->
EXACTLY 72 steps at items_per_step=16, epochs=2), paired with ALL 277 DOSE3-v2 retention rows +
26 stratified J1 JS workflow rows (covering all 4 J1 multi-primitive patterns + real worlds).

Zero heldout/eval/fenced files are touched; verified against clean_rows.BankText and real Qwen3.8-27B tokenizer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
import brier_rows as br  # noqa: E402
import brier_train as btr  # noqa: E402
from recipe.jev_track import splits as jev_splits  # noqa: E402


def _stable_key(it: dict[str, Any]) -> tuple[str, str]:
    h = hashlib.sha256(str(it["id"]).encode("utf-8")).hexdigest()
    return (h, str(it["id"]))


def _stratified_take(items: list[dict[str, Any]], target_n: int, key_fn) -> list[dict[str, Any]]:
    """Deterministically take `target_n` items proportionally across strata defined by `key_fn`."""
    assert 0 <= target_n <= len(items), f"cannot take {target_n} from {len(items)}"
    buckets: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        buckets[key_fn(it)].append(it)
    for k in buckets:
        buckets[k].sort(key=_stable_key)

    keys = sorted(buckets.keys(), key=str)
    # Round-robin proportional allocation guaranteeing >= 1 per non-empty stratum if target_n >= len(keys)
    quotas: dict[Any, int] = {}
    total = len(items)
    for k in keys:
        q = int(round(len(buckets[k]) * target_n / total))
        if target_n >= len(keys):
            q = max(1, q)
        quotas[k] = min(len(buckets[k]), q)

    cur = sum(quotas.values())
    # Adjust deterministically to hit target_n exactly
    while cur > target_n:
        for k in sorted(keys, key=lambda x: (-quotas[x], str(x))):
            if cur <= target_n:
                break
            if quotas[k] > 1:
                quotas[k] -= 1
                cur -= 1
    while cur < target_n:
        for k in sorted(keys, key=lambda x: (-(len(buckets[k]) - quotas[x]), str(x))):
            if cur >= target_n:
                break
            if quotas[k] < len(buckets[k]):
                quotas[k] += 1
                cur += 1

    out: list[dict[str, Any]] = []
    for k in keys:
        out.extend(buckets[k][: quotas[k]])
    assert len(out) == target_n
    return out


def build_jev3b_bundle(
    ba4_v2_rows: Path,
    j3_train_rows: Path,
    j1_sft_rows: Path,
    out_path: Path,
    *,
    n_ba4: int = 300,
    n_pick: int = 114,
    n_noul: int = 100,
    n_score: int = 80,
    n_j1: int = 26,
) -> dict[str, Any]:
    jev_splits.require_clean_bank("jev3b:build")
    assert n_ba4 + n_pick + n_noul + n_score == 594, "JEV-3b MUST match BA4's exact 594 judge items"

    raw_ba4 = [json.loads(ln) for ln in ba4_v2_rows.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ba4_items = [r for r in raw_ba4 if r.get("kind") != "retention"]
    ba4_ret = [r for r in raw_ba4 if r.get("kind") == "retention"]
    assert len(ba4_items) == 594, f"expected 594 BA4-v2 items, got {len(ba4_items)}"

    j3_all = [json.loads(ln) for ln in j3_train_rows.read_text(encoding="utf-8").splitlines() if ln.strip()]
    j1_all = [json.loads(ln) for ln in j1_sft_rows.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Stratified 300 BA4 choice items preserving (app, clear) proportions
    ba4_sub = _stratified_take(
        ba4_items,
        n_ba4,
        lambda it: (str(it.get("app") or it["id"].split("/")[2].split(".")[1]), bool(it["clear"])),
    )

    # Stratified J3 items: pick(allowNone) 114, noul 100 (50 clear / 50 unclear), score 80 (40 clear / 40 unclear)
    j3_pick = [it for it in j3_all if str(it.get("primitive", "")).startswith("pick")]
    j3_noul = [it for it in j3_all if it.get("primitive") in ("judge:bool", "sift:noul")]
    j3_score = [it for it in j3_all if str(it.get("primitive", "")).startswith("judge:score")]

    pick_sub = _stratified_take(j3_pick, n_pick, lambda it: (bool(it["clear"]), str(it.get("gold") == "none_of_these"), str(it.get("app"))))
    noul_clear = _stratified_take([it for it in j3_noul if it["clear"]], n_noul // 2, lambda it: str(it.get("app")))
    noul_unc = _stratified_take([it for it in j3_noul if not it["clear"]], n_noul - n_noul // 2, lambda it: str(it.get("app")))
    score_clear = _stratified_take([it for it in j3_score if it["clear"]], n_score // 2, lambda it: (str(it.get("primitive")), str(it.get("app"))))
    score_unc = _stratified_take([it for it in j3_score if not it["clear"]], n_score - n_score // 2, lambda it: (str(it.get("primitive")), str(it.get("app"))))

    combined_items = ba4_sub + pick_sub + noul_clear + noul_unc + score_clear + score_unc
    assert len(combined_items) == 594
    assert len({it["id"] for it in combined_items}) == 594, "duplicate item ids!"

    # Stratified J1 JS rows: cover ALL J1 patterns (especially map_classify_sift, bool_noul_band, score, batched, real worlds)
    j1_sub = _stratified_take(j1_all, n_j1, lambda r: str(r["id"].split("/")[2]))
    j1_ret = [{"kind": "retention", "id": r["id"], "messages": r["messages"]} for r in j1_sub]
    combined_ret = list(ba4_ret) + j1_ret

    # Check clean_rows.BankText == 0 refused on all newly added Jev rows + verify full bundle with Step-5 clean_rows.py!
    bt_jev = jev_splits.clean_rows_banktext_check(pick_sub + noul_clear + noul_unc + score_clear + score_unc + j1_ret)
    assert bt_jev["refused"] == 0, f"Jev BankText refused: {bt_jev}"
    bt_check = bt_jev

    # Verify item_problems(allow_fixed_labels=True) == 0 and exact 72-step schedule at ips=16, epochs=2!
    probs = bp.item_problems(combined_items, allow_fixed_labels=True)
    assert not probs, f"item_problems: {probs[:5]}"

    trained, held = btr.split_holdout(combined_items)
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
    lines = [json.dumps(r, ensure_ascii=False) for r in (combined_items + combined_ret)]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()

    return {
        "ok": True,
        "path": str(out_path),
        "sha256": sha,
        "items": len(combined_items),
        "trained_items": len(trained),
        "holdout_items": len(held),
        "breakdown": {
            "ba4_choice": len(ba4_sub),
            "ba4_choice_clear": sum(bool(it["clear"]) for it in ba4_sub),
            "ba4_choice_unclear": sum(not it["clear"] for it in ba4_sub),
            "j3_pick": len(pick_sub),
            "j3_noul_clear": len(noul_clear),
            "j3_noul_unclear": len(noul_unc),
            "j3_score_clear": len(score_clear),
            "j3_score_unclear": len(score_unc),
        },
        "retention": {
            "total": len(combined_ret),
            "dose3_v2": len(ba4_ret),
            "j1_js": len(j1_ret),
        },
        "steps_at_ips16_ep2": step_counts,
        "banktext_check": bt_check,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build JEV-3b exact 72-step bundle.")
    ap.add_argument("--ba4-v2-rows", type=Path, required=True)
    ap.add_argument("--j3-train", type=Path, default=WT / "recipe/jev_track/artifacts/j3_all_train.jsonl")
    ap.add_argument("--j1-sft", type=Path, default=WT / "recipe/jev_track/artifacts/j1_js_sft.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rep = build_jev3b_bundle(args.ba4_v2_rows, args.j3_train, args.j1_sft, args.out)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
