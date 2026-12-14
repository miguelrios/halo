#!/usr/bin/env python3
"""Deterministic, leakage-free train / local-eval split over clean qwen38 train banks.

All texts come strictly from `worlds/halo_worlds/banks/<app>/train_texts_qwen38.jsonl`
(model == "Qwen/Qwen3.8-27B", Apache-2.0, blind-verified) and real `split == "train"`
halo_worlds families. Zero heldout/eval/fenced files are ever touched.

Split contract:
  - Within each `(question, intended)` bucket of each clean app bank, rows are sorted
    deterministically by `(seed, text)`.
  - First `floor(0.8 * n)` rows -> `"train"` (Tracks J1, J2, J3).
  - Last `n - floor(0.8 * n)` rows -> `"eval"` (Local held-out-free Jev Eval Suite ONLY).
  - Real `halo_worlds` train families (`support.route_ticket`, `orders.complaint_triage`):
    - Train seeds: 101..124 (disjoint from BA4's 400000..400099 and from eval seeds).
    - Local eval seeds: 901..924.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

WT = Path(__file__).resolve().parents[2]
for _sub in ("worlds", "recipe", "bridge", "halo_env"):
    _p = str(WT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from halo_worlds import bank as hw_bank  # noqa: E402

CLEAN_APPS: tuple[str, ...] = (
    "billing",
    "claims",
    "fleet",
    "grants",
    "library",
    "orders",
    "rentals",
    "repairs",
    "support",
)

TRAIN_WORLD_SEEDS: tuple[int, ...] = tuple(range(101, 125))
EVAL_WORLD_SEEDS: tuple[int, ...] = tuple(range(901, 925))


def require_clean_bank(purpose: str = "jev-track") -> str:
    writer = hw_bank.require_trainable(purpose)
    if writer != "qwen38":
        raise SystemExit(f"REFUSED: {purpose} requires HALO_TEXT_BANK=qwen38, got {writer!r}")
    return writer


def load_qwen38_split(app: str, split: str) -> list[dict[str, Any]]:
    """Return deterministic 'train' (first 80%) or 'eval' (last 20%) rows per (question, intended)."""
    if split not in ("train", "eval"):
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
    require_clean_bank(f"jev-track:load:{app}:{split}")
    p = WT / f"worlds/halo_worlds/banks/{app}/train_texts_qwen38.jsonl"
    raw = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in raw:
        if row.get("model") != "Qwen/Qwen3.8-27B":
            raise SystemExit(f"REFUSED: non-qwen38 row in {p}: {row.get('model')!r}")
        buckets[(row["question"], row["intended"])].append(row)

    out: list[dict[str, Any]] = []
    for key in sorted(buckets):
        items = sorted(buckets[key], key=lambda r: (int(r.get("seed", 0)), r["text"]))
        cut = int(len(items) * 0.8)
        part = items[:cut] if split == "train" else items[cut:]
        out.extend(part)
    return out


def texts_for_app(app: str, split: str = "train", *, question: str | None = None, intended: str | None = None) -> list[dict[str, Any]]:
    rows = load_qwen38_split(app, split)
    if question is not None:
        rows = [r for r in rows if r["question"] == question]
    if intended is not None:
        rows = [r for r in rows if r["intended"] == intended]
    return rows


def clean_rows_banktext_check(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify ZERO untrainable (1017) bank text and ZERO teacher ids using recipe/clean_rows.py::BankText."""
    import clean_rows  # noqa: E402

    bt = clean_rows.BankText()
    refused: dict[str, list[str]] = {}
    for row in rows:
        rid = row.get("id", "")
        reasons: list[str] = []
        if clean_rows.TEACHER in rid:
            reasons.append("teacher item")
        if clean_rows.holds_bank_text(row, bt):
            reasons.append("untrainable bank text")
        if reasons:
            refused[rid] = reasons
    return {"rows": len(rows), "refused": len(refused), "by_reason": refused}
