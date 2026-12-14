#!/usr/bin/env python3
"""Provenance of a built SFT rows file, read from the rows themselves and today's worlds (nothing is taken from the
build's own manifest except the allowlist it publishes).

    python3.12 tools/rows_provenance_check.py --rows <messages.jsonl> --manifest <manifest.json> --out <result.json>

Fails (exit 1) unless, for every row:

- its source and the model that wrote its trained answer are on the published allowlist (``sft_build.refusal``);
- a script row was written by ``halo_worlds.compose`` (a program) or by deepseek-ai/DeepSeek-V4.1-Flash-1017, and by
  nothing else;
- a script row's family is a train-split family, and every seed its provenance names (the prompt seed, the teacher
  episode's prompt and unseen seeds, the verification seeds) is below ``TRAIN_SEED_LIMIT``;
- no message holds a hand-written eval bank text (``halo_env.bank_gate``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "halo_env"), str(HERE)]

import halo_worlds  # noqa: E402
from halo_worlds import core  # noqa: E402

import judged_text_check  # noqa: E402

SCRIPT_WRITERS = {"composed": "halo_worlds.compose", "teacher": "deepseek-ai/DeepSeek-V4.1-Flash-1017"}


def seeds_of(prov: dict) -> dict[str, list[int]]:
    verify = prov.get("verify") or {}
    out = {"prompt_seed": [prov.get("prompt_seed")], "episode_prompt_seed": [prov.get("episode_prompt_seed")],
           "episode_unseen_seeds": list(prov.get("episode_unseen_seeds") or []), "verify.prompt_seed": [verify.get("prompt_seed")],
           "verify.runs": [r.get("seed") for r in verify.get("runs") or []]}  # fmt: skip
    return {k: [int(s) for s in v if s is not None] for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from halo_env import bank_gate, sft_build

    raw = Path(args.rows).read_bytes()
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    allow = json.loads(Path(args.manifest).read_text())["sources_allowlist"]
    gate = bank_gate.Gate()
    findings: list[dict] = []
    sources: Counter = Counter()
    seeds_checked, max_seed = 0, -1
    for row in rows:
        kind = str(row.get("source") or "").partition(":")[0]
        sources[f"{row.get('source')} | answer by {row.get('teacher_model') or 'program'}"] += 1
        why = sft_build.refusal(row, allow)
        if why:
            findings.append({"id": row["id"], "check": "allowlist", "why": why})
        for hit in gate.row_hits(row):
            findings.append({"id": row["id"], "check": "eval_bank_text", "why": hit})
        if row.get("category") != "compile":
            if kind != "general":
                findings.append({"id": row["id"], "check": "source", "why": f"a non-script row from {row.get('source')!r}"})
            continue
        prov = json.loads(row.get("provenance") or "{}")
        if kind not in SCRIPT_WRITERS or prov.get("by") != SCRIPT_WRITERS[kind]:
            findings.append({"id": row["id"], "check": "script_writer", "why": f"{row.get('source')!r} by {prov.get('by')!r}"})
        if kind == "teacher" and row.get("teacher_model") != SCRIPT_WRITERS["teacher"]:
            findings.append({"id": row["id"], "check": "script_writer", "why": f"teacher_model {row.get('teacher_model')!r}"})
        try:  # curated and composed families alike
            split = halo_worlds.get(row.get("family_id")).split
        except KeyError:
            split = None
        if split != "train":
            findings.append({"id": row["id"], "check": "family_split", "why": f"{row.get('family_id')} is {split}"})
        named = seeds_of(prov)
        if not named["prompt_seed"] or not named["verify.runs"]:
            findings.append({"id": row["id"], "check": "seeds", "why": "no prompt seed or no verification seeds recorded"})
        for field, seeds in named.items():
            for seed in seeds:
                seeds_checked += 1
                max_seed = max(max_seed, seed)
                if not 0 <= seed < core.TRAIN_SEED_LIMIT:
                    findings.append({"id": row["id"], "check": "seed", "why": f"{field} {seed} is not a training seed"})
    result = {"check": "rows_provenance", "ok": not findings, "rows": len(rows), "rows_sha256": hashlib.sha256(raw).hexdigest(),
              "worlds_fingerprint": judged_text_check.worlds_fingerprint(), "train_seed_limit": core.TRAIN_SEED_LIMIT,
              "script_rows": sum(1 for r in rows if r.get("category") == "compile"), "seeds_checked": seeds_checked,
              "max_seed": max_seed, "eval_bank_keys": len(gate.keys), "sources": dict(sorted(sources.items())),
              "findings_by_check": dict(Counter(f["check"] for f in findings)), "findings": findings[:200]}  # fmt: skip
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "findings"}, indent=1))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
