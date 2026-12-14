"""The CPU training preflight (lead 12-06, every fit from now on): before any GPU, the combined training rows go 100%
through the trainer's own data path, and any error refuses the launch.

On one rows file (the file the fit uploads) and the fit's SFT yaml:

- ``message_shape``: every message of every row is judge_rows.message's five keys in order (role and content
  strings, thinking null, tool_calls null or a list, tool_call_id null or a string). A row with another shape makes
  datasets type the whole messages column as Json (GATE-PAIRS-v2 attempt 011101 died on exactly this in the DPO map;
  Halo's SFT path tokenizes it the same today, which is no reason to train on it).
- ``features``: Halo's loader (``load_datasets``, the yaml's split) types ``messages`` as a list of those five fields,
  never Json.
- ``tokenize``: every row of both splits through the same per-row chat-template tokenizer Halo maps
  (``HaloText.tokenize_row``); an exception on any row is a problem, and rows Halo drops for length are counted.
- ``pack``: Halo's ``_prepare_text_data`` (tokenize, coordinated pack, its collator), then every train pack through
  that collator in per-device batches. With a weight table (``--table``/``--weight``: wce_sft's path) the collator is
  wce_sft.as_weighted's, typed weights included: every batch must carry ``loss_weight`` (and ``loss_span_type`` for a
  typed table), and every train-split table document must be matched at least once.
- ``r5bank_guard``: halo_env.r5bank_guard's conflicts and the FRESH-BLOCK fence on the rows: 0.

Prints one line ``PREFLIGHT <json>`` last (counts only, no row text) and exits 0 iff ``ok``. Needs HALO_ROOT and the
CPU venv with Halo's dependencies.

    HALO_ROOT=<halo> python -B recipe/train_preflight.py --rows ROWS.jsonl --config recipe/qwen3.8-27b/r4_sft.yaml \\
        [--table TABLE.json --weight 32]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

RECIPE = Path(__file__).resolve().parent
WORK = RECIPE.parent
for _p in (RECIPE, RECIPE / "verify", WORK / "halo_env", WORK / "worlds", WORK / "modal_launch"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MESSAGE_KEYS = ("role", "content", "thinking", "tool_calls", "tool_call_id")  # judge_rows.message (test: equal)


def rows_of(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]  # U+2028 is text


def message_shape_problems(rows: list[dict]) -> list[str]:
    out = []
    for n, row in enumerate(rows):
        msgs = row.get("messages") if isinstance(row, dict) else None
        if not isinstance(msgs, list) or not msgs:
            out.append(f"row {n}: no messages list")
            continue
        for k, m in enumerate(msgs):
            if not isinstance(m, dict) or tuple(m) != MESSAGE_KEYS or not isinstance(m["role"], str) or \
                    not isinstance(m["content"], str) or m["thinking"] is not None or \
                    not (m["tool_calls"] is None or isinstance(m["tool_calls"], list)) or \
                    not (m["tool_call_id"] is None or isinstance(m["tool_call_id"], str)):
                out.append(f"row {n} ({str(row.get('id'))[:80]}) message {k}: keys "
                           f"{list(m) if isinstance(m, dict) else type(m).__name__}")
    return out


def feature_problems(ds) -> list[str]:
    out = []
    for split in ds:
        feat = ds[split].features.get("messages")
        inner = getattr(feat, "feature", None)
        if not isinstance(inner, dict) or tuple(inner) != MESSAGE_KEYS:
            out.append(f"{split}: datasets types messages as {type(feat).__name__}({type(inner).__name__}), "
                       f"not a list of {list(MESSAGE_KEYS)}")
    return out


def r5bank_problems(rows: list[dict], path: Path) -> list[str]:
    try:
        from halo_env import r5bank_guard, train_fence
    except Exception as e:  # noqa: BLE001 - fail closed
        return [f"r5bank_guard / train_fence cannot be imported ({type(e).__name__})"]
    return list(r5bank_guard.Guard().conflicts(rows, path)) + list(train_fence.conflicts(rows, path))


def run(rows_path: Path, config: Path, table: Path | None = None, weight: float | None = None,
        halo=None) -> dict[str, Any]:
    """The preflight record (module doc); ``halo`` is a HaloText for ``config`` (built here when None)."""
    rows_path = Path(rows_path)
    raw = rows_path.read_bytes()
    rows = rows_of(raw)
    rec: dict[str, Any] = {"rows": len(rows), "config": str(config), "table": str(table) if table else None,
                           "weight": weight, "problems": {}}
    probs = rec["problems"]

    def add(stage, items):
        if items:
            probs[stage] = list(items)[:20] + ([f"... {len(items) - 20} more"] if len(items) > 20 else [])
        rec.setdefault("counts", {})[stage] = len(items)

    add("message_shape", message_shape_problems(rows))
    add("r5bank_guard", r5bank_problems(rows, rows_path))
    stage = "halo"
    try:
        if halo is None:
            from halo_text import HaloText

            halo = HaloText(Path(config).resolve())
        add("halo_config", list(halo.problems))
        stage = "load"
        ds = halo.load([rows_path])
        rec["split"] = {s: len(ds[s]) for s in ds}
        add("features", feature_problems(ds))
        stage = "tokenize"
        bad, dropped, tokenized = [], 0, 0
        for split in ds:
            for i, row in enumerate(ds[split]):
                try:
                    tok = halo.tokenize_row(row)
                except Exception as e:  # noqa: BLE001 - every row's failure is reported
                    bad.append(f"{split} row {i} ({str(row.get('id'))[:80]}): {type(e).__name__}")
                    continue
                tokenized += 1
                dropped += 0 if halo.kept(tok) else 1
        rec.update(tokenized=tokenized, dropped_over_max_length=dropped)
        add("tokenize", bad)
        stage = "pack"
        packs, _, collator = halo.prepare(ds)
        rec["packs"] = len(packs)
        docs = None
        seen_file = None
        if table is not None:
            import wce_sft as wce

            docs = wce.load_table(table)
            seen_dir = tempfile.mkdtemp(prefix="preflight-seen-")
            seen_file = Path(seen_dir) / "seen.jsonl"
            collator = wce.as_weighted(collator, docs, float(weight), str(seen_file))
        bs = halo.sft.per_device_train_batch_size
        batches, missing = 0, []
        for start in range(0, len(packs), bs):
            batch = collator([packs[i] for i in range(start, min(start + bs, len(packs)))])
            batches += 1
            if docs is not None:
                import wce_sft as wce

                need = [wce.WEIGHT_KEY] + ([wce.TYPE_KEY] if any("types" in d for d in docs.values()) else [])
                missing += [f"batch {batches}: no {k}" for k in need if k not in batch]
        rec["batches"] = batches
        add("collate", missing)
        if docs is not None:
            seen = {}
            if seen_file.exists():
                for line in seen_file.read_text().splitlines():
                    k = json.loads(line)["key"]
                    seen[k] = seen.get(k, 0) + 1
            train = [k for k, d in docs.items() if d.get("split") == "train"]
            unseen = sorted(str(docs[k]["id"]) for k in train if not seen.get(k))
            rec["weighted"] = {"train_docs": len(train), "train_docs_seen": len(train) - len(unseen),
                               "matches": sum(seen.values()), "typed": any("types" in d for d in docs.values())}
            add("weights", [f"{len(unseen)} train-split table documents matched by no pack: {unseen[:5]}"] if unseen else [])
    except Exception as e:  # noqa: BLE001 - any error refuses the launch
        tb = traceback.extract_tb(e.__traceback__)
        where = f"{Path(tb[-1].filename).name}:{tb[-1].lineno}" if tb else "?"
        add(f"error_{stage}", [f"{type(e).__name__} at {where}"])
    rec["ok"] = not probs
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--table", type=Path)
    ap.add_argument("--weight", type=float)
    a = ap.parse_args(argv)
    if (a.table is None) != (a.weight is None):
        ap.error("--table and --weight go together")
    rec = run(a.rows, a.config, a.table, a.weight)
    print("PREFLIGHT " + json.dumps(rec, sort_keys=True), flush=True)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
