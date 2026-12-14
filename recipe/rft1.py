"""RFT-1: what its rebuild pins, and the zero-GPU verifier that checks the pins (recipe/valid_jev3.py's, for RFT-1).

RFT-1 is VALID-JEV-3 with the stage-1 rows and the fit's retention rows changed; the stages, settings and judge items
are VALID-JEV-3's. Stock Qwen3.8-27B -> a LoRA SFT that trains only each row's last assistant turn -> fold -> the
JEV-3c Brier fit on that fold -> fold. ``recipe/run_stage.py order rft1`` prints the commands, and
``bash recipe/rft1_chain.sh`` runs this verifier and then the four stages.

Stage 1 is DOSE3 v3.2's 201 replay rows and 80 runtime-options rows (byte for byte as JSON) plus 101 scripts written
by STOCK Qwen3.8-27B: first-shot answers sampled on 380 train-split tasks (``recipe/valid1/build_rft1_tasks.py``,
``modal_launch/rft1_sample_modal.py``; temperature 0.8, no repair turn) and kept only by deterministic verifiers
(``recipe/valid1/verify_rft1_samples.py``: the AgentRun compiler first shot, the world checker on two train seeds,
a QuickJS run, ``clean_rows.py check --sft``), then by the guards and filters of
``recipe/valid1/build_rft1_both_arms.py``. The verifier's kept rows ship as
``qwen3.8-27b/data/rft1/verified_kept.jsonl.gz`` with its report. The fit's bundle is the JEV-3c bundle's 594 judge
items and 62 JS and plumbing scripts (equal to ``qwen3.8-27b/jev3c/stage2.rows.jsonl``'s) with RFT-1's 342 one-turn
rows as retention.

    python3 recipe/rft1.py verify [--receipt FILE] [--no-split]
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _d in ("worlds", "halo_env", "bridge", "modal_launch"):
    if str(ROOT / _d) not in sys.path:
        sys.path.insert(0, str(ROOT / _d))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import valid_jev3 as vj3  # noqa: E402  (the stages, the stage-1 settings and the fit settings RFT-1 shares)

STOCK = vj3.STOCK
STAGE1_ROWS = {"path": "recipe/qwen3.8-27b/data/rft1/messages.jsonl", "rows": 382,
               "sha256": "33a6b68c78a5a6de64f7a9c1713676d236170376a8a82121e14f7347d90b520c"}
RETENTION = {"path": "recipe/qwen3.8-27b/data/rft1/retention.messages.jsonl", "rows": 342,
             "sha256": "5ff2f07e6d653114dc9419a5312487ce6803752f7fafb39b532e5d4cee289837"}
BUNDLE = {"path": "recipe/qwen3.8-27b/rft1/stage2.rows.jsonl", "rows": 998,
          "sha256": "babe9c059285ccf29ed3b8949d58727a22f24ad22ddf7decc069047ff6d2c8f0"}
# The verifier's kept rows, gzipped; the pin is the unpacked bytes' (the verifier's report records the same sha256).
KEPT = {"path": "recipe/qwen3.8-27b/data/rft1/verified_kept.jsonl.gz", "rows": 534,
        "sha256": "fbddf6ee284a7cb4fde810c516a2e910217a28853f5ea118b1c2d7cc2e091659"}
TASKS = {"path": "recipe/qwen3.8-27b/data/rft1/rft1_tasks.jsonl", "rows": 380,
         "sha256": "6073c9d81e248c511adf0816efa9400612f75ff307437f41d2cbc97b8a7ff9de"}
# The frozen probe the builder keeps every tool name of out of the rows (recipe/valid1/dynamic_probe.py): its taskset digest.
PROBE_TASKSET_SHA256 = "dfd5bf82fb710660d688b23297cfb34c3d765922999382b061fec15e17cae463"
KEPT_REPORT = {"path": "recipe/qwen3.8-27b/data/rft1/verify_report.json",
               "sha256": "f3a31abeae2753e0475feabc47dfa48dc5274e459e6417ea569c91cf18175081"}
STAGE1_CONFIG = "recipe/qwen3.8-27b/rft1_sft.yaml"
FIT_CONFIG = "recipe/qwen3.8-27b/rft1_fit.json"
STAGE1_EFFECTIVE = vj3.STAGE1_EFFECTIVE  # VALID-JEV-3's stage-1 settings; only the rows differ
STAGE1_KEEP_STEP = 51  # 3 epochs, 51 updates; the run saved 10 20 30 40 50 51 and folded 51
# Halo splits the 382 rows with test_size 0.01 at seed 42; these four are held out (the stage-1 run's record).
SPLIT_IDS = [
    "rtopts-valid/rtopts.clinic.5005",
    "rft1-stock/compose_plumb/gen.fleet.licence_check__not_planned-licence_expired-grade_mismatch/s331/k2",
    "rft1-stock/compose_plumb/gen.claims.stale_followup__closed-already_urgent-stale-waiting_days-state/s320/k7",
    "replay320/tool_use/call/048",
]
# The JEV-3c fit over RFT-1's bundle: VALID-JEV-3's FIT_CFG with the 404 retention rows (342 + 62).
FIT_CFG = {**vj3.FIT_CFG, "loss": {**vj3.FIT_CFG["loss"], "n_ret": 404}}
# Derived on CPU from the bundle by calibration_schedule (brier_train.schedule); the s42 fit record holds the same.
SCHEDULE = {"sha256": "2005d7d9d2a9e6bbabde83686062f6adf7b8cfbbdafad0d5f78850c6493eb6a2", "total_steps": 72,
            "steps_per_epoch": 36, "trained_items": 562, "holdout_items": 32}
STAGE1_SOURCES = {"self-replay": 201, "runtime-options-valid": 40, "runtime-options-repair": 40,
                  "rft1-stock-compose_plumbing": 60, "rft1-stock-compose_judged": 33, "rft1-stock-core_plumbing": 3,
                  "rft1-stock-filter_write": 5}
COMPOSITION = {"stage1_from_dose3_v32": 281, "stage1_from_kept": 101, "items_equal_jev3c": 594,
               "jev_scripts_equal_jev3c": 62, "retention_equal_rft1_retention": 342}
# The original runs' digests (reported beside a rebuild, never gated): stage 1's kept adapter and merge, and the s42
# fit's adapter and fold (its schedule digest is SCHEDULE's).
COMPARISON = {
    "label": "RFT-1 s42",
    "stage1": {"merge_serving_digest": "15cc44756c0722df5966b427508ab2ca58ddad09ec5ec109094a35a72a1e8331",
               "adapter_sha256": "c5606a143292b1e28bd2dc8f49d7a1a6751fbc2975ede77f9a4912381f46713a",
               "final_step": STAGE1_KEEP_STEP, "record": "stage-1 run record (RFT-1's rows, last assistant only)"},
    "fit": {"merge_serving_digest": "e4997fbf2a3655f278b6518a28b3ff3f6db0eb94118ce6b29b26d9f07338075f",
            "adapter_sha256": "73c39ec83c3d525320e16e4aafbfd9e1d2efb0177f6c4a358a6c79132e0707b1",
            "schedule_sha256": SCHEDULE["sha256"], "record": "RFT-1 stage-2 seed-42 fit and CPU fold"},
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def jsonl(data: bytes) -> list[dict]:
    return [json.loads(x) for x in data.decode().splitlines() if x.strip()]


def read(root: Path, pin: dict) -> bytes | None:
    path = root / pin["path"]
    if not path.is_file():
        return None
    data = path.read_bytes()
    return gzip.decompress(data) if pin["path"].endswith(".gz") else data


def row_files(root: Path = ROOT) -> dict:
    """Each pinned file by sha256 (a .gz by its unpacked bytes) and the row files by count."""
    out = {}
    for name, pin in (("stage1_rows", STAGE1_ROWS), ("retention", RETENTION), ("bundle", BUNDLE), ("kept", KEPT),
                      ("tasks", TASKS)):
        data = read(root, pin)
        got = sha256_bytes(data) if data is not None else None
        n = sum(1 for x in data.splitlines() if x.strip()) if data is not None else None
        out[name] = {"path": pin["path"], "sha256": got, "pin": pin["sha256"], "rows": n,
                     "ok": got == pin["sha256"] and n == pin["rows"]}
    data = read(root, KEPT_REPORT)
    report = json.loads(data) if data is not None else {}
    out["kept_report"] = {"path": KEPT_REPORT["path"], "ok": data is not None and sha256_bytes(data) == KEPT_REPORT["sha256"]
                          and report.get("kept_jsonl_sha256") == KEPT["sha256"]
                          and report.get("kept_rows_dedup") == KEPT["rows"]}
    return {"ok": all(v["ok"] for v in out.values()), "files": out}


def stage1_config(root: Path = ROOT) -> dict:
    import yaml

    cfg = yaml.safe_load((root / STAGE1_CONFIG).read_text())
    paths = {"chat_template", "dataset", "output_dir"}
    diff = {k: [cfg.get(k), v] for k, v in STAGE1_EFFECTIVE.items() if cfg.get(k) != v}
    extra = sorted(set(cfg) - set(STAGE1_EFFECTIVE) - paths)
    data_ok = cfg.get("dataset") == [STAGE1_ROWS["path"]]
    return {"ok": not diff and not extra and data_ok, "differs": diff, "extra_keys": extra, "dataset_ok": data_ok,
            "train_on_last_assistant_only": cfg.get("train_on_last_assistant_only")}


def split_ids(root: Path = ROOT) -> dict:
    try:
        from halo.data.sources.loading import load_datasets
    except ImportError as e:
        return {"ok": False, "ran": False, "error": f"Halo's loader is not importable ({e}); set HALO_ROOT on PYTHONPATH"}
    d = load_datasets([str(root / STAGE1_ROWS["path"])], 0.01, None, conversation_field="messages", seed=42,
                      template_columns={"tools_field": "tools"})
    got = list(d["test"]["id"])
    return {"ok": got == SPLIT_IDS, "ran": True, "ids": got, "train_rows": len(d["train"]), "test_rows": len(d["test"])}


def fit_settings(root: Path = ROOT) -> dict:
    return json.loads((root / FIT_CONFIG).read_text())


def calibration_schedule(root: Path = ROOT) -> dict:
    """The fit's schedule and config from the bundle at rft1_fit.json's settings, as valid_jev3.calibration_schedule."""
    from dataclasses import asdict

    import brier_preflight as bp
    import brier_rows as br
    import brier_train as btr

    fs = fit_settings(root)
    items, ret = br.read_rows((root / BUNDLE["path"]).read_bytes())
    trained, held = btr.split_holdout(items)
    cfg = btr.cfg_for(trained, ret, loss_over=fs["loss_over"], **fs["train"])
    plan = btr.schedule([it["id"] for it in trained], [r["id"] for r in ret], cfg)
    got = {"sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(), "total_steps": len(plan),
           "steps_per_epoch": -(-len(trained) // cfg.items_per_step), "trained_items": len(trained),
           "holdout_items": len(held)}
    cfg_got = json.loads(json.dumps(asdict(cfg)))
    problems = bp.item_problems(items, allow_fixed_labels=bool(fs["loss_over"].get("allow_fixed_labels")))
    rows_ok = fs["rows"] == BUNDLE["path"] and fs["rows_sha256"] == BUNDLE["sha256"]
    same_as_vj3 = {k: v for k, v in fs.items() if k not in ("arm", "about", "rows", "rows_sha256")} == \
        {k: v for k, v in vj3.fit_settings(root).items() if k not in ("arm", "about", "rows", "rows_sha256")}
    return {"ok": got == SCHEDULE and cfg_got == FIT_CFG and not problems and rows_ok and same_as_vj3,
            "schedule": got, "pin": SCHEDULE, "fit_cfg_ok": cfg_got == FIT_CFG, "item_problems": len(problems),
            "fit_config_rows_ok": rows_ok, "settings_same_as_valid_jev3": same_as_vj3}


def composition(root: Path = ROOT) -> dict:
    """What stage 1 and the bundle are made of, against the files they were made from: DOSE3 v3.2's rows and the
    verifier's kept rows for stage 1; the JEV-3c bundle's items and scripts and RFT-1's retention rows for the fit."""
    s1 = jsonl(read(root, STAGE1_ROWS))
    v32 = {r["id"]: r for r in jsonl(read(root, vj3.STAGE1_ROWS))}
    kept = {r["id"]: r for r in jsonl(read(root, KEPT))}
    stock = [r for r in s1 if r["source"].startswith("rft1-stock-")]
    s2 = jsonl(read(root, BUNDLE))
    j3c = jsonl(read(root, vj3.BUNDLE))
    j_items = {r["id"]: r for r in j3c if r.get("kind") != "retention"}
    j_scripts = {r["id"]: r for r in j3c if r.get("kind") == "retention" and r["id"].startswith("jev/")}
    items = [r for r in s2 if r.get("kind") != "retention"]
    ret = [r for r in s2 if r.get("kind") == "retention"]
    key = lambda m: json.dumps(m, sort_keys=True)  # noqa: E731
    want_ret = collections.Counter(key(r["messages"]) for r in jsonl(read(root, RETENTION)))
    got_ret = collections.Counter(key(r["messages"]) for r in ret if not r["id"].startswith("jev/"))
    got = {"stage1_from_dose3_v32": sum(r == v32.get(r["id"]) for r in s1),
           "stage1_from_kept": sum(r["id"] in kept and (r["messages"], r.get("tools")) == (kept[r["id"]]["messages"],
                                                                                         kept[r["id"]].get("tools"))
                                   for r in stock),
           "items_equal_jev3c": sum(r == j_items.get(r["id"]) for r in items),
           "jev_scripts_equal_jev3c": sum(r == j_scripts.get(r["id"]) for r in ret if r["id"].startswith("jev/")),
           "retention_equal_rft1_retention": sum(got_ret.values()) if got_ret == want_ret else -1}
    sources = dict(collections.Counter(r["source"] for r in s1))
    accounted = got["stage1_from_dose3_v32"] + got["stage1_from_kept"] == len(s1) and len(items) + len(ret) == len(s2)
    return {"ok": got == COMPOSITION and sources == STAGE1_SOURCES and accounted, "got": got, "want": COMPOSITION,
            "stage1_sources": sources}


def probe() -> dict:
    """The frozen probe's taskset, generated by its code, against its digest."""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "valid1"))
    import dynamic_probe

    got = dynamic_probe.probe_taskset_sha256()
    return {"ok": got == PROBE_TASKSET_SHA256, "taskset_sha256": got, "pin": PROBE_TASKSET_SHA256}


def verify(root: Path = ROOT, with_split: bool = True) -> dict:
    receipt = {"rft1_verify": 1, "stock": STOCK, "split_checked": with_split, "row_files": row_files(root),
               "valid_jev3_inputs": vj3.row_files(root), "stage1_config": stage1_config(root),
               "calibration_schedule": calibration_schedule(root), "composition": composition(root), "probe": probe(),
               "split": split_ids(root) if with_split else {"ok": True, "ran": False, "skipped": "--no-split"},
               "comparison_only": COMPARISON}
    receipt["ok"] = all(receipt[k]["ok"] for k in ("row_files", "valid_jev3_inputs", "stage1_config",
                                                  "calibration_schedule", "composition", "probe", "split"))
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("verify",))
    ap.add_argument("--receipt", default="", help="also write the receipt here")
    ap.add_argument("--no-split", action="store_true", help="skip Halo's split check (recorded in the receipt)")
    args = ap.parse_args(argv)
    receipt = verify(ROOT, with_split=not args.no_split)
    text = json.dumps(receipt, indent=1, sort_keys=True) + "\n"
    if args.receipt:
        Path(args.receipt).write_text(text)
    print(text, end="")
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
