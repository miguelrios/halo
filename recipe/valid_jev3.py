"""VALID-JEV-3: what its rebuild pins, and the zero-GPU verifier that checks the pins.

VALID-JEV-3 is stock Qwen3.8-27B -> a LoRA SFT on DOSE3 v3.2 that trains only each row's last assistant turn -> fold
-> the JEV-3c Brier fit on that fold -> fold. ``recipe/run_stage.py order valid-jev3`` prints the commands, and
``bash recipe/valid_jev3_chain.sh`` runs this verifier and then the four stages. Every stage takes the previous
stage's LOCAL output as its parent, reference and fold base; nothing here names a Modal volume or reads a run receipt.

The JEV-3c fit is BA4's Brier fit (modal_launch/brier_local.py, the same brier_train.fit) with three changes, all in
``qwen3.8-27b/vj3_fit.json``: the rows are the JEV-3c bundle (594 judge items: 300 of BA4-clean's choice items, 114
pick, 100 yes/no and 80 score items; 379 retention rows: DOSE3 v3.2's 317 one-turn rows, 26 JS workflow scripts, 36
plumbing scripts), ``allow_fixed_labels`` (a yes/no or score item is one row in its options' own order, not rotated),
and learning rate 6e-5 with retention weight 0.5.

The values from the original runs (the stage-1 run's adapter and merge, the s42 fit's adapter and fold) are
COMPARISON values: a rebuild is reported beside them and never gated on them. The gates are the inputs: the row files,
the split, the stage-1 config, and the fit configuration with its schedule, recomputed from the rows.

    python3 recipe/valid_jev3.py verify [--receipt FILE] [--no-split]

``verify`` needs no GPU (torch on CPU for the schedule; Halo's loader for the split, HALO_ROOT on PYTHONPATH; the check
fails, never skips, when the loader is missing unless ``--no-split`` is given, which the receipt records).

The rows are not rebuilt here. DOSE3 v3.2 rebuilds with ``recipe/dose3_v31.py --kind dose3-v3.2`` from DOSE3 v2 and the
runtime-options pairs (``recipe/runtime_options.py``), which needs the AgentRun compiler; the JEV-3c bundle's builders
are under ``recipe/jev_track/``. ``verify`` checks what each file is made of against the files it was made from
(``bundle_composition``).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _d in ("worlds", "halo_env", "bridge", "modal_launch"):  # halo_worlds for the plumbing check, brier_* for the fit
    if str(ROOT / _d) not in sys.path:
        sys.path.insert(0, str(ROOT / _d))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ba4  # noqa: E402  (recipe/ba4.py: the stock pin and DOSE3's effective config, which stage 1 extends)

STOCK = ba4.STOCK
STAGE1_ROWS = {"path": "recipe/qwen3.8-27b/data/dose3-valid32/messages.jsonl", "rows": 357,
               "sha256": "13dc03e9f0f0b39385e23f11fea7766410d37def58266871c9bffbd0783f8e47"}
STAGE1_RECORD = {"path": "recipe/qwen3.8-27b/data/dose3-valid32/record.json",
                 "sha256": "1f82282c6a5488da6b5a354138771b715635dff101d4f0e0abf6cb412dd31fe1"}
RETENTION = {"path": "recipe/qwen3.8-27b/data/dose3-valid32/retention.messages.jsonl", "rows": 317,
             "sha256": "a3108d57d20fddffc563954c6c30238c0d017572018ce6a6035543e04202fde3"}
BUNDLE = {"path": "recipe/qwen3.8-27b/jev3c/stage2.rows.jsonl", "rows": 973,
          "sha256": "3ec45707e7ad6e6277d23105f9f5b9ddb9fad9c7db96297dc8b39c394a04ff82"}
BA4_ROWS = ba4.BRIER_ROWS  # BA4-clean's Brier rows: 300 of their items are in the bundle, byte for byte as JSON
# The bundle builders' other inputs (recipe/jev_track/): the J3 train items (build_jev_brier_rows.py) and the J1 JS
# workflow scripts (build_jev_js_sft.py). The 36 plumbing scripts are halo_worlds.compose train families' own scripts.
J3_ITEMS = {"path": "recipe/jev_track/artifacts/j3_all_train.jsonl", "rows": 796,
            "sha256": "2ff0f43c428b8141cc3a5c4b3ff476edf2009012e6ca5f7258177dbe6202e1d3"}
J1_SCRIPTS = {"path": "recipe/jev_track/artifacts/j1_js_sft.jsonl", "rows": 51,
              "sha256": "655f72ed2f73304daff170e241d914261d5bcaa244f9b68175dc02d1bdacd72c"}
STAGE1_CONFIG = "recipe/qwen3.8-27b/vj3_sft.yaml"
FIT_CONFIG = "recipe/qwen3.8-27b/vj3_fit.json"
# Stage 1's effective SFT config: the run's sft_config less its container paths (chat_template, dataset, output_dir),
# which is DOSE3's (ba4.DOSE3_EFFECTIVE, lora_dropout the inherited 0.05) plus last-assistant-only training. Halo's
# train_on_completions_only, which last-assistant-only requires, is on by default.
STAGE1_EFFECTIVE = {**ba4.DOSE3_EFFECTIVE, "train_on_last_assistant_only": True}
STAGE1_KEEP_STEP = 48  # 3 epochs, 48 updates; the run saved 10 20 30 40 48 and folded 48
# Halo splits the 357 rows with test_size 0.01 at seed 42; these four are held out (the stage-1 run's record).
SPLIT_IDS = [
    "bmin/gen.grants.panel_declaration__direct_conflict-minor_interest-pending-application_ids/1004#0",
    "bmin/gen.repairs.data_handling__backup_too_large-backup-locked_device-wipe-storage_gb/1003#0",
    "bmin/gen.fleet.trip_closeout__damage-nothing_to_pay-over_trip_cap-delay_compensated-approved-with_receipt-expenses/1002#3",
    "replay320/instruction_following/054",
]
# The JEV-3c fit as brier_train.cfg_for builds it from vj3_fit.json over the bundle: the loss counts are the trained
# items' (562 of 594; 32 held out for the letter-drift read) and the 379 retention rows.
FIT_CFG = {"epochs": 2, "learning_rate": 6e-05, "warmup_steps": 4, "items_per_step": 16, "micro_rows": 20, "seed": 42,
           "lora_r": 64, "lora_alpha": 128,
           "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
           "max_grad_norm": 1.0, "ref_batch": 20, "gradient_checkpointing": True,
           "loss": {"w_brier": 1.0, "w_kl": 4.0, "w_rot": 0.25, "w_ret": 0.5, "n_items": 562, "n_clear": 361,
                    "n_ret": 379, "anchor_mask": "clear", "allow_fixed_labels": True}}
# Derived on CPU from the bundle by calibration_schedule below (brier_train.schedule); the recipe card records the s42
# fit's schedule digest as d6f48d04b4c1, the prefix of this one.
SCHEDULE = {"sha256": "d6f48d04b4c13fa664ec54732c7443db9c3a8aae45c70fea181f296540338dd3", "total_steps": 72,
            "steps_per_epoch": 36, "trained_items": 562, "holdout_items": 32}
# What the bundle is made of (bundle_composition): item and retention ids by prefix.
COMPOSITION = {"items": 594, "retention": 379, "ba4_clean_items": 300,
               "j3": {"pick": 114, "noul": 100, "score": 80}, "dose3_v32_retention": 317, "j1_scripts": 26,
               "plumbing_scripts": 36}
PROVENANCE = {"j3_items_equal_artifact": 294, "j1_scripts_equal_artifact": 26, "plumbing_scripts_equal_compose": 36}
# Provenance and comparison only. The two training images the original runs used (Modal image ids); a local rebuild
# runs the image compose.env pins.
IMAGES = {"train": ba4.IMAGES["train"], "modal_stage1_and_fit": "im-VWDm1h4DWM3KIlk8xsnbY0"}
# The original runs' digests: the stage-1 SFT's kept adapter and its merge, and the s42 fit's adapter and its fold.
# A rebuild is reported beside them; nothing gates on them (a bf16 FSDP retrain is not expected to reproduce the bytes).
COMPARISON = {
    "label": "VALID-JEV-3 s42",
    "stage1": {"merge_serving_digest": "23ff0b0ff21b502e8e48a119478c27fd6554741f4c67a338b7011ad90fb5f055",
               "adapter_sha256": "6e88000082109040034e3253e189c1e74804a92c6d577555b0b84fbcd670edbc",
               "final_step": STAGE1_KEEP_STEP, "record": "stage-1 run record (DOSE3 v3.2, last assistant only)"},
    "fit": {"merge_serving_digest": "83678d8e6911b322364ce7f6ecf43f0790805a60ec081b2a28975de7c8e11317",
            "adapter_sha256": "56fc2278df2f53b628886d9c63da5310f8a5ba5cb0175fcb2a6d277dfafb7411",
            "schedule_sha256": SCHEDULE["sha256"], "record": "JEV-3c stage-2 seed-42 fit and CPU fold"},
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def row_files(root: Path = ROOT) -> dict:
    """Each row file and the dose record by sha256, and the row files by count."""
    out = {}
    for name, pin in (("stage1_rows", STAGE1_ROWS), ("retention", RETENTION), ("bundle", BUNDLE),
                      ("stage1_record", STAGE1_RECORD), ("j3_items", J3_ITEMS), ("j1_scripts", J1_SCRIPTS)):
        path = root / pin["path"]
        got = sha256_file(path) if path.is_file() else None
        entry = {"path": pin["path"], "sha256": got, "pin": pin["sha256"], "ok": got == pin["sha256"]}
        if "rows" in pin:
            n = sum(1 for x in path.read_bytes().splitlines() if x.strip()) if path.is_file() else None
            entry.update(rows=n, ok=entry["ok"] and n == pin["rows"])
        out[name] = entry
    return {"ok": all(v["ok"] for v in out.values()), "files": out}


def stage1_config(root: Path = ROOT) -> dict:
    """vj3_sft.yaml against STAGE1_EFFECTIVE on every key, with its dataset the pinned rows file."""
    import yaml

    cfg = yaml.safe_load((root / STAGE1_CONFIG).read_text())
    paths = {"chat_template", "dataset", "output_dir"}
    diff = {k: [cfg.get(k), v] for k, v in STAGE1_EFFECTIVE.items() if cfg.get(k) != v}
    extra = sorted(set(cfg) - set(STAGE1_EFFECTIVE) - paths)
    data_ok = cfg.get("dataset") == [STAGE1_ROWS["path"]]
    return {"ok": not diff and not extra and data_ok, "differs": diff, "extra_keys": extra, "dataset_ok": data_ok,
            "train_on_last_assistant_only": cfg.get("train_on_last_assistant_only")}


def split_ids(root: Path = ROOT) -> dict:
    """The held-out ids Halo's loader gives for the stage-1 rows, against SPLIT_IDS in order."""
    try:
        from halo.data.sources.loading import load_datasets
    except ImportError as e:
        return {"ok": False, "ran": False, "error": f"Halo's loader is not importable ({e}); set HALO_ROOT on PYTHONPATH"}
    d = load_datasets([str(root / STAGE1_ROWS["path"])], 0.01, None, conversation_field="messages", seed=42,
                      template_columns={"tools_field": "tools"})
    got = list(d["test"]["id"])
    return {"ok": got == SPLIT_IDS, "ran": True, "ids": got, "matched_in_order": sum(a == b for a, b in zip(got, SPLIT_IDS)),
            "of": len(SPLIT_IDS), "train_rows": len(d["train"]), "test_rows": len(d["test"])}


def fit_settings(root: Path = ROOT) -> dict:
    return json.loads((root / FIT_CONFIG).read_text())


def calibration_schedule(root: Path = ROOT) -> dict:
    """The fit's step schedule from the bundle (brier_train.schedule over the trained items and the retention rows) at
    vj3_fit.json's settings: its sha256 and step counts against SCHEDULE, the fit config against FIT_CFG, and every
    item well formed with fixed labels allowed (brier_preflight.item_problems)."""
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
    return {"ok": got == SCHEDULE and cfg_got == FIT_CFG and not problems and rows_ok, "schedule": got, "pin": SCHEDULE,
            "fit_cfg_ok": cfg_got == FIT_CFG, "fit_cfg_differs": {k: [cfg_got.get(k), v] for k, v in FIT_CFG.items()
                                                                  if cfg_got.get(k) != v},
            "item_problems": len(problems), "fit_config_rows_ok": rows_ok}


def plumbing_scripts_from_compose(rows: list[dict]) -> int:
    """How many plumbing retention rows answer with their halo_worlds.compose train family's own script (the row id
    names the family): the builder emitted ``fam.script()`` and verified it on both executors."""
    try:
        from halo_worlds import compose
    except ImportError:
        return -1
    fams = {f.id: f for f in compose.families()}
    n = 0
    for r in rows:
        f = fams.get(r["id"].split("/")[3]) if r["id"].count("/") >= 3 else None
        last = r["messages"][-1]
        n += bool(f is not None and f.split == "train" and last["role"] == "assistant"
                  and last["content"] == f.script().strip() + "\n")
    return n


def bundle_composition(root: Path = ROOT) -> dict:
    """What the bundle is made of, against the files it was made from: BA4-clean's items equal as JSON to the shipped
    Brier rows' items, DOSE3 v3.2's retention rows equal as a multiset of message lists to its retention file, the J3
    items equal as JSON to the J3 builder's train items, the J1 scripts' messages equal to the J1 builder's rows, and
    the plumbing scripts equal to their compose families' scripts (halo_worlds on the path: worlds/)."""
    rows = jsonl(root / BUNDLE["path"])
    items = [r for r in rows if r.get("kind") != "retention"]
    ret = [r for r in rows if r.get("kind") == "retention"]
    ba4_items = {r["id"]: r for r in jsonl(root / BA4_ROWS["path"]) if r.get("kind") != "retention"}
    from_ba4 = [r for r in items if r["id"] in ba4_items]
    ba4_equal = sum(r == ba4_items[r["id"]] for r in from_ba4)
    j3 = collections.Counter(r["id"].split("/")[2] for r in items if r["id"].startswith("jev/j3/"))
    key = lambda m: json.dumps(m, sort_keys=True)  # noqa: E731
    want = collections.Counter(key(r["messages"]) for r in jsonl(root / RETENTION["path"]))
    got_ret = collections.Counter(key(r["messages"]) for r in ret if not r["id"].startswith("jev/"))
    got = {"items": len(items), "retention": len(ret), "ba4_clean_items": ba4_equal, "j3": dict(sorted(j3.items())),
           "dose3_v32_retention": sum(got_ret.values()) if got_ret == want else -1,
           "j1_scripts": sum(r["id"].startswith("jev/j1/") for r in ret),
           "plumbing_scripts": sum(r["id"].startswith("jev/jev3c/plumbing") for r in ret)}
    unaccounted = len(items) - len(from_ba4) - sum(j3.values())
    j3_rows = {r["id"]: r for r in jsonl(root / J3_ITEMS["path"])}
    j1_rows = {r["id"]: r for r in jsonl(root / J1_SCRIPTS["path"])}
    prov = {"j3_items_equal_artifact": sum(r == j3_rows.get(r["id"]) for r in items if r["id"].startswith("jev/j3/")),
            "j1_scripts_equal_artifact": sum(r["id"] in j1_rows and r["messages"] == j1_rows[r["id"]]["messages"]
                                             for r in ret if r["id"].startswith("jev/j1/")),
            "plumbing_scripts_equal_compose": plumbing_scripts_from_compose(
                [r for r in ret if r["id"].startswith("jev/jev3c/plumbing")])}
    return {"ok": got == COMPOSITION and len(from_ba4) == ba4_equal and unaccounted == 0 and prov == PROVENANCE,
            "got": got, "want": COMPOSITION, "items_unaccounted": unaccounted, "provenance": prov,
            "provenance_want": PROVENANCE}


def verify(root: Path = ROOT, with_split: bool = True) -> dict:
    receipt = {"valid_jev3_verify": 1, "stock": STOCK, "split_checked": with_split, "row_files": row_files(root),
               "stage1_config": stage1_config(root), "calibration_schedule": calibration_schedule(root),
               "bundle_composition": bundle_composition(root),
               "split": split_ids(root) if with_split else {"ok": True, "ran": False, "skipped": "--no-split"},
               "images": IMAGES, "comparison_only": COMPARISON}
    receipt["ok"] = all(receipt[k]["ok"] for k in ("row_files", "stage1_config", "calibration_schedule",
                                                  "bundle_composition", "split"))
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
