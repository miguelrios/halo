"""PROPOSED (review 1810a): what the BRIER-ANCHOR-4 rebuild pins, and the zero-GPU verifier that checks the pins.

BA4 is stock Qwen3.8-27B -> SFT-DOSE3 -> fold -> a Brier-calibration LoRA fit on DOSE3 (clear-anchor weight w_kl 4.0)
-> fold. ``recipe/run_stage.py order ba4`` prints the commands. Every stage takes the previous stage's LOCAL output as
its parent, reference and fold base; nothing here names a Modal volume, reads a historical receipt, or hashes a parent
under a path the original run used.

The values below that came from the original runs (DOSE3's merge and BA4's fit records) are COMPARISON values: a
rebuild is reported beside them and never gated on them (a bf16 FSDP retrain is not expected to reproduce the bytes).
The values that are gates are the inputs: the two row files, the dose record that names DOSE3's rows, the split, the
calibration schedule and the effective configs.

    python3 recipe/ba4.py verify [--receipt FILE] [--no-split]

``verify`` needs no GPU. The calibration schedule is recomputed from the rows (torch on CPU); the split is recomputed
with Halo's own loader (HALO_ROOT on PYTHONPATH), and the check fails, never skips, when the loader is missing unless
``--no-split`` is given, which the receipt records.

    python3 recipe/ba4.py rows --out DIR [--guards manifest|live]

``rows`` rebuilds the Brier rows file on CPU with no model call (``recipe/brier_rows_repro.py``: the original builder
``modal_launch/brier_rows.py``, run as it ran) into DIR and exits 0 only when the bytes are the pinned 4cceb4a0. The
default takes the 597 left-out item ids from the committed manifest; ``--guards live`` runs the three held-out-bank
guards and needs their manifests, which the overlay does not ship. ``verify`` runs the same rebuild in memory.

The clean rebuild (no DeepSeek-V4.1-Flash-1017 text in training): the pins below are the clean recipe's. DOSE3 is the
clean harvest's gate dose and its 0.60 superset over the filtered replay (277 rows: recipe/replay_filter.py, v1 and v2 flags), the Brier rows are ``recipe/clean_rows.py build``'s (594
items), and the split, schedule and loss counts are derived from those rows on CPU. COMPARISON holds the clean v2 runs'
own digests; BA4_1017_RUNS keeps BA4's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipe" / "qwen3.8-27b"
sys.path.insert(0, str(ROOT / "modal_launch"))

STOCK = {"model": "Qwen/Qwen3.8-27B", "revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0"}
DOSE3_ROWS = {"path": "recipe/qwen3.8-27b/data/dose3/messages.jsonl", "rows": 277,
              "sha256": "acef93dfdb79106b63522f54235bc737df90ab01212b0c6bf65bf82380eb93a0"}
DOSE3_RECORD = {"path": "recipe/qwen3.8-27b/data/dose3/r4dose.json",
                "sha256": "98e8ad56fcc961666106b276350d35d895c28760a8afbe37320b10060ddac47e"}
BRIER_ROWS = {"path": "recipe/qwen3.8-27b/brier/v1.rows.jsonl",
              "sha256": "4cceb4a07082ef81aa0b0822cc60c3961cf5d2a49a9ff7be2af749a162c19622"}
DOSE3_CONFIG = "recipe/qwen3.8-27b/dose3_sft.yaml"
# DOSE3's effective SFT config: the Modal run's sft_config (the bake record) less its three container paths
# (chat_template, dataset, output_dir, which the checkout's paths replace) and with lora_dropout written out. The run
# did not set lora_dropout; it inherited TRL ModelConfig's default, 0.05 (checked against trl in the image).
DOSE3_EFFECTIVE = {
    "model_name_or_path": "Qwen/Qwen3.8-27B", "model_revision": STOCK["revision"], "force_chat_template": True,
    "conversation_field": "messages", "tools_field": "tools", "assistant_message_template": "<|im_start|>assistant\n",
    "test_size": 0.01, "use_peft": True, "lora_r": 64, "lora_alpha": 128, "lora_dropout": 0.05,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1, "gradient_accumulation_steps": 2,
    "learning_rate": 3.0e-05, "lr_scheduler_type": "cosine", "warmup_steps": 2, "num_train_epochs": 3, "seed": 42,
    "data_seed": 42, "max_length": 8192, "packing": True, "gradient_checkpointing": True,
    "gradient_checkpointing_kwargs": {"use_reentrant": False}, "save_strategy": "steps", "save_steps": 10,
    "save_only_model": True, "eval_strategy": "epoch", "logging_steps": 1, "logging_first_step": True,
    "report_to": "none", "attn_implementation": "flash_attention_2", "fsdp_reshard_after_forward": True,
}
DOSE3_KEEP_STEP = 36  # the kept adapter: update 36, the last of the clean v2 3-epoch run (checkpoints 10 20 30 36)
# Halo splits the DOSE3 rows with test_size 0.01 at seed 42; these three ids are held out and never trained on.
# Derived on CPU from the clean, filtered DOSE3 (acef93df) with Halo's own loader (split_ids below), not from a run.
SPLIT_IDS = ["bmin/gen.grants.applicant_message__withdrawn-late_change-audit_hold-budget_change-stage/1034#1",
             "replay320/instruction_following/072",
             "bmin/gen.claims.document_reply__received-no_proof-proceed_without-no_receipt-not_new-items_without_receipt/1002#2"]
# The BA4 fit, as its record's fit.cfg holds it: seed 42, LoRA dropout 0 (twin_train.attach_lora sets 0.0), w_kl 4.0.
# The loss counts (n_items, n_clear, n_ret) are derived on CPU from the clean rows (brier_train.cfg_for over the
# trained items and DOSE3's retention rows); every other field is BA4's.
FIT_LORA_DROPOUT = 0.0
FIT_CFG = {"epochs": 2, "learning_rate": 0.0001, "warmup_steps": 4, "items_per_step": 16, "micro_rows": 20, "seed": 42,
           "lora_r": 64, "lora_alpha": 128,
           "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
           "max_grad_norm": 1.0, "ref_batch": 20, "gradient_checkpointing": True,
           "loss": {"w_brier": 1.0, "w_kl": 4.0, "w_rot": 0.25, "w_ret": 0.5, "n_items": 562, "n_clear": 374, "n_ret": 277,
                    "anchor_mask": "clear", "allow_fixed_labels": False}}
# anchor_mask is brier_loss's KL keep-mask (3545e1fc, added for the HARD-CLEAR arm). "clear" is BA4's term (ii) bit for
# bit: the fit ran before the field existed, with the clear mask; any other value is a different objective.
# allow_fixed_labels (added for VALID-JEV-3's JEV-3c fit, recipe/valid_jev3.py) is off: every BA4 item is rotated
# through all its options, as the fit ran before the field existed.
# Derived on CPU from the clean rows by calibration_schedule below (brier_train.schedule), not from a run.
SCHEDULE = {"sha256": "acd1e590b78cd7ddb6ceb0af4fd8d530e700e1ff97b63d6ad857423fa9e7be85", "total_steps": 72,
            "steps_per_epoch": 36, "trained_items": 562, "holdout_items": 32}
# Provenance and comparison only. The training image is the one every local stage runs (compose.env); the two Modal
# image ids are the ones the original DOSE3 bake and BA4 fit ran on.
IMAGES = {"train": "public.ecr.aws/whitecircle/halo:hopper-1.3.0@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5",
          "modal_dose3_bake": "im-htgXSeA7P4Wy8ORk4hyIli", "modal_ba4_fit": "im-VWDm1h4DWM3KIlk8xsnbY0"}
# BA4-clean v2's own run digests: the stage-1 SFT on DOSE3 v2 (acef93df) and its merge, from that run's receipt
# (work commit 61eceb91), and the seed-42 Brier fit on rows 4cceb4a0 and its fold, from its seed receipt. A rebuild
# is reported beside them; nothing gates on them (a bf16 FSDP retrain is not expected to reproduce the bytes).
COMPARISON = {
    "label": "BA4-clean v2",
    "dose3": {"merge_serving_digest": "1713b15c5e49b8455c7ca616b55bf550f1b989b48d8712ef3af3e273cd08a4f5",
              "adapter_sha256": "cccd70214cd936f0f3f6cfe4ec60bf90a69f1603d72fdb1346e7cf780035307a",
              "final_step": DOSE3_KEEP_STEP, "record": "stage-1 run receipt, clean DOSE3 v2 (work 61eceb91)"},
    "ba4": {"merge_serving_digest": "aed4080292864a6e48a6defba279090f8151be04ac62c631f2890b30e47f7a1a",
            "adapter_sha256": "c70a813edfdffd4b05e069014e0e987c8dbf877e2f3ee7a2585131f26dfe8607",
            "schedule_sha256": SCHEDULE["sha256"], "record": "stage-2 seed-42 receipt, clean Brier v2 (work 61eceb91)"},
}
# BA4's own runs (the 1017-bank recipe this one replaces), for the record only.
BA4_1017_RUNS = {
    "dose3": {"merge_serving_digest": "7fd3dc2cd80245e7a68e5868b5eaba9bd9cecb0b18c565686a497ee921802b15",
              "adapter_sha256": "ab5d6666ebd473b8633a5ef870b5a29c8a81fff1c5c5146d40d05b34b0fc3c5d",
              "final_step": 51, "record": "DOSE3 merge record c64dbe38 / bake record 29b1c645"},
    "ba4": {"merge_serving_digest": "ab529299b98964d38506d97e9acd1ca0d4cdf39c38678c1daee0658dd71ed99b",
            "adapter_sha256": "fe801804e1333b0f4535126d25f61f272c82ec9b5a4dac575a1be48a4d37497e",
            "schedule_sha256": "c84743452d8be1b12d047276048848b8aef4b0cd9d3b13f2f8e4814ffa8ea53f",
            "record": "BRIER-ANCHOR-4 build record 8bc64bb9"},
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_files(root: Path = ROOT) -> dict:
    """2 of 2: each row file and the dose record, by sha256 (and the DOSE3 rows by count)."""
    out, ok = {}, 0
    for name, pin in (("dose3_rows", DOSE3_ROWS), ("brier_rows", BRIER_ROWS), ("dose3_record", DOSE3_RECORD)):
        path = root / pin["path"]
        got = sha256_file(path) if path.is_file() else None
        out[name] = {"path": pin["path"], "sha256": got, "pin": pin["sha256"], "ok": got == pin["sha256"]}
    n = sum(1 for _ in (root / DOSE3_ROWS["path"]).open("rb")) if (root / DOSE3_ROWS["path"]).is_file() else None
    out["dose3_rows"]["rows"] = n
    out["dose3_rows"]["ok"] = out["dose3_rows"]["ok"] and n == DOSE3_ROWS["rows"]
    ok = sum(out[k]["ok"] for k in ("dose3_rows", "brier_rows"))
    return {"ok": ok == 2 and out["dose3_record"]["ok"], "row_files_matched": ok, "of": 2, "files": out}


def split_ids(root: Path = ROOT) -> dict:
    """The held-out ids Halo's loader gives for the DOSE3 rows, against SPLIT_IDS in order."""
    try:
        from halo.data.sources.loading import load_datasets
    except ImportError as e:
        return {"ok": False, "ran": False, "error": f"Halo's loader is not importable ({e}); set HALO_ROOT on PYTHONPATH"}
    d = load_datasets([str(root / DOSE3_ROWS["path"])], 0.01, None, conversation_field="messages", seed=42,
                      template_columns={"tools_field": "tools"})
    got = list(d["test"]["id"])
    return {"ok": got == SPLIT_IDS, "ran": True, "ids": got, "matched_in_order": sum(a == b for a, b in zip(got, SPLIT_IDS)),
            "of": len(SPLIT_IDS), "train_rows": len(d["train"]), "test_rows": len(d["test"])}


def calibration_schedule(root: Path = ROOT) -> dict:
    """The fit's step schedule from the rows (brier_train.schedule over the trained items and the retention rows) at
    the BA4 loss weights: its sha256 and step counts against SCHEDULE, and the fit config against FIT_CFG."""
    from dataclasses import asdict

    import brier_rows as br
    import brier_train as btr

    items, ret = br.read_rows((root / BRIER_ROWS["path"]).read_bytes())
    trained, held = btr.split_holdout(items)
    cfg = btr.cfg_for(trained, ret, loss_over={"w_kl": 4.0})
    plan = btr.schedule([it["id"] for it in trained], [r["id"] for r in ret], cfg)
    got = {"sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(), "total_steps": len(plan),
           "steps_per_epoch": -(-len(trained) // cfg.items_per_step), "trained_items": len(trained),
           "holdout_items": len(held)}
    cfg_got = json.loads(json.dumps(asdict(cfg)))
    return {"ok": got == SCHEDULE and cfg_got == FIT_CFG, "schedule": got, "pin": SCHEDULE,
            "fit_cfg_ok": cfg_got == FIT_CFG, "steps_matched": sum(1 for _ in plan) if got == SCHEDULE else 0,
            "of": SCHEDULE["total_steps"]}


def dose3_config(root: Path = ROOT) -> dict:
    """dose3_sft.yaml against DOSE3_EFFECTIVE on every key it names, with its dataset the pinned rows file."""
    import yaml

    cfg = yaml.safe_load((root / DOSE3_CONFIG).read_text())
    paths = {"chat_template", "dataset", "output_dir"}
    diff = {k: [cfg.get(k), v] for k, v in DOSE3_EFFECTIVE.items() if cfg.get(k) != v}
    extra = sorted(set(cfg) - set(DOSE3_EFFECTIVE) - paths)
    data_ok = cfg.get("dataset") == [DOSE3_ROWS["path"]]
    return {"ok": not diff and not extra and data_ok, "differs": diff, "extra_keys": extra, "dataset_ok": data_ok,
            "lora_dropout": cfg.get("lora_dropout")}


def repro():
    """recipe/brier_rows_repro.py, by path (recipe/ holds a judge_rows module the builder must not import)."""
    import importlib.util

    mod = sys.modules.get("brier_rows_repro")
    if mod is None:
        spec = importlib.util.spec_from_file_location("brier_rows_repro", Path(__file__).resolve().parent / "brier_rows_repro.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return mod


def brier_rows_rebuild(guards: str = "manifest") -> tuple[bytes, dict, dict]:
    """The Brier rows rebuilt (brier_rows_repro.rebuild), their manifest, and a receipt whose ``ok`` says the bytes are
    the pin and the rebuilt manifest matches the committed one on every field the mode recomputes."""
    data, manifest, receipt = repro().rebuild(guards)
    got = hashlib.sha256(data).hexdigest()
    ok = got == BRIER_ROWS["sha256"] and not receipt["manifest"]["differs"]
    return data, manifest, {"ok": ok, "sha256": got, "pin": BRIER_ROWS["sha256"], **receipt}


def verify(root: Path = ROOT, with_split: bool = True) -> dict:
    receipt = {"ba4_verify": 1, "stock": STOCK, "split_checked": with_split,
               "row_files": row_files(root), "dose3_config": dose3_config(root),
               "calibration_schedule": calibration_schedule(root), "brier_rows_rebuild": brier_rows_rebuild()[2],
               "split": split_ids(root) if with_split else {"ok": True, "ran": False, "skipped": "--no-split"},
               "images": IMAGES, "comparison_only": COMPARISON}
    receipt["ok"] = all(receipt[k]["ok"] for k in ("row_files", "dose3_config", "calibration_schedule",
                                                  "brier_rows_rebuild", "split"))
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("verify", "rows"))
    ap.add_argument("--receipt", default="", help="also write the receipt here")
    ap.add_argument("--no-split", action="store_true", help="verify: skip Halo's split check (recorded in the receipt)")
    ap.add_argument("--out", help="rows: a new or empty directory for v1.rows.jsonl, its manifest and receipt.json")
    ap.add_argument("--guards", choices=("manifest", "live"), default="manifest",
                    help="rows: dropped ids from the committed manifest, or the guards themselves (needs the banks)")
    args = ap.parse_args(argv)
    if args.cmd == "rows":
        if not args.out:
            ap.error("rows needs --out")
        data, manifest, receipt = brier_rows_rebuild(args.guards)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "v1.rows.jsonl").write_bytes(data)
        (out / "v1.rows-manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
        (out / "receipt.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
        print(json.dumps({"ok": receipt["ok"], "sha256": receipt["sha256"], "guards": args.guards,
                          "training_rows": receipt["rows"]["training_rows"], "manifest_differs": receipt["manifest"]["differs"]}))
        return 0 if receipt["ok"] else 1
    receipt = verify(ROOT, with_split=not args.no_split)
    text = json.dumps(receipt, indent=1, sort_keys=True) + "\n"
    if args.receipt:
        Path(args.receipt).write_text(text)
    print(text, end="")
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
