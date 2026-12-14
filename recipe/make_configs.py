#!/usr/bin/env python
"""Write the Qwen3.8-27B retrain recipe (``recipe/qwen3.8-27b/sft.yaml``, ``env_grpo.yaml``, ``judge_sft.yaml`` and
``r4_sft.yaml``)
from the code that trains the rungs, so the two can't drift.

    HALO_ROOT=<Halo checkout at 2ffbfc1> python recipe/make_configs.py          # rewrite the six files
    HALO_ROOT=<Halo checkout at 2ffbfc1> python recipe/make_configs.py --check  # exit 1 if one differs
    python recipe/make_configs.py --check                                       # in the submission fork: Halo is this tree

The configs come out of ``modal_launch/bake_train.py`` itself: its SFT builder (``_run_sft``) and its env GRPO run
(``env_grpo_remote``) are called with Modal, the subprocesses and the GPU probes stubbed, and each writes the exact
YAML it would hand Halo. ``judge_sft.yaml`` is the SFT builder's output with ``JUDGE_SFT`` laid over it (bake_train
has no judge-answer SFT yet) and its own rows; ``r4_sft.yaml`` is ``judge_sft.yaml`` with ``R4_SFT`` over it and the
dose rows. Only the container paths are then rewritten to paths in a Halo checkout that holds this
tree (the fork layout: ``halo_env/``, ``worlds/``, ``bridge/``, ``modal_launch/`` and ``recipe/`` beside ``halo/``),
by the table in ``PUBLIC_PATHS``; any other container path left in a config is an error. The rung settings (epochs,
seed, steps, learning rate) are ``RUNG1`` and ``RUNG2`` below, the same values the rung commands pass. Three settings
are added: ``model_revision``, the hub snapshot every rung loaded; env GRPO's ``environment_kwargs.ladder``, the
accuracy climb's reward (``FINAL_LADDER``); and env GRPO's ``model_name``, the name rollout requests send. The server answers only to the hub id (``--served-model-name``) even when it serves the rung-1 merge,
and Halo fills an unset ``model_name`` from ``model_name_or_path``, which the chained run points at the merge's path.

``inputs.json`` names every other input by path and sha256: the Halo commit and images, the runtime patch lock, the
AgentRun host, both chat templates and both datasets (from their cards).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
MODEL = "Qwen/Qwen3.8-27B"
OUT = HERE / "qwen3.8-27b"

# Rung 1 (HILLCLIMB.md): whole-epoch LoRA SFT, bake_sft_rung's argv.
RUNG1 = {"epochs": 3, "seed": 42, "warmup": 6}
# Rung 2: env GRPO from the rung-1 merge, bake_env_grpo's argv (--init-weights <rung-1 merged>).
# steps and lr are the smoke defaults until the climb's round-1 LR arms decide them (DRAFT below). save_steps is fixed:
# Halo's env GRPO saves nothing after train(), so a run with save_strategy 'no' leaves no adapter to evaluate.
# The grpo-judge order doesn't use these numbers: its env GRPO fields come from a card passed in (run_stage.py --card).
RUNG2 = {"steps": 2, "prompts_per_step": 4, "rollouts": 8, "lr": 2.0e-6, "n_prompts": 64, "save_steps": 20}
# Rung 3: the judge-answer SFT stage, from the base (the judge order) or from a merged env GRPO model (grpo-judge),
# laid over the SFT builder's config; every other setting is sft.yaml's. lora_r and lora_alpha are the builder's, restated so a change shows here.
JUDGE_SFT = {"num_train_epochs": 2, "learning_rate": 3.0e-5, "gradient_accumulation_steps": 2, "lora_r": 64,
             "lora_alpha": 128}
# Rung 4: the b-min dose SFT (lead, 12-02), judge_sft.yaml with this laid over it: warmup 2, lr 2e-5 (R20), and the
# update-10 checkpoint kept beside the last one (HF's step save also saves at the end; nothing caps the count).
R4_SFT = {"learning_rate": 2.0e-5, "warmup_steps": 2, "save_strategy": "steps", "save_steps": 10}
# PROPOSED (BA4 rebuild, review 1810a): SFT-DOSE3's profile over r4_sft.yaml, as the Modal run recorded it
# (label rung4-gate-dose3: 3 epochs, lr 3e-5, kept update 51 of the 3-epoch run). lora_dropout is TRL's ModelConfig
# default 0.05, which that run inherited; it is written out so the file does not depend on a default that moves.
DOSE3_SFT = {"num_train_epochs": 3, "learning_rate": 3.0e-5, "lora_dropout": 0.05}
# Its inputs: the judge rows (inputs.json judge_rows) and the base's replay rows (replay_rows), both in
# recipe/judge_sft_row.schema.json's shape. Halo can't load them as two files (recipe/judge_rows.py), so judge_sft
# writes them as one, JUDGE_SFT_ROWS (the replay rows first), and the config trains on that.
# Every input the judge SFT trains on ships under recipe/ (the overlay ships recipe/ whole and nothing under results/),
# each a byte copy of the committed blob that made it. The replay rows ship rather than being sampled on the box:
# vLLM's sampling isn't byte-reproducible, so a fresh run would never rebuild the pinned training file (lead, 12-02).
STATIC = "recipe/qwen3.8-27b/data"
JUDGE_ROWS = f"{STATIC}/judge-rows.jsonl"  # J3-LABELS (results/j3labels/judge-rows.jsonl at 0d38d0a)
REPLAY_PROMPTS = f"{STATIC}/replay-prompts.jsonl"  # REPLAY-PROMPTS (results/replay320/prompts.jsonl at 0cd38f3)
REPLAY_ROWS = f"{STATIC}/replay-280.messages.jsonl"  # REPLAY-280: the base's self_replay rows (results/bakeoff/... at fb54a1b)
REPLAY_RECORD = f"{STATIC}/replay-280.json"  # REPLAY-280's generation record, same commit
# Rung 4's rows ship too (lead 12-02): recipe/r4dose.py build --out on 9b51bf0's selection, copied byte for byte.
R4_DOSE = f"{STATIC}/r4-dose"
R4_SFT_ROWS = f"{R4_DOSE}/messages.jsonl"  # the build's messages.jsonl; r4_sft.yaml trains on it
DOSE3_DIR = f"{STATIC}/dose3"
DOSE3_SFT_ROWS = f"{DOSE3_DIR}/messages.jsonl"  # SFT-DOSE3's 383 rows (280 replay + 103 gated script rows), byte for byte
BRIER_ROWS = "recipe/qwen3.8-27b/brier/v1.rows.jsonl"  # BRIER-CAL-1's rows (605 judge items, 383 retention rows)
JUDGE_SFT_ROWS = "checkpoints/qwen3.8-27b/judge-sft-data/messages.jsonl"  # recipe/run_stage.py JUDGE_SFT_ROWS
# How the parent answers the replay prompts: the base's general_check serving (lead RECIPE-JUDGE, 13:10Z).
# - decoding and chat_template_kwargs: halo_env/halo_env/general_check.py SPECS["served"]. top_k is unset there too,
#   so the server's generation_config default applies (20, halo_env/cards/eval-q3b/spec.json serving.expected).
# - seed: general_check's per-request rule (SEED_RULE), the row id as the item id, at one fixed run seed.
# - concurrency: general_check's default --max_workers.
# - drop_limits: a truncated or unparsed reply is dropped and counted, never stored or repaired; the replay is refused
#   (nothing written) past 16 drops in all or 10% of any stratum's prompts (lead, RECIPE-JUDGE item 3).
# - serve: the server args of the base's general_check run beyond what docker-compose.vllm.yml (and the Modal
#   launcher) always pass: modal_launch/halo_modal.py MODELS["Qwen/Qwen3.8-27B"] and its vllm serve command, as
#   recorded in the run's session json. The chat template is compose.env's VLLM_CHAT_TEMPLATE (inputs.json templates).
REPLAY_SERVE = ["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml", "--reasoning-parser", "qwen3",
                "--default-chat-template-kwargs", '{"enable_thinking": false}', "--max-model-len", "32768",
                "--max-num-seqs", "256"]
# The base's general_check server ran at 0.90 (halo_modal.py start_server's default). Pinned on its own: each launcher
# sets it in its own slot (compose.env VLLM_GPU_MEM), so the flag never appears twice on one command line.
REPLAY_GPU_MEM = 0.90
# Unpinned inputs: a stage that reads one refuses until it has a sha256, and --final refuses while any is null. The
# rung-3 freeze fills them in at commit.
PENDING = {
    # PIN 2 (lead 12-02): the J3-LABELS rows (0d38d0a; manifest 5547f9f; reviewed, rebuilt byte-identically at
    # 36768f7), the committed blob's sha256 (git show 0d38d0a:<path> | sha256sum). The relabel of J3ROWS f0526fe7: only
    # the abstention option line differs, no answer changes. 1,000 oracle-label rows and 834 brief-label rows.
    "judge_rows": {"path": JUDGE_ROWS,
                   "sha256": "2cc69b599b1884a2b1d0a64c583a0a04ebd62eeb2c492a727966978d68023e08", "rows": 1834,
                   "note": "the judge rows (oracle-label choice rows, brief-label yes/no/unclear rows); J3-LABELS 0d38d0a"},
    # REPLAY-PROMPTS 0cd38f3: the committed blob's sha256 (git show 0cd38f3:<path> | sha256sum). Math was
    # removed by the freeze's declared fallback: the first 280 lines of a840db9c (IF 120, tool call 80, abstention 40,
    # knowledge 40). Drop limits and decoding are unchanged.
    "replay_prompts": {"path": REPLAY_PROMPTS,
                       "sha256": "00b8dfde2cca78c523e85f1be9c77725e3049cfec6f52994d237fdd5b82dfeec", "rows": 280,
                       "note": "the general replay prompts the parent answers (self_replay); REPLAY-PROMPTS 0cd38f3 (math removed)",
                       "decoding": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096},
                       "chat_template_kwargs": {"enable_thinking": False},
                       "seed": {"run_seed": 1, "rule": "int.from_bytes(sha256(f'{item_id}#{seed}').digest()[:8], 'big') % 2**31"},
                       "concurrency": 32, "on_truncated": "drop",
                       # the lead's 15:40Z ruling for 280 prompts, declared before the rerun: 14 in all (the 5% of 16
                       # of 320), 10% per stratum; a prompt in any other stratum (math) is refused
                       "drop_limits": {"total": 14, "stratum_fraction": 0.10},
                       "strata": ["instruction_following", "tool_use/call", "tool_use/abstention", "knowledge"],
                       "serve": REPLAY_SERVE,
                       "gpu_memory_utilization": REPLAY_GPU_MEM},
    # REPLAY-280 (fb54a1b): the base's answers to the 280 prompts above, at the pinned revision and decoding, 0 drops;
    # its record names the parent, the prompts' sha256 and this file's. judge_sft trains on these rows and checks both
    # pins; self_replay only samples a fresh set beside them and reports how it compares (verify-only).
    "replay_rows": {"path": REPLAY_ROWS,
                    "sha256": "b2046acab55e6e97d23594973a2cab3eaba03314a4322513ce4bc0fe6afe84f7", "rows": 280,
                    "parent": "base", "record": REPLAY_RECORD,
                    "record_sha256": "8be6aff19b669c8d5e2c31dbee20f30255d135058bbe56bbc0b0af0fe31bcd23",
                    "note": "the base's replay rows, shipped (REPLAY-280 fb54a1b); not regenerated on the box"},
    # The one file judge_sft trains on, built from the two inputs above it (recipe/judge_rows.py combine), pinned so a
    # rebuild that differs by a byte stops the run. PIN 2: P's replay rows REPLAY-280 (fb54a1b, sha256 b2046aca, 280
    # rows) then the J3-LABELS rows; judge_rows.py check passes on both and Halo's loader reads the combined file.
    "judge_sft_data": {"path": JUDGE_SFT_ROWS,
                       "sha256": "55021b0cffd438a51fb2f99322b4125e068c8cd2c10761077a950e41ff8fbb1b", "rows": 2114,
                       "order": "replay rows, then judge rows",
                       "note": "REPLAY-280 fb54a1b (b2046aca) + J3-LABELS 0d38d0a (2cc69b59), combined"},
    # Rung 4's training file (lead 12-02, after the review OK of 726ccbe, 332b885, e1db105): recipe/r4dose.py build
    # --replay replay_rows --targets results/r4harvest/bmin-harvest-select (9b51bf0, COMPLETE, 131 targets) --seed 0, at
    # the default max share 0.25 and this r4_sft.yaml. 280 replay rows, then 31 script rows (31 families, 7 all-pass);
    # script share 0.2440 packed, 0.2400 whole file. The record is the gate bake_train's r4_dose_problems reads; its
    # config_sha256 is this r4_sft.yaml's blob.
    "r4_dose_data": {"path": R4_SFT_ROWS,
                     "sha256": "5d4a6701cca81e1b18d46a1ebc3b699008e8d05485ed52c4186f789b298553b0", "rows": 311,
                     "order": "replay rows, then script rows",
                     "record": f"{R4_DOSE}/r4dose.json",
                     "record_sha256": "673313c005ab44c37f035c9293598bacb947c47078569cc2f7c5f35c7709d0ac",
                     "scripts": f"{R4_DOSE}/scripts.jsonl",
                     "scripts_sha256": "747061ad247f5ebd974e9bfda593f58512f761101dadbd6369e6845a587f617d",
                     "note": "REPLAY-280 (b2046aca) + 31 b-min script rows from 9b51bf0's selection, max share 0.25, seed 0"},
    # PROPOSED (BA4 rebuild): SFT-DOSE3's rows and the dose record that names them, and the Brier rows. The record's
    # own receipt chain (the gate re-verify job's output) is not shipped; the record is pinned by its sha256 instead.
    "dose3_data": {"path": DOSE3_SFT_ROWS,
                   "sha256": "acef93dfdb79106b63522f54235bc737df90ab01212b0c6bf65bf82380eb93a0", "rows": 277,
                   "order": "replay rows, then script rows",
                   "record": f"{DOSE3_DIR}/r4dose.json",
                   "record_sha256": "98e8ad56fcc961666106b276350d35d895c28760a8afbe37320b10060ddac47e",
                   "note": "REPLAY-280 (b2046aca) filtered to 201 (recipe/replay_filter.py) + 76 gated b-min script rows from the clean harvest, max share 0.60"},
    "brier_rows": {"path": BRIER_ROWS,
                   "sha256": "4cceb4a07082ef81aa0b0822cc60c3961cf5d2a49a9ff7be2af749a162c19622",
                   "manifest": "recipe/qwen3.8-27b/brier/v1.rows-manifest.json",
                   "note": "594 judge items at every rotation (398 clear, 196 unclear) and DOSE3's 277 retention rows"},
}

# The two inputs that move. Each swap is one line here, then a rerun of this script:
# - SFT rows: the file and its sha256 (one line); the card (SFT_CARD) must record that sha.
# - GRPO set: the card entry whose files_sha256 the build must reproduce.
SFT_ROWS, SFT_ROWS_SHA256 = "halo_env/data/sft-q3b-js-train6h/messages.jsonl", "0823e283eacf270b88dcb7f043b5caca5da9a9e79b15be4cacc95cfe632e031b"
GRPO_CARD_ENTRY = "real_run"
# Files that aren't the final recipe yet, and why; `--check --final` (packaging) refuses any.
DRAFT = {"env_grpo.yaml": "max_steps and learning_rate wait on the climb's round-1 LR arms (HILLCLIMB.md)",
         "judge_sft.yaml": "its rows aren't built and the rung-3 treatment freeze is a DRAFT",
         "r4_sft.yaml": "its rows are built and pinned (r4_dose_data); the rung is final only on its KEEP"}
# Rows that may train a shakedown but never the final recipe: harvested from eval episodes (GRADERPATH.md gap 2).
SHAKEDOWN_ONLY_SFT = {"45e652b8290ca6cbe04b1b8c3ed670bd6606f560b0f2377b35ac19664986da96"}
# The env GRPO reward ladder the accuracy climb runs (HILLCLIMB.md): written into env_grpo.yaml, and --final checks it.
FINAL_LADDER = {"cost_weight": 0, "repair_discount": 1}
# Every rung keeps its last checkpoint at a fixed step count; no eval or training signal picks or ends one. These keys
# select a checkpoint by an eval metric (HF Trainer) or end a GRPO run early (Halo's AsyncRolloutConfig), and each is
# off at the value given. Halo's and TRL's defaults are these values (recipe/tests pins that under their parsers), so
# --final only has to read the keys the files set.
FIXED_CHECKPOINT = {"load_best_model_at_end": False, "metric_for_best_model": None, "greater_is_better": None,
                    "early_stop_entropy_band": None, "early_stop_logratio_gap": None,
                    "early_stop_on_skipped_updates": False}

# Where each file lives in a Halo checkout that holds this tree. Paths are relative to the checkout root, which the
# trainer container mounts at /workspace and runs from. The data is not in git (halo_env/data/ is ignored, and the SFT
# rows are over the repo's 10 MB file limit): recipe/README.md says where each set comes from, and inputs.json pins it.
GRPO_DATA = "halo_env/data/grpo-env-q3b/real-run-n64/compile-grpo"
SFT_TEMPLATE = "modal_launch/templates/qwen3.8-sft-thinking-off.jinja"
SERVED_TEMPLATE = "jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja"  # Halo's own, at the pinned commit
# The hub snapshot every Qwen3.8 rung loaded (the bake-off and chain records name it). bake_train leaves the revision to
# the volume's HF cache; a retrain on a fresh cache would take whatever main is then, so the recipe pins it.
BASE_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
PUBLIC_PATHS = {
    "sft": {"model_revision": BASE_REVISION, "chat_template": SFT_TEMPLATE, "dataset": [SFT_ROWS],
            "output_dir": "checkpoints/qwen3.8-27b/sft"},
    "judge_sft": {"model_revision": BASE_REVISION, "chat_template": SFT_TEMPLATE, "dataset": [JUDGE_SFT_ROWS],
                  "output_dir": "checkpoints/qwen3.8-27b/judge-sft"},
    "r4_sft": {"model_revision": BASE_REVISION, "chat_template": SFT_TEMPLATE, "dataset": [R4_SFT_ROWS],
               "output_dir": "checkpoints/qwen3.8-27b/r4-sft"},
    "dose3_sft": {"model_revision": BASE_REVISION, "chat_template": SFT_TEMPLATE, "dataset": [DOSE3_SFT_ROWS],
                  "output_dir": "checkpoints/qwen3.8-27b/dose3-sft"},
    "env_grpo": {"model_name_or_path": MODEL, "model_name": MODEL, "model_revision": BASE_REVISION,
                 "chat_template": SERVED_TEMPLATE,
                 "dataset": [GRPO_DATA], "output_dir": "checkpoints/qwen3.8-27b/env-grpo"},
}
# Container directories (not this machine's), written from their names so the overlay's machine-path scan
# (halo_env/halo_env/fork_tree.py) sees no bare temp-dir literal.
CONTAINER_PREFIXES = tuple(f"/{d}/" for d in ("mnt", "opt", "tmp", "workspace", "root"))

HEADER = {
    "sft": ("Qwen3.8-27B rung 1: LoRA SFT. Written by recipe/make_configs.py from modal_launch/bake_train.py; don't edit "
            "by hand. Rows: recipe/qwen3.8-27b/inputs.json (sha256). Run from the checkout root: recipe/README.md."),
    "env_grpo": ("Qwen3.8-27B rung 2: env GRPO (agentrun_compile). Written by recipe/make_configs.py from "
                 "modal_launch/bake_train.py; don't edit by hand. model_name_or_path is the base (the sibling run); "
                 "the chained run overrides it with the rung-1 merge, recipe/README.md."),
    "judge_sft": ("Qwen3.8-27B rung 3: judge-answer LoRA SFT. Written by recipe/make_configs.py: bake_train's SFT config "
                  "with JUDGE_SFT laid over it; don't edit by hand. It trains from the base; recipe/run_stage.py "
                  "judge_sft --parent grpo overrides model_name_or_path with the merged env GRPO model. Rows: "
                  "recipe/qwen3.8-27b/inputs.json."),
    "r4_sft": ("Qwen3.8-27B rung 4: the b-min dose LoRA SFT. Written by recipe/make_configs.py: judge_sft.yaml with R4_SFT "
               "laid over it; don't edit by hand. model_name_or_path is the base; the run overrides it with the parent "
               "that served the b-min targets (recipe/r4dose.py checks they are its). Rows: recipe/r4dose.py build."),
    "dose3_sft": ("Qwen3.8-27B SFT-DOSE3, the parent of BRIER-ANCHOR-4 (PROPOSED, recipe/ba4.py). Written by "
                  "recipe/make_configs.py: r4_sft.yaml with DOSE3_SFT laid over it; don't edit by hand. It trains "
                  "from the base on the 383 DOSE3 rows; the kept adapter is update 51."),
}


def _load_bake_train():
    """``modal_launch/bake_train.py`` with Modal stubbed: decorators return the function itself. The stub stays in
    ``sys.modules`` for this process (bake_train imports grpo_modal again at call time)."""
    fake = mock.MagicMock()
    identity = lambda *a, **k: (lambda f: f)  # noqa: E731
    fake.App.return_value.function.side_effect = identity
    fake.App.return_value.local_entrypoint.side_effect = identity
    for name in ("modal", "grpo_modal", "bake_train", "kv_report"):
        sys.modules.pop(name, None)
    sys.modules["modal"] = fake
    for path in (str(halo_root()), str(WORK / "modal_launch")):  # bake_train imports Halo's package
        if path not in sys.path:
            sys.path.insert(0, path)
    import bake_train  # noqa: PLC0415
    import grpo_modal  # noqa: PLC0415

    return bake_train, grpo_modal


class _Stop(Exception):
    """Raised where the trainer would start: the config is on disk by then."""


def _completed(stdout: str = "") -> types.SimpleNamespace:
    return types.SimpleNamespace(returncode=0, stdout=stdout, stderr="")


def built_configs() -> dict[str, dict]:
    """``{"sft": cfg, "env_grpo": cfg, "judge_sft": cfg}``: rung 1 and rung 2 exactly as bake_train builds them, and
    rung 3 as its SFT builder does with JUDGE_SFT over it; container paths and all."""
    import yaml

    bt, gm = _load_bake_train()
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)
        run = cache / "sft-run"
        run.mkdir()
        with mock.patch.object(bt.subprocess, "run", return_value=_completed()):
            sft = bt._run_sft(MODEL, run, run / "data" / "messages.jsonl", 0, {}, epochs=RUNG1["epochs"], seed=RUNG1["seed"],
                              warmup=RUNG1["warmup"])["sft_config"]
            judge = bt._run_sft(MODEL, run, run / "data" / "messages.jsonl", 0, {}, epochs=JUDGE_SFT["num_train_epochs"],
                                seed=RUNG1["seed"], warmup=RUNG1["warmup"])["sft_config"]
        judge = {**judge, **JUDGE_SFT}
        r4 = {**judge, **R4_SFT}
        dose3 = {**r4, **DOSE3_SFT}
        init = "bake/rung1/merged"
        (cache / init).mkdir(parents=True)
        (cache / init / "config.json").write_text("{}")

        def run_stub(cmd, *a, **k):
            return _completed("PREFLIGHT {\"ok\": true}\n" if any("preflight" in str(c) for c in cmd) else "")

        served = json.dumps({"data": [{"id": MODEL, "root": f"{cache}/{init}"}]}).encode()
        tag = "rung2"
        with mock.patch.object(bt, "CACHE", str(cache)), \
                mock.patch.object(bt.proc_tree, "gpu_state", return_value={"ok": True}), \
                mock.patch.object(bt.proc_tree, "wait_gpu_state", return_value={"ok": True}), \
                mock.patch.object(bt.proc_tree, "descendants", return_value=[]), \
                mock.patch.object(bt.proc_tree, "kill_tree", return_value={"ok": True}), \
                mock.patch.object(bt.proc_tree, "cleanup", return_value={"ok": True}), \
                mock.patch.object(bt, "_sha", return_value=bt.PIN_SHA), \
                mock.patch.object(bt, "_dataset_card_check", return_value={"ok": True}), \
                mock.patch.object(bt.subprocess, "run", side_effect=run_stub), \
                mock.patch.object(bt.subprocess, "Popen", side_effect=_Stop), \
                mock.patch.object(gm, "start_server", return_value=mock.MagicMock(pid=0)), \
                mock.patch.object(gm, "wait_health", return_value=0.0), \
                mock.patch.object(gm, "_stop"), \
                mock.patch("urllib.request.urlopen", return_value=mock.MagicMock(read=lambda: served)):
            res = bt.env_grpo_remote(MODEL, tag, RUNG2["steps"], RUNG2["prompts_per_step"], RUNG2["rollouts"], RUNG2["lr"],
                                     n_prompts=RUNG2["n_prompts"], init_weights=init, save_steps=RUNG2["save_steps"])
        cpath = cache / "bake" / tag / "env_grpo.yaml"
        if not cpath.is_file():
            raise RuntimeError(f"bake_train wrote no env GRPO config (the stubs no longer fit it): {res.get('error')}")
        grpo = yaml.safe_load(cpath.read_text())
    return {"sft": sft, "env_grpo": grpo, "judge_sft": judge, "r4_sft": r4, "dose3_sft": dose3}


def with_ladder(env: dict) -> dict:
    """environment_kwargs with the accuracy climb's reward ladder nested where the env reads it. bake_train doesn't
    write one yet (the env's defaults, 0.15/0.8, are what aafcd4a refuses); once it does, it must write this one."""
    have = env.get("ladder")
    if have is not None and have != FINAL_LADDER:
        raise ValueError(f"bake_train writes the ladder {have}, the recipe runs {FINAL_LADDER}")
    return {**env, "ladder": dict(FINAL_LADDER)}


def public(kind: str, cfg: dict) -> dict:
    """``cfg`` with its container paths replaced by checkout paths; refuses any container path the table misses."""
    out = {**cfg, **PUBLIC_PATHS[kind]}
    if kind == "env_grpo":
        out["environment_kwargs"] = with_ladder(out["environment_kwargs"])
    left = [f"{k}={v!r}" for k, v in out.items() if any(p in json.dumps(v) for p in CONTAINER_PREFIXES)]
    if left:
        raise ValueError(f"{kind}: container paths not in PUBLIC_PATHS: {left}")
    return out


def render(kind: str, cfg: dict) -> str:
    import yaml

    head = "".join(f"# {line}\n" for line in _wrap(HEADER[kind]))
    return head + yaml.safe_dump(cfg, sort_keys=False)


def _wrap(text: str, width: int = 116) -> list[str]:
    import textwrap

    return textwrap.wrap(text, width)


HALO_COMMIT = "2ffbfc15639dc288163214618e17a2e76d63c1fa"
AGENTRUN_PIN = "fd651a1507"  # the AgentRun DSL commit the vendored host was built from (bake_train.PIN_SHA is its sha)
SFT_CARD = "halo_env/cards/sft-q3b-js/manifest.json"
GRPO_CARD = "halo_env/cards/grpo-env-q3b/manifest.json"
RUNTIME_LOCK = "recipe/runtime_lock.json"
# The vLLM image's digest as a 4 x H100 Lambda host pulled the tag on 2026-12-02. The train image's digest lives in the
# runtime lock, because the lock's held set was read on that image.
VLLM_IMAGE_DIGEST = "sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"


def train_image_digest() -> str:
    return json.loads((WORK / RUNTIME_LOCK).read_text())["image_digest"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def halo_root() -> Path:
    """The Halo checkout at HALO_COMMIT: ``$HALO_ROOT``, else this tree when it is the submission fork (Halo's ``halo/``
    beside ``recipe/``). Halo's package and served template are read from it. A fork's HEAD is a commit on HALO_COMMIT
    that adds files and changes none of Halo's; any other HEAD is refused."""
    root = os.environ.get("HALO_ROOT") or (str(WORK) if (WORK / "halo").is_dir() else "")
    if not root:
        raise SystemExit("set HALO_ROOT to a Halo checkout at " + HALO_COMMIT[:10])

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", root, *args], capture_output=True, text=True)

    head = git("rev-parse", "HEAD").stdout.strip()
    if head != HALO_COMMIT:
        on = git("merge-base", "--is-ancestor", HALO_COMMIT, "HEAD").returncode == 0
        changed = git("diff", "--name-only", "--no-renames", "--diff-filter=MDT", HALO_COMMIT, "HEAD").stdout.split() if on else []
        if not on or changed:
            raise SystemExit(f"HALO_ROOT {root} is at {head or '?'}, the recipe pins {HALO_COMMIT}"
                             + (f" and it changes Halo's {', '.join(changed[:5])}" if changed else ""))  # fmt: skip
    return Path(root)


def card_entry(card: dict, sha: str) -> dict:
    """The object in a card that records ``sha`` as a value (the rows' sha256); an error if the card never names it."""
    stack = [card]
    while stack:
        node = stack.pop(0)  # breadth first: the shallowest entry naming the sha
        if isinstance(node, dict):
            if sha in node.values():
                return node
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    raise SystemExit(f"no entry in the card records {sha}")


def inputs(bt, grpo_modal) -> dict:
    """Every input the two configs and the commands in recipe/README.md depend on, each by path and sha256."""
    sft_card = card_entry(json.loads((WORK / SFT_CARD).read_text()), SFT_ROWS_SHA256)
    grpo_card = json.loads((WORK / GRPO_CARD).read_text())[GRPO_CARD_ENTRY]
    return {
        "model": MODEL, "model_revision": BASE_REVISION,
        "halo": {"commit": HALO_COMMIT, "train_image": grpo_modal.TRAIN_IMAGE_TAG, "train_image_digest": train_image_digest(),
                 "vllm_image": grpo_modal.VLLM_IMAGE_TAG, "vllm_image_digest": VLLM_IMAGE_DIGEST},
        "runtime_patch": {"script": "recipe/runtime_patch.py", "lock": RUNTIME_LOCK,
                          "lock_sha256": _sha256(WORK / RUNTIME_LOCK)},
        "agentrun": {"dialect_pin": AGENTRUN_PIN, "host": bt.PIN_REL, "host_sha256": bt.PIN_SHA},
        "templates": {SFT_TEMPLATE: _sha256(WORK / SFT_TEMPLATE), SERVED_TEMPLATE: _sha256(halo_root() / SERVED_TEMPLATE)},
        "status": {name: f"draft: {why}" for name, why in DRAFT.items()},
        "sft_rows": {"path": SFT_ROWS, "sha256": SFT_ROWS_SHA256, "packed": SFT_ROWS + ".gz", "rows": sft_card.get("rows"),
                     "card": SFT_CARD,
                     "note": ("shakedown only (rows harvested from eval episodes); the final recipe swaps in the re-sourced "
                              "rows" if SFT_ROWS_SHA256 in SHAKEDOWN_ONLY_SFT else "")},
        "grpo_data": {"path": GRPO_DATA, "card": GRPO_CARD, "card_entry": GRPO_CARD_ENTRY, "rows": grpo_card["rows"],
                      "build": {"cwd": "halo_env", "argv": grpo_card["build"].replace("<dir>", "data/grpo-env-q3b/real-run-n64")},
                      "files_sha256": grpo_card["files_sha256"]},
        **PENDING,
        "rungs": {"rung1_sft": RUNG1, "rung2_env_grpo": RUNG2,
                  "rung3_judge_sft": {"epochs": JUDGE_SFT["num_train_epochs"], **JUDGE_SFT},
                  "rung4_r4_sft": {"epochs": JUDGE_SFT["num_train_epochs"], **JUDGE_SFT, **R4_SFT},
                  "dose3_sft": {"epochs": DOSE3_SFT["num_train_epochs"], **JUDGE_SFT, **R4_SFT, **DOSE3_SFT}},
    }


def compose_env(bt, grpo_modal) -> str:
    """docker-compose.vllm.yml's variables for this recipe: the images, the GPU split and the `vllm serve` flags
    grpo_modal.start_server adds to the compose command (bake_train's SERVER_EXTRA; no tool-call parser)."""
    served = "/" + SERVED_TEMPLATE  # the server service mounts ./jinja-templates at /jinja-templates
    lines = [
        "# docker-compose.vllm.yml variables for recipe/qwen3.8-27b. Written by recipe/make_configs.py; don't edit by hand.",
        "# Source it (set -a; . recipe/qwen3.8-27b/compose.env; set +a) after exporting HALO_SCRATCH: recipe/README.md.",
        "# Tag and digest: docker pulls and runs the digest, so a moved tag can't change what runs.",
        f"TRAIN_IMAGE={grpo_modal.TRAIN_IMAGE_TAG}@{train_image_digest()}",
        f"VLLM_IMAGE={grpo_modal.VLLM_IMAGE_TAG}@{VLLM_IMAGE_DIGEST}",
        "TRAINER_CUDA_DEVICES=0,1",
        "VLLM_CUDA_DEVICES=2",
        "VLLM_TP=1",
        "VLLM_GPU_MEM=0.85",
        f"VLLM_CHAT_TEMPLATE={served}",
        "# Empty, not unset: the rollout server runs without the auto tool-choice parser, as every rung's server did.",
        "VLLM_TOOL_CALLING_FLAGS=",
        f"VLLM_EXTRA_ARGS=\"{' '.join(bt.SERVER_EXTRA[MODEL])}\"",
    ]
    return "\n".join(lines) + "\n"


def final_problems(built: dict[str, dict]) -> list[str]:
    """Why these files can't be packaged as the final recipe; empty when they can."""
    out = [f"{name} is a draft: {why}" for name, why in DRAFT.items()]
    if "judge_sft" in built:
        for name, entry in PENDING.items():
            unset = [k for k in ("sha256", "rows") if k in entry and entry[k] is None]
            if unset:
                out.append(f"inputs.json {name} is not pinned: {unset} unset")
    if SFT_ROWS_SHA256 in SHAKEDOWN_ONLY_SFT:
        out.append(f"SFT rows {SFT_ROWS_SHA256[:8]} are shakedown-only (harvested from eval episodes)")
    env = built["env_grpo"]["environment_kwargs"]
    # Halo hands environment_kwargs to the env whole and the env takes the ladder nested (environment_kwargs.ladder);
    # a ladder key at the top level is an unknown argument there, so it fails the env build, not just this check.
    if flat := sorted(set(env) & set(FINAL_LADDER)):
        out.append(f"env_grpo.yaml sets {flat} at the top of environment_kwargs; the ladder goes under environment_kwargs.ladder")
    ladder = {k: (env.get("ladder") or {}).get(k) for k in FINAL_LADDER}
    if ladder != FINAL_LADDER:
        out.append(f"env_grpo.yaml's reward ladder is {ladder}, the accuracy climb runs {FINAL_LADDER}")
    if built["env_grpo"].get("save_strategy") in (None, "no"):
        out.append("env_grpo.yaml saves no adapter (save_strategy 'no')")
    for kind, cfg in built.items():
        if picks := {k: cfg[k] for k in FIXED_CHECKPOINT if k in cfg and cfg[k] != FIXED_CHECKPOINT[k]}:
            out.append(f"{kind}.yaml sets {picks}: a rung keeps its last checkpoint at a fixed step count, "
                       "never one an eval metric picks or an early stop ends")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with the committed files instead of writing them")
    ap.add_argument("--final", action="store_true", help="with --check: also refuse drafts and shakedown inputs (packaging)")
    args = ap.parse_args(argv)
    if args.final and not args.check:
        ap.error("--final goes with --check")
    built = built_configs()
    import bake_train  # noqa: PLC0415  (loaded with Modal stubbed by built_configs)
    import grpo_modal  # noqa: PLC0415

    texts = {f"{kind}.yaml": render(kind, public(kind, cfg)) for kind, cfg in built.items()}
    texts["inputs.json"] = json.dumps(inputs(bake_train, grpo_modal), indent=1) + "\n"
    texts["compose.env"] = compose_env(bake_train, grpo_modal)
    bad = []
    for name, text in texts.items():
        path = OUT / name
        if args.check:
            if not path.is_file() or path.read_text() != text:
                bad.append(str(path.relative_to(WORK)))
        else:
            path.write_text(text)
            print(f"wrote {path.relative_to(WORK)}")
    if bad:
        print(f"out of date with modal_launch/bake_train.py: {bad}; rerun python recipe/make_configs.py", file=sys.stderr)
        return 1
    if args.final:
        problems = final_problems({kind: public(kind, cfg) for kind, cfg in built.items()})  # what gets written
        for problem in problems:
            print(f"not final: {problem}", file=sys.stderr)
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
