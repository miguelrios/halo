"""Bake-off step 3 on Modal: the Halo trainability smoke for one student (render check, LoRA SFT, GRPO).

Reuses grpo_modal's combined image (Halo trainer + Halo's vLLM server in a venv), so the trainer and the server that
the GRPO step syncs weights into run in one container. Rows are uploaded to the volume per run (they are gitignored,
so a frozen worktree has none); their sha256 goes into every report.

    modal run modal_launch/bake_train.py::render_check --model google/gemma-4-26B-A4B-it --rows <messages.jsonl>
    modal run modal_launch/bake_train.py::bake_smoke --model google/gemma-4-26B-A4B-it --rows <dir with messages.jsonl>
    modal run modal_launch/bake_train.py::bake_env_grpo --model Qwen/Qwen3.8-27B [--sft-adapter bake/<tag>/sft/checkpoint-N]

Every function has a timeout; servers die with their function.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import modal

import proc_tree

from grpo_modal import CACHE, CODE, IGNORE, NCCL_ENV, app, combined_base_tilelang, combined_image, volume, with_code  # noqa: F401

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
GPU = os.environ.get("HALO_MODAL_GPU", "H100")
TPL = f"{CODE}/templates"
HALO_ROOT = Path(os.environ.get("HALO_ROOT", WORK.parent / "halo"))  # the checkout the bake-off server templates came from
SERVED = "/opt/halo-templates"  # same mount point as halo_modal, so the served file is byte-identical

# The AgentRun integration pin the env's bridge runs: halo/integration fd651a1507 (gaps A/B, compiler only), vendored
# byte for byte by bridge 9f148a0 with the schema/ it reads beside bin/ (the bare dist/cli.mjs alone fails at start,
# "Cannot find module '../schema/workflow.schema.json'"), so the run uses the vendored bundle and checks its sha. The
# bake-off env runs (8571fbc) ran the previous pin, 00ff5b5a19 (75d1bb6d...1063).
PIN_SHA = "a7af9f3e75a5f0f88b9f2a5830477c62b9a2e3fed2902176c1d2a630a058d281"
PIN_REL = "bridge/agentrun_bridge/vendor/bin/agentrun-host.mjs"
PIN_IN = f"{CODE}/bridge/agentrun_bridge/vendor/bin/agentrun-host.mjs"
GAPDUMP = f"{CODE}/gap_dump.py"  # per-step top-5 trainer-vs-vLLM log-prob gap tokens (lead E-BAKE9), on every GRPO run
PREFLIGHT = f"{CODE}/env_preflight.py"  # CPU-only env-backend check before the vLLM server (lead E-BAKE18)
CHAIN_CHECK = f"{CODE}/chain_check.py"  # SFT->GRPO chaining checks after the merge (lead E-BAKE14)
CHAIN_DIAG = f"{CODE}/chain_diag.py"  # the five diagnostics on the real fold (lead, 12-02, after chain 040938)
DRIFT = f"{CODE}/drift.py"  # LR arms: policy KL vs init on a fixed probe, and the merge rounding readout (lead, 12-02)

# Both students train on one image: Halo hopper-1.3.0 + vLLM 0.32.0 + tilelang (torch/triton held), which fla needs
# for Qwen3.8's gated-delta backward on Hopper (fla #640); Gemma never calls fla.
# Code-mode GRPO (E2, lead 12-02): halo_env's agentrun_codemode env runs each rollout's script in QuickJS through
# pi-codemode, which needs Node >= 22.19 and codemode_host's locked node_modules, installed as halo_modal's eval image
# does (same Node, same lockfile, /opt/node_modules reached from the mounted codemode_host/runner.mjs by walking up).
# These layers sit after the heavy base and before the code mounts, so the base stays cached; the image id changes.
CM_NODE_VERSION = "22.23.2"  # = halo_modal.NODE_VERSION
CM_NODE = f"/opt/node-v{CM_NODE_VERSION}-linux-x64/bin/node"
_codemode_base = (
    combined_base_tilelang
    .run_commands(f"curl -fsSL https://nodejs.org/dist/v{CM_NODE_VERSION}/node-v{CM_NODE_VERSION}-linux-x64.tar.xz"
                  " | tar -xJ -C /opt")
    .add_local_file(WORK / "halo_env/codemode_host/package.json", "/opt/codemode-deps/package.json", copy=True)
    .add_local_file(WORK / "halo_env/codemode_host/package-lock.json", "/opt/codemode-deps/package-lock.json", copy=True)
    .run_commands(f"cd /opt/codemode-deps && PATH=/opt/node-v{CM_NODE_VERSION}-linux-x64/bin:$PATH npm ci --ignore-scripts"
                  " && mv node_modules /opt/node_modules && ls /opt/node_modules/@earendil-works")
    .env({"HALO_NODE": CM_NODE, "HALO_PI_CODEMODE": "/opt/node_modules/@earendil-works/pi-codemode/dist/index.js"})
)
bake_image = (with_code(_codemode_base).add_local_python_source("grpo_modal").add_local_dir(HERE / "templates", TPL, ignore=IGNORE)
              .add_local_dir(HALO_ROOT / "jinja-templates", SERVED)
              .add_local_file(HERE / "gap_dump.py", GAPDUMP)
              .add_local_file(HERE / "env_preflight.py", PREFLIGHT)
              .add_local_file(HERE / "chain_check.py", CHAIN_CHECK)
              .add_local_file(HERE / "chain_diag.py", CHAIN_DIAG)
              .add_local_file(HERE / "drift.py", DRIFT)
              .add_local_dir(WORK / "compiler", f"{CODE}/compiler", ignore=IGNORE)  # pairs/dates.js: the code-mode prelude
              .add_local_python_source("kv_report", "proc_tree"))

# Per student: the template the server runs, the SFT render (a thinking-off variant where Halo's SFT path can't pass
# the switch), the assistant marker the collator trains after, and the template kwargs the server is sent.
STUDENTS = {
    "google/gemma-4-26B-A4B-it": {
        "served_template": f"{SERVED}/gemma4/gemma4-reasoning-effort.jinja",
        "sft_template": f"{TPL}/gemma4-sft-thinking-off.jinja",
        "assistant_marker": "<|turn>model\n",
        "serve_kwargs": {"enable_thinking": False},
        "doubled": ["<bos><bos>", "<|turn>model\n<|turn>model", "<turn|><turn|>", "<|channel>thought\n<channel|><|channel>",
                    "<|think|>"],
    },
    "Qwen/Qwen3.8-27B": {
        "served_template": f"{SERVED}/qwen3/qwen3.8-reasoning-effort.jinja",
        "sft_template": f"{TPL}/qwen3.8-sft-thinking-off.jinja",
        "assistant_marker": "<|im_start|>assistant\n",
        "serve_kwargs": {"enable_thinking": False},
        "doubled": ["<|im_start|>assistant\n<|im_start|>", "<|im_end|><|im_end|>", "</think>\n\n<think>", "Reasoning effort is set"],
    },
}


def _sha(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _norm_conv(messages: list[dict]) -> list[dict]:
    """Drop the row's null cells (thinking, tool_call_id) the way the dataset loader's columns would carry them."""
    return [{k: v for k, v in m.items() if v is not None} for m in messages]


@app.function(image=bake_image, cpu=4, memory=16384, volumes={CACHE: volume}, timeout=20 * 60)
def render_check_remote(model: str, rows: list[dict]) -> dict:
    """Render each row through Halo's own SFT path (tokenize_training_conversation) with the SFT template, and the
    same row minus its last turn as the server would (served template, add_generation_prompt, the serve kwargs).
    The SFT text must start with the served prompt byte for byte, then carry the final answer."""
    import copy

    from transformers import AutoTokenizer, GenerationConfig
    from halo.data.chat_render import render_chat_template, tokenize_training_conversation

    st = STUDENTS[model]
    base = AutoTokenizer.from_pretrained(model)
    sft_tok, srv_tok = copy.deepcopy(base), copy.deepcopy(base)
    sft_tok.chat_template = Path(st["sft_template"]).read_text()
    srv_tok.chat_template = Path(st["served_template"]).read_text()
    gc = GenerationConfig.from_pretrained(model)
    eos = gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id]
    out = {"model": model, "eos_ids": eos, "bos_id": base.bos_token_id, "rows": []}
    for row in rows:
        conv = _norm_conv(row["messages"])
        r: dict = {"id": row["id"], "kind": row["_kind"]}
        enc = tokenize_training_conversation(sft_tok, conv, row, frozenset(eos), conversation_field="messages",
                                             tools_field="tools")
        ids = enc["input_ids"]
        text = sft_tok.decode(ids)
        r["tokens"] = len(ids)
        r["bos_count"] = ids.count(base.bos_token_id)
        r["ends_with"] = sft_tok.convert_ids_to_tokens(ids[-3:])
        tools = json.loads(row["tools"]) if isinstance(row.get("tools"), str) else row.get("tools")
        last = max(i for i, m in enumerate(conv) if m["role"] == "assistant")
        kw = {"tools": tools} if tools is not None else {}
        served = render_chat_template(srv_tok, conv[:last], add_generation_prompt=True, **kw, **st["serve_kwargs"])
        r["served_prompt_is_prefix"] = text.startswith(served)
        if not r["served_prompt_is_prefix"]:
            n = next((i for i, (a, b) in enumerate(zip(text, served)) if a != b), min(len(text), len(served)))
            r["first_diff_at"] = n
            r["sft_at_diff"] = text[max(0, n - 120):n + 160]
            r["served_at_diff"] = served[max(0, n - 120):n + 160]
        rest = text[len(served):] if r["served_prompt_is_prefix"] else ""
        answer = conv[last].get("content") or ""
        r["answer_follows_prompt"] = bool(answer) and rest.lstrip().startswith(answer.strip()[:200])
        r["doubled"] = {d: text.count(d) for d in st["doubled"] if text.count(d) > (0 if d == "<|think|>" else 0)}
        r["marker_count"] = text.count(st["assistant_marker"])
        r["head"] = text[:700]
        r["tail"] = text[-260:]
        r["served_tail"] = served[-160:]
        out["rows"].append(r)
    return out


def pick_rows(path: str) -> list[dict]:
    """One row of each kind the lead named: composed plumbing, composed judged (a classify call), teacher, general,
    and a row with a tool-call turn."""
    want = {"composed_plumbing": None, "composed_judged": None, "teacher": None, "general": None, "tool_call": None}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        src = row["source"].split(":")[0]
        last = row["messages"][-1].get("content") or ""
        calls = any(m.get("tool_calls") for m in row["messages"])
        kind = ("tool_call" if calls else "general" if src == "general" else "teacher" if src == "teacher"
                else "composed_judged" if "models.classify" in last else "composed_plumbing")
        if want.get(kind) is None:
            row["_kind"] = kind
            want[kind] = row
        if all(want.values()):
            break
    return [r for r in want.values() if r]


@app.local_entrypoint()
def render_check(model: str = "google/gemma-4-26B-A4B-it", rows: str = "", out: str = "") -> None:
    picked = pick_rows(rows)
    res = render_check_remote.remote(model, picked)
    res["rows_file_sha256"] = _sha(rows)
    text = json.dumps(res, indent=1)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text)
    for r in res["rows"]:
        print(r["kind"], r["id"][:70], {k: r[k] for k in ("tokens", "bos_count", "served_prompt_is_prefix",
                                                         "answer_follows_prompt", "doubled", "marker_count", "ends_with")})
        if not r["served_prompt_is_prefix"]:
            print("  DIFF at", r["first_diff_at"], "\n  sft:", repr(r["sft_at_diff"]), "\n  srv:", repr(r["served_at_diff"]))


# ---------------------------------------------------------------------------------------------------------------------
# TODO(Q3b, lead 12-02): split each multi-turn tool_use row into one example per assistant turn: the prefix rendered
# exactly as vLLM serves it at that turn (served template, thinking off, add_generation_prompt), loss on that turn only.
# One render of the whole row can't match serving on every turn: a past turn re-rendered as history drops the empty
# thought channel it was sampled after (Gemma), so the smoke's single render matches turn 1 and not the history.
#
# Step 3 smoke: a 20-step LoRA SFT on the rows, then online GRPO steps with the LoRA folded into a full-weight NCCL
# push to a vLLM server in the same container. GRPO starts from the base weights with a fresh adapter: the smoke
# proves the trainer, the sync and the trainer-vs-engine log-prob parity, not the SFT checkpoint.

SFT_ARGS = {  # per student, on top of the shared LoRA SFT settings (Q3's: r64/a128, lr 1e-4 cosine, warmup 8, 8192)
    "google/gemma-4-26B-A4B-it": {
        "attn_implementation": "sdpa",  # Halo: the only viable backend (global_head_dim=512)
        "moe_balancing": "none",
        "expert_parallel_size": 2,  # EP=1 keeps all 128 experts on every rank: step 1 OOM'd at 76.8 GiB (12-02 00:36)
        "pad_token": "<pad>",
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],  # expert LoRA needs EP grouped adapters
        "gradient_checkpointing_kwargs": {"use_reentrant": True},  # MoE runs reentrant GC
    },
    "Qwen/Qwen3.8-27B": {
        "attn_implementation": "flash_attention_2",  # Halo: packed SFT rows on this family take FA2
        # ZeRO-3: under Halo's ZeRO-2 default a 27B dense model stays gathered through each forward (OOM at step 1).
        # Gemma can't take it: Halo rejects reshard_after_forward with an EP group (ep_group_size > 1).
        "fsdp_reshard_after_forward": True,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
    },
}
GRPO_ARGS = {
    "google/gemma-4-26B-A4B-it": {"attn_implementation": "sdpa", "moe_balancing": "none", "expert_parallel_size": 2,
                                  "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                                  "gradient_checkpointing_kwargs": {"use_reentrant": True}},
    "Qwen/Qwen3.8-27B": {"attn_implementation": "flash_attention_2", "fsdp_reshard_after_forward": True,
                         "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                         "gradient_checkpointing_kwargs": {"use_reentrant": False}},
}
SERVER_EXTRA = {
    "google/gemma-4-26B-A4B-it": ["--max-model-len", "8192"],
    # Hybrid: each running sequence holds one Mamba cache block. At 0.90 util the bake-off server had 325 blocks; this
    # server runs at 0.85 (~4 GB less pool, est. ~235 blocks), so 256 could refuse CUDA graph capture. 128 still covers
    # 32 rollouts plus their judge calls.
    "Qwen/Qwen3.8-27B": ["--max-model-len", "8192", "--max-num-seqs", "128"],
}


def _dict_lines(text: str) -> list[dict]:
    import ast

    out = []
    for m in re.finditer(r"^\{'[^\n]*\}$", text, re.M):
        try:
            out.append(ast.literal_eval(m.group(0)))
        except (ValueError, SyntaxError):
            pass
    return out


# The SFT builder's optimizer defaults (Q3, rung 1). Every card written before these became arguments ran with them, so
# a run that leaves them unset builds the same config byte for byte (test_sft_args.py pins it).
SFT_LR, SFT_GA, SFT_SCHEDULER = 1.0e-4, 8, "cosine"
# An SFT trains on SFT_RANKS ranks (GPUs 0..SFT_RANKS-1) in a container allocated SFT_GPUS (the third serves the
# merge chain's checks); the record carries both, and GPU-hours are billed on the allocation (lead 15:16Z).
SFT_RANKS, SFT_GPUS = 2, 3


def sft_config(model: str, run: Path, data: Path | list[Path], sft_steps: int, epochs: int = 0, seed: int = 42,
               warmup: int = 8, lr: float = SFT_LR, ga: int = SFT_GA, scheduler: str = SFT_SCHEDULER,
               extra: dict | None = None, save_steps: int = 0, base_path: str = "") -> dict:
    """The Halo SFT config _run_sft writes. ``base_path`` (a volume parent, PARENT_PINS: CW) is the directory Halo
    trains from in place of the hub id; the student's settings stay ``model``'s and no ``model_revision`` may ride in
    ``extra`` with it (a local directory has no revision). ``save_steps`` (epochs runs only; rung 4) saves an adapter every that many
    updates instead of at each epoch end; 0, the default, builds what the builder built before. ``data`` is one rows file or a list of them (Halo's ``dataset`` list, in
    order). ``lr``, ``ga`` (gradient accumulation steps) and ``scheduler`` default to the builder's old fixed values.
    ``extra`` keys are added last (a pin such as ``model_revision``); one that would replace a key the builder set is
    refused, so a caller can't override the builder by accident."""
    st = STUDENTS[model]
    if base_path and "model_revision" in (extra or {}):
        raise ValueError("a base_path parent takes no model_revision: a local directory has no Hub revision")
    cfg = {"model_name_or_path": base_path or model, "chat_template": st["sft_template"], "force_chat_template": True,
           "dataset": [str(d) for d in (data if isinstance(data, list) else [data])], "conversation_field": "messages",
           "tools_field": "tools",
           "assistant_message_template": st["assistant_marker"], "test_size": 0.01,
           "use_peft": True, "lora_r": 64, "lora_alpha": 128,
           "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1, "gradient_accumulation_steps": ga,
           "max_steps": sft_steps, "learning_rate": lr, "lr_scheduler_type": scheduler, "warmup_steps": warmup,
           "seed": seed, "data_seed": seed,
           "max_length": 8192, "packing": True, "gradient_checkpointing": True,
           "output_dir": str(run / "sft"), "save_strategy": "steps", "save_steps": sft_steps, "save_only_model": True,
           "eval_strategy": "no", "logging_steps": 1, "logging_first_step": True, "report_to": "none",
           **SFT_ARGS[model]}
    if epochs:
        del cfg["max_steps"], cfg["save_steps"]
        # Eval loss on the held-out rows (test_size) at every epoch end: the overfit signal next to train loss.
        cfg.update(num_train_epochs=epochs, save_strategy="epoch", eval_strategy="epoch")
        if save_steps:
            cfg.update(save_strategy="steps", save_steps=save_steps)
    elif save_steps:
        raise ValueError("save_steps is for an epochs run; a steps run saves at sft_steps")
    clash = sorted(set(extra or {}) & set(cfg))
    if clash:
        raise ValueError(f"extra would replace the builder's {clash}")
    cfg.update(extra or {})
    return cfg


def _run_sft(model: str, run: Path, data: Path | list[Path], sft_steps: int, env: dict, epochs: int = 0, seed: int = 42,
             warmup: int = 8, timeout_min: int = 75, lr: float = SFT_LR, ga: int = SFT_GA,
             scheduler: str = SFT_SCHEDULER, extra: dict | None = None, save_steps: int = 0, base_path: str = "") -> dict:
    """Halo LoRA SFT on GPUs 0,1 (the Q3 settings, the student's thinking-off SFT template); the adapter lands in
    run/sft/checkpoint-<sft_steps>. ``epochs`` > 0 trains whole epochs instead, saving an adapter at every epoch end
    (rung 1). ``seed`` is the trainer and data seed. ``lr``/``ga``/``scheduler``/``extra``: :func:`sft_config`.
    Returns the config, command, rc, loss by step, log tail and wall."""
    import yaml

    cfg = sft_config(model, run, data, sft_steps, epochs=epochs, seed=seed, warmup=warmup, lr=lr, ga=ga,
                     scheduler=scheduler, extra=extra, save_steps=save_steps, base_path=base_path)
    cfg_path = run / "sft.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    log = run / "sft.log"
    cmd = ["halo", "launch", "sft", str(cfg_path), "-n", str(SFT_RANKS)]
    t = time.monotonic()
    with log.open("w") as f:
        p = subprocess.run(cmd, cwd="/workspace", stdout=f, stderr=subprocess.STDOUT,
                           env={**env, "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(SFT_RANKS)))},
                           timeout=timeout_min * 60)
    text = log.read_text()
    logs = [d for d in _dict_lines(text) if "loss" in d and "train_runtime" not in d]
    return {"sft_config": cfg, "sft_command": cmd, "sft_cwd": "/workspace", "sft_rc": p.returncode, "sft_s": round(time.monotonic() - t, 1),
            "sft_loss_by_step": {i + 1: d.get("loss") for i, d in enumerate(logs)},
            "sft_eval": [d for d in _dict_lines(text) if "eval_loss" in d],
            "sft_train_summary": next((d for d in _dict_lines(text) if "train_runtime" in d), None), "sft_log_tail": text[-6000:]}


@app.function(image=bake_image, gpu=f"{GPU}:3", volumes={CACHE: volume}, single_use_containers=True, timeout=150 * 60)
def bake_smoke_remote(model: str, tag: str, sft_steps: int, grpo_steps: int, max_completion: int, skip_sft: bool) -> dict:
    import yaml

    from grpo_modal import _stop, start_server, wait_health

    st = STUDENTS[model]
    run = Path(f"{CACHE}/bake/{tag}")
    data = run / "data" / "messages.jsonl"
    res: dict = {"tag": tag, "model": model, "gpu": f"{GPU}:3", "rows_sha256": _sha(str(data)), "wall_s": {},
                 "image_id": os.environ.get("MODAL_IMAGE_ID")}
    t0 = time.monotonic()
    env = {**os.environ, **NCCL_ENV, "CUDA_VISIBLE_DEVICES": "0,1"}

    # --- SFT: 2 GPUs, global batch 16 (2 x 8), the Q3 LoRA settings, the thinking-off SFT template ---
    if not skip_sft:
        res.update(_run_sft(model, run, data, sft_steps, env))
        res["wall_s"]["sft"] = res.pop("sft_s")
        volume.commit()
        if res["sft_rc"] != 0:
            res["wall_s"]["total"] = round(time.monotonic() - t0, 1)
            return res

    # --- GRPO: vLLM on GPU 2 (weight-transfer NCCL), trainer on GPUs 0,1; LoRA folded into the push ---
    slog, tlog = run / "server.log", run / "grpo.log"
    t = time.monotonic()
    proc = start_server(model, "2", 8000, slog, ["--chat-template", st["served_template"], *SERVER_EXTRA[model]])
    try:
        res["wall_s"]["server_health"] = wait_health(proc, 8000, 2400)
        gcfg = {"model_name_or_path": model, "chat_template": st["served_template"], "force_chat_template": True,
                "dataset": "openai/gsm8k:main@train", "test_size": 0.01, "prompt_field": "question",
                "system_prompt": "Solve the problem step by step and put your final numeric answer in \\boxed{}.",
                "reasoning_effort": "low", "rewards": [{"source": "accuracy"}],
                "beta": 0.0, "num_iterations": 1, "epsilon": 0.15, "scale_rewards": "group", "num_generations": 4,
                "temperature": 1.0, "loss_type": "grpo", "per_device_train_batch_size": 4,
                # Lead E-BAKE11: per-token IS. TRL's default (sequence_mask) multiplies ~1,200 tokens' ratios, so
                # 0.01-nat noise per token moves whole completions' weights; Halo's preflight remedy says the same.
                **ONLINE_IS,
                "per_device_eval_batch_size": 4, "gradient_accumulation_steps": 1, "max_steps": grpo_steps,
                "learning_rate": 1.0e-5, "lr_scheduler_type": "constant", "max_prompt_length": 512,
                "max_completion_length": max_completion, "use_vllm": True, "vllm_mode": "server",
                "use_peft": True, "lora_r": 64, "lora_alpha": 128, "gradient_checkpointing": True,
                "output_dir": str(run / "grpo"), "save_strategy": "no", "eval_strategy": "no",
                "logging_steps": 1, "logging_first_step": True, "report_to": [], "log_completions": False,
                **GRPO_ARGS[model]}
        gpath = run / "grpo.yaml"
        gpath.write_text(yaml.safe_dump(gcfg, sort_keys=False))
        res["grpo_config"] = gcfg
        res["is_settings"] = {"path": "online", **ONLINE_IS}
        res["grpo_init"] = _grpo_init(model)
        cmd = ["torchrun", "--nproc_per_node=2", GAPDUMP, "scripts/training/grpo/online.py", str(gpath),
               "--vllm_server_host=127.0.0.1", "--vllm_server_port=8000"]
        t = time.monotonic()
        with tlog.open("w") as f:
            p = subprocess.run(cmd, cwd="/workspace", stdout=f, stderr=subprocess.STDOUT, env=env, timeout=60 * 60)
        res["wall_s"]["grpo"] = round(time.monotonic() - t, 1)
        res["grpo_rc"] = p.returncode
        text = tlog.read_text()
        steps = [d for d in _dict_lines(text) if "reward" in d]
        keep = ("loss", "grad_norm", "reward", "reward_std", "rewards/accuracy/mean", "frac_reward_zero_std",
                "completions/mean_length", "completions/clipped_ratio", "sampling/sampling_logp_difference/mean",
                "sampling/sampling_logp_difference/max", "sampling/importance_sampling_ratio/mean",
                "sampling/importance_sampling_ratio/max", "step_time")
        res["grpo_steps"] = [{k: d.get(k) for k in keep} for d in steps]
        res["parity_probe"] = [ln.strip()[-260:] for ln in text.splitlines() if "parity probe" in ln.lower()][:6]
        res["gap_dump"] = _gapdump_lines(text)
        res["is_settings_echo"] = [d for d in res["gap_dump"] if d.get("tag") == "GAPDUMP_ARGS"]
        res["grpo_log_tail"] = text[-8000:]
    except Exception as e:  # noqa: BLE001 - report it, the logs say why
        res["error"] = repr(e)
    finally:
        _stop(proc)
        res["server_log_tail"] = slog.read_text()[-5000:] if slog.exists() else ""
        res["wall_s"]["total"] = round(time.monotonic() - t0, 1)
        volume.commit()
    return res


@app.local_entrypoint()
def bake_smoke(model: str = "google/gemma-4-26B-A4B-it", rows_dir: str = "", sft_steps: int = 20, grpo_steps: int = 2,
          max_completion: int = 2048, skip_sft: bool = False, out: str = "", expect_sha: str = "") -> None:
    tag = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + model.split("/")[-1]
    local_sha0 = _sha(str(Path(rows_dir) / "messages.jsonl"))
    if expect_sha and local_sha0 != expect_sha:
        raise SystemExit(f"rows sha {local_sha0} != expected {expect_sha}")
    fenced = new_fit_problems([str(Path(rows_dir) / "messages.jsonl")])
    if fenced:
        raise SystemExit(f"the rows are refused for a new fit ({len(fenced)}): {fenced[:5]}")
    with volume.batch_upload() as b:
        for name in ("messages.jsonl", "manifest.json", "README.md"):
            b.put_file(str(Path(rows_dir) / name), f"/bake/{tag}/data/{name}")
    local_sha = _sha(str(Path(rows_dir) / "messages.jsonl"))
    print(f"tag {tag} rows sha256 {local_sha}", flush=True)
    if expect_sha and local_sha != expect_sha:
        raise SystemExit(f"rows sha {local_sha} != expected {expect_sha}")
    t = time.monotonic()
    res = bake_smoke_remote.remote(model, tag, sft_steps, grpo_steps, max_completion, skip_sft)
    res["local_wall_s"] = round(time.monotonic() - t, 1)
    res["rows_sha256_local"] = local_sha
    d = Path(out or f"results/bakeoff/{model.replace('/', '-')}/smoke")
    d.mkdir(parents=True, exist_ok=True)
    for key in ("sft_log_tail", "grpo_log_tail", "server_log_tail"):
        (d / f"smoke__{tag}.{key.replace('_tail', '')}").write_text(res.pop(key, ""))
    (d / f"smoke__{tag}.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("config")}, indent=1, default=str))


# ---------------------------------------------------------------------------------------------------------------------
# Env GRPO smoke (lead E-BAKE6): 2 steps of environmental GRPO on agentrun_compile, the js format (the reply is a
# script the bridge compiles), reward from the env's verifier, code nodes run in the confined trusted host (the
# bridge default, as in halo_env/configs; an untrusted host refuses any workflow with a code node), the judge answered
# by the student's own vLLM (logprobs), 4 train-family prompts x 8 rollouts per step. Same container shape as the smoke.

# Completion cap for env GRPO (lead E-BAKE3): p99 x 1.5 of the assistant-turn token length on the compile rows of
# sft-q3b-js 45e652b8 (1,224 rows), rounded up to 256. Gemma p99 806 -> 1209, Qwen3.8 p99 771 -> 1157; both -> 1280.
ENV_MAX_TOKENS = 1280

# The bridge runner the env builds, shared by the preflight and the training config so both check the same host. trusted
# stays at its default (a confined trusted host, as in halo_env/configs): an untrusted host refuses every workflow with
# a code node (Gemma env 012126).
ENV_RUNNER_KWARGS = {"timeout": 120}

# Importance-sampling correction (lead E-BAKE11). Online GRPO: per-token truncate at TRL's cap 3.0, not TRL's default
# sequence_mask (a ratio summed over ~1,200 tokens shrinks or masks whole completions for per-token noise).
# Environmental GRPO: Halo's own per-token truncate at vllm_importance_sampling_clip_max on the engine's sampled
# tokens. Its loss never reads vllm_importance_sampling_mode (environmental/loss/importance_sampling.py compute_is_ratio
# takes only clip_max), but environmental_rules.py:383 validates it against TRL's default and token_truncate, so it is
# set to token_truncate explicitly: the config names the correction the loss applies (lead, 12-02).
ENV_IS_ARGS = {"vllm_importance_sampling_correction": True, "vllm_importance_sampling_mode": "token_truncate",
               "vllm_importance_sampling_clip_max": 3.0}
ONLINE_IS = {"vllm_importance_sampling_correction": True, "vllm_importance_sampling_mode": "token_truncate",
             "vllm_importance_sampling_clip_max": 3.0}
ENV_IS = {"path": "environmental", "correction": "Halo per-token truncate (environmental/loss/importance_sampling.py)",
          **ENV_IS_ARGS, "train_on_sampled_tokens": True}


def _grpo_init(model: str, adapter_dir: str | None = None, revision: str | None = None,
               base_pin: dict | None = None, base_dir: str = "") -> dict:
    """Where a GRPO run's policy starts (lead E-BAKE13): the base id and the Hub commit its cached snapshot holds, and,
    for a chained run, the SFT adapter folded into it with that file's sha256. With ``base_pin`` (a volume parent,
    checked by volume_parent_problems before this) the base is that directory, named by its pinned weights; no Hub
    snapshot is looked up."""
    init: dict = {"kind": "base" if adapter_dir is None else "sft_adapter_merged", "base": model}
    if base_pin is not None:
        init.update(base=base_dir, base_weights=base_pin["weights"], base_parent=base_pin["parent"], base_revision=None)
    else:
        try:
            from huggingface_hub import snapshot_download

            init["base_revision"] = Path(_base_snapshot(snapshot_download, model, revision)).name
        except Exception as e:  # noqa: BLE001
            init["base_revision_error"] = repr(e)[:200]
    if adapter_dir is not None:
        init["adapter_dir"] = adapter_dir
        f = Path(adapter_dir) / "adapter_model.safetensors"
        init["adapter_sha256"] = _sha(str(f)) if f.exists() else None
    return init


def _gapdump_lines(text: str) -> list:
    """The GAPDUMP / GAPDUMP_ERROR records gap_dump.py printed, parsed."""
    out = []
    for ln in text.splitlines():
        for tag in ("GAPDUMP_ERROR ", "GAPDUMP_ARGS ", "GAPDUMP "):
            if tag in ln:
                try:
                    # raw_decode: another rank's partial line may follow the record on the same line
                    out.append({"tag": tag.strip(), **json.JSONDecoder().raw_decode(ln.split(tag, 1)[1])[0]})
                except ValueError:
                    out.append({"tag": tag.strip(), "raw": ln[-400:]})
                break
    return out

ENV_GRPO_ARGS = {
    "google/gemma-4-26B-A4B-it": {"attn_implementation": "sdpa", "moe_balancing": "none", "expert_parallel_size": 2,
                                  "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                                  "gradient_checkpointing_kwargs": {"use_reentrant": True}},
    "Qwen/Qwen3.8-27B": {"attn_implementation": "flash_attention_2", "fsdp_reshard_after_forward": True,
                         "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                         "gradient_checkpointing_kwargs": {"use_reentrant": False}},
}


# --- SFT->GRPO chaining (lead E-BAKE14) -------------------------------------------------------------------------------
# A chained run folds a Halo SFT LoRA adapter into its base inside the GRPO container (Halo's merge_peft_adapters.py,
# --streaming: shard by shard on CPU, no model loaded, tensors keep the base's dtype and key spelling and the base's
# config is copied), to container-local disk, then serves and trains from the merged dir. Checks before the server:
# chain_check.py identity (tokenizer, chat template, generation config identical to base; renders byte-equal), then
# weights, the merge gate (gate call A, 12-02: every target tensor == bf16(W + s*B@A) within 1% of ||s*B@A||, the changed
# set == the target set, every other tensor byte-equal), then logits (merged vs base + the unmerged adapter on 4 SFT
# rows), recorded and not gated: on Qwen3.8 the bf16 path difference between a merged and an unmerged forward exceeds a
# one-module fault (results/bakeoff/chain/README.md). After training: the step-1 weight-sync parity probe, recorded
# beside the same model's base-start env run.
MERGE_SCRIPT = "/workspace/scripts/after_training/merge_peft_adapters.py"
CHAIN_DIR = "/tmp/chain"  # container-local disk, not the volume: the merged checkpoint (~52-54 GB bf16) dies with it
# Modal's per-container disk quota defaults to 512 GiB ("A per-container disk quota that defaults to 512 GiB", Modal
# guide, Resources > Disk limits, read 2026-12-02); set explicitly so a chained run's disk is on the record. It holds
# one merged checkpoint plus the server's caches. Modal bills a disk request through the memory request at 20:1.
EPHEMERAL_DISK_MIB = 512 * 1024
# The step-1 weight-sync parity probe of each model's base-start env GRPO run (8571fbc: Gemma 013757, Qwen3.8 014623).
PARITY_BASE_RUN = {"google/gemma-4-26B-A4B-it": 0.010, "Qwen/Qwen3.8-27B": 0.001}


def _check_line(stdout: str, tag: str) -> dict:
    line = next((x for x in stdout.splitlines() if x.startswith(tag + " ")), "")
    try:
        return json.loads(line[len(tag) + 1:]) if line else {"ok": False, "error": f"no {tag} line"}
    except json.JSONDecodeError:
        return {"ok": False, "raw": line[-2000:]}


def _base_snapshot(snapshot_download, model: str, revision: str | None) -> str:
    """The cached base snapshot's directory: at ``revision`` when one is given (rung 3: 37561816, never the cache's
    default ref), else the cache default (the older rungs, unchanged)."""
    if revision:
        return snapshot_download(model, revision=revision, local_files_only=True)
    return snapshot_download(model, local_files_only=True)


def _chain(model: str, run: Path, adapter_dir: str, rows: str, env: dict, revision: str | None = None,
           base_dir: str = "") -> dict:
    """Merge the adapter to local disk and run the identity and weight gates, then the logit record; ``ok`` False stops
    the run before the server starts. Every step's record lands in the result either way. ``revision``: the base's
    Hub commit, resolved explicitly and refused unless the snapshot is that commit.

    ``base_dir``: a volume parent's directory (PARENT_PINS; the caller checked its digest), the base the adapter must
    have trained on and the one every step folds onto and compares against: the adapter's recorded base must be that
    directory (by path), the merge's adapter copy names it with no revision, and identity, weights and logits read it.
    No Hub snapshot is resolved, and a revision is refused with it."""
    st = STUDENTS[model]
    out: dict = {"adapter_dir": adapter_dir, "rows": rows, "ok": False, "s": {}}
    acfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    out["adapter_base"] = acfg.get("base_model_name_or_path")
    out["adapter_revision"] = acfg.get("revision")
    # Halo's SFT records the base either as the hub id or as the HF-cache snapshot path it loaded (Gemma's smoke wrote
    # the container-internal volume path, models--google--gemma-4-26B-A4B-it/snapshots/<sha>); both must name `model`.
    if base_dir:
        out["base_dir"] = base_dir
        if revision:
            out["error"] = f"a volume base {base_dir} takes no Hub revision (got {revision})"
            return out
        if not out["adapter_base"] or Path(out["adapter_base"]).resolve() != Path(base_dir).resolve():
            out["error"] = f"adapter base {out['adapter_base']!r} is not the volume parent {base_dir!r}"
            return out
        if out["adapter_revision"]:
            out["error"] = f"adapter records revision {out['adapter_revision']!r} of a local base {base_dir!r}"
            return out
        out["base_snapshot_revision"] = None
    else:
        snap = re.search(r"models--([^/]+)--([^/]+)/snapshots/([0-9a-f]{40})", out["adapter_base"] or "")
        if out["adapter_base"] != model and not (snap and f"{snap.group(1)}/{snap.group(2)}" == model):
            out["error"] = f"adapter base {out['adapter_base']!r} is not {model!r}"
            return out
        from huggingface_hub import snapshot_download

        out["base_revision_pinned"] = revision
        base_dir = _base_snapshot(snapshot_download, model, revision)
        out["base_snapshot_revision"] = Path(base_dir).name
        if revision and out["base_snapshot_revision"] != revision:
            out["error"] = f"base snapshot {out['base_snapshot_revision']} is not the pinned base revision {revision}"
            return out
        # A commit sha the adapter records (its revision, or its snapshot path) must be the snapshot merged into; a
        # branch name (or none) is only recorded.
        for rev in (out["adapter_revision"] or "", snap.group(3) if snap else ""):
            if re.fullmatch(r"[0-9a-f]{40}", rev) and rev != out["base_snapshot_revision"]:
                out["error"] = f"adapter base revision {rev} != cached base snapshot {out['base_snapshot_revision']}"
                return out
    # A local copy names the base by hub id and snapshot sha, so the merge and the checks resolve it through this
    # container's HF cache whatever path the SFT container saw (a volume parent: by its directory, no revision). The
    # volume copy is left as written.
    local = Path(CHAIN_DIR) / "adapter"
    shutil.rmtree(local, ignore_errors=True)
    shutil.copytree(adapter_dir, local, ignore=shutil.ignore_patterns("optimizer.pt", "scheduler.pt", "rng_state*.pth"))
    if out.get("base_dir"):
        acfg.update(base_model_name_or_path=base_dir, revision=None)
    else:
        acfg.update(base_model_name_or_path=model, revision=out["base_snapshot_revision"])
    (local / "adapter_config.json").write_text(json.dumps(acfg, indent=2))
    out["adapter_sha256"] = _sha(str(local / "adapter_model.safetensors"))
    adapter_dir = str(local)
    merged = f"{CHAIN_DIR}/merged"
    shutil.rmtree(merged, ignore_errors=True)
    Path(CHAIN_DIR).mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    with (run / "merge.log").open("w") as f:
        p = subprocess.run(["python", MERGE_SCRIPT, "--adapter_dir", adapter_dir, "--output_dir", merged, "--streaming"],
                           cwd="/workspace", stdout=f, stderr=subprocess.STDOUT, env=env, timeout=45 * 60)
    out["s"]["merge"] = round(time.monotonic() - t, 1)
    out["merge_rc"] = p.returncode
    out["merge_log_tail"] = (run / "merge.log").read_text()[-3000:]
    if p.returncode != 0:
        out["error"] = "merge failed (see merge_log_tail)"
        return out
    out["merged_dir"] = merged
    out["merged_bytes"] = sum(f.stat().st_size for f in Path(merged).rglob("*") if f.is_file())
    out["disk_free_bytes_after_merge"] = shutil.disk_usage(CHAIN_DIR).free

    t = time.monotonic()
    p = subprocess.run(["python", CHAIN_CHECK, "identity", "--base", base_dir, "--merged", merged, "--adapter", adapter_dir,
                        "--served-template", st["served_template"], "--sft-template", st["sft_template"], "--rows", rows,
                        "--serve-kwargs", json.dumps(st["serve_kwargs"])],
                       capture_output=True, text=True, env=env, timeout=15 * 60)
    out["s"]["identity"] = round(time.monotonic() - t, 1)
    out["identity"] = _check_line(p.stdout, "CHAIN_IDENTITY")
    if p.returncode != 0:
        out["identity"]["stderr"] = p.stderr[-3000:]
        out["error"] = "identity check failed (see identity)"
        return out

    # The merge gate: the adapter the SFT run saved (the local copy, byte-equal tensors) against the merged tensors.
    t = time.monotonic()
    p = subprocess.run(["python", CHAIN_CHECK, "weights", "--base", base_dir, "--merged", merged, "--adapter", adapter_dir],
                       capture_output=True, text=True, env=env, timeout=30 * 60)
    out["s"]["weights"] = round(time.monotonic() - t, 1)
    out["weights"] = _check_line(p.stdout, "CHAIN_WEIGHTS")
    out["weights"].pop("targets", None)  # 256 rows on Qwen3.8; the quantiles and the worst 10 stay
    if p.returncode != 0:
        out["weights"]["stderr"] = p.stderr[-3000:]
        out["error"] = "weight check failed (see weights)"
        return out

    # Recorded, not gated (gate call A). Its own process on GPUs 0,1, so its CUDA memory is gone before the server and
    # torchrun start.
    t = time.monotonic()
    p = subprocess.run(["python", CHAIN_CHECK, "logits", "--base-id", out.get("base_dir") or model, "--adapter",
                        adapter_dir, "--merged", merged,
                        "--sft-template", st["sft_template"], "--rows", rows],
                       cwd="/workspace", capture_output=True, text=True, env={**env, "CUDA_VISIBLE_DEVICES": "0,1"},
                       timeout=40 * 60)
    out["s"]["logits"] = round(time.monotonic() - t, 1)
    out["logits"] = _check_line(p.stdout, "CHAIN_LOGITS")
    out["logits"]["gated"] = False
    if p.returncode != 0:
        out["logits"]["stderr"] = p.stderr[-3000:]
    out["ok"] = True
    return out


GRPO_CARD = f"{CODE}/halo_env/cards/grpo-env-q3b/manifest.json"


WORLDS_FP = ("import halo_worlds; from halo_env.sft_build import worlds_fingerprint; "
             "print(worlds_fingerprint(halo_worlds))")


def _dataset_card_check(ds: Path, n_prompts: int, card_commit: str = "", worlds_fp: str = "") -> dict:
    """The built dataset's files against the grpo-env-q3b card: the smoke set (n=1) or the real-run set (n=64). Equal
    files don't make equal rollouts: the env generates each episode's worlds from the mounted halo_worlds, so its
    fingerprint (``worlds_fp``, computed in the container) must be the card's too (team C, 0c68fc2: 968b81c left
    every file byte-equal and changed 3,074 of 6,400 worlds). ``card_commit``: the manifest's last commit, from the
    launching tree."""
    card = json.loads(Path(GRPO_CARD).read_text())
    entry = {1: card, 64: card.get("real_run", {})}.get(n_prompts)
    if not entry or "files_sha256" not in entry:
        return {"ok": False, "error": f"no carded set for --n {n_prompts}"}
    want = entry["files_sha256"]
    got = {name: _sha(str(ds / name)) if (ds / name).is_file() else None for name in want}
    extra = sorted(str(f.relative_to(ds)) for f in ds.rglob("*") if f.is_file() and str(f.relative_to(ds)) not in want)
    card_fp = entry.get("worlds_fingerprint", card.get("worlds_fingerprint"))
    return {"ok": got == want and not extra and bool(worlds_fp) and worlds_fp == card_fp,
            "set": "real_run" if n_prompts == 64 else "smoke", "card_commit": card_commit or None,
            "manifest_sha256": _sha(GRPO_CARD), "worlds_fingerprint": {"card": card_fp, "mounted": worlds_fp}, "unseen_rule": entry.get("unseen_rule", card.get("unseen_rule")),
            "unseen_rule_commit": entry.get("unseen_rule_commit", card.get("unseen_rule_commit")),
            "card_halo_env_commit": entry.get("halo_env_commit"), "files_sha256": got,
            "mismatch": sorted(k for k in want if got.get(k) != want[k]), "extra": extra}


def _dataset_record(card: dict, work_commit: str) -> dict:
    """What grpo_init carries about the prompts (lead, 12-02): the reward/unseen-seed rule, the code commit, the set."""
    return {"reward_rule": card.get("unseen_rule"), "reward_rule_commit": card.get("unseen_rule_commit"),
            "halo_env_commit": work_commit or None, "dataset_set": card.get("set"), "dataset_card_commit": card.get("card_commit"),
            "dataset_train_arrow_sha256": (card.get("files_sha256") or {}).get("train/data-00000-of-00001.arrow")}


def _parity_value(lines: list[str]) -> float | None:
    for ln in lines:
        m = re.search(r"sit ([0-9.]+) nats", ln)
        if m:
            return float(m.group(1))
    return None


# Every GPU function here runs one call per container (single_use_containers): an auto-resume call after a failed segment
# gets a fresh container, never the one the failed trainer and server ran in (041352). The start guard and the cleanup
# stay as the backstop.
# The ceiling only: every subprocess carries its own timeout (trainer_timeout_min for the trainer), so a short run still
# ends on its own caps; a long run (Q3b real run, about 13 h) needs the room.
ENV_TYPES = ("agentrun_compile", "agentrun_codemode")
# The keys that define what a rollout is rewarded for. A resume (--tag <existing>) must match the first segment on
# every one, or it would continue one arm's checkpoints under another arm's reward (team A on dde475a, lead 12-02).
REWARD_KEYS = ("environment_type", "max_turns", "environment_kwargs", "rewards", "rollout_max_tokens",
               "rollout_temperature", "rollout_top_p", "model_name")


ENV_CLASSES = {"agentrun_compile": ("halo_env.compile_env", "AgentRunCompileEnv"),
               "agentrun_codemode": ("halo_env.codemode_env", "AgentRunCodemodeEnv")}


def env_effective(env_type: str, env_kwargs: dict) -> dict:
    """The env's constructor arguments as it will run: its signature defaults (read from the mounted halo_env, so a
    changed default such as codemode_timeout counts) overlaid with the config's environment_kwargs."""
    import importlib
    import inspect
    import sys

    for d in (f"{CODE}/halo_env", str(WORK / "halo_env")):
        if Path(d).is_dir() and d not in sys.path:
            sys.path.insert(0, d)
    mod, cls = ENV_CLASSES[env_type]
    sig = inspect.signature(getattr(importlib.import_module(mod), cls).__init__)
    out = {n: p.default for n, p in sig.parameters.items()
           if p.default is not inspect.Parameter.empty and p.kind is not p.VAR_KEYWORD}
    out.update(env_kwargs or {})
    return json.loads(json.dumps(out, default=repr))


def reward_keys(cfg: dict) -> dict:
    keys = {k: cfg.get(k) for k in REWARD_KEYS}
    keys["env_effective"] = env_effective(cfg["environment_type"], cfg.get("environment_kwargs") or {})
    return keys


# The trainer's adapter-fold rounding (team A, A4 fold-fix smoke): "" sets nothing (the trainer's default), "sr" and
# "rne" set the one env var the trainer reads, in the trainer process only. A record without the key was "".
FOLD_ENV = {"": {}, "sr": {"HALO_ENV_FOLD_SR": "1"}, "rne": {"HALO_ENV_FOLD_RNE": "1"}}


def fold_env(fold: str) -> dict:
    if fold not in FOLD_ENV:
        raise ValueError(f"fold {fold!r}: one of {tuple(FOLD_ENV)}")
    return dict(FOLD_ENV[fold])


def resume_refusal(first: dict, resume: dict, tag: str) -> str | None:
    """None when a resume trains under the first segment's reward; else every differing key, both values named."""
    diffs = []
    # environment_kwargs is read through env_effective (defaults overlaid with it), so naming a default explicitly
    # changes nothing and a moved default in halo_env refuses; a record without env_effective compares it raw.
    both = "env_effective" in first and "env_effective" in resume
    for k in (*REWARD_KEYS, "env_effective"):
        if both and k == "environment_kwargs":
            continue
        a, b = first.get(k), resume.get(k)
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            diffs += [f"{k}.{kk}: tag {tag} was {a.get(kk)!r}, resume asked {b.get(kk)!r}"
                      for kk in sorted(set(a) | set(b)) if a.get(kk) != b.get(kk)]
        elif k == "environment_type":
            diffs.append(f"tag {tag} was {a}, resume asked {b}")
        else:
            diffs.append(f"{k}: tag {tag} was {a!r}, resume asked {b!r}")
    if first.get("fold", "") != resume.get("fold", ""):
        diffs.append(f"fold: tag {tag} was {first.get('fold', '')!r}, resume asked {resume.get('fold', '')!r}")
    return ("resume refused, the reward differs from the first segment's: " + "; ".join(diffs)) if diffs else None


def _env_grpo_cfg(model: str, weights: str, ds: str, out_dir: str, *, steps: int, prompts_per_step: int, rollouts: int,
                  lr: float, max_tokens: int, save_steps: int = 0, resume: bool = False, lr_scheduler: str = "constant",
                  warmup_steps: int = 0, eval_steps: int = 0, eval_generations: int = 2,
                  env_type: str = "agentrun_compile") -> dict:
    """The env GRPO Halo config. ``env_type``: agentrun_compile (workflow mode, the default) or agentrun_codemode (E2,
    the code-mode sibling: the same script run in QuickJS; nothing else in the config differs). ``weights`` is what the trainer loads (the hub id, or a merged checkpoint's path); the
    server always answers to the hub id, so rollout requests name ``model`` (test_env_grpo_cfg.py)."""
    if env_type not in ENV_TYPES:
        raise ValueError(f"environment_type {env_type!r}: one of {ENV_TYPES}")
    st = STUDENTS[model]
    node_kwargs = {"extra_body": {"return_tokens_as_token_ids": False, "chat_template_kwargs": st["serve_kwargs"]}}
    per_rank = prompts_per_step * rollouts // 2
    # model_name: Halo fills an unset one from model_name_or_path, a merged path the server doesn't answer to (404).
    return {"model_name_or_path": weights, "model_name": model,
            "chat_template": st["served_template"], "force_chat_template": True,
            "use_peft": True, "lora_r": 64, "lora_alpha": 128,
            "environment_type": env_type, "max_turns": 2,
            "environment_kwargs": {"worlds": "halo_worlds", "runner": "agentrun_bridge:Runner",
                                  "runner_kwargs": ENV_RUNNER_KWARGS,
                                  "node_adapters": "openai", "node_base_url": "http://localhost:8000/v1",
                                  "node_model": model, "node_adapter_kwargs": node_kwargs,
                                  "format": "js", "k_unseen": 4, "max_length_cutoff_recoveries": 1,
                                  # Accuracy climb (HILLCLIMB.md): nested, Halo raises on flat keys; guard in
                                  # halo_env RewardConfig.check (aafcd4a) covers repairs.
                                  "ladder": {"cost_weight": 0, "repair_discount": 1}},
            "rewards": [{"source": "environment"}],
            "rollout_actor_budget": 32, "max_concurrent_rollouts": 32,
            "rollout_server_configs": [{"url": "http://localhost:8000", "group_port": 51216}],
            "rollout_connection_timeout": 180.0, "request_timeout": 300.0, "max_retries": 1, "episode_timeout": 900,
            "rollout_temperature": 1.0, "rollout_top_p": 1.0, "rollout_thinking": False, "rollout_max_tokens": max_tokens,
            "enable_prefetch": False,
            "dataset": [ds], "context_fields": ["family_id", "app", "split", "prompt_seed", "unseen_seeds"],
            "max_prompt_length": None,
            "num_generations": rollouts, "loss_type": "dapo", "beta": 0.0, "num_iterations": 1, "epsilon": 0.2,
            "use_chunked_grpo_logprobs": True, "scale_rewards": "batch", "scale_rewards_std_floor": 0.2,
            "drop_degenerate_groups": True, "balance_token_mass": True, "mask_truncated_completions": False,
            # eval_steps: Halo's own eval on the set's test rows (4 at n=64) every N steps and at the last one, the
            # test-split reward of the LR arms; each rank's batch holds whole groups (reject_straddling_eval_groups).
            # The 4 test rows x eval_generations each, at step 0 and every eval_steps: one rollout round of 2 rows per rank
            # (eval_rollout_batch_size counts trajectories per rank, as in Halo's code-contests example). TRL needs the
            # global eval batch (per-device x 2 ranks) divisible by num_generations_eval; per-device stays at 2 (no-grad
            # forwards) so the same config also parses on one CPU process.
            **({"eval_strategy": "steps", "eval_steps": eval_steps, "eval_on_start": True,
                "num_generations_eval": eval_generations, "per_device_eval_batch_size": eval_generations,
                "eval_rollout_batch_size": 2 * eval_generations, "dataloader_drop_last": False} if eval_steps
              else {"eval_strategy": "no", "num_generations_eval": 1, "per_device_eval_batch_size": 1}),
            "per_device_train_batch_size": 1, "gradient_accumulation_steps": per_rank,
            "max_steps": steps, "learning_rate": lr, "lr_scheduler_type": lr_scheduler, "warmup_steps": warmup_steps,
            "gradient_checkpointing": True, "output_dir": out_dir,
            **({"save_strategy": "steps", "save_steps": save_steps, "save_only_model": False} if save_steps
              else {"save_strategy": "no"}),
            **({"resume_from_checkpoint": True} if resume else {}),
            "logging_steps": 1, "logging_first_step": True, "report_to": "none",
            **ENV_IS_ARGS, **ENV_GRPO_ARGS[model]}


@app.function(image=bake_image, gpu=f"{GPU}:3", volumes={CACHE: volume}, single_use_containers=True, timeout=23 * 3600,
              ephemeral_disk=EPHEMERAL_DISK_MIB)
def env_grpo_remote(model: str, tag: str, steps: int, prompts_per_step: int, rollouts: int, lr: float,
                    max_tokens: int = ENV_MAX_TOKENS, sft_adapter: str = "", sft_rows: str = "", sft_steps: int = 0,
                    n_prompts: int = 1, work_commit: str = "", init_weights: str = "", save_steps: int = 0,
                    resume: bool = False, kill_after_step: int = 0, trainer_timeout_min: int = 90,
                    lr_scheduler: str = "constant", warmup_steps: int = 0, eval_steps: int = 0,
                    card_commit: str = "", env_type: str = "agentrun_compile", fold: str = "") -> dict:
    """``init_weights``: a merged checkpoint on the volume that its own run already gated (rung 1's bake/<tag>/merged),
    served and trained from as is. ``save_steps``: a full checkpoint (adapter, optimizer, scheduler, RNG) every N steps
    under bake/<tag>/env-grpo, committed to the volume as it lands. ``resume``: same tag, continue from the newest
    complete checkpoint. ``kill_after_step``: test only, SIGKILL the trainer once checkpoint-N is saved."""
    import yaml

    from grpo_modal import _stop, start_server, wait_health

    st = STUDENTS[model]
    run = Path(f"{CACHE}/bake/{tag}")
    run.mkdir(parents=True, exist_ok=True)
    res: dict = {"tag": tag, "model": model, "gpu": f"{GPU}:3", "pin_sha256": _sha(PIN_IN), "wall_s": {},
                 "image_id": os.environ.get("MODAL_IMAGE_ID")}
    # The container this segment ran in (kill/resume criterion 1: a resume segment runs in a new one).
    res["container"] = {k: os.environ.get(k) for k in ("MODAL_TASK_ID", "MODAL_IMAGE_ID", "MODAL_REGION")}
    res["start_gpus"] = proc_tree.gpu_state()
    if not res["start_gpus"]["ok"]:
        res["error"] = f"container not clean at start (a previous call's server or ranks?): {res['start_gpus']}"
        return res
    if res["pin_sha256"] != PIN_SHA:
        res["error"] = f"pin sha {res['pin_sha256']} != {PIN_SHA}"
        return res
    # The run's reward, fixed by its first segment: recorded there, and a resume that differs stops here, before
    # any GPU work. A run from before the record (the LR arms) reads its first config, env_grpo.yaml.
    want = reward_keys(_env_grpo_cfg(model, model, "-", "-", steps=steps, prompts_per_step=prompts_per_step,
                                     rollouts=rollouts, lr=lr, max_tokens=max_tokens, env_type=env_type))
    if fold:  # only a non-default fold is recorded, so a default run's record keeps its bytes
        want["fold"] = fold
    res["fold"] = {"mode": fold, "env": fold_env(fold)}
    rec = run / "reward_record.json"
    if resume:
        if rec.exists():
            first = json.loads(rec.read_text())
        elif (run / "env_grpo.yaml").exists():
            first = reward_keys(yaml.safe_load((run / "env_grpo.yaml").read_text()))
        else:
            res["error"] = f"resume refused: tag {tag} has no reward record and no env_grpo.yaml"
            return res
        why = resume_refusal(first, want, tag)
        if why:
            res["error"] = why
            return res
    if not rec.exists():
        rec.write_text(json.dumps(want, indent=2, sort_keys=True))
        volume.commit()
    res["reward_record"] = want
    t0 = time.monotonic()
    base_env = {**os.environ, "AGENTRUN_NODE_CACHE": f"{CACHE}/node-cache",
                "OPENAI_API_KEY": "EMPTY"}
    # Dataset: one row per train family at training seeds (< 1,000,000: the 1017-written bank), the js user turn.
    ds = run / "compile-grpo"
    if resume:
        shutil.rmtree(ds, ignore_errors=True)  # rebuilt byte for byte (the card check below holds it to that)
    t = time.monotonic()
    p = subprocess.run(["python", "-m", "halo_env.dataset", "--grpo", "--format", "js", "--n", str(n_prompts), "--n_test", "1",
                        "--k_unseen", "4", "--out", str(ds)], cwd=f"{CODE}/halo_env", capture_output=True, text=True,
                       env=base_env, timeout=900)
    res["dataset"] = {"rc": p.returncode, "out": (p.stdout + p.stderr)[-3000:], "s": round(time.monotonic() - t, 1)}
    if p.returncode != 0:
        return res
    # The in-container build must be the carded set byte for byte, on the card's worlds (lead, 12-02); anything else
    # refuses to start.
    p = subprocess.run(["python", "-c", WORLDS_FP], cwd=f"{CODE}/halo_env", capture_output=True, text=True, env=base_env,
                       timeout=300)
    res["dataset"]["card"] = _dataset_card_check(ds, n_prompts, card_commit, p.stdout.strip() if p.returncode == 0 else "")
    if not res["dataset"]["card"]["ok"]:
        res["error"] = "GRPO dataset differs from its card (see dataset.card)"
        return res
    # The bridge's Node, fetched once to the volume, and a compile probe, before any GPU work.
    p = subprocess.run(["python", "-c", "from agentrun_bridge import find_node; print(find_node())"], capture_output=True,
                       text=True, env=base_env, timeout=600)
    res["node"] = (p.stdout + p.stderr).strip()[-500:]
    # Env-backend preflight (lead E-BAKE18): the env's runner, same kwargs, validates and dry-runs every few-shot
    # workflow and the js compiler is present, before any GPU work; a refusal stops here with its code and message.
    t = time.monotonic()
    pythonpath = os.pathsep.join([f"{CODE}/halo_env", base_env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    p = subprocess.run(["python", PREFLIGHT, json.dumps(ENV_RUNNER_KWARGS), "js"], cwd=f"{CODE}/halo_env",
                       capture_output=True, text=True, env={**base_env, "PYTHONPATH": pythonpath}, timeout=600)
    line = next((x for x in p.stdout.splitlines() if x.startswith("PREFLIGHT ")), "")
    try:
        res["preflight"] = json.loads(line[len("PREFLIGHT "):]) if line else {"ok": False}
    except json.JSONDecodeError:
        res["preflight"] = {"ok": False, "raw": line[-2000:]}
    res["preflight"].update(rc=p.returncode, s=round(time.monotonic() - t, 1))
    if p.returncode != 0:
        res["preflight"]["stderr"] = p.stderr[-3000:]
        res["error"] = "env-backend preflight failed (see preflight)"
        return res

    # Chained run (lead E-BAKE14): merge the SFT adapter to local disk and check it before any server starts. The
    # server and trainer then load the merged dir; the server keeps answering to the hub id (--served-model-name), so
    # the env's judge adapter and Halo's served-model probe see the same name as a base-start run.
    weights = model
    if sft_steps:
        # SFT in this container first (lead E-PICK chaining test); its adapter is what the chain merges.
        data = run / "data" / "messages.jsonl"
        res["sft_rows_sha256"] = _sha(str(data))
        res.update(_run_sft(model, run, data, sft_steps, {**base_env, **NCCL_ENV}))
        res["wall_s"]["sft"] = res.pop("sft_s")
        volume.commit()
        if res["sft_rc"] != 0:
            res["error"] = "SFT failed (see sft_log_tail)"
            res["wall_s"]["total"] = round(time.monotonic() - t0, 1)
            return res
        sft_adapter, sft_rows = f"bake/{tag}/sft/checkpoint-{sft_steps}", f"bake/{tag}/data/messages.jsonl"
    if resume and sft_steps:
        res["error"] = "resume continues GRPO only; pass the first segment's adapter with --sft-adapter, not --sft-steps"
        return res
    if init_weights:
        if sft_adapter or sft_steps:
            res["error"] = "init_weights excludes sft_adapter and sft_steps"
            return res
        weights = f"{CACHE}/{init_weights}"
        if not (Path(weights) / "config.json").is_file():
            res["error"] = f"no checkpoint at {init_weights} on the volume"
            return res
    if sft_adapter:
        adapter_dir = f"{CACHE}/{sft_adapter}"
        rows = f"{CACHE}/{sft_rows}" if sft_rows else str(Path(adapter_dir).parents[1] / "data" / "messages.jsonl")
        t = time.monotonic()
        res["chain"] = _chain(model, run, adapter_dir, rows, {**base_env, "PYTHONPATH": pythonpath})
        res["wall_s"]["chain"] = round(time.monotonic() - t, 1)
        if not res["chain"]["ok"]:
            res["error"] = f"chain: {res['chain'].get('error')}"
            res["grpo_init"] = {**_grpo_init(model, adapter_dir), **_dataset_record(res["dataset"]["card"], work_commit)}
            res["wall_s"]["total"] = round(time.monotonic() - t0, 1)
            volume.commit()
            return res
        weights = res["chain"]["merged_dir"]

    seg = f".resume{len(list(run.glob('env_grpo.resume*.log'))) + 1}" if resume else ""
    slog, tlog = run / f"server{seg}.log", run / f"env_grpo{seg}.log"
    out_dir = run / "env-grpo"
    res["resume"] = {"requested": resume, "segment": seg or "first",
                     "checkpoints_before": sorted((c.name for c in out_dir.glob("checkpoint-*")), key=lambda n: int(n.split("-")[-1]))}
    if resume and not res["resume"]["checkpoints_before"]:
        res["error"] = "resume requested but no checkpoint under env-grpo"
        return res
    served_name = ["--served-model-name", model] if weights != model else []
    trainer, tracked = None, set()
    proc = start_server(weights, "2", 8000, slog, [*served_name, "--chat-template", st["served_template"], *SERVER_EXTRA[model]])
    try:
        res["wall_s"]["server_health"] = wait_health(proc, 8000, 2400)
        if weights != model:
            import urllib.request

            served = json.loads(urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=30).read())["data"]
            res["served_models"] = [{"id": m.get("id"), "root": m.get("root")} for m in served]
            # A wrong id, or a root that is present and names other weights, stops the run; a server that reports no
            # root is recorded (server.log's model path then says what loaded).
            root = served[0].get("root") if served else None
            if not served or served[0].get("id") != model or (root is not None and root != weights):
                raise RuntimeError(f"server is not serving {weights} as {model}: {res['served_models']}")
        cfg = _env_grpo_cfg(model, weights, str(ds), str(out_dir), steps=steps, prompts_per_step=prompts_per_step,
                            rollouts=rollouts, lr=lr, max_tokens=max_tokens, save_steps=save_steps, resume=resume,
                            lr_scheduler=lr_scheduler, warmup_steps=warmup_steps, eval_steps=eval_steps,
                            env_type=env_type)
        cpath = run / "env_grpo.yaml"
        cpath.write_text(yaml.safe_dump(cfg, sort_keys=False))
        res["config"] = cfg
        res["is_settings"] = dict(ENV_IS)
        res["grpo_init"] = _grpo_init(model, f"{CACHE}/{sft_adapter}" if sft_adapter else None)
        res["grpo_init"].update(_dataset_record(res["dataset"]["card"], work_commit))
        if sft_adapter:
            res["grpo_init"].update(merged_dir=weights, merge="merge_peft_adapters.py --streaming",
                                    merged_base_revision=res["chain"].get("base_snapshot_revision"))
        if init_weights:
            res["grpo_init"].update(kind="merged_checkpoint", merged_dir=init_weights,
                                    merged_non_weight_sha256={f.name: _sha(str(f)) for f in sorted(Path(weights).iterdir())
                                                              if f.is_file() and not f.name.endswith(".safetensors")})
        cmd = ["torchrun", "--nproc_per_node=2", GAPDUMP, f"{CODE}/halo_env/scripts/train_compile_grpo.py", str(cpath)]
        import threading

        t = time.monotonic()
        stop, killed = threading.Event(), {}

        def commit_loop() -> None:  # checkpoints reach the volume while the run goes on, not only at its end
            while not stop.wait(300):
                try:
                    volume.commit()
                except Exception:  # noqa: BLE001
                    pass

        def track_loop(trainer) -> None:  # the ranks' pids, so a cleanup still finds them once torchrun is gone
            while trainer.poll() is None and not stop.wait(10):
                tracked.update(proc_tree.descendants(trainer.pid))

        def kill_after_checkpoint(proc) -> None:  # test only: a hard stop right after checkpoint-N, as a preemption
            ck = out_dir / f"checkpoint-{kill_after_step}"
            while not stop.wait(5):
                if (ck / "trainer_state.json").is_file():
                    stop.wait(30)  # let the save finish
                    volume.commit()
                    killed.update(checkpoint=ck.name, after_s=round(time.monotonic() - t, 1))
                    killed.update(proc_tree.kill_tree(proc.pid, set(tracked)))
                    # The trainer's GPUs must be free once its tree is gone; the server keeps GPU 2.
                    killed["gpus_after"] = proc_tree.wait_gpu_state({0, 1}, port=None)
                    return

        with tlog.open("w") as f:
            trainer = subprocess.Popen(cmd, cwd="/workspace", stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                                    env={**base_env, **NCCL_ENV, "CUDA_VISIBLE_DEVICES": "0,1", "HALO_ROOT": "/workspace",
                                         "DIST_NCCL_TIMEOUT_MINUTES": "60", **fold_env(fold)})
            threads = [threading.Thread(target=commit_loop, daemon=True),
                       threading.Thread(target=track_loop, args=(trainer,), daemon=True)]
            if kill_after_step:
                threads.append(threading.Thread(target=kill_after_checkpoint, args=(trainer,), daemon=True))
            for th in threads:
                th.start()
            try:
                rc = trainer.wait(timeout=trainer_timeout_min * 60)
            except subprocess.TimeoutExpired:
                res["trainer_killed"] = proc_tree.kill_tree(trainer.pid, set(tracked))
                rc = trainer.wait()
                res["trainer_timeout"] = True
            stop.set()
        res["wall_s"]["env_grpo"] = round(time.monotonic() - t, 1)
        res["rc"] = rc
        res["resume"]["killed"] = killed or None
        if killed and not killed.get("gpus_after", {}).get("ok", False):
            res["error"] = f"trainer GPUs still held after the tree kill: {killed.get('gpus_after')}"
        res["resume"]["checkpoints_after"] = sorted((c.name for c in out_dir.glob("checkpoint-*")),
                                                    key=lambda n: int(n.split("-")[-1]))
        state = out_dir / res["resume"]["checkpoints_after"][-1] / "trainer_state.json" if res["resume"]["checkpoints_after"] else None
        res["resume"]["last_checkpoint_global_step"] = json.loads(state.read_text()).get("global_step") if state else None
        text = tlog.read_text()
        res["steps"] = [d for d in _dict_lines(text) if any("reward" in k for k in d)]
        res["parity_probe"] = [ln.strip()[-260:] for ln in text.splitlines() if "parity probe" in ln.lower()][:6]
        res["parity"] = {"step1_nats": _parity_value(res["parity_probe"]), "base_run_nats": PARITY_BASE_RUN.get(model)}
        res["gap_dump"] = _gapdump_lines(text)
        res["is_settings_echo"] = [d for d in res["gap_dump"] if d.get("tag") == "GAPDUMP_ARGS"]
        res["log_tail"] = text[-12000:]
        # KV/queue pressure (lead E-BAKE19 item 3): the server's own counters before it stops, and its stats lines.
        try:
            import urllib.request

            import kv_report

            prom = urllib.request.urlopen("http://localhost:8000/metrics", timeout=30).read().decode()
            (run / "vllm_metrics.prom").write_text(prom)
            res["kv"] = kv_report.report(slog.read_text(), prom)
        except Exception as e:  # noqa: BLE001 - a missing report never fails the run
            res["kv"] = {"error": repr(e)[:400]}
        # Episode-level facts the logs carry (stage counts) are read locally from the full log on the volume.
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
    finally:
        res["cleanup"] = proc_tree.cleanup(server=proc, trainer=trainer, tracked=tracked)
        res["end_gpus"] = proc_tree.wait_gpu_state()
        if not res["end_gpus"]["ok"] and not res.get("error"):
            res["error"] = f"GPUs or port still held after cleanup: {res['end_gpus']}"
        res["server_log_tail"] = slog.read_text()[-5000:] if slog.exists() else ""
        res["wall_s"]["total"] = round(time.monotonic() - t0, 1)
        volume.commit()
    return res


@app.local_entrypoint()
def bake_env_grpo(model: str = "google/gemma-4-26B-A4B-it", steps: int = 2, prompts_per_step: int = 4, rollouts: int = 8,
                  lr: float = 2.0e-6, max_tokens: int = 0, out: str = "", sft_adapter: str = "", sft_rows: str = "",
                  sft_steps: int = 0, rows_dir: str = "", expect_sha: str = "", n_prompts: int = 1,
                  init_weights: str = "", save_steps: int = 0, tag: str = "", kill_after_step: int = 0,
                  auto_resume: int = 0, trainer_timeout_min: int = 90, lr_scheduler: str = "constant",
                  warmup_steps: int = 0, eval_steps: int = 0, label: str = "", env_type: str = "agentrun_compile",
                  fold: str = "") -> None:
    """``--sft-adapter bake/<tag>/sft/checkpoint-N`` (a path on the volume) chains GRPO onto that SFT adapter; its rows
    default to bake/<tag>/data/messages.jsonl, or ``--sft-rows``. ``--sft-steps N --rows-dir <dir>`` runs the SFT in the
    same container first (rows uploaded, sha checked against ``--expect-sha``) and chains onto its adapter.
    ``--init-weights bake/<tag>/merged`` starts from a gated merged checkpoint. ``--save-steps N`` checkpoints every N
    steps; ``--tag <existing>`` resumes that run from its newest checkpoint; ``--auto-resume K`` resumes up to K times
    after a segment that stops early with a checkpoint on disk. ``--kill-after-step N`` is the kill/resume test.
    ``--fold sr|rne`` sets the trainer's fold rounding env var (FOLD_ENV); a resume must ask the same fold."""
    if env_type not in ENV_TYPES:
        raise SystemExit(f"--env-type {env_type!r}: one of {ENV_TYPES}")
    if fold not in FOLD_ENV:
        raise SystemExit(f"--fold {fold!r}: one of {tuple(FOLD_ENV)}")
    resume = bool(tag)
    kind = "chain" if (sft_adapter or sft_steps) else "envgrpo"
    if label and not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", label):
        raise SystemExit(f"--label {label!r}: lowercase words joined by '-'")
    tag = tag or time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + f"-{label or kind}-" + model.split("/")[-1]
    local_pin = _sha(str(WORK / PIN_REL))
    print(f"tag {tag} pin sha256 {local_pin}", flush=True)
    if local_pin != PIN_SHA:
        raise SystemExit(f"local pin sha {local_pin} != {PIN_SHA}")
    work_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=WORK, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "modal_launch", "halo_env", "bridge", "worlds"], cwd=WORK,
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit(f"run from a clean tree (the commit is recorded); dirty:\n{dirty}")
    card_commit = subprocess.run(["git", "log", "-1", "--format=%h", "--", "halo_env/cards/grpo-env-q3b/manifest.json"],
                                 cwd=WORK, capture_output=True, text=True).stdout.strip()
    print(f"work commit {work_commit} grpo card commit {card_commit}", flush=True)
    if sft_steps:
        if not rows_dir:
            raise SystemExit("--sft-steps needs --rows-dir")
        rows_sha = _sha(str(Path(rows_dir) / "messages.jsonl"))
        if expect_sha and not rows_sha.startswith(expect_sha):
            raise SystemExit(f"rows sha {rows_sha} != expected {expect_sha}")
        fenced = new_fit_problems([str(Path(rows_dir) / "messages.jsonl")])
        if fenced:
            raise SystemExit(f"the rows are refused for a new fit ({len(fenced)}): {fenced[:5]}")
        with volume.batch_upload() as b:
            b.put_file(str(Path(rows_dir) / "messages.jsonl"), f"/bake/{tag}/data/messages.jsonl")
        print(f"rows sha256 {rows_sha}", flush=True)
    d = Path(out or f"results/bakeoff/{model.replace('/', '-')}/smoke")
    d.mkdir(parents=True, exist_ok=True)
    for attempt in range(auto_resume + 1):
        t = time.monotonic()
        res = env_grpo_remote.remote(model, tag, steps, prompts_per_step, rollouts, lr, max_tokens or ENV_MAX_TOKENS,
                                     sft_adapter, sft_rows, sft_steps, n_prompts, work_commit, init_weights, save_steps,
                                     resume, kill_after_step if attempt == 0 else 0, trainer_timeout_min,
                                     lr_scheduler, warmup_steps, eval_steps, card_commit, env_type, fold)
        res["local_wall_s"] = round(time.monotonic() - t, 1)
        stem = f"env_grpo__{tag}" + (f".{res.get('resume', {}).get('segment', 'x')}" if resume else "")
        if "sft_log_tail" in res:
            (d / f"{stem}.sft.log").write_text(res.pop("sft_log_tail"))
        (d / f"{stem}.log").write_text(res.pop("log_tail", ""))
        (d / f"{stem}.server.log").write_text(res.pop("server_log_tail", ""))
        (d / f"{stem}.json").write_text(json.dumps(res, indent=2, default=str))
        print(json.dumps({k: v for k, v in res.items() if k != "config"}, indent=1, default=str), flush=True)
        ckpts = (res.get("resume") or {}).get("checkpoints_after") or []
        if res.get("rc") == 0 or not ckpts or res.get("error") and res.get("rc") is None:
            break  # finished, nothing to resume from, or failed before training
        print(f"SEGMENT stopped rc={res.get('rc')} at {ckpts[-1]}; resuming ({attempt + 1}/{auto_resume})", flush=True)
        resume = True


# --- Rung 1 (HILLCLIMB.md): full SFT on the rows, merge, the chain gates, merged weights saved to the volume ----------
# Halo splits a single-file dataset with datasets' train_test_split at its fixed seed (halo/data/sources/loading.py
# split_train_test); this runs the same loader on the same file, so the held-out ids are the ones SFT never trained on.
SPLIT_IDS = """
import json, sys
from halo.data.sources.loading import _load_whole_dataset
d = _load_whole_dataset(sys.argv[1], float(sys.argv[2]), placeholder_test=True)
test = d["test"]
ids = list(test["id"]) if "id" in test.column_names else None
print("SPLIT " + json.dumps({"train_rows": len(d["train"]), "test_rows": len(test), "test_ids": ids}))
"""


SPLIT_IDS_LIST = """
import json, sys
from halo.data.sources.loading import load_datasets
d = load_datasets(json.loads(sys.argv[1]), float(sys.argv[2]), None, conversation_field="messages",
                  seed=int(sys.argv[3]), template_columns={"tools_field": "tools"})
test = d["test"]
ids = list(test["id"]) if "id" in test.column_names else None
print("SPLIT " + json.dumps({"loader": "load_datasets", "train_rows": len(d["train"]), "test_rows": len(test),
                             "test_ids": ids}))
"""


# The installed versions of named distributions, as the interpreter that runs `halo launch` sees them (team F
# PACKCHECK d9fd402: Qwen3.8's gated delta-net layers keep packed rows apart only with these kernels).
KERNEL_VERSIONS = """
import importlib.metadata as m, json, sys
out = {}
for name in json.loads(sys.argv[1]):
    try:
        out[name] = m.version(name)
    except m.PackageNotFoundError:
        out[name] = None
print("KERNELS " + json.dumps(out))
"""


def kernel_problems(pins: dict, found: dict) -> list[str]:
    """Each pinned distribution installed at exactly its pinned version (recipe/runtime_lock.json held)."""
    return [f"{name} {found.get(name)!r} installed, runtime_lock pins {want!r}" for name, want in pins.items()
            if not want or found.get(name) != want]


def _halo_python() -> str:
    """The interpreter `halo launch` runs under: the shebang of the halo script on PATH."""
    halo = shutil.which("halo")
    if not halo:
        raise RuntimeError("no halo on PATH")
    first = Path(halo).read_text(errors="replace").splitlines()[0]
    if not first.startswith("#!"):
        raise RuntimeError(f"{halo} has no shebang: {first[:80]!r}")
    return first[2:].strip().split()[0]


def _installed_kernels(names: list[str], env: dict) -> dict:
    p = subprocess.run([_halo_python(), "-c", KERNEL_VERSIONS, json.dumps(names)], cwd="/workspace",
                       capture_output=True, text=True, env=env, timeout=300)
    line = next((x for x in p.stdout.splitlines() if x.startswith("KERNELS ")), None)
    if not line:
        raise RuntimeError(f"kernel version read failed: {(p.stdout + p.stderr)[-1500:]}")
    return json.loads(line[8:])


# --- Parents (lead 12-03, CW-as-parent): the base a judge-answer SFT trains on and its epoch merge folds onto. "base"
# is P from the Hub at inputs.json's 40-hex model_revision (unchanged). A volume parent is an entry of PARENT_PINS: a
# merged checkpoint on the volume named by its serving weights string (halo_modal serve_remote's
# "<path>@sha256:<digest>", the digest over the sorted (file, sha256) list) and the committed merge record that wrote it
# (its blob sha, merged.path, and the file shas both digests are recomputed from). Nothing outside the table is a
# parent. Before any GPU the launcher checks the record (parent_pin); in the container, before training, the
# directory's every file is hashed and must be the record's (volume_parent_problems).
PARENT_PINS = {
    "cw": {"weights": "bake/20261203-025104-rung4-dose-Qwen3.8-27B/merged-sft-s18"
                      "@sha256:697d2e41a9cb088f07fa1f90e6f70de5d5c8440ee8d1a0ef796bb947addff759",
           "model": "Qwen/Qwen3.8-27B",
           "record": {"commit": "a308b59",
                      "path": "results/bakeoff/Qwen-Qwen3.8-27B/rung4-child/"
                              "merge__20261203-025104-rung4-dose-Qwen3.8-27B__merged-sft-s18.json",
                      "sha256": "2b8061cc4267cf117ad13b8c9adc754443e803634dd025aba65b17a9bb3ee6b0"}},
}
WEIGHTS_PIN_RE = re.compile(r"(bake/[0-9]{8}-[0-9]{6}-[A-Za-z0-9.-]+/merged(?:-sft)?(?:-s[0-9]+|-epoch[0-9]+)?)"
                            r"@sha256:([0-9a-f]{64})")


def serving_digest(files_sha256: dict[str, str]) -> str:
    """halo_modal._dir_digest's digest: sha256 of json.dumps(sorted((relpath, sha256)))."""
    return hashlib.sha256(json.dumps(sorted(files_sha256.items())).encode()).hexdigest()


def parent_pin(parent: str, model: str, base_revision: str | None) -> dict:
    """A volume parent's pin, checked locally before any GPU: the table's entry, its weights string in the pin form,
    the merge record's committed bytes (at HEAD and at the named commit) on the pinned sha, a complete record of a
    merge of ``model`` at ``base_revision`` whose merged.path is the pin's, and both digests recomputed from its file
    shas (the serving digest the pin names, the record's own dir_sha256). SystemExit on any miss."""
    pin = PARENT_PINS.get(parent)
    if pin is None:
        raise SystemExit(f"--parent {parent!r}: base or one of {sorted(PARENT_PINS)}")
    m = WEIGHTS_PIN_RE.fullmatch(pin["weights"])
    if not m:
        raise SystemExit(f"parent {parent}: {pin['weights']!r} is not <bake/<tag>/merged...>@sha256:<64 hex>")
    if pin["model"] != model:
        raise SystemExit(f"parent {parent} is a {pin['model']} checkpoint, the yaml trains {model}")
    rec_pin = pin["record"]
    blobs = {ref: subprocess.run(["git", "show", f"{ref}:{rec_pin['path']}"], cwd=WORK, capture_output=True).stdout
             for ref in ("HEAD", rec_pin["commit"])}
    off = {ref: hashlib.sha256(b).hexdigest() for ref, b in blobs.items() if hashlib.sha256(b).hexdigest() != rec_pin["sha256"]}
    if off:
        raise SystemExit(f"parent {parent}: merge record {rec_pin['path']} sha256 {off} is not {rec_pin['sha256']}")
    rec = json.loads(blobs["HEAD"])
    merged = rec.get("merged") or {}
    files = merged.get("files_sha256") or {}
    chain = rec.get("chain") or {}
    problems = []
    if rec.get("error") or chain.get("ok") is not True:
        problems.append(f"the merge did not complete (error {rec.get('error')!r}, chain ok {chain.get('ok')!r})")
    if rec.get("model") != model:
        problems.append(f"the record merges onto {rec.get('model')!r}, not {model!r}")
    if chain.get("base_snapshot_revision") != base_revision:
        problems.append(f"the record's base snapshot is {chain.get('base_snapshot_revision')!r}, not {base_revision!r}")
    if merged.get("path") != m.group(1):
        problems.append(f"the record wrote {merged.get('path')!r}, the pin names {m.group(1)!r}")
    if not files or serving_digest(files) != m.group(2):
        problems.append(f"the record's files digest to {serving_digest(files) if files else None}, not {m.group(2)}")
    if not files or dir_digest(files) != merged.get("dir_sha256"):
        problems.append("the record's files do not give its own dir_sha256")
    if problems:
        raise SystemExit(f"parent {parent} ({pin['weights']}): {problems}")
    return {"parent": parent, "weights": pin["weights"], "path": m.group(1), "digest": m.group(2),
            "files_sha256": dict(files), "dir_sha256": merged["dir_sha256"], "record": dict(rec_pin)}


def volume_parent_problems(base_pin: dict, root: str) -> tuple[str, list[str], dict]:
    """In the container, before the parent is used: ``root``/<pin path>'s every file hashed, the map equal to the
    record's and its serving digest the pin's. Returns (the directory, the problems, what was found)."""
    d = Path(root) / base_pin["path"]
    found: dict = {}
    if not (d / "config.json").is_file():
        return str(d), [f"no checkpoint at {base_pin['path']} on the volume"], found
    got = {str(f.relative_to(d)): _sha(str(f)) for f in sorted(x for x in d.rglob("*") if x.is_file())}
    found = {"files": len(got), "serving_digest": serving_digest(got), "dir_sha256": dir_digest(got)}
    want = base_pin["files_sha256"]
    problems = []
    if got != want:
        problems.append(f"files differ from the merge record: missing {sorted(set(want) - set(got))}, extra "
                        f"{sorted(set(got) - set(want))}, changed {sorted(k for k in set(got) & set(want) if got[k] != want[k])}")
    if found["serving_digest"] != base_pin["digest"]:
        problems.append(f"serving digest {found['serving_digest']} is not the pin's {base_pin['digest']}")
    return str(d), problems, found


def _logits_ran(logits) -> bool:
    """chain.logits ran: its CHAIN_LOGITS line parsed (none of _check_line's "error"/"raw" keys), with a non-empty
    summary and rows. Its ok and stderr say nothing about that (see cw_smoke_problems)."""
    return bool(isinstance(logits, dict) and not {"error", "raw"} & set(logits)
                and isinstance(logits.get("summary"), dict) and logits["summary"]
                and isinstance(logits.get("rows"), list) and logits["rows"])


def cw_smoke_problems(res: dict, pin: dict) -> list[str]:
    """cw_smoke's verdict on sft_rung_remote's record (keep_merged False): the two pieces no unit test reaches. Halo
    trained one epoch from the verified volume parent, and the streaming merge folded the adapter onto it: the chain
    passed (identity and weights gated against the parent dir) and ran logits there; the discarded merge has the
    parent's file layout, changed weights, and an original_adapter_config naming the parent dir with no revision. An
    empty list passes."""
    cw = f"{CACHE}/{pin['path']}"
    out = []
    if res.get("error"):
        out.append(f"run error: {str(res['error'])[:500]}")
    if res.get("sft_rc") != 0:
        out.append(f"SFT rc {res.get('sft_rc')!r}")
    if len(res.get("epoch_adapters") or []) != 1:
        out.append(f"epoch adapters {res.get('epoch_adapters')!r}, not one")
    found = (res.get("base_pin") or {}).get("found") or {}
    if (found.get("serving_digest"), found.get("dir_sha256")) != (pin["digest"], pin["dir_sha256"]):
        out.append(f"the parent dir was not verified against the pin before use (found {found!r})")
    init = res.get("init") or {}
    if (init.get("base"), init.get("base_weights"), init.get("base_revision")) != (cw, pin["weights"], None):
        out.append(f"the init record names base {init.get('base')!r} at {init.get('base_revision')!r}, not {cw}")
    chain = res.get("chain") or {}
    if chain.get("ok") is not True or chain.get("base_dir") != cw:
        out.append(f"the chain did not pass onto {cw} (ok {chain.get('ok')!r}, base_dir {chain.get('base_dir')!r})")
    # Logits are recorded, not gated, and chain_check logits exits 1 whenever its own ungated gate is false, so ok and
    # stderr say nothing about whether it ran (CW's merge record a308b59: ok False, a stderr, a full summary; B 12-03).
    # It ran when its CHAIN_LOGITS line parsed: none of _check_line's "error" (no line) or "raw" (unparsable) keys, a
    # non-empty summary and non-empty rows.
    if not _logits_ran(chain.get("logits")):
        out.append("logits did not run against the parent dir (no parsed CHAIN_LOGITS line: see chain.logits)")
    merged = res.get("merged") or {}
    shas, want = merged.get("files_sha256") or {}, pin["files_sha256"]
    if merged.get("discarded") is not True or merged.get("path") is not None:
        out.append(f"the smoke's merge was kept ({merged.get('path')!r})")
    if set(shas) != set(want):
        out.append(f"the merge's layout is not the parent's: missing {sorted(set(want) - set(shas))}, "
                   f"extra {sorted(set(shas) - set(want))}")
    weights = [k for k in want if k.endswith(".safetensors")]
    if not weights or all(shas.get(k) == want[k] for k in weights):
        out.append("no weight file differs from the parent's: nothing was folded in")
    oac = merged.get("original_adapter_config")
    if not isinstance(oac, dict) or oac.get("base_model_name_or_path") != cw or oac.get("revision"):
        base = oac.get("base_model_name_or_path") if isinstance(oac, dict) else None
        out.append(f"original_adapter_config names base {base!r}, not {cw} without a revision")
    return out


@app.function(image=bake_image, gpu=f"{GPU}:{SFT_GPUS}", volumes={CACHE: volume}, single_use_containers=True,
              timeout=240 * 60, ephemeral_disk=EPHEMERAL_DISK_MIB)
def sft_rung_remote(model: str, tag: str, epochs: int, seed: int, warmup: int, work_commit: str, command: str,
                    lr: float = SFT_LR, ga: int = SFT_GA, scheduler: str = SFT_SCHEDULER,
                    datasets: dict | None = None, extra: dict | None = None, merge_epoch: int = 0,
                    kernels: dict | None = None, base_revision: str | None = None,
                    base_pin: dict | None = None, keep_merged: bool = True) -> dict:
    """``datasets``: ``{file name under bake/<tag>/data/: expected sha256}``, trained in that order (default: the one
    messages.jsonl, unchecked here: the entrypoint checked it). Each listed file's sha must match before training. The
    first file is the one the held-out split and the merge gate's logits read.

    ``merge_epoch``: the epoch whose adapter is merged, gated and saved, to ``bake/<tag>/merged-epoch<n>`` (0, the
    default: the last epoch, to ``bake/<tag>/merged``, as before). Rung 3's pilot is the epoch-1 merge, and the later
    epochs' adapters stay unmerged and unserved until it passes (lead 13:20Z); merge_adapter merges one later. Every
    epoch's adapter_model.safetensors sha256 is recorded either way.

    ``kernels``: ``{distribution: version}`` (rung 3: recipe/runtime_lock.json's causal-conv1d and
    flash-linear-attention). Read in this container under halo's interpreter before any training, recorded, and refused
    unless each equals its pin.

    ``base_revision``: the base's Hub commit; the merge chain resolves the base at exactly it (rung 3: 37561816) and
    refuses another snapshot. None keeps the older rungs' cache default.

    ``base_pin``: a volume parent (parent_pin's dict; CW). Before the kernels or any training its directory is hashed
    and refused unless every file is the merge record's (volume_parent_problems); then Halo trains from that directory
    (sft_config base_path, no model_revision), and the merge chain folds onto it and gates against it (_chain
    base_dir). It refuses with a ``base_revision`` or an ``extra`` model_revision.

    ``keep_merged`` False (cw_smoke): the gated merge is hashed where the chain wrote it, in this container, recorded
    with its original_adapter_config/adapter_config.json, and discarded with the container; nothing merged is saved.

    Every epoch's adapter must have a sha256 before anything is merged. The merged directory is recorded with every
    file's sha256, .safetensors included, and ``dir_sha256`` (dir_digest, as merge_remote). The record carries
    ``train_ranks`` (SFT_RANKS) and ``gpus_allocated`` (SFT_GPUS) apart."""
    run = Path(f"{CACHE}/bake/{tag}")
    files = [run / "data" / name for name in (datasets or {"messages.jsonl": None})]
    data = files[0]
    res: dict = {"tag": tag, "model": model, "gpu": f"{GPU}:{SFT_GPUS}", "gpus_allocated": SFT_GPUS,
                 "train_ranks": SFT_RANKS, "base_revision": base_revision, "image_id": os.environ.get("MODAL_IMAGE_ID"),
                 "work_commit": work_commit, "command": command, "pin_sha256": PIN_SHA, "seed": seed,
                 "rows_sha256": _sha(str(data)), "wall_s": {}}
    if (lr, ga, scheduler) != (SFT_LR, SFT_GA, SFT_SCHEDULER) or datasets or extra:
        res["train_args"] = {"lr": lr, "ga": ga, "scheduler": scheduler, "extra": extra}
    if datasets:
        res["datasets_sha256"] = {name: _sha(str(f)) for name, f in zip(datasets, files)}
        bad = {n: (res["datasets_sha256"][n], want) for n, want in datasets.items() if res["datasets_sha256"][n] != want}
        if bad:
            res["error"] = f"dataset sha256 mismatch on the volume: {bad}"
            return res
    t0 = time.monotonic()
    base_env = {**os.environ}
    base_dir = ""
    try:
        if base_pin is not None:
            res["base_pin"] = {k: base_pin[k] for k in ("parent", "weights", "dir_sha256", "record")}
            if base_revision or "model_revision" in (extra or {}):
                res["error"] = f"a volume parent takes no Hub revision (base_revision {base_revision!r}, extra {extra!r})"
                return res
            t = time.monotonic()
            base_dir, bad, found = volume_parent_problems(base_pin, CACHE)
            res["wall_s"]["parent_hash"] = round(time.monotonic() - t, 1)
            res["base_pin"]["found"] = found
            if bad:
                res["error"] = f"parent {base_pin['parent']}: {bad}"
                return res
        if kernels is not None:
            res["kernel_pins"] = dict(kernels)
            res["kernel_versions"] = _installed_kernels(list(kernels), base_env)
            bad = kernel_problems(kernels, res["kernel_versions"])
            if not kernels or bad:
                res["error"] = f"kernel versions: {bad or 'no kernels pinned'}"
                return res
        if datasets:  # the files load together under Halo's own loader (a column type differing between them stops it),
            # and their held-out rows are Halo's split of the combined set: checked before any GPU time on the SFT
            p = subprocess.run(["python", "-c", SPLIT_IDS_LIST, json.dumps([str(f) for f in files]),
                                str(sft_config(model, run, files, 0, epochs=epochs)["test_size"]), str(seed)],
                               cwd="/workspace", capture_output=True, text=True, env=base_env, timeout=600)
            line = next((x for x in p.stdout.splitlines() if x.startswith("SPLIT ")), None)
            res["split"] = json.loads(line[6:]) if line else {"error": (p.stdout + p.stderr)[-2000:]}
            if not line:
                res["error"] = "the datasets don't load together under Halo's loader (see split.error)"
                return res
        sft = _run_sft(model, run, files if datasets else data, 0, {**base_env, **NCCL_ENV}, epochs=epochs, seed=seed,
                       warmup=warmup, timeout_min=150, lr=lr, ga=ga, scheduler=scheduler, extra=extra,
                       **({"base_path": base_dir} if base_dir else {}))
        res["wall_s"]["sft"] = sft.pop("sft_s")
        res.update(sft)
        volume.commit()
        if not datasets:  # the held-out rows, by Halo's own split of this file at the config's test_size
            p = subprocess.run(["python", "-c", SPLIT_IDS, str(data), str(sft["sft_config"]["test_size"])],
                               cwd="/workspace", capture_output=True, text=True, env=base_env, timeout=600)
            line = next((x for x in p.stdout.splitlines() if x.startswith("SPLIT ")), None)
            res["split"] = json.loads(line[6:]) if line else {"error": (p.stdout + p.stderr)[-2000:]}
        if res["sft_rc"] != 0:
            res["error"] = "SFT failed (see sft_log_tail)"
            return res
        ckpts = sorted((run / "sft").glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[-1]))
        res["epoch_adapters"] = [f"bake/{tag}/sft/{c.name}" for c in ckpts]
        res["epoch_adapter_sha256"] = {f"bake/{tag}/sft/{c.name}": _sha(str(c / "adapter_model.safetensors"))
                                       for c in ckpts if (c / "adapter_model.safetensors").is_file()}
        if len(ckpts) != epochs:
            res["error"] = f"expected {epochs} epoch checkpoints, found {[c.name for c in ckpts]}"
            return res
        unhashed = [a for a in res["epoch_adapters"] if a not in res["epoch_adapter_sha256"]]
        if unhashed:
            res["error"] = f"epoch adapter without adapter_model.safetensors (no sha256): {unhashed}"
            return res
        if not 0 <= merge_epoch <= epochs:
            res["error"] = f"merge_epoch {merge_epoch} is not an epoch of {epochs}"
            return res
        final = str(ckpts[merge_epoch - 1] if merge_epoch else ckpts[-1])
        if merge_epoch:
            res["merged_epoch"] = merge_epoch
        res["init"] = _grpo_init(model, final, revision=base_revision,
                                 **({"base_pin": base_pin, "base_dir": base_dir} if base_dir else {}))
        pythonpath = os.pathsep.join([f"{CODE}/halo_env", base_env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        t = time.monotonic()
        res["chain"] = _chain(model, run, final, str(data), {**base_env, "PYTHONPATH": pythonpath},
                              revision=base_revision, **({"base_dir": base_dir} if base_dir else {}))
        res["wall_s"]["chain"] = round(time.monotonic() - t, 1)
        if not res["chain"]["ok"]:
            res["error"] = f"chain: {res['chain'].get('error')}"
            return res
        if not keep_merged:
            t = time.monotonic()
            src = Path(res["chain"]["merged_dir"])
            files = sorted(f for f in src.rglob("*") if f.is_file())
            shas = {str(f.relative_to(src)): _sha(str(f)) for f in files}
            oac = src / "original_adapter_config" / "adapter_config.json"
            res["merged"] = {"path": None, "discarded": True, "bytes": sum(f.stat().st_size for f in files),
                             "files_sha256": shas, "dir_sha256": dir_digest(shas), "serving_digest": serving_digest(shas),
                             "original_adapter_config": json.loads(oac.read_text()) if oac.is_file() else None}
            res["wall_s"]["hash"] = round(time.monotonic() - t, 1)
            return res
        # The gated merge (base tokenizer/template/gen-config restored by the identity check) is the rung-1 checkpoint.
        t = time.monotonic()
        dest = run / (f"merged-epoch{merge_epoch}" if merge_epoch else "merged")
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(res["chain"]["merged_dir"], dest)
        volume.commit()
        res["wall_s"]["save_merged"] = round(time.monotonic() - t, 1)
        t = time.monotonic()
        files = sorted(f for f in dest.rglob("*") if f.is_file())
        shas = {str(f.relative_to(dest)): _sha(str(f)) for f in files}
        res["merged"] = {"path": f"bake/{tag}/{dest.name}", "bytes": sum(f.stat().st_size for f in files),
                         "files": {str(f.relative_to(dest)): f.stat().st_size for f in files},
                         "files_sha256": shas, "dir_sha256": dir_digest(shas),
                         "dir_sha256_is": "sha256 of the sorted sha256sum manifest"}
        res["wall_s"]["hash"] = round(time.monotonic() - t, 1)
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
    finally:
        res["wall_s"]["total"] = round(time.monotonic() - t0, 1)
        volume.commit()
    return res


def sft_args_flags(lr: float, ga: int, scheduler: str) -> str:
    """The recorded command's optimizer flags: only the ones that differ from the builder's defaults, so a card written
    before they were arguments reads the same."""
    flags = [(k, v) for k, v, d in (("lr", lr, SFT_LR), ("ga", ga, SFT_GA), ("scheduler", scheduler, SFT_SCHEDULER))
             if v != d]
    return "".join(f" --{k} {v}" for k, v in flags)


@app.local_entrypoint()
def bake_sft_rung(model: str = "Qwen/Qwen3.8-27B", rows_dir: str = "", expect_sha: str = "", epochs: int = 3,
                  seed: int = 42, warmup: int = 6, label: str = "", out: str = "", lr: float = SFT_LR,
                  ga: int = SFT_GA, scheduler: str = SFT_SCHEDULER) -> None:
    """An SFT rung, named by ``--label`` (rung0-shakedown, rung1, ...): SFT for whole epochs on ``--rows-dir``/messages.jsonl (sha checked against ``--expect-sha``), an adapter
    kept per epoch, the last one merged and gated (chain_check identity + weights; logits recorded), the merged weights
    saved to bake/<tag>/merged. The label goes into the tag, the volume path and the results dir. A rung0-shakedown
    checkpoint is a pipeline test and never a KEEP candidate (HILLCLIMB.md, rung 1). Records the seed, the full Halo config, the commands and the held-out row ids."""
    import sys

    if not rows_dir or not expect_sha or not re.fullmatch(r"rung\d+(-[a-z0-9]+)*", label):
        raise SystemExit("--rows-dir, --expect-sha and --label (rung<n>[-name], e.g. rung0-shakedown) are required")
    tag = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + f"-{label}-" + model.split("/")[-1]
    work_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=WORK, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "modal_launch", "halo_env"], cwd=WORK,
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit(f"run from a clean tree (the commit is recorded); dirty:\n{dirty}")
    rows = Path(rows_dir) / "messages.jsonl"
    rows_sha = _sha(str(rows))
    if not rows_sha.startswith(expect_sha):
        raise SystemExit(f"rows sha {rows_sha} != expected {expect_sha}")
    fenced = new_fit_problems([str(rows)])
    if fenced:
        raise SystemExit(f"the rows are refused for a new fit ({len(fenced)}): {fenced[:5]}")
    print(f"tag {tag} work commit {work_commit} rows sha256 {rows_sha}", flush=True)
    with volume.batch_upload() as b:
        b.put_file(str(rows), f"/bake/{tag}/data/messages.jsonl")
    # The command as typed, minus this machine's paths (the rows are named by their sha).
    argv = [a if not a.startswith(("/", "~")) else Path(a).name for a in sys.argv]
    command = "modal run modal_launch/bake_train.py::bake_sft_rung " + " ".join(
        f"--{k.replace('_', '-')} {v}" for k, v in (("model", model), ("epochs", epochs), ("seed", seed),
                                                     ("warmup", warmup), ("expect-sha", expect_sha),
                                                     ("label", label))) + " --rows-dir <rows>" + sft_args_flags(lr, ga, scheduler)
    t = time.monotonic()
    res = sft_rung_remote.remote(model, tag, epochs, seed, warmup, work_commit, command, lr, ga, scheduler)
    res["local_wall_s"] = round(time.monotonic() - t, 1)
    res["local_argv"] = argv
    res["label"] = label
    res["keep_candidate"] = not label.startswith("rung0")
    d = Path(out or f"results/bakeoff/{model.replace('/', '-')}/{label}")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"sft_rung__{tag}.sft.log").write_text(res.pop("sft_log_tail", ""))
    (d / f"sft_rung__{tag}.json").write_text(json.dumps(res, indent=2, default=str))
    print("RUNG " + json.dumps({k: res.get(k) for k in ("tag", "label", "keep_candidate", "error", "sft_rc", "wall_s", "split", "epoch_adapters",
                                                         "sft_eval", "merged")}, default=str)[:4000])


# --- Merge an adapter already on the volume (lead item 6, 12-02: the LR arms' step-64 checkpoints, for team F's
# fold_check and a general check). The same gated merge as an SFT rung: _chain (merge_peft_adapters.py --streaming onto
# the cached hub base, chain_check identity + weights gated, logits recorded), then a copy to the volume.
MERGE_ADAPTER_RE = re.compile(r"(bake/[0-9]{8}-[0-9]{6}-[A-Za-z0-9.-]+)/(env-grpo|sft)/checkpoint-([0-9]+)")


def merge_dest(adapter: str) -> str:
    """bake/<tag>/env-grpo/checkpoint-N -> bake/<tag>/merged-sN; bake/<tag>/sft/checkpoint-N -> bake/<tag>/merged-sft-sN
    (an SFT rung's own bake/<tag>/merged stays its final epoch's); anything else is refused."""
    m = MERGE_ADAPTER_RE.fullmatch(adapter)
    if not m:
        raise SystemExit(f"--adapter must be bake/<tag>/(env-grpo|sft)/checkpoint-<n>, got {adapter!r}")
    return f"{m.group(1)}/merged-{'sft-' if m.group(2) == 'sft' else ''}s{m.group(3)}"


def dir_digest(files_sha256: dict[str, str]) -> str:
    """One sha for a directory: sha256 of its ``sha256sum``-style manifest (``<sha>  <relpath>\\n``, sorted by path)."""
    manifest = "".join(f"{files_sha256[p]}  {p}\n" for p in sorted(files_sha256))
    return hashlib.sha256(manifest.encode()).hexdigest()


def merge_base_revision(model: str) -> str:
    """The Hub commit a merge folds ``model`` onto: inputs.json's model_revision as committed at HEAD (the recorded work
    commit's bytes, not the working tree), refused unless ``model`` is inputs.json's model and the revision is a 40-hex
    commit. CW's merge passed none and folded onto the cache default (cw-repro-audit gap 4)."""
    try:
        inputs = json.loads(_head_blob(JUDGE_INPUTS))
    except ValueError:
        inputs = None
    if not isinstance(inputs, dict):
        raise SystemExit(f"{JUDGE_INPUTS} at HEAD is not a JSON object; the merge base revision is pinned there")
    rev = inputs.get("model_revision")
    if model != inputs.get("model") or not (isinstance(rev, str) and re.fullmatch(r"[0-9a-f]{40}", rev)):
        raise SystemExit(f"merge of {model!r}: {JUDGE_INPUTS} at HEAD pins {inputs.get('model')!r}@{rev!r} (the model "
                         "must be that one and the revision a 40-hex commit)")
    return rev


@app.function(image=bake_image, gpu=f"{GPU}:3", volumes={CACHE: volume}, single_use_containers=True, timeout=120 * 60,
              ephemeral_disk=EPHEMERAL_DISK_MIB)
def merge_remote(model: str, adapter: str, rows: str, work_commit: str, revision: str) -> dict:
    """``revision``: the base's 40-hex Hub commit (merge_base_revision); the chain resolves the base at exactly it and
    refuses a snapshot that is not it. Anything else is refused before the adapter is read."""
    dest_rel = merge_dest(adapter)
    res: dict = {"model": model, "adapter": adapter, "rows": rows, "work_commit": work_commit, "gpu": f"{GPU}:3",
                 "image_id": os.environ.get("MODAL_IMAGE_ID"), "pin_sha256": PIN_SHA, "base_revision_pinned": revision,
                 "wall_s": {}}
    t0 = time.monotonic()
    try:
        if not (isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision)):
            res["error"] = f"the merge base needs a 40-hex Hub revision, got {revision!r}"
            return res
        ad = Path(CACHE) / adapter
        res["adapter_model_sha256"] = _sha(str(ad / "adapter_model.safetensors"))
        base_env = {**os.environ}
        pythonpath = os.pathsep.join([f"{CODE}/halo_env", base_env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        t = time.monotonic()
        # merge.log goes beside the destination, never into bake/<tag>/ where an SFT rung's own merge.log lives
        logdir = Path(CACHE) / f"{dest_rel}.chain"
        logdir.mkdir(parents=True, exist_ok=True)
        res["merge_log"] = f"{dest_rel}.chain/merge.log"
        res["chain"] = _chain(model, logdir, str(ad), f"{CACHE}/{rows}", {**base_env, "PYTHONPATH": pythonpath},
                              revision=revision)
        res["wall_s"]["chain"] = round(time.monotonic() - t, 1)
        if not res["chain"]["ok"]:
            res["error"] = f"chain: {res['chain'].get('error')}"
            return res
        t = time.monotonic()
        dest = Path(CACHE) / dest_rel
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(res["chain"]["merged_dir"], dest)
        volume.commit()
        res["wall_s"]["save_merged"] = round(time.monotonic() - t, 1)
        t = time.monotonic()
        files = sorted(f for f in dest.rglob("*") if f.is_file())
        shas = {str(f.relative_to(dest)): _sha(str(f)) for f in files}
        res["merged"] = {"path": dest_rel, "bytes": sum(f.stat().st_size for f in files), "files_sha256": shas,
                         "dir_sha256": dir_digest(shas), "dir_sha256_is": "sha256 of the sorted sha256sum manifest"}
        res["wall_s"]["hash"] = round(time.monotonic() - t, 1)
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
    finally:
        res["wall_s"]["total"] = round(time.monotonic() - t0, 1)
        volume.commit()
    return res


@app.local_entrypoint()
def merge_adapter(adapter: str = "", model: str = "Qwen/Qwen3.8-27B",
                  rows: str = "bake/20261202-065222-rung1-sft-Qwen3.8-27B/data/messages.jsonl", out: str = "") -> None:
    """``--adapter bake/<tag>/env-grpo/checkpoint-<n>`` (or ``sft/checkpoint-<n>``): merged and gated as rung 1's SFT
    adapter was, saved to bake/<tag>/merged-s<n> (merged-sft-s<n>). ``--rows`` only feeds the recorded (ungated) logits check; the default is rung 1's SFT rows.
    The base is folded at merge_base_revision(model), recorded as base_revision_pinned."""
    dest = merge_dest(adapter)
    revision = merge_base_revision(model)
    work_commit = _clean_commit()
    print(f"merge {adapter} -> {dest} base {model}@{revision} work commit {work_commit}", flush=True)
    t = time.monotonic()
    res = merge_remote.remote(model, adapter, rows, work_commit, revision)
    res["local_wall_s"] = round(time.monotonic() - t, 1)
    tag = adapter.split("/")[1]
    d = Path(out or f"results/bakeoff/{model.replace('/', '-')}/lr-arms")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"merge__{tag}__{Path(dest).name}.json").write_text(json.dumps(res, indent=2, default=str))
    print("MERGE " + json.dumps({k: res.get(k) for k in ("adapter", "adapter_model_sha256", "base_revision_pinned", "error",
                                                         "wall_s")}
                                | {"merged_path": (res.get("merged") or {}).get("path"),
                                   "dir_sha256": (res.get("merged") or {}).get("dir_sha256"),
                                   "chain_ok": (res.get("chain") or {}).get("ok")}, default=str))


# --- Chain diagnostics (lead, 12-02): noise floor, absolute logps, where the top deltas sit, the fp32 weight-level fold
# check, and a real-model fault (one module dropped from the adapter before merging). One container, the chain run's
# checkpoint-20 adapter, the same 4 rows the logit gate read.
def _drop_module(adapter_dir: Path, out: Path) -> str:
    """A copy of the adapter with one module's A and B removed: the middle layer's mlp.down_proj (chosen before the
    run, not by its size). Returns the module name the merge will leave at base."""
    from safetensors.torch import load_file, save_file

    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(adapter_dir, out)
    sd = load_file(str(out / "adapter_model.safetensors"))
    mods = sorted({k.rsplit(".lora_", 1)[0] for k in sd if ".lora_" in k})
    layers = sorted({int(m.group(1)) for k in mods if (m := re.search(r"\.layers\.(\d+)\.mlp\.down_proj$", k))})
    mid = layers[len(layers) // 2]
    module = next(k for k in mods if k.endswith(f".layers.{mid}.mlp.down_proj"))
    kept = {k: v for k, v in sd.items() if not k.startswith(module + ".lora_")}
    if len(sd) - len(kept) != 2:
        raise RuntimeError(f"dropping {module} removed {len(sd) - len(kept)} tensors, expected 2")
    save_file(kept, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    return module.removeprefix("base_model.model.")


@app.function(image=bake_image, gpu=f"{GPU}:3", volumes={CACHE: volume}, single_use_containers=True, timeout=120 * 60,
              ephemeral_disk=EPHEMERAL_DISK_MIB)
def chain_diag_remote(model: str, adapter: str, rows: str, work_commit: str) -> dict:
    from huggingface_hub import snapshot_download

    st = STUDENTS[model]
    adapter_dir = Path(f"{CACHE}/{adapter}")
    rows_path = f"{CACHE}/{rows}"
    res: dict = {"model": model, "adapter": adapter, "rows": rows, "rows_sha256": _sha(rows_path), "work_commit": work_commit,
                 "image_id": os.environ.get("MODAL_IMAGE_ID"), "s": {}}
    t0 = time.monotonic()
    try:
        base_dir = snapshot_download(model, local_files_only=True)
        res["base_snapshot_revision"] = Path(base_dir).name
        d = Path("/tmp/diag")
        d.mkdir(parents=True, exist_ok=True)
        local = d / "adapter"
        shutil.rmtree(local, ignore_errors=True)
        shutil.copytree(adapter_dir, local, ignore=shutil.ignore_patterns("optimizer.pt", "scheduler.pt", "rng_state*.pth"))
        acfg = json.loads((local / "adapter_config.json").read_text())
        acfg.update(base_model_name_or_path=model, revision=res["base_snapshot_revision"])
        (local / "adapter_config.json").write_text(json.dumps(acfg, indent=2))
        res["adapter_sha256"] = _sha(str(local / "adapter_model.safetensors"))
        fault = d / "adapter-fault"
        res["fault_dropped_module"] = _drop_module(local, fault)
        res["fault_adapter_sha256"] = _sha(str(fault / "adapter_model.safetensors"))
        env = {**os.environ}
        for name, adp in (("merged", local), ("merged_fault", fault)):
            t = time.monotonic()
            out = d / name
            shutil.rmtree(out, ignore_errors=True)
            p = subprocess.run(["python", MERGE_SCRIPT, "--adapter_dir", str(adp), "--output_dir", str(out), "--streaming"],
                               cwd="/workspace", capture_output=True, text=True, env=env, timeout=45 * 60)
            res["s"][f"merge_{name}"] = round(time.monotonic() - t, 1)
            if p.returncode != 0:
                res["error"] = f"merge {name} failed: {(p.stdout + p.stderr)[-3000:]}"
                return res
        # Weight checks on CPU run beside the forwards on the GPUs.
        t = time.monotonic()
        wprocs = {name: subprocess.Popen(["python", CHAIN_DIAG, "weights", "--base", base_dir, "--merged", str(d / name),
                                          "--adapter", str(local)] + (["--dropped", res["fault_dropped_module"]]
                                                                      if name == "merged_fault" else []),
                                         cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
                  for name in ("merged", "merged_fault")}
        p = subprocess.run(["python", CHAIN_DIAG, "forwards", "--base-id", model, "--adapter", str(local), "--merged",
                            str(d / "merged"), "--merged-fault", str(d / "merged_fault"), "--sft-template", st["sft_template"],
                            "--rows", rows_path], cwd="/workspace", capture_output=True, text=True, env=env, timeout=60 * 60)
        res["s"]["forwards"] = round(time.monotonic() - t, 1)
        res["forwards"] = _check_line(p.stdout, "CHAIN_DIAG_FORWARDS")
        if p.returncode != 0:
            res["forwards"]["stderr"] = p.stderr[-3000:]
        for name, wp in wprocs.items():
            try:
                so, se = wp.communicate(timeout=30 * 60)
            except subprocess.TimeoutExpired:
                wp.kill()
                so, se = wp.communicate()
            res[f"weights_{name}"] = _check_line(so, "CHAIN_DIAG_WEIGHTS")
            if wp.returncode != 0:
                res[f"weights_{name}"]["stderr"] = se[-3000:]
        res["s"]["weights_done"] = round(time.monotonic() - t, 1)
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
    finally:
        res["s"]["total"] = round(time.monotonic() - t0, 1)
    return res


@app.local_entrypoint()
def chain_diag(model: str = "Qwen/Qwen3.8-27B", adapter: str = "bake/20261202-032458-chain-Qwen3.8-27B/sft/checkpoint-20",
               rows: str = "bake/20261202-032458-chain-Qwen3.8-27B/data/messages.jsonl", out: str = "") -> None:
    work_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=WORK, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "modal_launch"], cwd=WORK, capture_output=True,
                           text=True).stdout.strip()
    if dirty:
        raise SystemExit(f"run from a clean tree (the commit is recorded); dirty:\n{dirty}")
    tag = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-chaindiag-" + model.split("/")[-1]
    print(f"tag {tag} work commit {work_commit}", flush=True)
    t = time.monotonic()
    res = chain_diag_remote.remote(model, adapter, rows, work_commit)
    res["tag"] = tag
    res["local_wall_s"] = round(time.monotonic() - t, 1)
    d = Path(out or f"results/bakeoff/{model.replace('/', '-')}/chain")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"diag__{tag}.json").write_text(json.dumps(res, indent=2, default=str))
    f = res.get("forwards") or {}
    print("CHAINDIAG " + json.dumps({"tag": tag, "error": res.get("error"), "s": res.get("s"),
                                     "forwards_ok": f.get("ok"), "forwards_error": f.get("error"),
                                     "secondary_gate": f.get("secondary_gate"),
                                     "weights_ok": (res.get("weights_merged") or {}).get("ok"),
                                     "fault_weights_ok": (res.get("weights_merged_fault") or {}).get("ok")}, default=str)[:4000])


# --- LR arms (lead, 12-02): the drift probe, policy KL vs init per checkpoint, and the merge rounding readout --------
# One probe for both arms and every step: base's replies at rollout settings (temperature 1, top_p 1, the rollout token
# cap, thinking off) to the grpo-env-q3b test rows (dev families at the GRPO test block; never trained on), n per row.
DRIFT_PROBE_N = 8


CODEMODE_TESTS = ["tests/test_codemode_mode.py", "tests/test_codemode_declarations.py", "tests/test_codemode_env.py"]


@app.function(image=bake_image, cpu=4, memory=16384, timeout=15 * 60)
def codemode_preflight_remote() -> dict:
    """The training image runs QuickJS scripts (E2 code-mode GRPO): Node's version, pi-codemode's install, and halo_env's
    code-mode tests on real scripts. A skipped test fails it: those tests skip when Node or node_modules is missing."""
    import sys

    res: dict = {"container": {k: os.environ.get(k) for k in ("MODAL_TASK_ID", "MODAL_IMAGE_ID", "MODAL_REGION")}}
    node = subprocess.run([os.environ["HALO_NODE"], "--version"], capture_output=True, text=True)
    res["node"] = node.stdout.strip() or node.stderr.strip()
    v = tuple(int(x) for x in res["node"].lstrip("v").split(".")[:2]) if res["node"].startswith("v") else (0, 0)
    pi = Path(os.environ["HALO_PI_CODEMODE"])
    res["pi_codemode"] = json.loads((pi.parent.parent / "package.json").read_text()).get("version") if pi.exists() else None
    tests = [t for t in CODEMODE_TESTS if (Path(f"{CODE}/halo_env") / t).exists()]
    res["tests"] = tests
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs", *tests],
                       cwd=f"{CODE}/halo_env", capture_output=True, text=True, timeout=600)
    res["pytest_rc"], res["stdout"] = p.returncode, (p.stdout + p.stderr)[-4000:]
    tail = res["stdout"].strip().splitlines()[-1] if res["stdout"].strip() else ""
    res["summary"] = tail
    res["ok"] = (v >= (22, 19) and res["pi_codemode"] is not None and p.returncode == 0 and "passed" in tail
                 and "skipped" not in tail)
    return res


@app.function(image=bake_image, gpu=GPU, volumes={CACHE: volume}, single_use_containers=True, timeout=40 * 60)
def drift_probe_remote(model: str, name: str, seed: int = 0) -> dict:
    import sys
    import urllib.request

    from transformers import AutoTokenizer

    from grpo_modal import start_server, wait_health

    sys.path.insert(0, CODE)
    import drift  # the probe's prompt ids go through drift.prompt_ids, which drift_selftest covers

    st = STUDENTS[model]
    out = Path(f"{CACHE}/drift/{name}.jsonl")
    res: dict = {"model": model, "name": name, "seed": seed, "n": DRIFT_PROBE_N, "max_tokens": ENV_MAX_TOKENS,
                 "image_id": os.environ.get("MODAL_IMAGE_ID"), "container": os.environ.get("MODAL_TASK_ID")}
    if out.exists():
        res["error"] = f"{out.name} exists on the volume; a probe is written once"
        return res
    proc = None
    try:
        ds = Path("/tmp/probe-ds")
        p = subprocess.run(["python", "-m", "halo_env.dataset", "--grpo", "--format", "js", "--n", "1", "--n_test", "1",
                            "--k_unseen", "4", "--out", str(ds)], cwd=f"{CODE}/halo_env", capture_output=True, text=True,
                           timeout=900)
        if p.returncode != 0:
            res["error"] = f"dataset: {(p.stdout + p.stderr)[-2000:]}"
            return res
        from datasets import load_from_disk

        test = load_from_disk(str(ds))["test"]
        res["test_ids"] = list(test["id"])
        slog = Path("/tmp/probe-server.log")
        proc = start_server(model, "0", 8000, slog, ["--chat-template", st["served_template"], *SERVER_EXTRA[model]])
        res["server_health_s"] = wait_health(proc, 8000, 1500)
        tok = AutoTokenizer.from_pretrained(model)
        template = Path(st["served_template"]).read_text()
        rows = []
        for i, r in enumerate(test):
            body = {"model": model, "messages": [{"role": "user", "content": r["prompt"]}], "n": DRIFT_PROBE_N,
                    "temperature": 1.0, "top_p": 1.0, "max_tokens": ENV_MAX_TOKENS, "seed": seed + i,
                    "chat_template_kwargs": st["serve_kwargs"]}
            req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            reply = json.loads(urllib.request.urlopen(req, timeout=900).read())
            msgs = [{"role": "user", "content": r["prompt"]}]
            pids = tok.apply_chat_template(msgs, chat_template=template, tokenize=True, add_generation_prompt=True,
                                           **st["serve_kwargs"])
            pids = drift.prompt_ids(pids)
            for k, ch in enumerate(reply["choices"]):
                text = ch["message"].get("content") or ""
                cids = tok(text, add_special_tokens=False)["input_ids"]
                rows.append({"id": r["id"], "sample": k, "finish": ch.get("finish_reason"), "start": len(pids),
                             "ids": pids + cids, "text": text})
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(x) + "\n" for x in rows))
        volume.commit()
        res.update(rows=len(rows), sha256=_sha(str(out)), completion_tokens=sum(len(x["ids"]) - x["start"] for x in rows),
                   empty=sum(1 for x in rows if not x["text"]), finish=sorted({str(x["finish"]) for x in rows}))
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
    finally:
        if proc is not None:
            res["cleanup"] = proc_tree.stop_server(proc)
    return res


@app.function(image=bake_image, gpu=f"{GPU}:2", memory=65536, volumes={CACHE: volume}, single_use_containers=True,
              timeout=90 * 60)
def drift_remote(model: str, adapters: str, probe: str, fold_last: bool, work_commit: str, fold_each: bool = False) -> dict:
    """``adapters``: name=<volume path>,... in step order (checkpoint dirs or an SFT adapter). Each is copied locally with
    its base named by hub id and snapshot, as the chain checks do."""
    from huggingface_hub import snapshot_download

    res: dict = {"model": model, "adapters": adapters, "probe": probe, "fold_last": fold_last, "fold_each": fold_each,
                 "work_commit": work_commit,
                 "image_id": os.environ.get("MODAL_IMAGE_ID"), "container": os.environ.get("MODAL_TASK_ID"), "s": {}}
    t0 = time.monotonic()
    try:
        rev = Path(snapshot_download(model, local_files_only=True)).name
        res["base_snapshot_revision"] = rev
        local, states = [], {}
        for pair in adapters.split(","):
            name, rel = pair.split("=", 1)
            src = Path(f"{CACHE}/{rel}")
            dst = Path("/tmp/drift") / name
            shutil.rmtree(dst, ignore_errors=True)
            dst.mkdir(parents=True)
            for f in ("adapter_model.safetensors", "adapter_config.json"):
                shutil.copy2(src / f, dst / f)
            acfg = json.loads((dst / "adapter_config.json").read_text())
            acfg.update(base_model_name_or_path=model, revision=rev)
            (dst / "adapter_config.json").write_text(json.dumps(acfg, indent=2))
            local.append(f"{name}={dst}")
            if (src / "trainer_state.json").is_file():
                ts = json.loads((src / "trainer_state.json").read_text())
                states[name] = {"global_step": ts.get("global_step"),
                                "log": [h for h in ts.get("log_history", []) if "learning_rate" in h][-3:]}
        res["trainer_states"] = states
        out = Path("/tmp/drift/out.json")
        p = subprocess.run(["python", DRIFT, "kl", "--base-id", model, "--adapters", ",".join(local), "--probe",
                            f"{CACHE}/{probe}", "--out", str(out)] + (["--fold-last"] if fold_last else [])
                           + (["--fold-each"] if fold_each else []),
                           cwd="/workspace", capture_output=True, text=True, timeout=80 * 60)
        res["rc"] = p.returncode
        if p.returncode != 0:
            res["error"] = f"drift: {(p.stdout + p.stderr)[-4000:]}"
        else:
            res["drift"] = json.loads(out.read_text())
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
    finally:
        res["s"]["total"] = round(time.monotonic() - t0, 1)
    return res


def _clean_commit() -> str:
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "modal_launch", "halo_env"], cwd=WORK, capture_output=True,
                           text=True).stdout.strip()
    if dirty:
        raise SystemExit(f"run from a clean tree (the commit is recorded); dirty:\n{dirty}")
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=WORK, capture_output=True, text=True).stdout.strip()


@app.local_entrypoint()
def codemode_preflight() -> None:
    res = codemode_preflight_remote.remote()
    print(json.dumps({k: v for k, v in res.items() if k != "stdout"}, indent=1))
    print(res["stdout"][-2500:])
    if not res["ok"]:
        raise SystemExit("codemode preflight FAILED")


@app.local_entrypoint()
def drift_probe(model: str = "Qwen/Qwen3.8-27B", name: str = "probe-q3b-test4x8-s0-v2", seed: int = 0, out: str = "") -> None:
    work_commit = _clean_commit()
    res = drift_probe_remote.remote(model, name, seed)
    res["work_commit"] = work_commit
    d = Path(out or f"results/bakeoff/{model.replace('/', '-')}/lr-arms")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"drift_probe__{name}.json").write_text(json.dumps(res, indent=2, default=str))
    print("DRIFT_PROBE " + json.dumps(res, default=str)[:3000], flush=True)


@app.local_entrypoint()
def drift(model: str = "Qwen/Qwen3.8-27B", adapters: str = "", probe: str = "drift/probe-q3b-test4x8-s0-v2.jsonl",
          fold_last: bool = False, label: str = "", out: str = "", fold_each: bool = False) -> None:
    """``--adapters s20=bake/<tag>/env-grpo/checkpoint-20,...`` in step order; ``--fold-last`` adds the rounding readout
    for the last adapter, ``--fold-each`` for every adapter (each folded from the base)."""
    if fold_last and fold_each:
        raise SystemExit("--fold-each already folds the last adapter; give one of the two")
    if not adapters or not re.fullmatch(r"[a-z0-9-]+", label or "x"):
        raise SystemExit("--adapters name=path,... required; --label lowercase words joined by '-'")
    work_commit = _clean_commit()
    tag = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + f"-drift-{label or 'run'}"
    print(f"tag {tag} work commit {work_commit}", flush=True)
    t = time.monotonic()
    res = drift_remote.remote(model, adapters, probe, fold_last, work_commit, fold_each)
    res.update(tag=tag, local_wall_s=round(time.monotonic() - t, 1))
    d = Path(out or f"results/bakeoff/{model.replace('/', '-')}/lr-arms")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"drift__{tag}.json").write_text(json.dumps(res, indent=2, default=str))
    dr = res.get("drift") or {}
    print("DRIFT " + json.dumps({"tag": tag, "error": res.get("error"), "per_token": dr.get("per_token"),
                                 "fold": (dr.get("fold") or {}).get("summary"), "effect_kept": dr.get("effect_kept"),
                                 "folds": {n: {"summary": f["summary"], "effect_kept": f["effect_kept"]}
                                           for n, f in (dr.get("folds") or {}).items()},
                                 "s": res.get("s")}, default=str)[:4000], flush=True)


# --- Rung 3: the judge-answer SFT (lead RUNG3-LAUNCH, 12-02 13:10Z; rewired on team F's RECIPE-JUDGE 20eaf1d). Its
# training values come from team F's recipe/qwen3.8-27b/judge_sft.yaml (make_configs.py writes it from this file's SFT
# builder); no second copy lives here: the launch builds the config from the yaml's values with sft_config and refuses
# if any setting other than the yaml's public paths differs. It trains on ONE file, judge_rows.combine(replay rows,
# judge rows) (Halo refuses the two side by side), rebuilt here from the two pinned inputs and refused unless its sha256
# is inputs.json judge_sft_data.sha256. The replay rows come from halo_modal.py::self_replay (modal_launch/replay_launch.py).
JUDGE_SFT_YAML = "recipe/qwen3.8-27b/judge_sft.yaml"
JUDGE_PATH_KEYS = ("dataset", "output_dir", "chat_template")  # make_configs PUBLIC_PATHS: the checkout's paths, not ours
JUDGE_DATA = "messages.jsonl"  # the combined file, under bake/<tag>/data/ (run_stage JUDGE_SFT_ROWS's name)
JUDGE_INPUTS = "recipe/qwen3.8-27b/inputs.json"
SHA256_RE = re.compile(r"[0-9a-f]{64}")
RUNTIME_LOCK = "recipe/runtime_lock.json"
JUDGE_KERNELS = ("causal-conv1d", "flash-linear-attention")  # team F PACKCHECK d9fd402 (lead)
JUDGE_PILOT_EPOCH = 1  # lead 13:20Z: the pilot is this run's epoch-1 adapter, merged; epoch 2 stays unmerged until it passes
# The replay rows each parent's judge SFT may train on. "base": REPLAY-280, P's own replies (inputs.json replay_rows,
# checked through --replay-record). A volume parent's replay source is the lead's design call (12-03, after
# REFQ-CW); until it is made here, --parent cw refuses after its pin checks and before anything is uploaded.
PARENT_REPLAY = {"base": "REPLAY-280 (inputs.json replay_rows)", "cw": None}
JUDGE_LABEL_RE = re.compile(r"rung[0-9]+(-[a-z0-9]+)*")  # rung3-judge, rung5-judge-cw, ...: a tag and a results dir name


def judge_kernel_pins(lock: dict) -> tuple[dict, list[str]]:
    """JUDGE_KERNELS' versions as runtime_lock.json holds them, and the problems (a kernel the lock doesn't hold)."""
    held = lock.get("held") or {}
    pins = {name: held.get(name) for name in JUDGE_KERNELS}
    return pins, [f"{RUNTIME_LOCK} holds no {name} version" for name, v in pins.items() if not v]


def judge_sft_args(cfg: dict) -> dict:
    """The SFT builder's arguments a judge_sft.yaml states (sft_config's keyword names)."""
    args = {"model": cfg["model_name_or_path"], "epochs": cfg["num_train_epochs"], "seed": cfg["seed"],
            "warmup": cfg["warmup_steps"], "lr": cfg["learning_rate"], "ga": cfg["gradient_accumulation_steps"],
            "scheduler": cfg["lr_scheduler_type"],
            "extra": {"model_revision": cfg["model_revision"]} if "model_revision" in cfg else {}}
    if cfg.get("save_strategy") == "steps":  # rung 4's r4_sft.yaml; judge_sft.yaml saves by epoch and gets no key
        args["save_steps"] = cfg.get("save_steps")
    return args


def judge_sft_drift(cfg: dict) -> list[str]:
    """Every way the config sft_config builds from the yaml's values differs from the yaml, outside its public paths.
    The chat template is compared by file name (the yaml names the checkout's copy, the builder the image's)."""
    a = judge_sft_args(cfg)
    built = sft_config(a["model"], Path("/run"), [Path(JUDGE_DATA)], 0, epochs=a["epochs"], seed=a["seed"],
                       warmup=a["warmup"], lr=a["lr"], ga=a["ga"], scheduler=a["scheduler"], extra=a["extra"],
                       save_steps=a.get("save_steps") or 0)
    out = [f"{k}: yaml {cfg.get(k, '<unset>')!r}, builder {built.get(k, '<unset>')!r}"
           for k in sorted(set(cfg) | set(built)) if k not in JUDGE_PATH_KEYS and cfg.get(k, "<unset>") != built.get(k, "<unset>")]
    if Path(str(cfg.get("chat_template"))).name != Path(built["chat_template"]).name:
        out.append(f"chat_template: yaml {cfg.get('chat_template')!r}, builder {built['chat_template']!r}")
    if not isinstance(cfg.get("dataset"), list) or len(cfg["dataset"]) != 1:
        out.append(f"dataset: the yaml lists {cfg.get('dataset')}, the launch trains on one combined file")
    return out


def _head_blob(rel: str) -> bytes:
    """``rel``'s committed bytes at WORK's HEAD (empty if it is not tracked there)."""
    return subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=WORK, capture_output=True).stdout


def pinned_rows(path: str, want: str, what: str) -> str:
    """``path``'s sha256, refused unless ``want`` is a full sha256 and equal to it."""
    if not SHA256_RE.fullmatch(want or ""):
        raise SystemExit(f"--{what}-sha must be the rows file's full sha256 (64 hex), got {want!r}")
    if not path or not Path(path).is_file():
        raise SystemExit(f"--{what}-rows {path!r}: no such file")
    got = _sha(path)
    if got != want:
        raise SystemExit(f"--{what}-rows sha256 {got} != --{what}-sha {want}")
    fenced = new_fit_problems([path])
    if fenced:
        raise SystemExit(f"--{what}-rows is refused for a new fit ({len(fenced)}): {fenced[:5]}")
    return got


# train6h (sft_build's teacher rows, 360 of them on training block 8): retired as a training input (lead 12-05).
# recipe/qwen3.8-27b/sft.yaml and inputs.json still list it and stay as written, so past bakes reproduce; a NEW fit
# that names it, by path or by bytes, is refused here.
TRAIN6H = "halo_env/data/sft-q3b-js-train6h/messages.jsonl"
TRAIN6H_SHA256 = "0823e283eacf270b88dcb7f043b5caca5da9a9e79b15be4cacc95cfe632e031b"


def new_fit_problems(paths: list) -> list[str]:
    """The FRESH-BLOCK fence on a new fit's dataset files (lead 12-05): train6h by path or bytes, and every row
    :func:`fence_problems` refuses (training block 8, its unseen pools, a ``<family>/<block-8 seed>`` id). A file that
    can't be read or parsed is a problem too (fail-closed). Empty when clean. Relative paths are the checkout's."""
    out = []
    for p in paths:
        f = Path(p) if Path(p).is_absolute() else WORK / p
        if f.resolve().as_posix().endswith("/" + TRAIN6H):
            out.append(f"{p}: train6h is retired as a training input (sft_build's block-8 rows)")
        try:
            data = f.read_bytes()
            rows = [json.loads(x) for x in data.decode("utf-8").split("\n") if x.strip()]
        except OSError as e:
            out.append(f"{p}: the rows can't be read for the training fence ({type(e).__name__})")
            continue
        except ValueError as e:
            out.append(f"{p}: a row is not JSON, so the training fence can't check it ({type(e).__name__})")
            continue
        if hashlib.sha256(data).hexdigest() == TRAIN6H_SHA256:
            out.append(f"{p}: holds train6h's bytes (sha256 {TRAIN6H_SHA256[:8]}), retired as a training input")
        out += fence_problems(rows, Path(p))
    return out


def yaml_fit_problems(yaml_path: str) -> list[str]:
    """:func:`new_fit_problems` on the files a Halo SFT yaml's ``dataset`` lists, as a new fit would resolve them."""
    import yaml

    f = Path(yaml_path) if Path(yaml_path).is_absolute() else WORK / yaml_path
    ds = (yaml.safe_load(f.read_text()) or {}).get("dataset")
    ds = [ds] if isinstance(ds, str) else ds
    if not isinstance(ds, list) or not ds:
        return [f"{yaml_path}: no dataset list to check"]
    return new_fit_problems(ds)


@app.local_entrypoint()
def bake_judge_sft(judge_rows: str = "", judge_sha: str = "", replay_rows: str = "", replay_sha: str = "",
                   replay_record: str = "", label: str = "rung3-judge", out: str = "", gate_manifest: str = "",
                   parent: str = "base") -> None:
    """Rung 3's judge-answer LoRA SFT from judge_sft.yaml's model (P, the stock base) on the combined file. Refuses
    unless: the judge rows match --judge-sha and inputs.json judge_rows.sha256; the replay rows match --replay-sha and
    the rows_sha256 of --replay-record (self_replay's record, P at the pinned revision, the pinned prompts, no error);
    both files pass judge_rows.file_problems; judge_rows.combine(replay, judge) has inputs.json judge_sft_data.sha256; the tree
    is clean (modal_launch, halo_env, recipe); the yaml agrees with the builder; recipe/runtime_lock.json holds
    causal-conv1d and flash-linear-attention, and the training container has exactly those versions installed;
    --gate-manifest is an SFTGATE manifest (halo_env/halo_env/sft_gate.py) that passes, every section and overall, on
    exactly these judge, replay and combined shas; the yaml's model and model_revision are inputs.json's, and the merge
    resolves the base at that revision. Both epochs train on 2 ranks of a 3-H100 allocation; only the epoch-1 adapter
    (the pilot) is merged and gated, its directory digested; every epoch adapter's sha256 is required and recorded.

    ``--parent cw`` (lead 12-03): the base is PARENT_PINS["cw"], checked by parent_pin before anything else and hashed
    in the container before training. The yaml stays P's and is checked as above (its model_revision, if it states
    one, must be inputs.json's: CW's record must be a merge onto that snapshot); Halo trains from the CW directory
    with no model_revision, and the epoch merge folds onto CW. A yaml with no model_revision is refused for the base
    and accepted for a volume parent. A parent whose replay source is undecided (PARENT_REPLAY) refuses."""
    import sys

    import yaml

    from replay_launch import (combined_rows, gate_manifest_problems, judge_pin_problems, judge_rows as load_judge_rows,
                               sft_gate, sha256_file)

    if not JUDGE_LABEL_RE.fullmatch(label):
        raise SystemExit("--label rung<n>[-name]")
    if parent not in PARENT_REPLAY:
        raise SystemExit(f"--parent {parent!r}: one of {sorted(PARENT_REPLAY)}")
    inputs = json.loads((WORK / JUDGE_INPUTS).read_text())
    base_pin = parent_pin(parent, inputs.get("model"), inputs.get("model_revision")) if parent != "base" else None
    if PARENT_REPLAY[parent] is None:
        raise SystemExit(f"--parent {parent}: its replay source is not decided (PARENT_REPLAY; the lead's call)")
    pinned_rows(judge_rows, judge_sha, "judge")
    pinned_rows(replay_rows, replay_sha, "replay")
    if not replay_record or not Path(replay_record).is_file():
        raise SystemExit("--replay-record: self_replay's record (replay__<tag>.json) that wrote the replay rows")
    problems = judge_pin_problems(inputs, judge_sha, json.loads(Path(replay_record).read_text()), replay_sha)
    if problems:
        raise SystemExit(f"the rows don't match their pins: {problems}")
    jr = load_judge_rows(WORK)
    combined = inputs.get("judge_sft_data") or {}
    combined_sha = combined.get("sha256")
    data, problems = combined_rows(jr, Path(judge_rows), Path(replay_rows), combined)
    if problems:
        raise SystemExit(f"the combined training file is refused: {problems[:20]}")
    fenced = fence_problems([json.loads(x) for x in data.decode("utf-8").split("\n") if x.strip()])
    if fenced:
        raise SystemExit(f"the combined training file is refused by the training fence ({len(fenced)}): {fenced[:5]}")
    if not gate_manifest or not Path(gate_manifest).is_file():
        raise SystemExit("--gate-manifest: the SFTGATE manifest (halo_env/halo_env/sft_gate.py --out) of these rows")
    gate = json.loads(Path(gate_manifest).read_text())
    problems = gate_manifest_problems(gate, sft_gate(), combined_sha, judge_sha, replay_sha)
    if problems:
        raise SystemExit(f"the gate manifest is refused: {problems}")
    work_commit = _clean_commit()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "recipe"], cwd=WORK, capture_output=True,
                           text=True).stdout.strip()
    if dirty:
        raise SystemExit(f"run from a clean tree (the recipe is read); dirty:\n{dirty}")
    kernels, bad = judge_kernel_pins(json.loads((WORK / RUNTIME_LOCK).read_text()))
    if bad:
        raise SystemExit(f"kernel pins: {bad}")
    ypath = WORK / JUDGE_SFT_YAML
    cfg = yaml.safe_load(ypath.read_text())
    drift = judge_sft_drift(cfg)
    if drift:
        raise SystemExit(f"{JUDGE_SFT_YAML} and the SFT builder disagree: {drift}")
    a = judge_sft_args(cfg)
    base_revision = inputs.get("model_revision")
    yaml_revision = a["extra"].get("model_revision", base_revision if base_pin else None)
    if not (isinstance(base_revision, str) and re.fullmatch(r"[0-9a-f]{40}", base_revision)) or \
            (a["model"], yaml_revision) != (inputs.get("model"), base_revision):
        raise SystemExit(f"{JUDGE_SFT_YAML} trains {a['model']}@{a['extra'].get('model_revision')}; inputs.json pins "
                         f"{inputs.get('model')}@{base_revision} (model and revision must agree, a 40-hex commit)")
    yaml_args, remote_revision = a, base_revision
    if base_pin:  # Halo trains from the CW directory: no Hub revision rides with it (sft_config refuses one)
        a, remote_revision = {**a, "extra": {k: v for k, v in a["extra"].items() if k != "model_revision"}}, None
    tag = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + f"-{label}-" + a["model"].split("/")[-1]
    print(f"tag {tag} work commit {work_commit} yaml sha256 {_sha(str(ypath))} combined {combined_sha}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / JUDGE_DATA
        local.write_bytes(data)
        with volume.batch_upload() as b:
            b.put_file(str(local), f"/bake/{tag}/data/{JUDGE_DATA}")
    command = (f"modal run modal_launch/bake_train.py::bake_judge_sft --judge-sha {judge_sha} --replay-sha {replay_sha} "
               f"--label {label} --parent {parent} --judge-rows <judge rows> --replay-rows <replay rows> "
               f"--replay-record {Path(replay_record).name} --gate-manifest {Path(gate_manifest).name}")
    t = time.monotonic()
    res = sft_rung_remote.remote(a["model"], tag, a["epochs"], a["seed"], a["warmup"], work_commit, command, a["lr"],
                                 a["ga"], a["scheduler"], {JUDGE_DATA: combined_sha}, a["extra"], JUDGE_PILOT_EPOCH,
                                 kernels, remote_revision, base_pin, True)  # True: keep_merged, the pilot is served
    res.update(local_wall_s=round(time.monotonic() - t, 1), label=label, keep_candidate=True, parent=parent,
               local_argv=[x if not x.startswith(("/", "~")) else Path(x).name for x in sys.argv],
               judge_sft_yaml={"path": JUDGE_SFT_YAML, "sha256": _sha(str(ypath)), "args": yaml_args},
               trained_args=a, base_pin=({k: base_pin[k] for k in ("parent", "weights", "dir_sha256", "record")}
                                         if base_pin else None),
               runtime_lock={"path": RUNTIME_LOCK, "sha256": _sha(str(WORK / RUNTIME_LOCK)), "kernels": kernels},
               gate_manifest={"name": Path(gate_manifest).name, "sha256": _sha(gate_manifest), "pass": gate["gate"]["pass"],
                              "kind": gate["gate"]["kind"], "version": gate["gate"]["version"],
                              "combined_sha256": gate["combined_sha256"]},
               data={"judge_rows_sha256": judge_sha, "replay_rows_sha256": replay_sha, "combined_sha256": combined_sha,
                     "order": combined.get("order"), "schema_sha256": sha256_file(jr.SCHEMA),
                     "replay_record": {"name": Path(replay_record).name, "sha256": _sha(replay_record)}})
    d = Path(out or f"results/bakeoff/{a['model'].replace('/', '-')}/{label}")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"sft_rung__{tag}.sft.log").write_text(res.pop("sft_log_tail", ""))
    (d / f"sft_rung__{tag}.json").write_text(json.dumps(res, indent=2, default=str))
    print("RUNG " + json.dumps({k: res.get(k) for k in ("tag", "label", "error", "sft_rc", "wall_s", "split",
                                                         "epoch_adapters", "epoch_adapter_sha256", "merged_epoch",
                                                         "kernel_versions", "train_ranks", "gpus_allocated",
                                                         "base_revision", "merged")}, default=str)[:4000])


# --- Rung 4: the b-min dose LoRA SFT (lead 12-02, modelled on RUNG3-LAUNCH). Its values come from team F's
# recipe/qwen3.8-27b/r4_sft.yaml (332b885: judge_sft.yaml with lr 2e-5, warmup 2, 2 epochs, an adapter every 10 updates),
# whose committed blob must be R4_SFT_YAML_SHA. It trains on ONE file, recipe/r4dose.py build's messages.jsonl, refused
# unless its sha256 is the launch's --r4-sha and r4dose.json's built sha, and r4dose.json's gate is the all-zeros gate
# r4dose writes (r4dose refuses to write a gate with a conflict; team F's field checks are re-read here all the same).
# It trains stock P at the yaml's pinned revision and keeps update 10 and the final adapter; nothing is merged here.
R4_SFT_YAML = "recipe/qwen3.8-27b/r4_sft.yaml"
R4_SFT_YAML_SHA = "d8c8d40a1bff794edadc3ae7cb037da7d2797ede4feb90aa7c06dba4f9d49aea"  # team F c205c23: dataset = the shipped r4-dose rows (lead 12-02)
R4_KEEP_STEP = 10  # lead: update 10 and the final adapter are kept
# K11 (Peer; lead 12-03): r4_dose_problems reads some of r4dose.json's fields, so a record missing others passed. The
# --dose file must be this committed record, byte for byte; a named retry's dose gets its own pin and freeze line.
R4_DOSE = "recipe/qwen3.8-27b/data/r4-dose/r4dose.json"
R4_DOSE_SHA = "673313c005ab44c37f035c9293598bacb947c47078569cc2f7c5f35c7709d0ac"  # team F c205c23's blob
R4_DATA = "messages.jsonl"
# BT-GATE (lead 09:47Z, 09:58Z): rung 4's sibling on bmin-self-gated script rows, chosen by --label rung4-gate. Same
# yaml (R4_SFT_YAML at R4_SFT_YAML_SHA: seed, LR, epochs, warmup, LoRA r/alpha/targets, save steps), same replay rows
# (r4dose checks them), same kept update; only the script rows differ. Its dose is its own committed record, pinned
# after the GPU re-verify and the CPU build (K11: a named retry's dose gets its own pin and freeze line). While the pin
# is unset the label refuses before any upload.
GATE_LABEL = "rung4-gate"
GATE_DOSE = "recipe/qwen3.8-27b/data/gate-dose/r4dose.json"
GATE_DOSE_SHA: str | None = "a0db7922a580eb05582b8e2b98a026ebfe761b2125e261b8cc3d17b8d6347c8b"  # set from the real build's r4dose.json, never from a projection
# PROPOSED (BA4 rebuild, review 1810a): SFT-DOSE3's own label. DOSE3 trained 3 epochs at lr 3e-5 on the 383 rows built from
# the gate dose (its r4dose.json carries the gate dose's sha256 in ``contains``); the Modal run (work commit d981ec17)
# also took a --panel eval file that this lineage's bake_r4_sft has no flag for, and no panel is read or required here:
# the fit-only path trains and keeps update 10 and the final adapter, as the bake record's own ``kept`` shows (final 51).
# The dose is pinned by the sha256 its bake record names (r4dose.sha256), not re-derived from the re-verify receipt, which is
# not shipped; that receipt is a comparison value (ba4.COMPARISON) and ``gate_receipt_problems`` is not run for this label.
DOSE3_LABEL = "rung4-gate-dose3"
DOSE3_DOSE = "recipe/qwen3.8-27b/data/dose3/r4dose.json"
DOSE3_DOSE_SHA: str | None = "98e8ad56fcc961666106b276350d35d895c28760a8afbe37320b10060ddac47e"  # the bake record's r4dose.sha256
DOSE3_PROFILES = {DOSE3_LABEL: {"num_train_epochs": 3, "learning_rate": 3.0e-5}}  # the record's r4_sft_yaml.profile.override
DOSE_SOURCES = {R4_DOSE: ("bmin-self", None), GATE_DOSE: ("bmin-self-gated",),
                DOSE3_DOSE: ("bmin-self-gated",)}  # targets.source each dose must carry
# GATE-COHORT-RULE (8a771489, lead 12-05): the gate dose trains under exactly two profiles. A is the pinned yaml as is;
# E3 is the same yaml, rows, dose and receipt with one named override, num_train_epochs 2 -> 3 (the cosine schedule is
# the trainer's over all three epochs: 27 updates on 33 packs), its own label, tag and outputs, from stock P. Any other
# rung4-gate* label refuses.
GATE_E3_LABEL = "rung4-gate-e3"
GATE_PROFILES = {GATE_LABEL: {}, GATE_E3_LABEL: {"num_train_epochs": 3}}


def dose_pin(label: str) -> tuple[str, str | None, str, tuple]:
    """(committed path, sha256 pin, the pin's name, the targets sources it admits) of the dose ``label`` trains. Both
    gate profiles train the one gate dose (one re-verify receipt, bound by its hash in that dose)."""
    if label in GATE_PROFILES:
        return GATE_DOSE, GATE_DOSE_SHA, "GATE_DOSE_SHA", DOSE_SOURCES[GATE_DOSE]
    if label in DOSE3_PROFILES:
        return DOSE3_DOSE, DOSE3_DOSE_SHA, "DOSE3_DOSE_SHA", DOSE_SOURCES[DOSE3_DOSE]
    if label.startswith(GATE_LABEL):
        raise SystemExit(f"--label {label}: the gate dose trains under exactly {sorted(GATE_PROFILES)}")
    return R4_DOSE, R4_DOSE_SHA, "R4_DOSE_SHA", DOSE_SOURCES[R4_DOSE]


def profile_cfg(label: str, cfg: dict) -> tuple[dict, dict | None]:
    """(the config ``label`` trains, its recorded profile or None): the pinned yaml's values with the profile's named
    override, which must change exactly the keys it names and only to new values."""
    over = GATE_PROFILES.get(label) or DOSE3_PROFILES.get(label) or {}
    if not over:
        return cfg, None
    if any(k not in cfg or cfg[k] == v for k, v in over.items()):
        raise SystemExit(f"--label {label}: the override {over} must change keys the pinned yaml sets")
    return {**cfg, **over}, {"label": label, "override": dict(over)}


def gate_receipt_problems(dose: dict) -> list[str]:
    """BT-GATE (Peer 1105a, open item (b); 5b, Peer 1220a and 1320a): a gate dose trains only from the re-verify
    job's own non-dry output. The dose's ``targets.gate`` must name a non-dry receipt (recipe/r4dose.py
    reverify_check), not a projection, and the committed receipt blob must still hash to it. The receipt's own
    contents are then read: job gate-reverify, typed ``dry: false``, failure "", every shard listed with the int rc 0,
    no redaction refused, P serving; its input (committed, by sha256, gated from the dose's base), draws, shard count
    and gated-verify.jsonl digest equal the dose's; and the targets r4dose reconciled with that job (targets.gate
    .reconciled) are the dose's targets_sha256. Peer 1405a: the shard list is a complete partition 0..N-1 of the
    dose's N (``shard_topology_problems``), and the job's attempt file and the receipt's manifest are re-hashed from
    git objects at launch against the receipt, the dose and its reconciliation, the manifest also against the
    verifier's registered one (``committed_evidence_problems``). Its ``gate_ledger`` must account for every original
    base target."""
    gate = (dose.get("targets") or {}).get("gate") or {}
    rv = gate.get("reverify") if isinstance(gate.get("reverify"), dict) else None
    out = []
    if gate.get("projection") is not False or rv is None or rv.get("dry") is not False:
        return ["the gate dose has no non-dry re-verify receipt (a projection or a dry run never trains)"]
    blob = _head_blob(rv.get("receipt") or "")
    if not blob or hashlib.sha256(blob).hexdigest() != rv.get("receipt_sha256"):
        out.append(f"the re-verify receipt {rv.get('receipt')} is not committed as its sha256")
    else:
        out += receipt_content_problems(blob, rv, gate, dose.get("targets") or {})
    led = dose.get("gate_ledger") or {}
    tot = led.get("totals") or {}
    if not tot or tot.get("before") != (gate.get("base") or {}).get("targets") or led.get("reverify") != rv:
        out.append("the gate ledger does not account for the base targets through this receipt")
    return out


def receipt_content_problems(blob: bytes, rv: dict, gate: dict, targets: dict) -> list[str]:
    """5b: what the committed receipt itself says, against the dose that names it (gate_receipt_problems)."""
    try:
        rec = json.loads(blob)
    except ValueError:
        return ["the committed re-verify receipt is not JSON"]
    if not isinstance(rec, dict):
        return ["the committed re-verify receipt is not a record"]
    out = []
    if rec.get("job") != "gate-reverify":
        out.append(f"the receipt is a {rec.get('job')!r} record, not 'gate-reverify'")
    if rec.get("dry") is not False:
        out.append(f"the receipt itself says dry {rec.get('dry')!r}: only a non-dry re-verify trains")
    if rec.get("failure") != "":
        out.append(f"the receipt itself records failure {str(rec.get('failure'))[:200]!r}")
    shards, rc = rec.get("shards"), rec.get("verify_rc")
    if not (isinstance(shards, list) and shards and isinstance(rc, dict) and sorted(rc) == sorted(shards)
            and all(type(v) is int and v == 0 for v in rc.values())):
        out.append(f"the receipt's shards {shards!r} did not all return the int rc 0: {rc!r}")
    out += shard_topology_problems(shards, rv.get("shards"))
    if rec.get("redaction_refused") != []:
        out.append(f"the receipt refused a redaction: {rec.get('redaction_refused')!r}")
    if (rec.get("serving") or {}).get("weights") != targets.get("parent"):
        out.append(f"the receipt served {(rec.get('serving') or {}).get('weights')!r}, not the dose's parent "
                   f"{targets.get('parent')!r}")
    inp = rec.get("input") or {}
    if inp.get("sha256") != rv.get("input_sha256") or inp.get("draws") != rv.get("draws") or \
            not isinstance(inp.get("draws"), int):
        out.append("the receipt's input (sha256, draws) is not the dose's")
    else:
        raw = _head_blob(inp.get("path") or "")
        base = gate.get("base") or {}
        try:
            got = json.loads(raw).get("base") if raw and hashlib.sha256(raw).hexdigest() == inp["sha256"] else None
        except ValueError:
            got = None
        if got != {"selection_sha256": base.get("selection_sha256"), "targets_sha256": base.get("targets_sha256")}:
            out.append(f"the receipt's input {inp.get('path')} is not committed as its sha256 or not gated from the "
                       "dose's base")
    attempts = (rec.get("files_sha256") or {}).get("gated-verify.jsonl")
    if not attempts or attempts != rv.get("gated_verify_sha256"):
        out.append("the receipt's gated-verify.jsonl is not the dose's attempts (sha256)")
    out += committed_evidence_problems(rec, rv, gate)
    if not isinstance(shards, list) or rv.get("shards") != len(shards):
        out.append("the receipt's shard count is not the dose's")
    rc_ = gate.get("reconciled") or {}
    want = targets.get("targets_sha256")
    if not want or rv.get("targets_sha256") != want or rc_.get("targets_sha256") != want or \
            rc_.get("attempts_sha256") != attempts or rc_.get("input_sha256") != inp.get("sha256"):
        out.append("the dose's targets were not reconciled with this receipt's job (targets, attempts, input sha256)")
    return out


REVERIFY_MANIFEST = "results/r4harvest/harvest-manifest.json"  # gate_modal.MANIFEST: the verifier's registered manifest
REVERIFY_MANIFEST_SHA = "f6e2cda77a18c12e03d02ec5462a35675980418961306ac63fb9faa6b194b887"  # gate_modal.MANIFEST_SHA (test)
SHARD_RE = re.compile(r"(0|[1-9][0-9]*)/([1-9][0-9]*)")


def shard_topology_problems(shards, dose_count) -> list[str]:
    """Peer 1405a hole 3: the receipt's shard list is a complete partition. Every entry is ``i/N`` with one common
    positive N, the indices are exactly 0..N-1 each once, and N is both the list's length and the dose's shard count
    (a success list of 0/3 and 1/3 omits the partition that owns its draws)."""
    if not isinstance(shards, list) or not shards:
        return ["the receipt lists no shards"]
    parsed = [SHARD_RE.fullmatch(x) if isinstance(x, str) else None for x in shards]
    if not all(parsed):
        return [f"the receipt's shards {shards!r} are not all i/N"]
    ns = {int(m.group(2)) for m in parsed}
    idx = sorted(int(m.group(1)) for m in parsed)
    n = next(iter(ns)) if len(ns) == 1 else None
    if n is None or idx != list(range(n)) or len(shards) != n or type(dose_count) is not int or dose_count != n:
        return [f"the receipt's shards {shards!r} are not exactly one entry for each index 0..N-1 of one N equal to the "
                f"dose's shard count {dose_count!r}"]
    return []


def _work_bytes(rel: str) -> bytes | None:
    """``rel``'s working-copy bytes under WORK (None if it is not a file there)."""
    path = WORK / rel
    return path.read_bytes() if rel and path.is_file() else None


def committed_evidence_problems(rec: dict, rv: dict, gate: dict) -> list[str]:
    """Peer 1405a holes 1 and 2: the bake re-derives the evidence from committed bytes at launch, never from what the
    dose recorded earlier. The job's attempt file is the gated-verify.jsonl beside the receipt (gate_modal writes both
    into the job's own directory; no path the dose names is trusted). It is read from git objects at HEAD, its working
    copy must be those bytes, and their sha256 must be the receipt's gated-verify.jsonl digest, the dose's and its
    reconciliation's attempts_sha256. The receipt's manifest is the verifier's registered one (path and sha256), its
    committed blob hashes to that, and the reconciliation was run on it."""
    out = []
    rc_ = gate.get("reconciled") if isinstance(gate.get("reconciled"), dict) else {}
    want = (rec.get("files_sha256") or {}).get("gated-verify.jsonl")
    att_rel = (Path(rv.get("receipt") or "").parent / "gated-verify.jsonl").as_posix() if rv.get("receipt") else ""
    blob = _head_blob(att_rel) if att_rel else b""
    got = hashlib.sha256(blob).hexdigest() if blob else None
    if not blob or _work_bytes(att_rel) != blob:
        out.append(f"the job's attempt file {att_rel or '<none>'} beside the receipt is not committed as its working copy")
    elif not (got == want == rv.get("gated_verify_sha256") == rc_.get("attempts_sha256")):
        out.append(f"the job's committed attempt file {att_rel} hashes to {got}, not the receipt's {want}, the dose's "
                   f"{rv.get('gated_verify_sha256')} and the reconciliation's {rc_.get('attempts_sha256')}")
    man = rec.get("manifest") if isinstance(rec.get("manifest"), dict) else {}
    mblob = _head_blob(man.get("path") or "") if man.get("path") == REVERIFY_MANIFEST else b""
    if (man.get("path"), man.get("sha256")) != (REVERIFY_MANIFEST, REVERIFY_MANIFEST_SHA) or not mblob or \
            hashlib.sha256(mblob).hexdigest() != REVERIFY_MANIFEST_SHA or rc_.get("manifest_sha256") != REVERIFY_MANIFEST_SHA:
        out.append(f"the receipt's manifest {man.get('path')!r} {str(man.get('sha256'))[:12]} is not the registered "
                   f"{REVERIFY_MANIFEST} {REVERIFY_MANIFEST_SHA[:12]} the reconciliation used "
                   f"({str(rc_.get('manifest_sha256'))[:12]})")
    return out


def _zero(v) -> bool:
    return type(v) is int and v == 0


def r4_dose_problems(dose: dict, rows_sha: str, yaml_sha: str, parent: str) -> list[str]:
    """Every way r4dose.json is not the gate for exactly these rows: team F's five field checks (gate kind and version,
    the gate's built sha and conflicts, training_conflicts on the built file and every input, r4bank_guard conflicts on
    every input, targets.verdict COMPLETE), the top-level built sha equal to the gate's, the yaml it was dosed for, and
    the parent its targets came from. Counts must be the int 0 (not False, not 0.0); a missing field is a problem."""
    out = []
    gate = dose.get("gate") if isinstance(dose.get("gate"), dict) else {}
    if not gate:
        out.append("no gate")
    if gate.get("kind") != "r4dose" or type(gate.get("version")) is not int or gate.get("version") != 1:
        out.append(f"gate kind/version {gate.get('kind')!r}/{gate.get('version')!r}, not 'r4dose'/1")
    built = gate.get("built") or {}
    if built.get("sha256") != rows_sha:
        out.append(f"gate.built.sha256 {built.get('sha256')} is not the rows' {rows_sha}")
    if not _zero(built.get("conflicts")):
        out.append(f"gate.built.conflicts {built.get('conflicts')!r}")
    tc = gate.get("training_conflicts") or {}
    if not _zero(tc.get("built")):
        out.append(f"gate.training_conflicts.built {tc.get('built')!r}")
    tci = tc.get("inputs")
    if not isinstance(tci, dict) or not tci or not all(_zero(v) for v in tci.values()):
        out.append(f"gate.training_conflicts.inputs {tci!r}")
    gi = (gate.get("r4bank_guard") or {}).get("inputs")
    if not isinstance(gi, dict) or not gi or not all(isinstance(v, dict) and _zero(v.get("conflicts")) for v in gi.values()):
        out.append(f"gate.r4bank_guard.inputs conflicts {gi!r}"[:300])
    targets = dose.get("targets") if isinstance(dose.get("targets"), dict) else {}
    if targets.get("verdict") != "COMPLETE":
        out.append(f"targets.verdict {targets.get('verdict')!r}, not 'COMPLETE'")
    if (dose.get("built") or {}).get("sha256") != rows_sha:
        out.append(f"built.sha256 {(dose.get('built') or {}).get('sha256')} is not the rows' {rows_sha}")
    if dose.get("config_sha256") != yaml_sha:
        out.append(f"config_sha256 {dose.get('config_sha256')} is not the pinned r4_sft.yaml {yaml_sha}")
    if targets.get("parent") != parent:
        out.append(f"targets.parent {targets.get('parent')!r} is not {parent!r}")
    return out


def r5bank_rows_problems(rows_path: str) -> list[str]:
    """R5BANK's training guard (halo_env.r5bank_guard, lead 12-03 after R5GUARD-WIRE) on the rows file the launch
    trains: a seed of blocks 440 to 443 or their unseen pools, r4bank's rule, or judged text shared with a bank world at
    the gate's rule. A bank that cannot be read as committed, or a guard that cannot be imported
    (:func:`_r5bank_guard_module`), is a problem too (fail-closed). Empty when clean."""
    try:
        guard = _r5bank_guard_module().Guard()
    except SystemExit as e:
        return [str(e)]
    rows = [json.loads(line) for line in Path(rows_path).read_bytes().decode("utf-8").split("\n") if line.strip()]
    return guard.conflicts(rows, Path(rows_path)) + fence_problems(rows, Path(rows_path))


def fence_problems(rows: list, path: Path | None = None) -> list[str]:
    """The FRESH-BLOCK training fence (halo_env.train_fence, lead 12-05): a row on fenced training block 8, its unseen
    pools or a ``<family>/<block-8 seed>`` id. Imported like the R5BANK guard; an import failure is a problem
    (fail-closed). Empty when clean."""
    _r5bank_guard_module()  # puts this tree's halo_env first on the path, or refuses
    import importlib

    try:
        fence = importlib.import_module("halo_env.train_fence")
    except Exception as e:  # noqa: BLE001 - any import failure fails closed
        return [f"training fence: halo_env.train_fence cannot be imported ({type(e).__name__})"]
    return fence.conflicts(rows, path)


def _dirty(paths: list[str]) -> str:
    return subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=WORK, capture_output=True,
                          text=True).stdout.strip()


@app.function(image=bake_image, gpu=f"{GPU}:{SFT_RANKS}", volumes={CACHE: volume}, single_use_containers=True,
              timeout=180 * 60, ephemeral_disk=EPHEMERAL_DISK_MIB)
def sft_r4_remote(model: str, tag: str, epochs: int, seed: int, warmup: int, work_commit: str, command: str,
                  lr: float, ga: int, scheduler: str, rows_sha: str, extra: dict, save_steps: int, keep_step: int,
                  kernels: dict, base_revision: str) -> dict:
    """Rung 4's LoRA SFT on bake/<tag>/data/messages.jsonl, on SFT_RANKS ranks of an SFT_RANKS-GPU allocation (no merge,
    so no third GPU). Refuses before training unless the file on the volume has ``rows_sha`` and the training
    container's kernels are ``kernels``. Records every checkpoint's adapter_model.safetensors and adapter_config.json
    sha256, and keeps ``update_<keep_step>`` (checkpoint-<keep_step>) and ``final`` (the highest step); a run without
    both, or without their safetensors, is an error."""
    run = Path(f"{CACHE}/bake/{tag}")
    data = run / "data" / R4_DATA
    res: dict = {"tag": tag, "model": model, "gpu": f"{GPU}:{SFT_RANKS}", "gpus_allocated": SFT_RANKS,
                 "train_ranks": SFT_RANKS, "base_revision": base_revision, "image_id": os.environ.get("MODAL_IMAGE_ID"),
                 "work_commit": work_commit, "command": command, "pin_sha256": PIN_SHA, "seed": seed,
                 "train_args": {"lr": lr, "ga": ga, "scheduler": scheduler, "extra": extra, "epochs": epochs,
                                "warmup": warmup, "save_steps": save_steps},
                 "rows_sha256": _sha(str(data)) if data.is_file() else None, "wall_s": {}}
    if res["rows_sha256"] != rows_sha:
        res["error"] = f"rows sha256 on the volume {res['rows_sha256']} is not the pinned {rows_sha}"
        return res
    t0 = time.monotonic()
    base_env = {**os.environ}
    try:
        res["kernel_pins"] = dict(kernels or {})
        res["kernel_versions"] = _installed_kernels(list(kernels or {}), base_env)
        bad = kernel_problems(kernels or {}, res["kernel_versions"])
        if not kernels or bad:
            res["error"] = f"kernel versions: {bad or 'no kernels pinned'}"
            return res
        test_size = sft_config(model, run, data, 0, epochs=epochs, save_steps=save_steps)["test_size"]
        p = subprocess.run(["python", "-c", SPLIT_IDS_LIST, json.dumps([str(data)]), str(test_size), str(seed)],
                           cwd="/workspace", capture_output=True, text=True, env=base_env, timeout=600)
        line = next((x for x in p.stdout.splitlines() if x.startswith("SPLIT ")), None)
        res["split"] = json.loads(line[6:]) if line else {"error": (p.stdout + p.stderr)[-2000:]}
        if not line:
            res["error"] = "the rows don't load under Halo's loader (see split.error)"
            return res
        sft = _run_sft(model, run, data, 0, {**base_env, **NCCL_ENV}, epochs=epochs, seed=seed, warmup=warmup,
                       timeout_min=150, lr=lr, ga=ga, scheduler=scheduler, extra=extra, save_steps=save_steps)
        res["wall_s"]["sft"] = sft.pop("sft_s")
        res.update(sft)
        volume.commit()
        if res["sft_rc"] != 0:
            res["error"] = "SFT failed (see sft_log_tail)"
            return res
        ckpts = sorted((run / "sft").glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[-1]))
        res["adapters"] = {f"bake/{tag}/sft/{c.name}": {f: _sha(str(c / f)) for f in
                                                        ("adapter_model.safetensors", "adapter_config.json")
                                                        if (c / f).is_file()} for c in ckpts}
        by_step = {int(c.name.split("-")[-1]): f"bake/{tag}/sft/{c.name}" for c in ckpts}
        if keep_step not in by_step:
            res["error"] = f"no checkpoint-{keep_step} (update {keep_step}); found {sorted(by_step)}"
            return res
        res["final_step"] = max(by_step)
        res["kept"] = {f"update_{keep_step}": by_step[keep_step], "final": by_step[res["final_step"]]}
        res["kept_sha256"] = {k: res["adapters"][v].get("adapter_model.safetensors") for k, v in res["kept"].items()}
        unhashed = [k for k, v in res["kept_sha256"].items() if not v]
        if unhashed:
            res["error"] = f"kept adapter without adapter_model.safetensors (no sha256): {unhashed}"
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
    finally:
        res["wall_s"]["total"] = round(time.monotonic() - t0, 1)
        volume.commit()
    return res


@app.local_entrypoint()
def bake_r4_sft(r4_rows: str = "", r4_sha: str = "", dose: str = "", label: str = "rung4-dose", out: str = "") -> None:
    """Rung 4's b-min dose LoRA SFT from r4_sft.yaml's model (P, the stock base, at its pinned revision) on r4dose's
    messages.jsonl. Refuses before any upload or GPU unless: --r4-rows has the full sha256 --r4-sha; --dose (r4dose.json)
    passes r4_dose_problems for it, the pinned yaml and the parent, and is the committed R4_DOSE blob whose sha256 is
    R4_DOSE_SHA, byte for byte; the rows pass r5bank_rows_problems (R5BANK's guard, fail-closed); the committed r4_sft.yaml blob is R4_SFT_YAML_SHA and
    the working file is that blob; the yaml agrees with the SFT builder; its model and revision are inputs.json's; the
    tree is clean (modal_launch, halo_env, recipe); runtime_lock holds the kernels. Keeps update 10 and the final
    adapter, each with its sha256, and writes the record and log under results/."""
    import sys

    import yaml

    if not re.fullmatch(r"rung4(-[a-z0-9]+)*", label):
        raise SystemExit("--label rung4[-name]")
    pinned_rows(r4_rows, r4_sha, "r4")
    if not dose or not Path(dose).is_file():
        raise SystemExit("--dose: recipe/r4dose.py build's r4dose.json for these rows")
    dose_bytes = Path(dose).read_bytes()
    blob = subprocess.run(["git", "show", f"HEAD:{R4_SFT_YAML}"], cwd=WORK, capture_output=True).stdout
    blob_sha = hashlib.sha256(blob).hexdigest()
    if blob_sha != R4_SFT_YAML_SHA:
        raise SystemExit(f"committed {R4_SFT_YAML} sha256 {blob_sha} is not the pin {R4_SFT_YAML_SHA}")
    if (WORK / R4_SFT_YAML).read_bytes() != blob:
        raise SystemExit(f"the working {R4_SFT_YAML} is not the committed blob")
    pin_path, pin_sha, pin_name, sources = dose_pin(label)
    if pin_sha is None:
        raise SystemExit(f"--label {label}: {pin_name} is unset (pinned from the real re-verify and build, not before)")
    dose_sha = hashlib.sha256(dose_bytes).hexdigest()
    if dose_sha != pin_sha:
        raise SystemExit(f"--dose sha256 {dose_sha} is not {pin_name} {pin_sha}")
    if dose_bytes != _head_blob(pin_path):  # with the line above, the committed blob is the pin too
        raise SystemExit(f"--dose is not the committed {pin_path} blob")
    source = (json.loads(dose_bytes).get("targets") or {}).get("source")
    if source not in sources:
        raise SystemExit(f"--label {label} trains targets of source {sources}; the dose's are {source!r} (no mixing)")
    if label in GATE_PROFILES:
        receipt = gate_receipt_problems(json.loads(dose_bytes))
        if receipt:
            raise SystemExit(f"the gate dose is refused: {receipt}")
    pinned_cfg = yaml.safe_load(blob)
    cfg, profile = profile_cfg(label, pinned_cfg)
    a = judge_sft_args(cfg)
    inputs = json.loads((WORK / JUDGE_INPUTS).read_text())
    base_revision = inputs.get("model_revision")
    if not (isinstance(base_revision, str) and re.fullmatch(r"[0-9a-f]{40}", base_revision)) or \
            (a["model"], a["extra"].get("model_revision")) != (inputs.get("model"), base_revision):
        raise SystemExit(f"{R4_SFT_YAML} trains {a['model']}@{a['extra'].get('model_revision')}; inputs.json pins "
                         f"{inputs.get('model')}@{base_revision} (stock P: model and revision must agree)")
    problems = r4_dose_problems(json.loads(dose_bytes), r4_sha, R4_SFT_YAML_SHA, f"{a['model']}@{base_revision}")
    if problems:
        raise SystemExit(f"r4dose.json is refused: {problems}")
    r5 = r5bank_rows_problems(r4_rows)
    if r5:
        raise SystemExit(f"--r4-rows is refused by the R5BANK guard ({len(r5)}): {r5[:5]}")
    work_commit = _clean_commit()
    dirty = _dirty(["recipe"])
    if dirty:
        raise SystemExit(f"run from a clean tree (the recipe is read); dirty:\n{dirty}")
    drift = judge_sft_drift(pinned_cfg) + judge_sft_drift(cfg)
    if drift:
        raise SystemExit(f"{R4_SFT_YAML} and the SFT builder disagree: {drift}")
    if a.get("save_steps") != R4_KEEP_STEP:
        raise SystemExit(f"{R4_SFT_YAML} saves every {a.get('save_steps')!r} updates; the kept update is {R4_KEEP_STEP}")
    kernels, bad = judge_kernel_pins(json.loads((WORK / RUNTIME_LOCK).read_text()))
    if bad:
        raise SystemExit(f"kernel pins: {bad}")
    tag = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + f"-{label}-" + a["model"].split("/")[-1]
    print(f"tag {tag} work commit {work_commit} yaml sha256 {blob_sha} rows {r4_sha}", flush=True)
    with volume.batch_upload() as b:
        b.put_file(str(r4_rows), f"/bake/{tag}/data/{R4_DATA}")
    command = (f"modal run modal_launch/bake_train.py::bake_r4_sft --r4-sha {r4_sha} --label {label} "
               f"--r4-rows <rows> --dose {Path(dose).name}")
    t = time.monotonic()
    res = sft_r4_remote.remote(model=a["model"], tag=tag, epochs=a["epochs"], seed=a["seed"], warmup=a["warmup"],
                               work_commit=work_commit, command=command, lr=a["lr"], ga=a["ga"],
                               scheduler=a["scheduler"], rows_sha=r4_sha, extra=a["extra"], save_steps=a["save_steps"],
                               keep_step=R4_KEEP_STEP, kernels=kernels, base_revision=base_revision)
    res.update(local_wall_s=round(time.monotonic() - t, 1), label=label, rows_sha256=r4_sha,
               local_argv=[x if not x.startswith(("/", "~")) else Path(x).name for x in sys.argv],
               r4_sft_yaml={"path": R4_SFT_YAML, "sha256": blob_sha, "args": a, **({"profile": profile} if profile else {})},
               runtime_lock={"path": RUNTIME_LOCK, "sha256": _sha(str(WORK / RUNTIME_LOCK)), "kernels": kernels},
               r4dose={"name": Path(dose).name, "sha256": hashlib.sha256(dose_bytes).hexdigest(),
                       "gate": json.loads(dose_bytes).get("gate")})
    d = Path(out or f"results/bakeoff/{a['model'].replace('/', '-')}/{label}")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"sft_r4__{tag}.sft.log").write_text(res.pop("sft_log_tail", ""))
    (d / f"sft_r4__{tag}.json").write_text(json.dumps(res, indent=2, default=str))
    print("RUNG4 " + json.dumps({k: res.get(k) for k in ("tag", "label", "error", "sft_rc", "wall_s", "split", "kept",
                                                          "kept_sha256", "final_step", "kernel_versions",
                                                          "gpus_allocated", "base_revision")}, default=str)[:4000])
    if res.get("error"):
        raise SystemExit(f"bake_r4_sft: {res['error'][:2000]}")


# --- CW smoke (lead 12-03, authorized separately; pinned, not run): the two pieces of CW-as-parent no unit test reaches,
# Halo SFT from a local-dir base and the streaming merge onto it (original_adapter_config/ included). One epoch on the
# first --n-rows rows of a pinned rows file, from CW, merged and gated against CW, hashed in the container and
# discarded. The Modal timeout is the compute cap: H100:SFT_GPUS for --timeout-min minutes at most.
CW_SMOKE_LABEL = "rung0-cw-smoke"  # rung0: a pipeline test, never a KEEP candidate
CW_SMOKE_MAX_MIN = 30
# The default timeout, from measured parts plus 30% (lead 12-03): each part the slowest measured instance of the same
# work on H100:3 bake-image calls. Model loading is inside sft_one_update; the vLLM slot's 230.6 s start (REFQ-CW) is
# a serving load, not this function's container start.
CW_SMOKE_PARTS_S = {
    "container_start": 16.7,  # local_wall_s - wall_s.total: rung-3 judge SFT c6e141a 16.7, rung-4 SFT 13.7, a308b59 9.0
    "parent_hash": 73.5,      # one 27B merged dir hashed: c6e141a wall_s.hash 73.5, a308b59 48.8
    "sft_one_update": 130.6,  # c6e141a: sft 383.5 - train_runtime 261.1 (load, data, save) + 261.1 / 32 steps
    "chain": 587.2,           # c6e141a 587.2 (weights 272.7); a308b59 352.7 (weights 75.5), the same 256 targets
    "merged_hash": 73.5,      # as parent_hash (the discarded merge is hashed in place)
}
CW_SMOKE_MARGIN = 1.3
CW_SMOKE_TIMEOUT_MIN = -(-int(sum(CW_SMOKE_PARTS_S.values()) * CW_SMOKE_MARGIN) // 60)  # ceil: 881.5 s x 1.3 -> 20


def _timeout_errors() -> tuple:
    """The Modal exception a remote call raises when its function timeout ends it (none under a test stub)."""
    exc = getattr(getattr(modal, "exception", None), "FunctionTimeoutError", None)
    return (exc,) if isinstance(exc, type) else ()


def _error_head(e: BaseException) -> str:
    """The exception's type and the first line of its text, at most 200 characters: a longer dump could carry a URL or
    an environment (lead 12-03, B's note on 4be8200)."""
    return f"{type(e).__name__}: {(str(e).splitlines() or [''])[0]}"[:200]


@app.local_entrypoint()
def cw_smoke(smoke_rows: str = "", smoke_sha: str = "", n_rows: int = 16, timeout_min: int = CW_SMOKE_TIMEOUT_MIN,
             out: str = "") -> None:
    """Refuses before any upload or GPU unless: --smoke-rows has the full sha256 --smoke-sha and at least --n-rows
    rows (2..64); --timeout-min is 1..CW_SMOKE_MAX_MIN; inputs.json pins the model and revision CW's record merged onto;
    parent_pin("cw") holds; the tree is clean (modal_launch, halo_env, recipe); runtime_lock holds the kernels. Then
    sft_rung_remote (1 epoch, warmup 0, base_pin CW, keep_merged False) under a Modal timeout of --timeout-min; a
    timeout, or any other exception from the remote, is INCOMPLETE with the record still written. Writes the record
    (cw_smoke_problems as smoke_problems) and exits non-zero unless it passes. Default --timeout-min: CW_SMOKE_PARTS_S."""
    import io
    import sys

    pinned_rows(smoke_rows, smoke_sha, "smoke")
    if not 2 <= n_rows <= 64:
        raise SystemExit(f"--n-rows {n_rows}: 2..64 (one epoch is about one update at SFT_GA {SFT_GA} x {SFT_RANKS} ranks)")
    if not 1 <= timeout_min <= CW_SMOKE_MAX_MIN:
        raise SystemExit(f"--timeout-min {timeout_min}: 1..{CW_SMOKE_MAX_MIN} (the cap, H100:{SFT_GPUS})")
    lines = Path(smoke_rows).read_bytes().splitlines(keepends=True)
    if len(lines) < n_rows:
        raise SystemExit(f"--smoke-rows has {len(lines)} rows, fewer than --n-rows {n_rows}")
    head = b"".join(lines[:n_rows])
    inputs = json.loads((WORK / JUDGE_INPUTS).read_text())
    model, base_revision = inputs.get("model"), inputs.get("model_revision")
    pin = parent_pin("cw", model, base_revision)
    work_commit = _clean_commit()
    dirty = _dirty(["recipe"])
    if dirty:
        raise SystemExit(f"run from a clean tree (the recipe is read); dirty:\n{dirty}")
    kernels, bad = judge_kernel_pins(json.loads((WORK / RUNTIME_LOCK).read_text()))
    if bad:
        raise SystemExit(f"kernel pins: {bad}")
    tag = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + f"-{CW_SMOKE_LABEL}-" + model.split("/")[-1]
    head_sha = hashlib.sha256(head).hexdigest()
    print(f"tag {tag} work commit {work_commit} parent {pin['weights']} rows {smoke_sha}[:{n_rows}] = {head_sha} "
          f"cap {timeout_min} min on H100:{SFT_GPUS}", flush=True)
    with volume.batch_upload() as b:
        b.put_file(io.BytesIO(head), f"/bake/{tag}/data/messages.jsonl")
    command = (f"modal run modal_launch/bake_train.py::cw_smoke --smoke-sha {smoke_sha} --n-rows {n_rows} "
               f"--timeout-min {timeout_min} --smoke-rows <rows>")
    t = time.monotonic()
    try:
        res = sft_rung_remote.with_options(timeout=timeout_min * 60).remote(
            model, tag, 1, 42, 0, work_commit, command, kernels=kernels, base_pin=pin, keep_merged=False)
    except _timeout_errors() as e:
        res = {"tag": tag, "error": f"INCOMPLETE: the {timeout_min} min cap ended the remote ({_error_head(e)})"}
        problems = ["INCOMPLETE: timeout"]
    except Exception as e:  # any other remote failure still writes the record (B 12-03)
        res = {"tag": tag, "error": f"INCOMPLETE: the remote raised {_error_head(e)}"}
        problems = ["INCOMPLETE: remote error"]
    else:
        problems = cw_smoke_problems(res, pin)
    res.update(local_wall_s=round(time.monotonic() - t, 1), label=CW_SMOKE_LABEL, keep_candidate=False,
               local_argv=[x if not x.startswith(("/", "~")) else Path(x).name for x in sys.argv],
               smoke={"rows_sha256": smoke_sha, "n_rows": n_rows, "head_sha256": head_sha, "timeout_min": timeout_min,
                      "gpu": f"{GPU}:{SFT_GPUS}", "parent": pin["weights"], "parent_record": pin["record"],
                      # the default timeout's derivation (lead 12-03): the slowest measured part each, x margin, ceil
                      "budget": {"parts_s": dict(CW_SMOKE_PARTS_S), "sources": ["c6e141a", "a308b59"],
                                 "sum_s": round(sum(CW_SMOKE_PARTS_S.values()), 1), "margin": CW_SMOKE_MARGIN,
                                 "default_timeout_min": CW_SMOKE_TIMEOUT_MIN}},
               runtime_lock={"path": RUNTIME_LOCK, "sha256": _sha(str(WORK / RUNTIME_LOCK)), "kernels": kernels},
               smoke_problems=problems, smoke_ok=not problems,
               # left on the volume (lead 12-03: kept, listed here; volumes are not cleaned from a lane)
               volume_leftovers=[f"bake/{tag}/data/messages.jsonl", *(res.get("epoch_adapters") or [f"bake/{tag}/sft/"])])
    d = Path(out or f"results/bakeoff/{model.replace('/', '-')}/{CW_SMOKE_LABEL}")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"cw_smoke__{tag}.sft.log").write_text(res.pop("sft_log_tail", "") or "")
    (d / f"cw_smoke__{tag}.json").write_text(json.dumps(res, indent=2, default=str))
    print("CW_SMOKE " + json.dumps({k: res.get(k) for k in ("tag", "smoke_ok", "smoke_problems", "error", "sft_rc",
                                                             "wall_s", "sft_loss_by_step")}, default=str)[:4000])
    if problems:
        raise SystemExit(f"cw_smoke: {problems}")


# --- JUDGE-SCREEN (lead 12-03 08:50Z, ruling (a)): one judge-answer SFT epoch from CW on C's rows, the epoch-1 adapter
# merged onto CW, gated and KEPT at bake/<tag>/merged-epoch1 for the compile screen (halo_modal.killscreen_compile
# --weights ... --expect-digest) and the 239-item first-token read (halo_modal.hold) that C's rule judges. bake_judge_sft
# and PARENT_REPLAY are untouched. The pin slots below are literals that refuse while empty; they are filled in one
# commit once C's rule has B's PASS. Steps 1-3 and both first-token reads have a hard budget of JS_CAP_H100_S
# (lead 12-03 09:2xZ, rung-2.md): every limit is derived from it (js_budget) so the worst cases sum within it, and the
# launcher refuses otherwise (the lead's ruling: report, never trim rows to fit).
JS_LABEL = "rung5-judge-screen"
# The fresh-CW native-replay read gates the SFT (lead 12-03, in code): its committed record (C's reader, after B's PASS)
# must say COMPLETE, CW's first-token argmax agreeing with the recorded answer on >= 0.99 of ss0's 1152 calls (the 239
# are report-only, excluded), read from CW's own weights. R54 (Peer #11, Peer F4.1/F4.4): the record is read as the
# pinned reader writes it (native_replay.py's top-level fields, no dotted lookups): written by that reader's blob, on
# ss0 with its pinned plan, no problems, the agreement recomputed from its exact counts, every answer first-token.
JS_CW_READ = ("results/judge-screen/cw-read.json",  # the fresh-CW read, COMPLETE (7b66139); path at HEAD
              "c7414d85986eb7973c347c9b95c9ef5324ce8c366ed6a395292ab94ee936c53e")  # its committed blob's sha256
JS_CW_READ_RULE = ("results/judge-screen/native_replay.py",  # C's reader at ba479c1 (judge_screen.NATIVE_RULE, d8652e9)
                   "99c59419414a9670054d03125f5a9e6ca8d6499235f64da06f183d1b4ca39fc3")
JS_CW_READ_SESSION = "child.ss0"  # BANK-ATTRIB's name for CW's ss0 (native_replay.BINDING)
JS_CW_READ_KEY_SET = "edce507fd0cf776f3f12fc88e41b9cbfe378de6974332d05bf3fb95825e7314b"  # `plan` at ba479c1: 1138 keys
JS_CW_READ_CALL_SEQUENCE = "f7c0b3b7953c3dc70fa58c296d1764b57bd2f02ce38728ad83cc22b4479a3f65"  # `plan` at ba479c1
JS_CW_READ_MIN_AGREEMENT = 0.99
JS_CW_READ_CALLS = 1152  # ss0's recorded calls, each with a recorded choice (`plan`: calls)
JS_CW_READ_KEYS = 1138   # ss0's distinct keys, one first-token body each (`plan`: keys); a CW read posts each once
JS_ROWS_SHA = "bbe0a97cb470d0eb5874b5190203dcdb9168900ab644c9c6672f02381162cc61"  # sha256 of C's messages.jsonl (70853f1)
JS_N_ROWS = 1058            # its line count
JS_BUILDER_RECORD = ("results/judge-screen/rows/build.json",  # build_rows.py's record of the rows (C, 70853f1)
                     "3be69cd5a18d08724023180935d9a312a1f2259885f9ac3df62415fbebcc1102")  # its committed blob's sha256
JS_TRAINED_ARGS: dict = {  # C's hyperparameters, bake_judge_sft's trained_args shape (JS_TRAINED_KEYS): build.json's
    "model": "Qwen/Qwen3.8-27B", "epochs": 1, "seed": 42, "warmup": 0.05, "lr": 2e-05, "ga": 2,
    "scheduler": "cosine", "extra": {}}
JS_TRAINED_KEYS = ("model", "epochs", "seed", "warmup", "lr", "ga", "scheduler", "extra")
JS_MERGE_EPOCH = 1
JS_MAX_LENGTH = 8192        # as in rung 4 (lead 08:50Z): the builder's, bound on the trained config
JS_CAP_H100_S = 8100        # steps 1-3 and both first-token reads, worst case (AMENDMENT 3: HARD 2.25 H100-h, from the
#                             largest open count NATIVE-ROWS allows, 461 worlds x 3 + 311 = 1694 rows; was 7200)
JS_MARGIN = 1.3             # the least headroom over each estimate the derived limits may give (lead 08:50Z)
# R5-BANK's training guard on the rows themselves (lead 12-03, from B's 7244634 review): halo_env.r5bank_guard pinned to
# this manifest blob (203d1c2:results/r5bank/manifest.json), and the builder record's own gate.r5bank_guard must agree.
JS_R5BANK_MANIFEST_SHA = "f81b984e71e201f315dcc2964fb1873445bd145c88ec3e6d6534f9588edff065"
# Step 1's wall on H100:SFT_GPUS: the CW-parent table (lead 12-03, after AMENDMENT 2): each part measured on CW
# itself, the actual parent (a308b59 CW's own merge for chain/save/hash, d542e96 the CW smoke for start/hash/other),
# plus a per-row-epoch rate. sft_fixed has no long CW-parent instance: c6e141a's, the slowest. The rate is rung 4's rows
# (307 rows, 2 epochs); rows much longer under packing (writer scripts) train slower: an assumption, recorded.
JS_STEP1_PARTS_S = {
    "container_start": 10.3,  # d542e96 local_wall_s 620.3 - wall_s.total 610.0
    "parent_hash": 132.8,     # d542e96 wall_s.parent_hash, CW's dir hashed before training
    "split_and_kernels": 17.4,  # d542e96 wall_s.total - its listed parts
    "sft_fixed": 122.4,       # c6e141a sft 383.5 - train_runtime 261.1 (ad27605 111.4, d542e96 84.5)
    "chain": 352.7,           # a308b59, CW's own merge (d542e96 293.5)
    "save_merged": 53.2,      # a308b59
    "merged_hash": 48.8,      # a308b59 (d542e96 45.5)
}
# recorded beside the table, not used (lead): the slowest instances, c6e141a's merge onto P
JS_STEP1_OUTLIERS_S = {"chain": 587.2, "save_merged": 76.6, "merged_hash": 73.5, "source": "c6e141a"}
JS_SFT_S_PER_ROW_EPOCH = 0.3129  # ad27605 train_runtime 192.1 / (307 rows x 2 epochs) (c6e141a 0.0624)
JS_STEP1_OVERHEAD_S = 16.7  # container time outside the Modal timeout: the slowest container start (c6e141a), on top
JS_COMPILE_S = 444.5        # 5a18541 ks-compile.record.json gpu_container_s, CW served as --weights
JS_SLOT_STARTUP_S = 310.4   # 5a18541 server_startup_s: the slowest weights-slot start, the digest inside the cap
JS_SLOT_OVERHEAD_S = 19.9   # 5a18541 gpu_container_s 444.5 - startup 310.4 - compile 114.2: spawn and teardown
# The planning rate (s, posts): REFQ-ABLATE's slot read 508 posts in about 200 s (lead 09:14Z; no committed record
# times it). The fresh-CW read runs first and measures the real rate on r4bank-length requests; the child's read TTL
# is then recomputed from it (js_child_read_ttl).
JS_READ_RATE = (200.0, 508)
JS_READ_POSTS = 1152 + 239  # per model (AMENDMENT 2): ss0's r4bank judge requests (lead: 1152; C counts 1138 distinct)
# AMENDMENT 3's dose check, child only and binding: the child's read also reads 120 of its own training gold-abstain
# rows (a salted-hash sample of A's rows, C's same reader); gold argmax < 60/120 is UNDERDOSED. The CW read is unchanged.
JS_CHILD_DOSE_POSTS = 120
JS_CHILD_READ_POSTS = JS_READ_POSTS + JS_CHILD_DOSE_POSTS
JS_READS = ("read_cw", "read_child")  # in launch order: the fresh CW first (a gate before the SFT), the child last
# each limit at most its function's own timeout (sft_rung_remote 240 min, serve_remote 4 h)
JS_MAX_LIMIT_S = {"sft_merge": 240 * 60, "compile": 4 * 3600, "read_child": 4 * 3600, "read_cw": 4 * 3600}


def js_budget(n_rows: int, epochs: int = 1) -> dict:
    """The plan for steps 1-3 and both reads from the pinned row count: each step's estimate (wall s), its limit (step
    1's Modal timeout; the compile's and each read's TTL from vLLM's launch, cap_from_start) and its worst case, GPUs x
    (limit + overhead). The limits are the estimates scaled by m = (cap - the overheads) / the estimates, floored and at
    most the function's own timeout, so the worst cases sum within JS_CAP_H100_S; ``fits`` needs m >= JS_MARGIN and
    that sum within the cap. ``max_n_rows``: the most rows that fit (-1: none)."""
    import math

    def read(posts: int) -> float:
        return JS_SLOT_STARTUP_S + posts * JS_READ_RATE[0] / JS_READ_RATE[1] + JS_SLOT_OVERHEAD_S
    parts = sum(JS_STEP1_PARTS_S.values())

    def steps(n: int) -> dict:  # in launch order
        return {"read_cw": (1, read(JS_READ_POSTS), JS_SLOT_OVERHEAD_S),
                "sft_merge": (SFT_GPUS, parts + JS_SFT_S_PER_ROW_EPOCH * n * epochs, JS_STEP1_OVERHEAD_S),
                "compile": (1, JS_COMPILE_S, JS_SLOT_OVERHEAD_S),
                "read_child": (1, read(JS_CHILD_READ_POSTS), JS_SLOT_OVERHEAD_S)}

    def scale(n: int) -> float:
        st = steps(n)
        return (JS_CAP_H100_S - sum(g * o for g, _, o in st.values())) / sum(g * e for g, e, _ in st.values())

    st, m = steps(n_rows), scale(n_rows)
    plan = {}
    for name, (g, e, o) in st.items():
        limit = min(math.floor(e * m), JS_MAX_LIMIT_S[name])
        plan[name] = {"gpus": g, "estimate_s": round(e, 1), "limit_s": limit, "overhead_s": o,
                      "worst_h100_s": round(g * (limit + o), 1)}
    worst = sum(g * (plan[name]["limit_s"] + o) for name, (g, _, o) in st.items())
    max_n = -1
    if scale(0) >= JS_MARGIN:  # m falls as n grows: the largest n with m >= JS_MARGIN
        lo, hi = 0, 1
        while scale(hi) >= JS_MARGIN:
            lo, hi = hi, hi * 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if scale(mid) >= JS_MARGIN else (lo, mid)
        max_n = lo
    return {"n_rows": n_rows, "epochs": epochs, "cap_h100_s": JS_CAP_H100_S, "margin_min": JS_MARGIN,
            "scale": round(m, 4), "steps": plan,
            "estimate_h100_s": round(sum(g * e for g, e, _ in st.values()), 1), "worst_h100_s": round(worst, 1),
            "fits": m >= JS_MARGIN and worst <= JS_CAP_H100_S, "max_n_rows": max_n,
            "inputs": {"step1_parts_s": dict(JS_STEP1_PARTS_S), "step1_outliers_s": dict(JS_STEP1_OUTLIERS_S),
                       "sft_s_per_row_epoch": JS_SFT_S_PER_ROW_EPOCH,
                       "compile_s": JS_COMPILE_S, "slot_startup_s": JS_SLOT_STARTUP_S,
                       "slot_overhead_s": JS_SLOT_OVERHEAD_S, "read_rate_s_posts": list(JS_READ_RATE),
                       "read_posts": JS_READ_POSTS, "child_read_posts": JS_CHILD_READ_POSTS}}


def js_child_read_ttl(used_h100_s: dict, cw_read_posts: int, cw_read_s: float) -> dict:
    """The child's read TTL, recomputed at its launch (lead 12-03): the rate the fresh-CW read measured
    (``cw_read_s`` of reading for ``cw_read_posts`` posts, no startup), the child's estimate at that rate, and the TTL
    the cap leaves after the GPU-s every earlier step actually used (``used_h100_s``: read_cw, sft_merge, compile).
    ``fits`` needs the TTL to be at least JS_MARGIN x the estimate; launch the child's read with ``ttl_s`` only then."""
    import math

    missing = sorted({"read_cw", "sft_merge", "compile"} - set(used_h100_s))
    if missing or cw_read_posts <= 0 or cw_read_s <= 0:
        raise ValueError(f"js_child_read_ttl: used GPU-s for {missing} missing, or no measured read")
    rate = cw_read_s / cw_read_posts
    estimate = JS_SLOT_STARTUP_S + JS_CHILD_READ_POSTS * rate + JS_SLOT_OVERHEAD_S  # ss0 + the 239 + the dose 120
    left = JS_CAP_H100_S - sum(used_h100_s.values()) - JS_SLOT_OVERHEAD_S
    ttl = min(math.floor(left), JS_MAX_LIMIT_S["read_child"])
    return {"s_per_post": round(rate, 4), "estimate_s": round(estimate, 1), "used_h100_s": dict(used_h100_s),
            "ttl_s": ttl, "worst_h100_s": round(sum(used_h100_s.values()) + ttl + JS_SLOT_OVERHEAD_S, 1),
            "fits": ttl >= JS_MARGIN * estimate}


def _r5bank_guard_module():
    """halo_env.r5bank_guard from this tree (its bank loader reads worlds through halo_env.backends). An import failure
    refuses: no training input is admitted without the bank to check it against."""
    import sys

    for d in (WORK / "halo_env", WORK / "worlds"):
        if d.is_dir() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
    import importlib

    try:  # import_module, not `from halo_env import`: a cached package attribute would bypass sys.modules
        r5bank_guard = importlib.import_module("halo_env.r5bank_guard")
    except Exception as e:  # noqa: BLE001 - any import failure fails closed
        raise SystemExit(f"R5BANK guard: halo_env.r5bank_guard cannot be imported ({type(e).__name__}), so no training "
                         "input is admitted") from None
    return r5bank_guard


def js_r5bank_check(builder: dict, rows: list, rows_path: str) -> dict:
    """The builder record's gate.r5bank_guard (pass true, manifest JS_R5BANK_MANIFEST_SHA), the module pinned to the same
    manifest, then Guard().conflicts on every row of --rows itself (about 10 s); any conflict refuses. Returns the
    guard's record for the run record."""
    gate = builder.get("gate") if isinstance(builder.get("gate"), dict) else {}
    g = gate.get("r5bank_guard") if isinstance(gate.get("r5bank_guard"), dict) else {}
    if g.get("pass") is not True or g.get("manifest_sha256") != JS_R5BANK_MANIFEST_SHA:
        raise SystemExit(f"the builder record's gate.r5bank_guard is not pass true on manifest "
                         f"{JS_R5BANK_MANIFEST_SHA[:12]} (pass {g.get('pass')!r}, manifest_sha256 "
                         f"{str(g.get('manifest_sha256'))[:12]!r})")
    mod = _r5bank_guard_module()
    if getattr(mod, "MANIFEST_SHA256", None) != JS_R5BANK_MANIFEST_SHA:
        raise SystemExit(f"halo_env.r5bank_guard pins manifest {str(getattr(mod, 'MANIFEST_SHA256', None))[:12]}, "
                         f"not JS_R5BANK_MANIFEST_SHA {JS_R5BANK_MANIFEST_SHA[:12]}")
    guard = mod.Guard()  # refuses (SystemExit) unless the manifest file is that blob and canon
    if guard.manifest_sha256 != JS_R5BANK_MANIFEST_SHA:
        raise SystemExit(f"the loaded R5 bank is {guard.manifest_sha256[:12]}, not {JS_R5BANK_MANIFEST_SHA[:12]}")
    found = guard.conflicts(rows, rows_path)
    if found:
        more = f" (and {len(found) - 5} more)" if len(found) > 5 else ""
        raise SystemExit(f"R5BANK guard: --rows has {len(found)} conflicts: " + "; ".join(found[:5]) + more)
    fenced = fence_problems(rows, Path(rows_path))
    if fenced:
        raise SystemExit(f"training fence: --rows has {len(fenced)} conflicts: " + "; ".join(fenced[:5]))
    return {**guard.record(), "rows_checked": len(rows), "conflicts": 0, "builder_gate": dict(g)}


def js_cw_read_check(cw_weights: str, cw_answers: str) -> dict:
    """The fresh-CW read's committed record opens the gate to the SFT, or refuses: the blob at HEAD is JS_CW_READ's
    sha256 and the working file is that blob, and the record (native_replay.py's fields) says:
    - written by JS_CW_READ_RULE (rule == {path, sha256}), as reader "cw", on JS_CW_READ_SESSION, over the pinned plan
      (key_set_sha256 == JS_CW_READ_KEY_SET, call_sequence_sha256 == JS_CW_READ_CALL_SEQUENCE: both pins are derived
      from C's committed requests by the reader's own ``plan``, in the tests, never copied from the record), from CW's
      weights, top level and serving.weights alike (Peer R57 D6);
    - status COMPLETE with an empty problems list and no error, and the pinned reader's own verdict functions
      (status_of, valid_enough, from the committed blob JS_CW_READ_RULE pins) give COMPLETE on the record's counts;
    - validity on exact counts: calls == recorded_calls == expected_calls == JS_CW_READ_CALLS (no recorded call
      without a choice), agree an int in [0, calls] with agree x 100 >= round(JS_CW_READ_MIN_AGREEMENT x 100) x calls,
      the stated agreement == agree / calls, min == the bar;
    - first-token evidence on every answer, counted both ways (lead 12-03, Peer R57 D6): posts.planned == posted ==
      calibrated == JS_CW_READ_KEYS (every body posted once and answered from the first token) with uncalibrated
      == 0, and validity.first_token_calls == JS_CW_READ_CALLS (every call's answer a first-token read);
    - answers_sha256 (64 hex), carried into the SFT record so the combiner can bind replay's CW answers (Peer #12).
    Then the record is re-derived from ``cw_answers``, the answers file the read wrote (Peer R59-pre B6.1/B6.3, lead
    12-03): read once, outside any git work tree, its sha256 the record's answers_sha256, finite JSON. The record must
    equal, type-strict (the pinned reader's ``same``, both sides key-sorted), the file's header (every field but
    answers and dose_answers) with each key the CPU derives overwritten by the pinned reader on HEAD's plan (its PINS
    checked first): name, rule, reader, session, key_set_sha256, call_sequence_sha256, posts.planned (every planned
    body), posts.calibrated and uncalibrated (counted on the answers as ``read`` counts them), validity (``validity``
    of the answers), status (``status_of``) and answers_sha256. What it cannot re-derive must hold: status COMPLETE,
    problems [], no error, weights and serving.weights CW's, serving the reader's own ``serving.parse`` of itself,
    posts.posted == planned, http_requests an int >= posted, every answer a first-token read (``all_first_token``),
    ``valid_enough`` of the re-derived validity, no dose (the CW read posts none). Only the file's sha256 is carried on,
    never its path (outside git)."""
    path, sha = JS_CW_READ
    blob = _head_blob(path)
    if hashlib.sha256(blob).hexdigest() != sha:
        raise SystemExit(f"committed {path} sha256 {hashlib.sha256(blob).hexdigest()} is not JS_CW_READ's {sha}")
    if not (WORK / path).is_file() or (WORK / path).read_bytes() != blob:
        raise SystemExit(f"the working {path} is not the committed blob")
    try:
        rec = json.loads(blob)
    except ValueError:
        raise SystemExit(f"{path} is not JSON") from None
    if not isinstance(rec, dict):
        raise SystemExit(f"{path} is not a JSON object")
    rule = {"path": JS_CW_READ_RULE[0], "sha256": JS_CW_READ_RULE[1]}
    bad = [f"{k} {rec.get(k)!r}, not {want!r}" for k, want in (
        ("name", "native-replay"), ("rule", rule), ("reader", "cw"), ("session", JS_CW_READ_SESSION),
        ("key_set_sha256", JS_CW_READ_KEY_SET), ("call_sequence_sha256", JS_CW_READ_CALL_SEQUENCE),
        ("weights", cw_weights), ("status", "COMPLETE"))
        if rec.get(k) != want or type(rec.get(k)) is not type(want)]
    if rec.get("problems") != [] or type(rec.get("problems")) is not list:
        bad.append(f"problems {rec.get('problems')!r}, not []")
    if rec.get("error"):
        bad.append(f"error {rec.get('error')!r}")
    served = (rec.get("serving") if isinstance(rec.get("serving"), dict) else {}).get("weights")
    if served != cw_weights:
        bad.append(f"serving.weights {served!r}, not {cw_weights!r}")
    v = rec.get("validity") if isinstance(rec.get("validity"), dict) else {}
    n, agree, stated = v.get("calls"), v.get("agree"), v.get("agreement")
    for k in ("recorded_calls", "expected_calls", "first_token_calls"):
        if not (type(v.get(k)) is int and v[k] == JS_CW_READ_CALLS):
            bad.append(f"validity.{k} {v.get(k)!r}, not {JS_CW_READ_CALLS}")
    if not (type(n) is int and n == JS_CW_READ_CALLS):
        bad.append(f"validity.calls {n!r}, not {JS_CW_READ_CALLS}")
    elif not (type(agree) is int and 0 <= agree <= n):
        bad.append(f"validity.agree {agree!r}, not an int in [0, {n}]")
    else:
        if agree * 100 < round(JS_CW_READ_MIN_AGREEMENT * 100) * n:
            bad.append(f"validity.agree {agree}/{n}, under {JS_CW_READ_MIN_AGREEMENT}")
        if type(stated) is not float or stated != agree / n:
            bad.append(f"validity.agreement {stated!r} is not agree / calls ({agree}/{n})")
    if v.get("min") != JS_CW_READ_MIN_AGREEMENT or type(v.get("min")) is not float:
        bad.append(f"validity.min {v.get('min')!r}, not {JS_CW_READ_MIN_AGREEMENT}")
    posts = rec.get("posts") if isinstance(rec.get("posts"), dict) else {}
    if not (type(posts.get("uncalibrated")) is int and posts["uncalibrated"] == 0):
        bad.append(f"posts.uncalibrated {posts.get('uncalibrated')!r}, not 0 (a text-fallback answer)")
    for k in ("planned", "posted", "calibrated"):
        if not (type(posts.get(k)) is int and posts[k] == JS_CW_READ_KEYS):
            bad.append(f"posts.{k} {posts.get(k)!r}, not {JS_CW_READ_KEYS} (every key once, from the first token)")
    if not (type(posts.get("http_requests")) is int and type(posts.get("posted")) is int
            and posts["http_requests"] >= posts["posted"]):
        bad.append(f"posts.http_requests {posts.get('http_requests')!r}, not an int >= posted")
    if not (isinstance(rec.get("answers_sha256"), str) and SHA256_RE.fullmatch(rec["answers_sha256"])):
        bad.append(f"answers_sha256 {rec.get('answers_sha256')!r}, not 64 hex")
    nr, sessions, requests, keys, tools = _cw_plan()
    if not bad:  # the reader's own verdict on these counts (only once every count above is the pinned one)
        if nr.status_of("cw", rec["problems"], v) != "COMPLETE" or not nr.valid_enough(v, JS_CW_READ_CALLS):
            bad.append(f"the pinned reader's status_of/valid_enough do not give COMPLETE on validity {v!r}")
    bad += _cw_answers_problems(rec, cw_answers, nr, sessions, requests, keys, tools)
    if bad:
        raise SystemExit(f"the fresh-CW read {path} does not open the SFT (lead 12-03, R54, R57 D6, R59-pre B6): {bad}")
    return {"path": path, "sha256": sha, "rule": rule, "session": rec["session"], "status": rec["status"],
            "calls": n, "agree": agree, "agreement": stated, "weights": rec["weights"],
            "call_sequence_sha256": rec["call_sequence_sha256"], "answers_sha256": rec["answers_sha256"]}


def _cw_answers_problems(rec: dict, cw_answers: str, nr, sessions, requests, keys, tools) -> list[str]:
    """Peer R59-pre B6.3: the committed record ``rec`` against the answers file the read wrote (js_cw_read_check)."""
    def finite(c: str):
        raise ValueError(f"non-finite {c}")

    out = []
    f = Path(cw_answers) if cw_answers else None
    if f is None or not f.is_file():
        return [f"--cw-answers is not a file (the answers the read wrote, sha256 {rec.get('answers_sha256')!r})"]
    if not nr.outside_git(f):
        return ["--cw-answers is inside a git work tree (the read writes its answers outside any)"]
    raw = f.read_bytes()  # once: the sha256 and the parse are of the same bytes
    if hashlib.sha256(raw).hexdigest() != rec.get("answers_sha256"):
        return [f"--cw-answers sha256 {hashlib.sha256(raw).hexdigest()} is not the record's answers_sha256 "
                f"{rec.get('answers_sha256')!r}"]
    try:
        cw = json.loads(raw, parse_constant=finite)
    except ValueError as e:
        return [f"--cw-answers is not finite JSON ({e})"]
    if not isinstance(cw, dict) or not isinstance(cw.get("answers"), dict):
        return ["--cw-answers is not a JSON object with an answers object"]
    answers = cw["answers"]
    if cw.get("dose_answers") != {} or "dose" in cw:
        out.append(f"--cw-answers carries a dose ({sorted(cw.get('dose_answers') or {})[:3]}, dose "
                   f"{'dose' in cw}): the CW read posts none")
    if not all(isinstance(a, dict) for a in answers.values()):
        return out + ["--cw-answers holds an answer that is not a JSON object"]
    valid = nr.validity(sessions, keys, answers)[nr.BINDING]
    header = {k: x for k, x in cw.items() if k not in ("answers", "dose_answers")}
    calibrated = sum(1 for a in answers.values() if a.get("calibrated") is True)
    problems = header.get("problems") if isinstance(header.get("problems"), list) else ["problems is not a list"]
    expected = header | {
        "name": nr.NAME, "rule": {"path": JS_CW_READ_RULE[0], "sha256": JS_CW_READ_RULE[1]}, "reader": "cw",
        "session": nr.BINDING, "key_set_sha256": nr.key_set_sha(requests),
        "call_sequence_sha256": nr.call_sequence_sha(sessions[nr.BINDING], keys[nr.BINDING]),
        "posts": (header.get("posts") if isinstance(header.get("posts"), dict) else {}) | {
            "planned": sum(len(k) for k in requests), "calibrated": calibrated, "uncalibrated": len(answers) - calibrated},
        "validity": valid, "status": nr.status_of("cw", problems, valid), "answers_sha256": hashlib.sha256(raw).hexdigest()}

    def keysorted(x):
        if isinstance(x, dict):
            return {k: keysorted(x[k]) for k in sorted(x)}
        return [keysorted(y) for y in x] if isinstance(x, list) else x

    if not nr.same(keysorted(rec), keysorted(expected)):
        diff = sorted(k for k in set(rec) | set(expected) if not nr.same(keysorted(rec.get(k)), keysorted(expected.get(k))))
        out.append(f"the record does not re-derive from --cw-answers (type-strict): {diff}")
    serving = header.get("serving")
    try:
        reparsed = tools["serving"].parse(json.dumps(serving))
    except (TypeError, ValueError) as e:
        reparsed = f"unparsed ({e})"
    if not nr.same(keysorted(serving), keysorted(reparsed)):
        out.append(f"--cw-answers serving is not its own serving.parse: {reparsed!r}")
    if nr.all_first_token(answers, requests) is not True:
        out.append("--cw-answers: an answer is not a first-token read (all_first_token)")
    if nr.valid_enough(valid) is not True:
        out.append(f"--cw-answers re-derives validity {valid.get('agree')}/{valid.get('calls')}: not valid_enough")
    return out


_CW_PLAN: list = []


def _cw_plan():
    """(the pinned reader, its sessions, requests by key, keys by session, its tools) on WORK's HEAD: C's own ``load``
    and ``plan`` (zero network, about 3 s), once per process, after the reader's PINS hold (check_pins)."""
    if not _CW_PLAN:
        nr = _pinned_reader()
        bad = nr.check_pins()
        if bad:
            raise SystemExit(f"the pinned reader's inputs are not its pinned blobs: {bad}")
        tools = nr.tools_()
        sessions = nr.load(tools)
        requests, keys, _ = nr.plan(sessions)
        _CW_PLAN.append((nr, sessions, requests, keys, tools))
    return _CW_PLAN[0]


def _pinned_reader():
    """C's native_replay.py at JS_CW_READ_RULE: refused unless HEAD's blob is that sha256 and the working file is that
    blob; loaded from the working file (judge_screen.load_module's way), so its WORK is this tree's and its ``tools_``
    and ``load`` read this tree's sessions. Its module level imports the standard library only."""
    import importlib.util

    path, want = JS_CW_READ_RULE
    blob = _head_blob(path)
    if hashlib.sha256(blob).hexdigest() != want:
        raise SystemExit(f"committed {path} sha256 {hashlib.sha256(blob).hexdigest()[:12]} is not JS_CW_READ_RULE's {want[:12]}")
    if not (WORK / path).is_file() or (WORK / path).read_bytes() != blob:
        raise SystemExit(f"the working {path} is not the committed blob JS_CW_READ_RULE pins")
    spec = importlib.util.spec_from_file_location("native_replay_pinned", WORK / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def js_pin_problems() -> list[str]:
    """The empty pin slots and malformed hyperparameters, before anything else is read."""
    out = []
    if not SHA256_RE.fullmatch(JS_ROWS_SHA):
        out.append("JS_ROWS_SHA is not pinned (64 hex)")
    if not (isinstance(JS_N_ROWS, int) and not isinstance(JS_N_ROWS, bool) and JS_N_ROWS > 0):
        out.append("JS_N_ROWS is not pinned (a positive int)")
    path, sha = JS_BUILDER_RECORD
    if not path or not SHA256_RE.fullmatch(sha or ""):
        out.append("JS_BUILDER_RECORD is not pinned (path, 64-hex sha256)")
    path, sha = JS_CW_READ
    if not path or not SHA256_RE.fullmatch(sha or ""):
        out.append("JS_CW_READ is not pinned (the fresh-CW read record: path, 64-hex sha256)")
    if not JS_CW_READ_RULE[0] or not SHA256_RE.fullmatch(JS_CW_READ_RULE[1] or "") or \
            not SHA256_RE.fullmatch(JS_CW_READ_KEY_SET or "") or not JS_CW_READ_SESSION or \
            not SHA256_RE.fullmatch(JS_CW_READ_CALL_SEQUENCE or ""):
        out.append("JS_CW_READ_RULE, JS_CW_READ_KEY_SET, JS_CW_READ_CALL_SEQUENCE or JS_CW_READ_SESSION is not pinned "
                   "(C's reader)")
    a = JS_TRAINED_ARGS
    if set(a) != set(JS_TRAINED_KEYS):
        out.append(f"JS_TRAINED_ARGS is not pinned: keys {sorted(a)}, want {sorted(JS_TRAINED_KEYS)}")
        return out

    def is_int(v) -> bool:
        return isinstance(v, int) and not isinstance(v, bool)

    if a["epochs"] != 1 or a["scheduler"] != "cosine" or a["extra"] != {}:
        out.append(f"JS_TRAINED_ARGS: epochs 1, scheduler cosine, extra {{}} (got {a['epochs']!r}, "
                   f"{a['scheduler']!r}, {a['extra']!r})")
    if not (isinstance(a["lr"], float) and 0 < a["lr"] < 1e-3):
        out.append(f"JS_TRAINED_ARGS lr {a['lr']!r}: a float in (0, 1e-3)")
    if not (is_int(a["ga"]) and a["ga"] >= 1):
        out.append(f"JS_TRAINED_ARGS ga {a['ga']!r}: an int >= 1")
    # warmup: steps (an int >= 1) or a ratio in (0, 1): the image's transformers 5.24.1 (runtime_lock) reads a float
    # warmup_steps < 1 as ceil(ratio x the real step count), i.e. max(1, ceil(0.05 x steps)) at 0.05 (lead 08:50Z)
    w = a["warmup"]
    if not ((is_int(w) and w >= 1) or (isinstance(w, float) and 0 < w < 1)):
        out.append(f"JS_TRAINED_ARGS warmup {w!r}: an int >= 1 or a ratio in (0, 1)")
    if not is_int(a["seed"]):
        out.append(f"JS_TRAINED_ARGS seed {a['seed']!r}: an int")
    return out


def js_problems(res: dict, pin: dict, tag: str, rows_sha: str, n_rows: int) -> list[str]:
    """bake_judge_screen's verdict on sft_rung_remote's record (keep_merged True, merge_epoch 1): one epoch trained
    from the verified CW dir on the pinned rows with the pinned hyperparameters, the epoch-1 adapter folded onto CW by a
    chain that passed and ran logits there (the trained sft_config is bound to the pins and JS_MAX_LENGTH), saved at bake/<tag>/merged-epoch1 with CW's file layout, changed weights and
    its own dir digest. The kept merge's original_adapter_config content is not read here (sft_rung_remote records only
    its sha256 in this branch). An empty list passes."""
    cw = f"{CACHE}/{pin['path']}"
    a = JS_TRAINED_ARGS
    out = []
    if res.get("error"):
        out.append(f"run error: {str(res['error'])[:500]}")
    if res.get("sft_rc") != 0:
        out.append(f"SFT rc {res.get('sft_rc')!r}")
    if res.get("datasets_sha256") != {JUDGE_DATA: rows_sha}:
        out.append(f"the volume's rows are not the pinned ones: {res.get('datasets_sha256')!r}")
    split = res.get("split") or {}
    if not all(isinstance(split.get(k), int) for k in ("train_rows", "test_rows")) or \
            split["train_rows"] + split["test_rows"] != n_rows:
        out.append(f"Halo's split saw {split.get('train_rows')!r} + {split.get('test_rows')!r} rows, not {n_rows}")
    trained = res.get("train_args") or {}
    if (trained.get("lr"), trained.get("ga"), trained.get("scheduler"), res.get("seed")) != \
            (a["lr"], a["ga"], a["scheduler"], a["seed"]):
        out.append(f"trained with lr/ga/scheduler/seed {(trained.get('lr'), trained.get('ga'), trained.get('scheduler'), res.get('seed'))}, "
                   f"not the pin's {(a['lr'], a['ga'], a['scheduler'], a['seed'])}")
    # the config Halo was handed (sft_rung_remote records _run_sft's sft_config), not the call's arguments echoed back
    want_cfg = {"model_name_or_path": cw, "num_train_epochs": a["epochs"], "learning_rate": a["lr"],
                "gradient_accumulation_steps": a["ga"], "lr_scheduler_type": a["scheduler"], "warmup_steps": a["warmup"],
                "seed": a["seed"], "data_seed": a["seed"], "max_length": JS_MAX_LENGTH, "packing": True}
    cfg = res.get("sft_config") or {}
    off = {k: (cfg.get(k), v) for k, v in want_cfg.items() if cfg.get(k) != v}
    if off:
        out.append(f"the trained sft_config is not the pin's: {off}")
    adapters = res.get("epoch_adapters") or []
    if len(adapters) != 1 or adapters[0] not in (res.get("epoch_adapter_sha256") or {}):
        out.append(f"epoch adapters {adapters!r}: not one with a sha256")
    if res.get("merged_epoch") != JS_MERGE_EPOCH:
        out.append(f"merged epoch {res.get('merged_epoch')!r}, not {JS_MERGE_EPOCH}")
    found = (res.get("base_pin") or {}).get("found") or {}
    if (found.get("serving_digest"), found.get("dir_sha256")) != (pin["digest"], pin["dir_sha256"]):
        out.append(f"the parent dir was not verified against the pin before use (found {found!r})")
    init = res.get("init") or {}
    if (init.get("base"), init.get("base_weights"), init.get("base_revision")) != (cw, pin["weights"], None):
        out.append(f"the init record names base {init.get('base')!r} at {init.get('base_revision')!r}, not {cw}")
    chain = res.get("chain") or {}
    if chain.get("ok") is not True or chain.get("base_dir") != cw:
        out.append(f"the chain did not pass onto {cw} (ok {chain.get('ok')!r}, base_dir {chain.get('base_dir')!r})")
    if not _logits_ran(chain.get("logits")):
        out.append("logits did not run against the parent dir (no parsed CHAIN_LOGITS line: see chain.logits)")
    merged = res.get("merged") or {}
    shas, want = merged.get("files_sha256") or {}, pin["files_sha256"]
    if merged.get("path") != f"bake/{tag}/merged-epoch{JS_MERGE_EPOCH}":
        out.append(f"the merge was saved at {merged.get('path')!r}, not bake/{tag}/merged-epoch{JS_MERGE_EPOCH}")
    if set(shas) != set(want):
        out.append(f"the merge's layout is not the parent's: missing {sorted(set(want) - set(shas))}, "
                   f"extra {sorted(set(shas) - set(want))}")
    weights = [k for k in want if k.endswith(".safetensors")]
    if not weights or all(shas.get(k) == want[k] for k in weights):
        out.append("no weight file differs from the parent's: nothing was folded in")
    if not shas or dir_digest(shas) != merged.get("dir_sha256"):
        out.append("the merge's files do not give its own dir_sha256")
    return out


@app.local_entrypoint()
def bake_judge_screen(rows: str = "", rows_sha: str = "", out: str = "", cw_answers: str = "") -> None:
    """JUDGE-SCREEN step 1 (lead 12-03 08:50Z). Refuses before any upload or GPU unless: every pin slot is filled
    (js_pin_problems); --rows has --rows-sha, which is JS_ROWS_SHA, JS_N_ROWS lines, each a JSON object with a
    messages list; JS_BUILDER_RECORD's committed blob has its sha256, the working file is that blob, and it states no
    error, rows_sha256 JS_ROWS_SHA, n_rows JS_N_ROWS and trained_args JS_TRAINED_ARGS; js_r5bank_check (the builder's
    gate.r5bank_guard, then the guard on every row of --rows); JS_TRAINED_ARGS trains inputs.json's model; parent_pin("cw")
    holds; js_cw_read_check (the fresh-CW read's committed record, by the pinned reader on ss0's plan: COMPLETE, no problems, agree >= 0.99 of 1152 on exact counts, every answer first-token, CW's weights, and the record re-derived from --cw-answers, the answers file the read wrote outside git, whose sha256 is its answers_sha256: Peer R59-pre B6); the tree is clean (modal_launch, halo_env, recipe); runtime_lock holds the kernels; js_budget fits for
    JS_N_ROWS (every limit at least JS_MARGIN x its estimate, the worst cases within JS_CAP_H100_S). Then
    sft_rung_remote (1 epoch from CW, the pinned hyperparameters, the rows' sha checked on the volume, epoch 1 merged
    and kept) under the plan's step-1 Modal timeout; the record carries the compile's and each read's TTL; a timeout
    or any other remote exception is INCOMPLETE with the record written. Writes the record (js_problems) and exits
    non-zero unless it passes; ``child_weights`` (the next steps' --weights@sha256:<serving digest>) only on a pass."""
    import io
    import sys

    bad = js_pin_problems()
    if bad:
        raise SystemExit(f"bake_judge_screen: pin slots refuse (lead 08:50Z: filled in one commit after B's PASS): {bad}")
    pinned_rows(rows, rows_sha, "rows")
    if rows_sha != JS_ROWS_SHA:
        raise SystemExit(f"--rows-sha {rows_sha} is not JS_ROWS_SHA {JS_ROWS_SHA}")
    data = Path(rows).read_bytes()
    if hashlib.sha256(data).hexdigest() != JS_ROWS_SHA:
        raise SystemExit("--rows changed after its sha256 was read")
    lines = data.splitlines()
    if len(lines) != JS_N_ROWS:
        raise SystemExit(f"--rows has {len(lines)} rows, JS_N_ROWS is {JS_N_ROWS}")
    parsed = []
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except ValueError:
            raise SystemExit(f"--rows line {i + 1} is not JSON") from None
        if not (isinstance(row, dict) and isinstance(row.get("messages"), list) and row["messages"]):
            raise SystemExit(f"--rows line {i + 1}: no messages list")
        parsed.append(row)
    bpath, bsha = JS_BUILDER_RECORD
    blob = _head_blob(bpath)
    if hashlib.sha256(blob).hexdigest() != bsha:
        raise SystemExit(f"committed {bpath} sha256 {hashlib.sha256(blob).hexdigest()} is not the pin {bsha}")
    if not (WORK / bpath).is_file() or (WORK / bpath).read_bytes() != blob:
        raise SystemExit(f"the working {bpath} is not the committed blob")
    builder = json.loads(blob)
    if not isinstance(builder, dict) or builder.get("error") or \
            (builder.get("rows_sha256"), builder.get("n_rows")) != (JS_ROWS_SHA, JS_N_ROWS):
        raise SystemExit(f"{bpath} does not state these rows without an error (rows_sha256 "
                         f"{builder.get('rows_sha256') if isinstance(builder, dict) else None!r}, n_rows "
                         f"{builder.get('n_rows') if isinstance(builder, dict) else None!r})")
    if builder.get("trained_args") != JS_TRAINED_ARGS:  # C's rule binds the same args after the run: agree before it
        raise SystemExit(f"{bpath} trained_args {builder.get('trained_args')!r} are not JS_TRAINED_ARGS {JS_TRAINED_ARGS!r}")
    r5bank = js_r5bank_check(builder, parsed, rows)  # before any upload: every row of the file itself
    inputs = json.loads((WORK / JUDGE_INPUTS).read_text())
    model, base_revision = inputs.get("model"), inputs.get("model_revision")
    a = dict(JS_TRAINED_ARGS)
    if a["model"] != model:
        raise SystemExit(f"JS_TRAINED_ARGS trains {a['model']!r}; inputs.json pins {model!r}")
    pin = parent_pin("cw", model, base_revision)
    cw_read = js_cw_read_check(pin["weights"], cw_answers)  # the gate: no SFT without the fresh-CW read's COMPLETE record
    work_commit = _clean_commit()
    dirty = _dirty(["recipe"])
    if dirty:
        raise SystemExit(f"run from a clean tree (the recipe is read); dirty:\n{dirty}")
    kernels, bad = judge_kernel_pins(json.loads((WORK / RUNTIME_LOCK).read_text()))
    if bad:
        raise SystemExit(f"kernel pins: {bad}")
    budget = js_budget(JS_N_ROWS, a["epochs"])
    if not budget["fits"]:
        raise SystemExit(f"JUDGE-SCREEN does not fit {JS_CAP_H100_S} H100-s for {JS_N_ROWS} rows: scale "
                         f"{budget['scale']} (least {JS_MARGIN}), worst {budget['worst_h100_s']}, fits up to "
                         f"{budget['max_n_rows']} rows: report to the lead, do not trim rows. {json.dumps(budget)}")
    timeout_s = budget["steps"]["sft_merge"]["limit_s"]
    tag = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + f"-{JS_LABEL}-" + model.split("/")[-1]
    print(f"tag {tag} work commit {work_commit} parent {pin['weights']} rows {JS_ROWS_SHA} ({JS_N_ROWS}) "
          f"worst {budget['worst_h100_s']} H100-s, step-1 cap {timeout_s} s on H100:{SFT_GPUS}", flush=True)
    with volume.batch_upload() as b:
        b.put_file(io.BytesIO(data), f"/bake/{tag}/data/{JUDGE_DATA}")
    command = f"modal run modal_launch/bake_train.py::bake_judge_screen --rows-sha {rows_sha} --rows <rows> --cw-answers <cw.answers.json>"
    t = time.monotonic()
    try:
        res = sft_rung_remote.with_options(timeout=timeout_s).remote(
            model, tag, a["epochs"], a["seed"], a["warmup"], work_commit, command, lr=a["lr"], ga=a["ga"],
            scheduler=a["scheduler"], datasets={JUDGE_DATA: JS_ROWS_SHA}, merge_epoch=JS_MERGE_EPOCH, kernels=kernels,
            base_pin=pin, keep_merged=True)
    except _timeout_errors() as e:
        res = {"tag": tag, "error": f"INCOMPLETE: the {timeout_s} s cap ended the remote ({_error_head(e)})"}
        problems = ["INCOMPLETE: timeout"]
    except Exception as e:  # any other remote failure still writes the record
        res = {"tag": tag, "error": f"INCOMPLETE: the remote raised {_error_head(e)}"}
        problems = ["INCOMPLETE: remote error"]
    else:
        problems = js_problems(res, pin, tag, JS_ROWS_SHA, JS_N_ROWS)
    merged = res.get("merged") or {}
    if merged.get("files_sha256"):
        merged["serving_digest"] = serving_digest(merged["files_sha256"])
    res.update(local_wall_s=round(time.monotonic() - t, 1), label=JS_LABEL, keep_candidate=False, parent="cw",
               local_argv=[x if not x.startswith(("/", "~")) else Path(x).name for x in sys.argv],
               r5bank_guard=r5bank, cw_read=cw_read, trained_args=a, base_pin={k: pin[k] for k in ("parent", "weights", "dir_sha256", "record")},
               data={"combined_sha256": JS_ROWS_SHA, "n_rows": JS_N_ROWS,
                     "builder_record": {"path": bpath, "sha256": bsha}},
               budget={**budget, "gpu": f"{GPU}:{SFT_GPUS}",
                       "sources": ["c6e141a", "d542e96", "ad27605", "a308b59", "5a18541",
                                   "REFQ-ABLATE read rate (lead 09:14Z)"]},
               runtime_lock={"path": RUNTIME_LOCK, "sha256": _sha(str(WORK / RUNTIME_LOCK)), "kernels": kernels},
               screen_problems=problems, screen_ok=not problems,
               # left on the volume; deleted only after the verdict, by exact path, with the lead's OK (08:50Z)
               volume_leftovers=[f"bake/{tag}/data/{JUDGE_DATA}", f"bake/{tag}/sft/",
                                 f"bake/{tag}/merged-epoch{JS_MERGE_EPOCH}"])
    if not problems:
        res["child_weights"] = f"{merged['path']}@sha256:{merged['serving_digest']}"
    d = Path(out or f"results/bakeoff/{model.replace('/', '-')}/{JS_LABEL}")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"judge_screen__{tag}.sft.log").write_text(res.pop("sft_log_tail", "") or "")
    (d / f"judge_screen__{tag}.json").write_text(json.dumps(res, indent=2, default=str))
    print("JUDGE_SCREEN " + json.dumps({k: res.get(k) for k in ("tag", "screen_ok", "screen_problems", "error", "sft_rc",
                                                                 "wall_s", "child_weights", "sft_loss_by_step")},
                                       default=str)[:4000])
    if problems:
        raise SystemExit(f"bake_judge_screen: {problems}")
