"""Detached Modal 1xH100 vLLM sampler for RFT-1 on STOCK Qwen/Qwen3.8-27B (allowed training text).

Samples K first-shot JS workflow completions per clean split=='train' task (no repair turn) at temp=0.8,
streaming raw samples directly to `/mnt/halo/rft1/stock_raw_samples.jsonl` + `volume.commit()` so the job
survives the 05:30Z host reboot cleanly when run with `modal run --detach`.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

HERE = Path(__file__).resolve().parent
VALID1_WT = HERE.parent
HALO_ROOT = Path(os.environ.get("HALO_ROOT", str(HERE.parent)))
TASKS_FILE = Path(os.environ.get("RFT1_TASKS_FILE", "rft1_tasks.jsonl"))
OUT_NAME = os.environ.get("RFT1_OUT_NAME", "stock_raw_samples.jsonl")
VLLM_IMAGE_TAG = os.environ.get("HALO_VLLM_IMAGE", "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
GPU = os.environ.get("HALO_MODAL_GPU", "H100!")
CODE = "/opt/halo-comp"
TEMPLATES = "/opt/halo-templates"
CACHE = "/mnt/halo"
IGNORE = ["**/__pycache__", "**/*.pyc", "**/.pytest_cache", "**/node_modules"]

STOCK_WEIGHTS = "Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0"
RFT1_OUT_DIR = f"{CACHE}/rft1"

app = modal.App("halo-rft1-stock-sample")
volume = modal.Volume.from_name("halo-comp-cache", create_if_missing=True, version=2)

_eval_env = {
    "HF_HOME": f"{CACHE}/hf",
    "HF_HUB_ENABLE_HF_TRANSFER": "0",
    "AGENTRUN_NODE_CACHE": f"{CACHE}/node",
    "HALO_ROOT": CODE,
    "PYTHONPATH": f"{CODE}:{CODE}/halo_env:{CODE}/worlds:{CODE}/bridge:{CODE}/recipe",
}

sample_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        "ln -sf /usr/bin/python3 /usr/local/bin/python",
        "python3 -m pip install --break-system-packages 'modal==1.5.0'",
    )
    .env(_eval_env)
    .add_local_dir(VALID1_WT / "worlds", f"{CODE}/worlds", ignore=IGNORE)
    .add_local_dir(VALID1_WT / "bridge", f"{CODE}/bridge", ignore=IGNORE)
    .add_local_dir(VALID1_WT / "halo_env", f"{CODE}/halo_env", ignore=IGNORE)
    .add_local_dir(HALO_ROOT / "jinja-templates", TEMPLATES)
    .add_local_dir(HALO_ROOT / "jinja-templates", f"{CODE}/jinja-templates")
    .add_local_file(TASKS_FILE, f"{CODE}/rft1_tasks.jsonl")
    .add_local_python_source("rft1_sample_modal")
)


def _sample_one(base_url: str, model: str, task_idx: int, task: dict, sample_idx: int, temperature: float) -> dict:
    payload = {
        "model": model,
        "messages": task["messages"],
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": 4096,
        "seed": 10000 + task_idx * 100 + sample_idx,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        ch = body["choices"][0]
        return {
            "task_id": task["task_id"],
            "bucket": task["bucket"],
            "family_id": task["family_id"],
            "app": task["app"],
            "seed": task["seed"],
            "sample_idx": sample_idx,
            "temperature": temperature,
            "content": ch["message"].get("content") or "",
            "finish_reason": ch.get("finish_reason"),
            "usage": body.get("usage"),
            "latency_s": round(time.monotonic() - t0, 2),
            "error": None,
        }
    except Exception as e:
        return {
            "task_id": task["task_id"],
            "bucket": task["bucket"],
            "family_id": task["family_id"],
            "app": task["app"],
            "seed": task["seed"],
            "sample_idx": sample_idx,
            "temperature": temperature,
            "content": "",
            "finish_reason": None,
            "usage": None,
            "latency_s": round(time.monotonic() - t0, 2),
            "error": repr(e)[:400],
        }


@app.function(
    image=sample_image,
    gpu=GPU,
    volumes={CACHE: volume},
    single_use_containers=True,
    timeout=60 * 60,
)
def rft1_sample_remote(temperature: float = 0.8, max_workers: int = 48) -> dict:
    sys.path.insert(0, CODE)
    sys.path.insert(0, f"{CODE}/halo_env")
    from halo_env import eval_command as ec

    t0 = time.monotonic()
    tasks = [json.loads(line) for line in Path(f"{CODE}/rft1_tasks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    jobs = [
        (ti, t, int(k))
        for ti, t in enumerate(tasks)
        for k in (t.get("sample_indices") or list(range(int(t["k_samples"]))))
    ]

    spec = ec.load_spec(Path(f"{CODE}/halo_env/cards/eval-q3b/spec.json"))
    tpl = ec.chat_template(spec, Path(CODE))
    facts = ec.pinned_facts(spec)
    source_path, weights_id = ec.resolve_weights(STOCK_WEIGHTS)
    argv = ec.server_argv(spec, str(source_path), tpl, port=8000, gpu_memory=0.90)

    out_dir = Path(RFT1_OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / OUT_NAME
    tmp_jsonl = out_dir / f"{OUT_NAME}.tmp"
    server_log = Path(tempfile.gettempdir()) / "vllm_rft1_sample.log"

    done = 0
    errors = 0
    with ec.Server(argv, server_log, port=8000, startup_timeout_s=600.0) as srv:
        startup_s = srv.startup_s
        t_gen = time.monotonic()
        with tmp_jsonl.open("w", encoding="utf-8") as f:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [
                    pool.submit(_sample_one, srv.root_url, facts["served_model_name"], ti, t, k, temperature)
                    for ti, t, k in jobs
                ]
                for fut in as_completed(futs):
                    row = fut.result()
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    done += 1
                    if row["error"]:
                        errors += 1
                    if done % 500 == 0 or done == len(jobs):
                        f.flush()
                        volume.commit()
                        print(f"[rft1-sample] {done}/{len(jobs)} errors={errors} elapsed={time.monotonic()-t_gen:.1f}s", flush=True)
        gen_s = round(time.monotonic() - t_gen, 1)

    tmp_jsonl.rename(out_jsonl)
    summary = {
        "status": "COMPLETE",
        "sampler_weights": STOCK_WEIGHTS,
        "weights_id": weights_id,
        "served_model_name": facts["served_model_name"],
        "temperature": temperature,
        "tasks": len(tasks),
        "total_jobs": len(jobs),
        "completed": done,
        "errors": errors,
        "vllm_startup_s": startup_s,
        "gen_s": gen_s,
        "wall_s": round(time.monotonic() - t0, 1),
        "out_path": str(out_jsonl),
        "container": os.environ.get("MODAL_TASK_ID"),
        "image_id": os.environ.get("MODAL_IMAGE_ID"),
    }
    (out_dir / "sample_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    print(f"RFT1_SAMPLE_COMPLETE {json.dumps(summary)}", flush=True)
    return summary


@app.local_entrypoint()
def run_rft1_sample_detached(temperature: float = 0.8, max_workers: int = 48) -> None:
    print(f"[rft1_sample_modal] launching detached STOCK Qwen3.8-27B RFT-1 sampler (temp={temperature}, workers={max_workers} -> /mnt/halo/rft1/)", flush=True)
    res = rft1_sample_remote.remote(temperature=temperature, max_workers=max_workers)
    print("RFT1_SAMPLE_RESULT", json.dumps(res), flush=True)
