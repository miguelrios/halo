"""Online GRPO on Modal: Halo's trainer and Halo's vLLM rollout server in one container, on two GPUs.

Halo runs online GRPO as two containers on one host (docker-compose.vllm.yml): the vLLM server image on one GPU, the
trainer image on the rest, HTTP for rollouts and an NCCL group for weight sync over 127.0.0.1. Modal gives a function
one image, and Halo's weight-sync rendezvous is IPv4-only (AF_INET, gethostbyname) while Modal's private container
network (i6pn) is IPv6, so two Modal functions cannot form the group as shipped. This file takes the other route: one
combined image. The trainer image stays as is; the server image's Python packages (vLLM 0.32.0 and its torch, with
Halo's patches, NCCL pin and parser plugins) go into a separate venv at /opt/vllm-venv, so neither stack sees the
other's torch. The server process gets the server image's environment (PYTHONPATH with Halo's sitecustomize patches,
VLLM_NCCL_SO_PATH, the V2 model runner), which also keeps the image identity the trainer's preflight checks.

    modal run modal_launch/grpo_modal.py::check                       # image check: serve a small model, read identity
    modal run modal_launch/grpo_modal.py::smoke                       # Halo's online GRPO smoke example, 1 + 1 GPUs

Every function has a timeout and the server dies with the function.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

HERE = Path(__file__).resolve().parent
WORK = HERE.parent

TRAIN_IMAGE_TAG = os.environ.get("HALO_TRAIN_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
VLLM_IMAGE_TAG = os.environ.get("HALO_VLLM_IMAGE", "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
GPU = os.environ.get("HALO_MODAL_GPU", "H100")

VENV = "/opt/vllm-venv"
SITE = f"{VENV}/lib/python3.12/site-packages"
SERVER_SITE = "/usr/local/lib/python3.12/dist-packages"  # where the server image keeps its packages
CODE = "/opt/halo-comp"
IGNORE = ["**/__pycache__", "**/*.pyc", "**/.pytest_cache", "data", "**/node_modules"]

app = modal.App("halo-comp-grpo")
volume = modal.Volume.from_name("halo-comp-cache", create_if_missing=True, version=2)
CACHE = "/mnt/halo"

combined_base = (
    modal.Image.from_registry(TRAIN_IMAGE_TAG)
    .entrypoint([])
    .run_commands("pip install 'whitehalo==1.3.0'", f"python3 -m venv --without-pip {VENV}")
    .dockerfile_commands(
        [
            f"COPY --from={VLLM_IMAGE_TAG} {SERVER_SITE} {SITE}",
            f"COPY --from={VLLM_IMAGE_TAG} /opt/vllm_patches /opt/vllm_patches",
            f"COPY --from={VLLM_IMAGE_TAG} /opt/nccl_compat /opt/nccl_compat",
            f"COPY --from={VLLM_IMAGE_TAG} /opt/gpt_oss_text_tool_parser.py /opt/gpt_oss_reasoning_parser.py /opt/",
            f"COPY --from={VLLM_IMAGE_TAG} /usr/local/bin/vllm {VENV}/bin/vllm",
        ]
    )
    # .pth files and the CLI shebang name the server image's site dir; point them at the venv's.
    .run_commands(
        f"grep -l '{SERVER_SITE}' {SITE}/*.pth 2>/dev/null | xargs -r sed -i 's|{SERVER_SITE}|{SITE}|g'",
        f"sed -i '1s|.*|#!{VENV}/bin/python3|' {VENV}/bin/vllm",
        f"cd / && env -i PATH=/usr/bin:/bin PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat {VENV}/bin/python3 -c "
        "'import sys, vllm, torch; print(\"server stack\", vllm.__version__, torch.__version__, sys.prefix)'",
        "python3 -c 'import torch, halo; print(\"trainer stack\", torch.__version__, halo.__file__)'",
    )
    .env(
        {
            "HF_HOME": f"{CACHE}/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": f"/workspace:{CODE}/halo_env:{CODE}/worlds:{CODE}/bridge",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)


def with_code(image: modal.Image) -> modal.Image:
    """The local code layers, added last (Modal allows no build step after a local mount)."""
    return (image.add_local_dir(WORK / "worlds", f"{CODE}/worlds", ignore=IGNORE)
            .add_local_dir(WORK / "bridge", f"{CODE}/bridge", ignore=IGNORE)
            .add_local_dir(WORK / "halo_env", f"{CODE}/halo_env", ignore=IGNORE))


combined_image = with_code(combined_base)

# fla refuses its gated chunk backward (chunk_bwd_dqkwg) on Hopper under Triton >= 3.4.0, < 3.7.1 (fla #640) unless
# tilelang is installed; Qwen3.8's gated-delta layers hit it on the first backward. Installed with the trainer's torch
# and triton held at their image versions, so nothing else in the stack moves.
combined_base_tilelang = combined_base.run_commands(
    "python3 -c 'import torch, triton; print(f\"torch=={torch.__version__}\\ntriton=={triton.__version__}\")' > /tmp/pins.txt",
    # --no-deps: a resolve against torch's declared requirements downgrades the image's NCCL (2.31.2 -> 2.28.9) and
    # cuBLAS (13.8 -> 13.1). tilelang's other deps are already in the image except these two pure-Python/z3 wheels.
    "cat /tmp/pins.txt && pip install --no-deps 'tilelang==0.1.16' cloudpickle 'z3-solver>=4.13.0,<4.15.5' -c /tmp/pins.txt",
    "pip check 2>&1 | grep -i 'tilelang\\|nccl\\|cublas' || true",
    # Fail the build if the install moved torch or triton (lead E-BAKE16).
    "python3 -c 'import torch, triton; print(f\"torch=={torch.__version__}\\ntriton=={triton.__version__}\")' > /tmp/pins_after.txt"
    " && diff /tmp/pins.txt /tmp/pins_after.txt && echo 'torch/triton unchanged'",
    "python3 -c 'import importlib.metadata as m; print(\"nccl\", m.version(\"nvidia-nccl-cu13\"), \"cublas\", m.version(\"nvidia-cublas\"))'",
    "python3 -c 'import torch, triton, tilelang, fla; print(\"tilelang stack\", torch.__version__, triton.__version__, "
    "tilelang.__version__, fla.__version__)'",
)

# The NCCL recipe docker-compose.vllm.yml sets on both services (no fabric, socket net, NVLink P2P).
NCCL_ENV = {"NCCL_DEBUG": "WARN", "NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_P2P_LEVEL": "NVL"}


def server_env(gpus: str) -> dict:
    """The server image's environment, not the trainer's: its CUDA libs, Halo's patches, its NCCL."""
    keep = {k: v for k, v in os.environ.items() if k in ("HOME", "HF_HOME", "HF_HUB_ENABLE_HF_TRANSFER", "TMPDIR",
                                                          "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES")}
    return {
        **keep,
        **NCCL_ENV,
        "PATH": f"{VENV}/bin:/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LD_LIBRARY_PATH": "/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib",
        "CUDA_HOME": "/usr/local/cuda",
        "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
        "VLLM_NCCL_SO_PATH": f"{SITE}/nvidia/nccl/lib/libnccl.so.2",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
        "VLLM_ENABLE_CUDA_COMPATIBILITY": "0",
        "CUDA_VISIBLE_DEVICES": gpus,
    }


def start_server(model: str, gpus: str, port: int, log: Path, extra: list[str]) -> subprocess.Popen:
    """docker-compose.vllm.yml's `vllm serve` command line, with its load-bearing flags."""
    cmd = [f"{VENV}/bin/python3", f"{VENV}/bin/vllm", "serve", model, "--host", "127.0.0.1", "--port", str(port),
           "--tensor-parallel-size", "1", "--gpu-memory-utilization", "0.85", "--dtype", "auto",
           "--weight-transfer-config", '{"backend": "nccl"}', "--moe-backend", "triton",
           "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching", *extra]
    return subprocess.Popen(cmd, env=server_env(gpus), stdout=log.open("w"), stderr=subprocess.STDOUT, cwd="/tmp")


def wait_health(proc: subprocess.Popen, port: int, timeout_s: int) -> float:
    import urllib.request

    t = time.monotonic()
    while time.monotonic() - t < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode} before /health")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
            return round(time.monotonic() - t, 1)
        except Exception:
            time.sleep(3)
    raise TimeoutError(f"no /health after {timeout_s}s")


def _get(url: str) -> str:
    import urllib.request

    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read().decode()


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()


@app.function(image=combined_image, gpu=GPU, volumes={CACHE: volume}, timeout=30 * 60)
def check_remote(model: str) -> dict:
    """Serve ``model`` from the venv, read the image identity on /server_info, generate a few tokens."""
    import urllib.request

    out: dict = {}
    log = Path("/tmp/server.log")
    proc = start_server(model, "0", 8000, log, [])
    try:
        out["health_s"] = wait_health(proc, 8000, 900)
        info = json.loads(_get("http://127.0.0.1:8000/server_info"))
        flat = json.dumps(info)
        i = flat.find("VLLM_HALO_PATCHES")
        out["identity"] = flat[i:i + 300] if i >= 0 else None
        body = json.dumps({"model": model, "prompt": "2 + 3 =", "max_tokens": 8, "temperature": 0}).encode()
        req = urllib.request.Request("http://127.0.0.1:8000/v1/completions", body, {"Content-Type": "application/json"})
        out["completion"] = json.loads(urllib.request.urlopen(req, timeout=60).read())["choices"][0]["text"]
    except Exception as e:  # noqa: BLE001 - report, the log tail says why
        out["error"] = repr(e)
    finally:
        _stop(proc)
        out["server_log_tail"] = log.read_text()[-8000:] if log.exists() else ""
        volume.commit()
    return out


@app.local_entrypoint()
def check(model: str = "Qwen/Qwen3-0.6B") -> None:
    t = time.monotonic()
    res = check_remote.remote(model)
    tail = res.pop("server_log_tail")
    print(json.dumps(res, indent=1))
    if "error" in res:
        print(tail)
    print(f"wall {time.monotonic() - t:.0f}s")


@app.function(image=combined_image, gpu=f"{GPU}:2", volumes={CACHE: volume}, timeout=2 * 3600)
def smoke_remote(config: str, model: str, tag: str, overrides: list[str], server_extra: list[str]) -> dict:
    """Server on GPU 0, Halo's online GRPO trainer (torchrun, 1 process) on GPU 1, as Halo's smoke example launches."""
    out_dir = Path(f"{CACHE}/grpo/{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    slog, tlog = out_dir / "server.log", out_dir / "train.log"
    res: dict = {"tag": tag}
    t0 = time.monotonic()
    proc = start_server(model, "0", 8000, slog, server_extra)
    try:
        res["server_health_s"] = wait_health(proc, 8000, 1200)
        cmd = ["torchrun", "--nproc_per_node=1", "scripts/training/grpo/online.py", config,
               f"--output_dir={out_dir}/ckpt", "--vllm_server_host=127.0.0.1", "--vllm_server_port=8000", *overrides]
        res["cmd"] = " ".join(cmd)
        t = time.monotonic()
        with tlog.open("w") as f:
            p = subprocess.run(cmd, cwd="/workspace", stdout=f, stderr=subprocess.STDOUT, timeout=90 * 60,
                               env={**os.environ, **NCCL_ENV, "CUDA_VISIBLE_DEVICES": "1"})
        res["train_rc"], res["train_s"] = p.returncode, round(time.monotonic() - t, 1)
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
    finally:
        _stop(proc)
        res["wall_s"] = round(time.monotonic() - t0, 1)
        res["server_log_tail"] = slog.read_text()[-6000:] if slog.exists() else ""
        res["train_log_tail"] = tlog.read_text()[-20000:] if tlog.exists() else ""
        volume.commit()
    return res


@app.local_entrypoint()
def smoke(config: str = "examples/grpo/online/qwen3/online-grpo-qwen3-4b-smoke.yaml",
          model: str = "Qwen/Qwen3-4B-Instruct-2507", overrides: str = "", out: str = "results/grpo") -> None:
    tag = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    t = time.monotonic()
    res = smoke_remote.remote(config, model, tag, overrides.split() if overrides else [], [])
    res["local_wall_s"] = round(time.monotonic() - t, 1)
    d = WORK / out
    d.mkdir(parents=True, exist_ok=True)
    (d / f"smoke__{tag}.train.log").write_text(res.pop("train_log_tail"))
    (d / f"smoke__{tag}.server.log").write_text(res.pop("server_log_tail"))
    (d / f"smoke__{tag}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))
    print((d / f"smoke__{tag}.train.log").read_text()[-4000:])
