"""Modal launcher SKETCH for the compile-env runs. Not run, not tested against Modal; read it before launching anything.

    modal run halo_env/launch/modal_launch.py::grpo --config halo_env/configs/grpo-qwen3-8b-compile-lora.yaml
    modal run halo_env/launch/modal_launch.py::sft  --config halo_env/configs/sft-qwen3-8b-lora.yaml
    modal run halo_env/launch/modal_launch.py::evaluate --model Qwen/Qwen3-8B --mode emit

Layout. Halo keeps the trainer and the rollout servers in separate images (each pins its own torch), so a GRPO run is
two containers: 4 GPUs of vLLM servers on ``halo:vllm-0.32.0-1.3.0`` and 4 trainer GPUs on ``halo:hopper-1.3.0``, the
same release. They talk over Modal's private network (``i6pn``): HTTP for rollouts and an NCCL group for the weight
sync, which runs on sockets (no InfiniBand between containers). Each container gets the three packages of this
entry (halo_env, worlds, bridge) mounted at /entry and on PYTHONPATH.

Keys. None is written here. The Hub token (gated models only) and a White Circle key (only if the config enables that
term) come from Modal secrets named on the command line, read from the environment inside the container, never
printed. Checkpoints and the datasets go to a Modal volume.

To verify before a first launch (marked VERIFY below): the i6pn address lookup, that vLLM binds and serves on it,
that the NCCL group forms across the two containers with the socket transport, and the GPU names Modal offers.
"""

from __future__ import annotations

import os
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

import modal

RELEASE = "1.3.0"
TRAIN_IMAGE = f"public.ecr.aws/whitecircle/halo:hopper-{RELEASE}"
VLLM_IMAGE = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{RELEASE}"
HALO_IN_IMAGE = "/workspace"                      # the image's Halo checkout (its release tag)
ENTRY = "/entry"
WORK = Path(__file__).resolve().parents[2]         # the directory holding halo_env/, worlds/, bridge/
GPU = "H100"                                       # VERIFY: Modal's name for the Hopper GPU type

NCCL_SOCKETS = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_SOCKET_IFNAME": "^docker,veth,lo"}


def _with_entry(image: modal.Image) -> modal.Image:
    for name in ("halo_env", "worlds", "bridge"):
        image = image.add_local_dir(str(WORK / name), f"{ENTRY}/{name}", ignore=["**/__pycache__", "**/results", "**/data"])
    return image.env({"PYTHONPATH": f"{ENTRY}/halo_env:{ENTRY}/worlds:{ENTRY}/bridge:{HALO_IN_IMAGE}"})


train_image = _with_entry(modal.Image.from_registry(TRAIN_IMAGE))
vllm_image = _with_entry(modal.Image.from_registry(VLLM_IMAGE))
volume = modal.Volume.from_name("agentrun-compile", create_if_missing=True)
rendezvous = modal.Dict.from_name("agentrun-compile-rendezvous", create_if_missing=True)
app = modal.App("agentrun-compile")
VOL = "/vol"


def _secrets() -> list[modal.Secret]:
    """Secret names from the launching shell (MODAL_SECRETS=hf,whitecircle); their values never pass through here."""
    names = [n for n in os.environ.get("MODAL_SECRETS", "").split(",") if n]
    return [modal.Secret.from_name(n) for n in names]


def _i6pn_address() -> str:
    """VERIFY: the container's private IPv6 address on Modal's i6pn network."""
    infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET6)
    return next(addr[4][0] for addr in infos if not addr[4][0].startswith("fe80"))


def _run(cmd: list[str], **kw) -> subprocess.Popen:
    print("+", shlex.join(cmd), flush=True)
    return subprocess.Popen(cmd, **kw)


def _vllm_cmd(model: str, port: int, *, chat_template: str | None, extra: list[str]) -> list[str]:
    cmd = [
        "vllm", "serve", model, "--host", "::", "--port", str(port), "--tensor-parallel-size", "2",
        "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
        "--weight-transfer-config", '{"backend":"nccl"}', "--enable-prefix-caching",
    ]  # fmt: skip
    if chat_template:
        cmd += ["--chat-template", f"{HALO_IN_IMAGE}/{chat_template}"]
    return cmd + extra


def _wait_ready(url: str, timeout_s: float = 1800) -> None:
    import urllib.request

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5):
                return
        except OSError:
            time.sleep(10)
    raise TimeoutError(f"{url} not healthy after {timeout_s} s")


# --- rollout servers (vLLM image) --------------------------------------------------------------------------------


@app.function(image=vllm_image, gpu=f"{GPU}:4", i6pn=True, timeout=24 * 3600, volumes={VOL: volume}, secrets=_secrets())
def serve(run_id: str, model: str, chat_template: str | None = None, extra: list[str] | None = None) -> None:
    """Two servers (TP=2 each) on ports 8000/8001; publishes their address and serves until the run says done."""
    env = {**os.environ, **NCCL_SOCKETS, "HF_HOME": f"{VOL}/hf"}
    procs = []
    for i, port in enumerate((8000, 8001)):
        gpus = f"{2 * i},{2 * i + 1}"
        cmd = _vllm_cmd(model, port, chat_template=chat_template, extra=extra or [])
        procs.append(_run(cmd, env={**env, "CUDA_VISIBLE_DEVICES": gpus}))
    host = _i6pn_address()
    for port in (8000, 8001):
        _wait_ready(f"http://[{host}]:{port}")
    rendezvous[run_id] = {"host": host, "ports": [8000, 8001]}
    while not rendezvous.get(f"{run_id}/done"):
        if any(p.poll() is not None for p in procs):
            raise RuntimeError("a vLLM server exited")
        time.sleep(30)
    for p in procs:
        p.terminate()


# --- training (Halo image) ---------------------------------------------------------------------------------------


def _point_config_at(config: Path, host: str, out: Path) -> Path:
    """The config with rollout_server_configs and the env's node_base_url on the server container's address."""
    import yaml

    body = yaml.safe_load(config.read_text())
    body["rollout_server_configs"] = [
        {"url": f"http://[{host}]:{8000 + i}", "group_port": 51216 + i} for i in range(2)
    ]
    kwargs = body.setdefault("environment_kwargs", {})
    if kwargs.get("node_adapters", "openai") == "openai":
        kwargs["node_base_url"] = f"http://[{host}]:8000/v1"
    body["output_dir"] = f"{VOL}/checkpoints/{config.stem}"
    out.write_text(yaml.safe_dump(body, sort_keys=False))
    return out


@app.function(image=train_image, gpu=f"{GPU}:4", i6pn=True, timeout=24 * 3600, volumes={VOL: volume}, secrets=_secrets())
def grpo(config: str, server_flags: str = "", n: int = 64, n_test: int = 8, k_unseen: int = 4) -> None:
    import yaml

    run_id = f"grpo-{int(time.time())}"
    cfg = Path(config) if config.startswith("/") else Path(ENTRY) / config  # e.g. halo_env/configs/<name>.yaml
    body = yaml.safe_load(cfg.read_text())
    template = body.get("chat_template")
    serve.spawn(run_id, body["model_name_or_path"], template, shlex.split(server_flags))
    data = Path(VOL) / "data" / "compile-grpo"
    if not data.exists():
        subprocess.run(
            [sys.executable, "-m", "halo_env.dataset", "--grpo", "--n", str(n), "--n_test", str(n_test),
             "--k_unseen", str(k_unseen), "--out", str(data)], check=True,
        )  # fmt: skip
    while run_id not in rendezvous:
        time.sleep(15)
    host = rendezvous[run_id]["host"]
    local = _point_config_at(cfg, host, Path("/tmp") / cfg.name)
    env = {**os.environ, **NCCL_SOCKETS, "DIST_NCCL_TIMEOUT_MINUTES": "60", "HF_HOME": f"{VOL}/hf", "HALO_ROOT": HALO_IN_IMAGE}
    try:
        subprocess.run(
            ["torchrun", "--nproc_per_node=4", f"{ENTRY}/halo_env/scripts/train_compile_grpo.py", str(local),
             f"--dataset={data}"], cwd=HALO_IN_IMAGE, env=env, check=True,
        )  # fmt: skip
    finally:
        rendezvous[f"{run_id}/done"] = True
        volume.commit()


@app.function(image=train_image, gpu=f"{GPU}:8", timeout=12 * 3600, volumes={VOL: volume}, secrets=_secrets())
def sft(config: str, n: int = 24) -> None:
    cfg = Path(ENTRY) / config if not config.startswith("/") else Path(config)
    gptoss = "gptoss" in cfg.name
    data = Path(VOL) / "data" / ("compile-sft-gptoss.jsonl" if gptoss else "compile-sft.jsonl")
    cmd = [sys.executable, "-m", "halo_env.sft_data", "--n", str(n), "--out", str(data)]
    if gptoss:
        cmd += ["--thinking", "plan", "--reasoning_effort", "low"]
    subprocess.run(cmd, check=True)
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": f"{VOL}/hf"}
    hopper = ["--attn_implementation=eager", "--packing=false"] if gptoss else []
    subprocess.run(
        ["torchrun", "--nproc_per_node=8", "scripts/training/sft.py", str(cfg), f"--dataset={data}",
         f"--output_dir={VOL}/checkpoints/{cfg.stem}", *hopper], cwd=HALO_IN_IMAGE, env=env, check=True,
    )  # fmt: skip
    volume.commit()


@app.function(image=train_image, i6pn=True, timeout=6 * 3600, volumes={VOL: volume}, secrets=_secrets())
def evaluate(model: str, mode: str = "emit", splits: str = "dev heldout_family", n: int = 8, chat_template: str = "") -> None:
    """The eval command against a vLLM server in its own container; results land on the volume."""
    run_id = f"eval-{int(time.time())}"
    serve.spawn(run_id, model, chat_template or None, [])
    while run_id not in rendezvous:
        time.sleep(15)
    url = f"http://[{rendezvous[run_id]['host']}]:8000/v1"
    try:
        subprocess.run(
            [sys.executable, "-m", "halo_env.eval", "--base_url", url, "--model", model, "--mode", mode,
             "--splits", *splits.split(), "--n", str(n), "--out", f"{VOL}/results"],
            check=True,
        )  # fmt: skip
    finally:
        rendezvous[f"{run_id}/done"] = True
        volume.commit()
