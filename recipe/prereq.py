#!/usr/bin/env python3
"""Host check before the stages: the train image is the one the runtime lock was read on, and CUDA starts on every GPU.

    python3 recipe/prereq.py     # from the fork root, after setup (recipe/README.md)

It reads TRAIN_IMAGE from recipe/qwen3.8-27b/compose.env and runs `docker`, nothing else. It exits non-zero and says
why when:
- compose.env's train image digest isn't the one runtime_lock.json was read on, or docker can't get that digest;
- CUDA init fails inside the train image. Error 802 ("system not yet initialized") on an NVSwitch (SXM) host means
  nvidia-fabricmanager isn't running: the message gives its state from `systemctl is-active`. The recipe never starts a
  system service on your host. Start it yourself (`sudo systemctl start nvidia-fabricmanager`), then rerun this;
- a GPU fails a one-element op, or the host has fewer than the 3 GPUs the recipe uses.

It prints one `PREREQ_CHECK {json}` line with what it found, including whether the train image carries Node (it
doesn't; the bridge fetches its pinned Node on first use). Standard library only.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

RECIPE = Path(__file__).resolve().parent
LOCK = RECIPE / "runtime_lock.json"
COMPOSE_ENV = RECIPE / "qwen3.8-27b" / "compose.env"
GPUS_NEEDED = 3  # trainer on 0 and 1, the vLLM server on 2
FM_802 = "CUDA 802: nvidia-fabricmanager is {state}; on NVSwitch (SXM) boxes it must be active"

# Runs inside the train image. cuInit's own return code tells 802 apart from other failures; torch then touches
# every device.
PROBE = r"""
import ctypes, sys
try:
    cuda = ctypes.CDLL("libcuda.so.1")
except OSError as e:
    print("CUINIT nolib", str(e)[:200]); sys.exit(0)
rc = cuda.cuInit(0)
print("CUINIT", rc)
if rc != 0:
    sys.exit(0)
n = ctypes.c_int()
cuda.cuDeviceGetCount(ctypes.byref(n))
print("CUDEVICES", n.value)
import torch
for i in range(torch.cuda.device_count()):
    try:
        torch.ones(1, device=f"cuda:{i}").sum().item()
        print("GPU", i, "ok")
    except Exception as e:
        print("GPU", i, "FAIL", repr(e)[:300])
"""

Run = Callable[[list], subprocess.CompletedProcess]


class PrereqError(SystemExit):
    def __init__(self, msg: str) -> None:
        super().__init__(f"prereq: FAIL: {msg}")


def _run(cmd: list) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=1800)


def compose_value(text: str, key: str) -> str:
    for line in text.splitlines():
        if line.startswith(key + "="):
            return line.split("=", 1)[1].strip().strip('"')
    raise PrereqError(f"{COMPOSE_ENV.name} sets no {key}")


def check_image(ref: str, lock: dict, run: Run = _run) -> dict:
    """compose.env's train image is the lock's digest, and docker holds exactly that digest under it."""
    want = lock["image_digest"]
    pinned = ref.split("@", 1)[1] if "@" in ref else ""
    if pinned != want:
        raise PrereqError(f"compose.env's TRAIN_IMAGE pins {pinned or 'no digest'}; {LOCK.name} was read on "
                          f"{lock['image']}@{want}")
    fmt = ["docker", "image", "inspect", "--format", "{{json .RepoDigests}}", ref]
    got = run(fmt)
    pulled = False
    if got.returncode != 0:
        pull = run(["docker", "pull", "-q", ref])
        if pull.returncode != 0:
            raise PrereqError(f"docker can't pull {ref}, the digest {LOCK.name} was read on: "
                              f"{(pull.stderr or pull.stdout).strip()[-400:]}")
        pulled, got = True, run(fmt)
    digests = re.findall(r"sha256:[0-9a-f]{64}", got.stdout or "")
    if want not in digests:
        raise PrereqError(f"the train image resolves to {digests or 'no digest'}; {LOCK.name} was read on {want}")
    return {"train_image": ref, "digest_ok": True, "pulled": pulled}


def check_gpus(ref: str, run: Run = _run) -> dict:
    """CUDA init and a one-element op on every GPU, inside the train image."""
    # The image's own entrypoint, as the stages run it: on a host whose kernel driver is older than the image's CUDA,
    # NVIDIA's entrypoint turns on CUDA forward compatibility, and a probe that skips it tests the wrong libcuda.
    p = run(["docker", "run", "--rm", "--gpus", "all", ref, "python3", "-c", PROBE])
    out = p.stdout or ""
    m = re.search(r"^CUINIT (\S+)", out, re.M)
    if p.returncode != 0 or not m:
        raise PrereqError(f"the CUDA probe didn't run in {ref} (rc {p.returncode}): {(p.stderr or out).strip()[-600:]}")
    if m.group(1) == "802":
        fm = run(["systemctl", "is-active", "nvidia-fabricmanager"])
        state = (fm.stdout or "").strip() or "unknown"
        raise PrereqError(FM_802.format(state=state))
    if m.group(1) != "0":
        raise PrereqError(f"CUDA init failed in {ref}: cuInit returned {m.group(1)}")
    failed = re.findall(r"^GPU (\d+) FAIL (.*)$", out, re.M)
    ok = re.findall(r"^GPU (\d+) ok$", out, re.M)
    if failed:
        raise PrereqError(f"GPU {failed[0][0]} failed a one-element op: {failed[0][1]}")
    if len(ok) < GPUS_NEEDED:
        raise PrereqError(f"{len(ok)} GPU(s) answered; the recipe uses {GPUS_NEEDED}")
    return {"gpus_ok": len(ok)}


def node_in_image(ref: str, run: Run = _run) -> str:
    p = run(["docker", "run", "--rm", ref, "sh", "-c", "command -v node >/dev/null && node --version || echo none"])
    return (p.stdout or "").strip().splitlines()[-1] if p.returncode == 0 and p.stdout.strip() else "unknown"


def main(argv: list | None = None, run: Run = _run) -> int:
    lock = json.loads(LOCK.read_text())
    ref = compose_value(COMPOSE_ENV.read_text(), "TRAIN_IMAGE")
    record = {**check_image(ref, lock, run), **check_gpus(ref, run), "node_in_train_image": node_in_image(ref, run)}
    print("PREREQ_CHECK " + json.dumps(record), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
