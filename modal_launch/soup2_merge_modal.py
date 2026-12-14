"""CPU-only Modal streaming uniform 1/5 weight soup for SOUP-2 (RFT-1 s42..s46, shared parent 15cc4475).

0.00 training H100-h: averages all 5 RFT-1 Stage-2 fits in FP32 -> BF16 shard by shard, commits to
`/mnt/halo/models/20261210-soup2-rft1-5fit-uniform-Qwen3.8-27B`, and writes merge_record.json.
Evals then run via the standard bundle headline / local / probe / general_check launchers.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

VLLM_IMAGE_TAG = os.environ.get("HALO_VLLM_IMAGE", "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
CACHE = "/mnt/halo"

SOUP2_MEMBERS = [
    "models/20261210-062943-rft1-replace76-72step-s42-Qwen3.8-27B",
    "models/20261210-065820-rft1-replace76-72step-s43-Qwen3.8-27B",
    "models/20261210-062953-rft1-replace76-72step-s44-Qwen3.8-27B",
    "models/20261210-073446-rft1-replace76-72step-s45-Qwen3.8-27B",
    "models/20261210-073451-rft1-replace76-72step-s46-Qwen3.8-27B",
]
SOUP2_DEST_REL = "models/20261210-soup2-rft1-5fit-uniform-Qwen3.8-27B"
SOUP2_OUT_DIR = f"{CACHE}/soup2"

app = modal.App("halo-soup2-merge")
volume = modal.Volume.from_name("halo-comp-cache", create_if_missing=True, version=2)

cpu_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        "ln -sf /usr/bin/python3 /usr/local/bin/python",
        "python3 -m pip install --break-system-packages 'modal==1.5.0'",
    )
    .add_local_python_source("soup2_merge_modal")
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


@app.function(
    image=cpu_image,
    cpu=8,
    memory=32768,
    volumes={CACHE: volume},
    single_use_containers=True,
    timeout=30 * 60,
)
def soup2_merge_cpu_remote(prereg_sha: str) -> dict:
    """Exact CPU streaming uniform 1/5 weight average (fp32 accumulate -> bf16) over RFT-1 s42..s46."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.monotonic()
    for _attempt in range(3):
        try:
            volume.reload()
            break
        except Exception as _e:
            print(f"[soup2-merge] volume.reload attempt {_attempt+1} failed: {_e}", flush=True)
            if _attempt < 2:
                time.sleep(5)

    member_dirs = [Path(CACHE) / rel for rel in SOUP2_MEMBERS]
    for d in member_dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"Missing soup2 member on volume: {d}")

    dest_dir = Path(CACHE) / SOUP2_DEST_REL
    tmp_dir = Path(CACHE) / f"{SOUP2_DEST_REL}.tmp-{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    ref_dir = member_dirs[0]
    index = json.loads((ref_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = sorted(set(index["weight_map"].values()))

    n = len(member_dirs)
    inv_n = 1.0 / float(n)
    files_sha: dict[str, str] = {}
    total_delta_l2_sq = 0.0
    total_tensors = 0

    for shard in shards:
        ts0 = time.monotonic()
        handles = [safe_open(str(d / shard), framework="pt", device="cpu") for d in member_dirs]
        try:
            keys = sorted(handles[0].keys())
            for h in handles[1:]:
                if sorted(h.keys()) != keys:
                    raise ValueError(f"Shard {shard} key mismatch across soup2 members")
            out_tensors: dict[str, torch.Tensor] = {}
            for k in keys:
                t_ref = handles[0].get_tensor(k)
                dtype = t_ref.dtype
                if dtype.is_floating_point:
                    acc = t_ref.to(torch.float32)
                    for h in handles[1:]:
                        ti = h.get_tensor(k)
                        if ti.shape != t_ref.shape or ti.dtype != dtype:
                            raise ValueError(f"Tensor {k} shape/dtype mismatch")
                        acc.add_(ti.to(torch.float32))
                    acc.mul_(inv_n)
                    avg = acc.to(dtype)
                    diff = avg.to(torch.float32) - t_ref.to(torch.float32)
                    total_delta_l2_sq += float((diff * diff).sum().item())
                    out_tensors[k] = avg
                else:
                    out_tensors[k] = t_ref
                total_tensors += 1
            out_shard = tmp_dir / shard
            save_file(out_tensors, str(out_shard), metadata={"format": "pt"})
            files_sha[shard] = _sha256_file(out_shard)
            del out_tensors
            print(f"[soup2-merge] {shard} done in {time.monotonic() - ts0:.1f}s sha={files_sha[shard][:12]}", flush=True)
        finally:
            del handles

    for item in sorted(ref_dir.iterdir()):
        if item.name.endswith(".safetensors") or item.name == "crc32.txt":
            continue
        dst = tmp_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst)
        elif item.is_file():
            shutil.copy2(item, dst)
            files_sha[item.name] = _sha256_file(dst)

    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    tmp_dir.rename(dest_dir)

    manifest = "\n".join(f"{k}:{v}" for k, v in sorted(files_sha.items()))
    dir_sha = hashlib.sha256(manifest.encode("utf-8")).hexdigest()

    rec = {
        "status": "COMPLETE",
        "tag": "20261210-soup2-rft1-5fit-uniform-Qwen3.8-27B",
        "prereg_sha256": prereg_sha,
        "members": SOUP2_MEMBERS,
        "weights_uniform": [inv_n] * n,
        "dest_rel": SOUP2_DEST_REL,
        "shards": len(shards),
        "total_tensors": total_tensors,
        "delta_l2_vs_s42": round(total_delta_l2_sq ** 0.5, 6),
        "dir_sha256": dir_sha,
        "files_sha256": files_sha,
        "wall_s": round(time.monotonic() - t0, 1),
        "gpu_h100_h": 0.0,
        "container": os.environ.get("MODAL_TASK_ID"),
    }
    out_meta = Path(SOUP2_OUT_DIR)
    out_meta.mkdir(parents=True, exist_ok=True)
    (out_meta / "merge_record.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    print(f"SOUP2_MERGE_COMPLETE dest={SOUP2_DEST_REL} dir_sha={dir_sha[:12]} delta_vs_s42={rec['delta_l2_vs_s42']} wall_s={rec['wall_s']}", flush=True)
    return rec


@app.local_entrypoint()
def run_soup2_merge(prereg_sha: str, out_json: str = "") -> None:
    rec = soup2_merge_cpu_remote.remote(prereg_sha)
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print("SOUP2_MERGE_RESULT", json.dumps({k: rec[k] for k in ("status", "dest_rel", "dir_sha256", "delta_l2_vs_s42", "wall_s", "gpu_h100_h")}), flush=True)
