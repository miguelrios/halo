"""SOUP-2's merge on a local machine: the uniform average of N merged checkpoints that share one parent.

    python3 recipe/soup2_merge.py --members DIR [DIR ...] --out DIR [--record FILE]

The same arithmetic as modal_launch/soup2_merge_modal.py (sha256 e36d0293, the run that made SOUP-2), without Modal or
a volume: for every tensor of every shard, in the order the members are given, a floating tensor is accumulated in fp32,
multiplied by 1/N and cast back to its dtype; any other tensor is the first member's. Every non-weight file is the first
member's, except crc32.txt, which describes that member's shards and not the soup's. The record lists the members,
the uniform weights, the output files' sha256 and the directory digest (sha256 of the sorted ``name:sha256`` lines, as
the original run computed it). Since every member is the shared parent plus its own delta, the result is the parent plus
the mean delta (recipe/tests/test_soup2.py checks this on small tensors).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def soup(members: list[Path], out: Path) -> dict:
    """Write the uniform soup of ``members`` to ``out`` (a new directory) and return its record. Nothing is left at
    ``out`` when the members disagree on keys, shapes or dtypes."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.monotonic()
    members = [Path(m) for m in members]
    if len(members) < 2:
        raise ValueError("a soup needs at least two members")
    for d in members:
        if not (d / "model.safetensors.index.json").is_file():
            raise FileNotFoundError(f"{d} has no model.safetensors.index.json")
    if out.exists():
        raise FileExistsError(f"{out} already exists: one attempt per directory")
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        ref = members[0]
        shards = sorted(set(json.loads((ref / "model.safetensors.index.json").read_text())["weight_map"].values()))
        inv_n = 1.0 / float(len(members))
        files: dict[str, str] = {}
        delta_sq, tensors = 0.0, 0
        for shard in shards:
            handles = [safe_open(str(d / shard), framework="pt", device="cpu") for d in members]
            keys = sorted(handles[0].keys())
            if any(sorted(h.keys()) != keys for h in handles[1:]):
                raise ValueError(f"shard {shard}: key mismatch across members")
            out_tensors = {}
            for k in keys:
                t_ref = handles[0].get_tensor(k)
                if t_ref.dtype.is_floating_point:
                    acc = t_ref.to(torch.float32)
                    for h in handles[1:]:
                        ti = h.get_tensor(k)
                        if ti.shape != t_ref.shape or ti.dtype != t_ref.dtype:
                            raise ValueError(f"tensor {k}: shape/dtype mismatch across members")
                        acc.add_(ti.to(torch.float32))
                    acc.mul_(inv_n)
                    avg = acc.to(t_ref.dtype)
                    diff = avg.to(torch.float32) - t_ref.to(torch.float32)
                    delta_sq += float((diff * diff).sum().item())
                    out_tensors[k] = avg
                else:
                    out_tensors[k] = t_ref
                tensors += 1
            save_file(out_tensors, str(tmp / shard), metadata={"format": "pt"})
            files[shard] = sha256_file(tmp / shard)
        for item in sorted(ref.iterdir()):
            if item.name.endswith(".safetensors") or item.name == "crc32.txt":
                continue
            if item.is_dir():
                shutil.copytree(item, tmp / item.name)
            elif item.is_file():
                shutil.copy2(item, tmp / item.name)
                files[item.name] = sha256_file(tmp / item.name)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    tmp.rename(out)
    manifest = "\n".join(f"{k}:{v}" for k, v in sorted(files.items()))
    return {"status": "COMPLETE", "members": [str(m) for m in members], "weights_uniform": [inv_n] * len(members),
            "out": str(out), "shards": len(shards), "total_tensors": tensors,
            "delta_l2_vs_first": round(delta_sq ** 0.5, 6),
            "dir_sha256": hashlib.sha256(manifest.encode("utf-8")).hexdigest(), "files_sha256": files,
            "wall_s": round(time.monotonic() - t0, 1)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--record", default="", help="also write the record here (default: <out>.soup-record.json)")
    args = ap.parse_args(argv)
    rec = soup([Path(m) for m in args.members], Path(args.out))
    Path(args.record or f"{args.out}.soup-record.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("status", "shards", "total_tensors", "dir_sha256", "wall_s")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
