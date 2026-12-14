#!/usr/bin/env python3
"""Recorded, never gating: how much of the LoRA delta survives the bf16 fold, per target module.

    python3 recipe/fold_check.py <base snapshot dir> <adapter dir> <merged dir>

The merge stage runs it after the gates and prints its record; its exit status and numbers decide nothing. A fold can
be exact (``resid`` equal to ``round_loss``) and still drop most of a small adapter's delta, because each element under
half a bf16 ulp of its weight rounds back to the base value. That is a property of the adapter's size, which this
measures, not a merge fault (the merge's gates are chain_check's identity and weight checks). Prints one FOLD_DIAG
{json} line. For every adapter target W (base), M (merged), delta = scale * B @ A in fp32:
  resid      ||M - (W + delta)|| / ||delta||          what the fold lost against exact arithmetic
  round_loss ||bf16(W + delta) - (W + delta)|| / ||delta||   what rounding alone must lose (the floor for resid)
  sub_ulp    share of delta elements smaller than half a bf16 ulp of W (they round back to W)
"""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def index(d: Path) -> dict:
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                out[k] = f
    return out


def get(idx: dict, key: str, dev: str):
    with safe_open(str(idx[key]), "pt", device=dev) as h:
        return h.get_tensor(key)


def main(base: str, adapter: str, merged: str) -> dict:
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    a_dir = Path(adapter)
    cfg = json.loads((a_dir / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / (cfg["r"] ** 0.5 if cfg.get("use_rslora") else cfg["r"])
    mods: dict = {}
    with safe_open(str(a_dir / "adapter_model.safetensors"), "pt", device=dev) as h:
        for k in h.keys():
            if ".lora_" in k:
                m, half = k.removeprefix("base_model.model.").rsplit(".lora_", 1)
                mods.setdefault(m, {})[half[0]] = h.get_tensor(k).float()
    bi, mi = index(Path(base)), index(Path(merged))
    rows, missing = [], []
    for m, ab in sorted(mods.items()):
        key = f"{m}.weight"
        if key not in bi or key not in mi:
            missing.append(m)
            continue
        w, mw = get(bi, key, dev), get(mi, key, dev)
        delta = (ab["B"] @ ab["A"]) * scale
        exact = w.float() + delta
        dn = delta.norm().item()
        ulp = torch.pow(2.0, torch.floor(torch.log2(w.float().abs().clamp_min(1e-30))) - 7)
        rows.append({
            "module": m,
            "equal_to_base": bool(torch.equal(w, mw)),
            "changed_fraction": (w != mw).float().mean().item(),
            "delta_norm": dn,
            "delta_abs_mean": delta.abs().mean().item(),
            "resid": (mw.float() - exact).norm().item() / dn if dn else None,
            "round_loss": (exact.to(w.dtype).float() - exact).norm().item() / dn if dn else None,
            "sub_ulp": (delta.abs() < ulp / 2).float().mean().item(),
        })
        del w, mw, delta, exact, ulp
    def q(key):
        v = sorted(r[key] for r in rows if r[key] is not None)
        return {"min": v[0], "median": v[len(v) // 2], "max": v[-1]} if v else None
    tot = sum(r["delta_norm"] ** 2 for r in rows) or 1.0
    return {
        "n_targets": len(mods), "n_checked": len(rows), "missing": missing, "scale": scale,
        "n_equal_to_base": sum(r["equal_to_base"] for r in rows),
        "resid": q("resid"), "round_loss": q("round_loss"), "sub_ulp": q("sub_ulp"),
        "changed_fraction": q("changed_fraction"), "delta_abs_mean": q("delta_abs_mean"),
        "resid_delta_weighted": (sum((r["resid"] or 0) ** 2 * r["delta_norm"] ** 2 for r in rows) / tot) ** 0.5,
        "worst": sorted(rows, key=lambda r: -(r["resid"] or 0))[:5],
    }


if __name__ == "__main__":
    res = main(*sys.argv[1:4])
    print("FOLD_DIAG " + json.dumps(res), flush=True)
