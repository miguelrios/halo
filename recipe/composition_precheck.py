#!/usr/bin/env python3
"""The composition pre-check of results/freeze-pins/composition-pin.md (49d07ff): concatenate two adapters with
recipe/cat_lora.py, fold the result onto P with Halo's stock streaming merger, and apply the pin's PASS rule.

    HALO_ROOT=<halo> python3 recipe/composition_precheck.py --base <P snapshot dir> --adapters <A1> <A2> \\
        --work <empty dir> [--json <record>]

The merger reads P from each adapter config's base_model_name_or_path at its recorded revision. --base must be that
snapshot; the byte checks below fail if it isn't. The script runs two merges into --work: cat/ folded to merged/, and
zero/ (cat/ with every lora_B zeroed) folded to zero_merged/. After each fold it restores P's serving files as
modal_launch/chain_check.py identity does before the pipeline serves a merge: the merger saves the adapters' tokenizer
and chat template over P's, and the restore puts back each of P's files in chain_check's RESTORE_FILES (tokenizer, chat
template, generation config, README) and deletes any file in its TOKENIZER_FILES that P lacks. The lists are
chain_check's own objects; the loop is restore() below (lead 12-02: chain_check.py stays untouched while the rung-3
pilot runs through it). The record lists what each restore did (``restore``, keyed as chain_check's record keys it).
Whether the adapters' tokenizer encodes the same as P's is chain_check identity's render gate, not this check's.

PASS iff every check passes. Any miss holds composition.
- configs: both source configs match (cat_lora's rule: base revision, target set, r, alpha, no rslora, DoRA or bias).
- inventory: the merged checkpoint holds P's tensor names, dtypes and shapes.
- non_targets: every tensor no adapter targets is byte-equal to P's.
- serving_assets: after the restore, every non-weight file of P's (config, generation config, tokenizer, chat
  template) is byte-equal in the merged dir. A non-tokenizer file the merge changed (config.json) is not restored and
  fails here. Files only the merge adds (original_adapter_config/) are listed, not failed.
- targets: for every target, ||folded - BF16(P.float() + s_1 B_1 A_1 + s_2 B_2 A_2)|| <= 1% of the FP32
  summed-delta norm ||s_1 B_1 A_1 + s_2 B_2 A_2||, with s_i = alpha_i / r_i read from each source adapter. The
  reference is built from the two original adapters, never from the concatenation, so a concatenation assembled wrong
  fails even when the merger folds it faithfully. A target whose summed delta is zero must equal P exactly.
- zero: the zero-delta fold reproduces every one of P's tensors byte for byte.
- negative_control: the first target (sorted by name) that the fold changed is refolded with adapter 2's
  contribution zeroed, BF16(P.float() + s_1 B_1 A_1), and measured against the same reference. It must FAIL the 1% bar.
  If it passes, the check has shown no power to see a lost adapter, and the pre-check fails.

Prints one ``COMPOSITION_PRECHECK {json}`` line. Exit 0 PASS, 1 FAIL, 2 could not run (a merge exited non-zero, or
an input is unreadable)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
TOL = 0.01


def _load_cat_lora():
    spec = importlib.util.spec_from_file_location("cat_lora", HERE / "cat_lora.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_chain_check():
    spec = importlib.util.spec_from_file_location("chain_check", HERE.parent / "modal_launch" / "chain_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cl = _load_cat_lora()
chain = _load_chain_check()
CHECKS = ("configs", "inventory", "non_targets", "serving_assets", "targets", "zero", "negative_control")


class CannotRun(Exception):
    """An input or a merge the check needs is missing or failed."""


def within(resid: float) -> bool:
    """The pin's bar: the relative residual is at most 1% of the FP32 summed-delta norm."""
    return resid <= TOL


def _index(d: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    files = sorted(Path(d).glob("*.safetensors"))
    if not files:
        raise CannotRun(f"{Path(d).name} holds no safetensors")
    for f in files:
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                out[k] = f
    return out


def _get(idx: dict[str, Path], key: str) -> torch.Tensor:
    with safe_open(str(idx[key]), "pt") as h:
        return h.get_tensor(key)


def _meta(idx: dict[str, Path]) -> dict[str, tuple[str, list[int]]]:
    out = {}
    for f in sorted(set(idx.values())):
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                s = h.get_slice(k)
                out[k] = (s.get_dtype(), list(s.get_shape()))
    return out


def _bytes_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _assets(d: Path) -> set[str]:
    return {p.relative_to(d).as_posix() for p in Path(d).rglob("*") if p.is_file()
            and not p.name.endswith(".safetensors") and not p.name.endswith(".safetensors.index.json")}


def _adapter(d: Path) -> tuple[float, dict[str, dict[str, torch.Tensor]]]:
    cfg = json.loads((Path(d) / cl.CONFIG).read_text())
    if cfg.get("use_rslora"):
        raise CannotRun(f"{Path(d).name} uses rslora")
    mods: dict[str, dict[str, torch.Tensor]] = {}
    for k, t in load_file(str(Path(d) / cl.WEIGHTS)).items():
        m = cl.KEY.match(k)
        if m:
            mods.setdefault(m["module"], {})[m["half"]] = t.float()
    return cfg["lora_alpha"] / cfg["r"], mods


def check(base: Path, adapters: Sequence[Path], merged: Path, zero_merged: Path) -> dict:
    base, merged, zero_merged = Path(base), Path(merged), Path(zero_merged)
    got: dict[str, dict] = {}
    try:
        cl.validate(adapters)
        got["configs"] = {"pass": True, "why": "both source configs and tensors match"}
    except cl.Refused as why:
        got["configs"] = {"pass": False, "why": str(why)}
    (s1, m1), (s2, m2) = (_adapter(a) for a in adapters)
    targets = sorted(set(m1) | set(m2))
    pi, mi, zi = _index(base), _index(merged), _index(zero_merged)
    pmeta, mmeta, zmeta = _meta(pi), _meta(mi), _meta(zi)
    keys = {m: f"{m}.weight" for m in targets}
    absent = sorted(k for k in keys.values() if k not in pi)
    inv_bad = sorted(k for k in set(pmeta) | set(mmeta) if pmeta.get(k) != mmeta.get(k))
    got["inventory"] = {"pass": not inv_bad and not absent, "differ": inv_bad, "targets_not_in_P": absent}

    others = sorted(set(pmeta) - set(keys.values()))
    differ = [k for k in others if k in mi and not _bytes_equal(_get(pi, k), _get(mi, k))]
    got["non_targets"] = {"pass": not differ and all(k in mi for k in others), "n": len(others), "differ": differ}

    pa, ma = _assets(base), _assets(merged)
    bad_assets = sorted(n for n in pa if n not in ma or (base / n).read_bytes() != (merged / n).read_bytes())
    got["serving_assets"] = {"pass": not bad_assets, "n": len(pa), "differ": bad_assets, "extra": sorted(ma - pa)}

    rows: dict[str, dict] = {}
    control_module = None
    for m in targets:
        k = keys[m]
        if k not in pi or k not in mi:
            rows[m] = {"resid": float("inf"), "pass": False, "why": "not stored under its own key"}
            continue
        p, f = _get(pi, k), _get(mi, k)
        d1 = s1 * (m1[m]["B"] @ m1[m]["A"]) if m in m1 else torch.zeros(p.shape)
        d2 = s2 * (m2[m]["B"] @ m2[m]["A"]) if m in m2 else torch.zeros(p.shape)
        delta = d1 + d2
        ref = (p.float() + delta).to(p.dtype)
        dn = delta.norm().item()
        if dn == 0:
            ok = _bytes_equal(f, p)
            rows[m] = {"resid": 0.0 if ok else float("inf"), "pass": ok, "delta_norm": 0.0}
        else:
            resid = (f.float() - ref.float()).norm().item() / dn
            rows[m] = {"resid": resid, "pass": within(resid), "delta_norm": dn,
                       "changed_fraction": (f != p).float().mean().item()}
        if control_module is None and not _bytes_equal(f, p) and dn:
            control_module = m
            faulted = (p.float() + d1).to(p.dtype)
            control_resid = (faulted.float() - ref.float()).norm().item() / dn
    got["targets"] = {"pass": bool(rows) and all(r["pass"] for r in rows.values()), "n": len(rows),
                      "max_resid": max((r["resid"] for r in rows.values()), default=None)}

    zbad = sorted(k for k in set(pmeta) | set(zmeta) if pmeta.get(k) != zmeta.get(k)
                  or not _bytes_equal(_get(pi, k), _get(zi, k)))
    got["zero"] = {"pass": not zbad, "differ": zbad}

    if control_module is None:
        got["negative_control"] = {"pass": False, "why": "no target changed: there is no module to refold"}
    else:
        failed_bar = not within(control_resid)
        got["negative_control"] = {"pass": failed_bar, "module": control_module, "zeroed": "adapter 2",
                                   "resid": control_resid,
                                   "why": ("the refold without adapter 2 fails the 1% bar, as it must" if failed_bar else
                                           "the refold without adapter 2 passes the 1% bar: the check can't see a lost adapter")}
    failed = [c for c in CHECKS if not got[c]["pass"]]
    return {"verdict": "FAIL" if failed else "PASS", "failed": failed, **got, "targets": rows,
            "targets_summary": got["targets"], "scales": [s1, s2], "bar": TOL}


def merge(adapter: Path, out: Path, halo_root: str) -> None:
    """Halo's stock streaming merger, as recipe/run_stage.py's merge stage runs it."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [halo_root, os.environ.get("PYTHONPATH")]))}
    cmd = [sys.executable, "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(adapter),
           "--output_dir", str(out), "--streaming"]
    p = subprocess.run(cmd, cwd=halo_root, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise CannotRun(f"the merge of {Path(adapter).name} exited {p.returncode}: {p.stderr[-800:]}")


def restore(base: Path, merged: Path) -> tuple[list[str], list[str]]:
    """chain_check identity's restore on a merged dir, with chain_check's own file lists: each of P's top-level files
    in RESTORE_FILES whose bytes the merge changed or dropped is copied back from P, and each top-level file in
    TOKENIZER_FILES that P lacks is deleted. Any other file the merge changed (config.json) stays as shipped, so
    serving_assets fails on it. Returns (restored, removed)."""
    base_aux, shipped = chain._aux_files(base), chain._aux_files(merged)
    restored, removed = [], []
    for name, sha in base_aux.items():
        if name in chain.RESTORE_FILES and shipped.get(name) != sha:
            shutil.copyfile((base / name).resolve(), merged / name)
            restored.append(name)
    for name in sorted(set(shipped) - set(base_aux)):
        if name in chain.TOKENIZER_FILES:
            (merged / name).unlink()
            removed.append(name)
    return restored, removed


def zero_adapter(src: Path, out: Path) -> None:
    """``src`` with every lora_B zeroed: a fold of it adds an exactly zero delta."""
    shutil.copytree(src, out)
    tensors = load_file(str(src / cl.WEIGHTS))
    save_file({k: torch.zeros_like(t) if ".lora_B." in k else t for k, t in tensors.items()}, str(out / cl.WEIGHTS))


def run(base: Path, adapters: Sequence[Path], work: Path, *, halo_root: str) -> dict:
    work = Path(work)
    if work.exists() and any(work.iterdir()):
        raise CannotRun(f"{work} is not empty")
    work.mkdir(parents=True, exist_ok=True)
    try:
        record_cat = cl.cat(Path(adapters[0]), Path(adapters[1]), work / "cat")
    except cl.Refused as why:
        return {"verdict": "FAIL", "failed": ["configs"], "configs": {"pass": False, "why": str(why)}}
    zero_adapter(work / "cat", work / "zero")
    restore_record = {}
    for adapter, out in (("cat", "merged"), ("zero", "zero_merged")):
        merge(work / adapter, work / out, halo_root)
        restored, removed = restore(Path(base), work / out)
        restore_record[out] = {"restored_from_base": restored, "removed": removed}
    record = check(base, adapters, work / "merged", work / "zero_merged")
    record["cat"] = record_cat
    record["restore"] = restore_record
    record["merged_dir_sha256"] = cl.dir_sha256(work / "merged")
    record["zero_merged_dir_sha256"] = cl.dir_sha256(work / "zero_merged")
    record["base_files_sha256"] = {n: cl.sha256(Path(base) / n) for n in sorted(_assets(Path(base)))}
    return record


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="P's snapshot dir, the base both adapters name")
    ap.add_argument("--adapters", nargs=2, required=True, metavar=("A1", "A2"))
    ap.add_argument("--work", required=True, help="an empty dir for cat/, zero/, merged/ and zero_merged/")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    halo_root = os.environ.get("HALO_ROOT")
    try:
        if not halo_root:
            raise CannotRun("set HALO_ROOT to the Halo checkout whose streaming merger folds the adapter")
        record = run(Path(args.base), [Path(a) for a in args.adapters], Path(args.work), halo_root=halo_root)
    except (CannotRun, OSError, ValueError) as why:
        record = {"verdict": "INCOMPLETE", "why": f"{type(why).__name__}: {why}"}
    line = json.dumps(record, default=str)
    print("COMPOSITION_PRECHECK " + line)
    if args.json:
        Path(args.json).write_text(json.dumps(record, indent=1, default=str) + "\n")
    return {"PASS": 0, "FAIL": 1}.get(record["verdict"], 2)


if __name__ == "__main__":
    sys.exit(main())
