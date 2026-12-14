#!/usr/bin/env python3
"""Two LoRA adapters as one: the rank-concatenated sum of results/freeze-pins/composition-pin.md (49d07ff).

    python3 recipe/cat_lora.py <adapter 1 (J)> <adapter 2 (B)> <out dir>

For every target module, A_cat = [A_1; A_2] (dim 0) and B_cat = [B_1, B_2] (dim 1), saved in FP32 as one PEFT adapter
with r = r_1 + r_2 and lora_alpha = 2 alpha_1, so its scale stays alpha_1 / r_1 and scale * B_cat A_cat = Delta_1 +
Delta_2 exactly. Adapter 1 comes first. Nothing is trained.

It refuses unless the two adapters can be summed this way:
- Their configs must match on base model, base revision, target set, r, lora_alpha and task. Neither may use rslora,
  DoRA, a bias, modules_to_save, a rank or alpha pattern, fan_in_fan_out, a layer subset or another PEFT type. Every
  other config key must match too, except lora_dropout, inference_mode, init_lora_weights and peft_version, which do
  not enter the delta.
- Their tensors must be only lora_A / lora_B weights. Both must train the same modules, all inside the target set,
  with the same dtypes, the same shapes, and the configured rank.
- They must be two different adapters (different adapter_model.safetensors digests).
- Sidecars: a router balancing-bias file is refused, since two of them don't sum. Tokenizer files and
  training_provenance.json are carried only when both adapters hold byte-equal copies. Any other file (README,
  training_args.bin, optimizer state) is not carried, and is listed in the record.

The output dir must be new or empty. It gets adapter_config.json, adapter_model.safetensors, the carried files and
cat_lora.json, the record. The record holds both inputs' adapter_model and adapter_config sha256, the base model and
revision, r, alpha, scale, every module's A and B shapes, and the output's digests. It is also printed as one
``CAT_LORA {json}`` line. Exit 0 written, 1 refused (``CAT_LORA REFUSED: <why>``)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
RECORD = "cat_lora.json"
KEY = re.compile(r"^base_model\.model\.(?P<module>.+)\.lora_(?P<half>[AB])\.weight$")
# Config keys that never enter B A * alpha / r: the rest must be equal in both adapters.
IGNORED = frozenset({"lora_dropout", "inference_mode", "init_lora_weights", "peft_version"})
# Settings under which the sum is not 2 B_cat A_cat, or which change which tensors a fold touches: each must be off.
OFF = ("use_rslora", "use_dora", "lora_bias", "modules_to_save", "rank_pattern", "alpha_pattern", "fan_in_fan_out",
       "layers_to_transform", "layer_replication", "target_parameters", "trainable_token_indices", "use_qalora")
ROUTER_BIASES = "router_balancing_biases.pt"
PROVENANCE = "training_provenance.json"
TOKENIZER = re.compile(r"^(tokenizer.*\.json|tokenizer\.model|special_tokens_map\.json|added_tokens\.json|vocab\.json|"
                       r"merges\.txt|chat_template\.(jinja|json)|(video_)?(pre)?processor_config\.json)$")


class Refused(Exception):
    """The two adapters can't be summed as one rank-concatenated adapter."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def dir_sha256(d: Path) -> str:
    """fold_modal's manifest digest: sha256 over ``<file sha256>  <relative path>`` lines, sorted by path."""
    files = sorted(p for p in Path(d).rglob("*") if p.is_file())
    return hashlib.sha256("".join(f"{sha256(p)}  {p.relative_to(d).as_posix()}\n" for p in files).encode()).hexdigest()


def _config(d: Path) -> dict:
    try:
        return json.loads((d / CONFIG).read_text())
    except (OSError, ValueError) as exc:
        raise Refused(f"{d.name}/{CONFIG}: {type(exc).__name__}") from None


def _tensors(d: Path) -> dict[str, dict[str, torch.Tensor]]:
    if not (d / WEIGHTS).is_file():
        raise Refused(f"{d.name} has no {WEIGHTS}")
    mods: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(str(d / WEIGHTS), "pt") as h:
        for k in h.keys():
            m = KEY.match(k)
            if not m:
                raise Refused(f"{d.name}: {k} is not a LoRA A or B weight")
            mods.setdefault(m["module"], {})[m["half"]] = h.get_tensor(k)
    half = sorted(m for m, ab in mods.items() if set(ab) != {"A", "B"})
    if half:
        raise Refused(f"{d.name}: {half[:3]} have only one of lora_A, lora_B")
    return mods


def _check_configs(c1: dict, c2: dict) -> None:
    if c1.get("peft_type") != "LORA" or c2.get("peft_type") != "LORA":
        raise Refused(f"peft_type {c1.get('peft_type')!r}, {c2.get('peft_type')!r}: needs LORA")
    for key in OFF:
        if c1.get(key) or c2.get(key):
            raise Refused(f"{key} is set ({c1.get(key)!r}, {c2.get(key)!r}): the concatenated sum needs it off")
    if c1.get("bias", "none") != "none" or c2.get("bias", "none") != "none":
        raise Refused(f"bias {c1.get('bias')!r}, {c2.get('bias')!r}: needs none")
    for key in ("base_model_name_or_path", "revision", "r", "lora_alpha", "task_type"):
        if c1.get(key) != c2.get(key):
            raise Refused(f"{key} differs: {c1.get(key)!r} vs {c2.get(key)!r}")
    if set(c1.get("target_modules") or ()) != set(c2.get("target_modules") or ()):
        raise Refused(f"target_modules differ: {sorted(c1.get('target_modules') or ())} vs "
                      f"{sorted(c2.get('target_modules') or ())}")
    other = sorted(k for k in (set(c1) | set(c2)) - IGNORED - {"target_modules"} if c1.get(k) != c2.get(k))
    if other:
        raise Refused(f"config keys differ: {other}")
    if not isinstance(c1["r"], int) or c1["r"] <= 0:
        raise Refused(f"r {c1['r']!r} is not a positive integer")


def _check_tensors(cfg: dict, t1: dict, t2: dict) -> None:
    if set(t1) != set(t2):
        only = sorted(set(t1) ^ set(t2))
        raise Refused(f"a module only one adapter trains: {only[:3]}")
    targets = set(cfg.get("target_modules") or ())
    outside = sorted(m for m in t1 if m.rsplit(".", 1)[-1] not in targets)
    if outside:
        raise Refused(f"modules outside the target set: {outside[:3]}")
    r = cfg["r"]
    for m in sorted(t1):
        for half in "AB":
            a, b = t1[m][half], t2[m][half]
            if a.dtype != b.dtype:
                raise Refused(f"dtype differs on {m}.lora_{half}: {a.dtype} vs {b.dtype}")
            if a.shape != b.shape:
                raise Refused(f"shape differs on {m}.lora_{half}: {tuple(a.shape)} vs {tuple(b.shape)}")
        if t1[m]["A"].dim() != 2 or t1[m]["A"].shape[0] != r or t1[m]["B"].shape[1] != r:
            raise Refused(f"{m}: A {tuple(t1[m]['A'].shape)}, B {tuple(t1[m]['B'].shape)} are not of rank {r}")


def _files(d: Path) -> set[str]:
    return {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()} - {CONFIG, WEIGHTS}


def _carry(d1: Path, d2: Path) -> tuple[list[str], dict[str, list[str]]]:
    f1, f2 = _files(d1), _files(d2)
    if ROUTER_BIASES in f1 | f2:
        raise Refused(f"router balancing biases ({ROUTER_BIASES}) can't be summed")
    carried = []
    for name in sorted(n for n in f1 | f2 if n == PROVENANCE or TOKENIZER.match(n)):
        what = "provenance" if name == PROVENANCE else "tokenizer"
        if name not in f1 or name not in f2:
            raise Refused(f"{what} file {name} in one adapter only")
        if (d1 / name).read_bytes() != (d2 / name).read_bytes():
            raise Refused(f"{what} file {name} differs between the adapters")
        carried.append(name)
    rest = {str(i): sorted(f - set(carried)) for i, f in enumerate((f1, f2))}
    return carried, rest


def _stack(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """A stacked by rows, B by columns, in the adapters' order, in FP32 (exact for FP32 or BF16 inputs)."""
    return torch.cat([x.float() for x in a], 0).contiguous(), torch.cat([x.float() for x in b], 1).contiguous()


def validate(adapters: Sequence[Path]) -> tuple[dict, list[dict]]:
    """Both adapters' configs and tensors, refused unless they sum as one concatenated adapter."""
    if len(adapters) != 2:
        raise Refused(f"needs two adapters, got {len(adapters)}")
    d1, d2 = (Path(a) for a in adapters)
    if (d1 / WEIGHTS).is_file() and (d2 / WEIGHTS).is_file() and sha256(d1 / WEIGHTS) == sha256(d2 / WEIGHTS):
        raise Refused("the same adapter twice (equal adapter_model.safetensors)")
    c1, c2 = _config(d1), _config(d2)
    _check_configs(c1, c2)
    t1, t2 = _tensors(d1), _tensors(d2)
    _check_tensors(c1, t1, t2)
    return c1, [t1, t2]


def cat(adapter1: Path, adapter2: Path, out: Path) -> dict:
    d1, d2, out = Path(adapter1), Path(adapter2), Path(out)
    if out.exists() and any(out.iterdir()):
        raise Refused(f"{out} is not empty")
    c1, (t1, t2) = validate((d1, d2))
    carried, rest = _carry(d1, d2)
    tensors, modules = {}, {}
    for m in sorted(t1):
        a, b = _stack([t1[m]["A"], t2[m]["A"]], [t1[m]["B"], t2[m]["B"]])
        tensors[f"base_model.model.{m}.lora_A.weight"], tensors[f"base_model.model.{m}.lora_B.weight"] = a, b
        modules[m] = {"A": list(a.shape), "B": list(b.shape)}
    r = 2 * c1["r"]
    alpha = 2 * c1["lora_alpha"]
    cfg = {**c1, "r": r, "lora_alpha": alpha}
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / WEIGHTS))
    (out / CONFIG).write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    for name in carried:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(d1 / name, out / name)
    record = {
        "method": "rank-concatenated LoRA sum (composition-pin.md): A_cat = [A_1; A_2], B_cat = [B_1, B_2]",
        "inputs": [{"name": d.name, "adapter_model_sha256": sha256(d / WEIGHTS), "adapter_config_sha256": sha256(d / CONFIG),
                    "r": c1["r"], "lora_alpha": c1["lora_alpha"]} for d in (d1, d2)],
        "base_model_name_or_path": c1.get("base_model_name_or_path"), "revision": c1.get("revision"),
        "target_modules": sorted(c1.get("target_modules") or ()), "r": r, "lora_alpha": alpha, "scale": alpha / r,
        "dtype": "float32", "modules": modules, "carried": carried, "not_carried": rest,
        "output": {"adapter_model_sha256": sha256(out / WEIGHTS), "adapter_config_sha256": sha256(out / CONFIG)},
    }
    (out / RECORD).write_text(json.dumps(record, indent=1) + "\n")
    return record


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3:
        print(__doc__.split("\n\n")[1])
        return 2
    try:
        record = cat(Path(args[0]), Path(args[1]), Path(args[2]))
    except Refused as why:
        print(f"CAT_LORA REFUSED: {why}")
        return 1
    print("CAT_LORA " + json.dumps(record))
    return 0


if __name__ == "__main__":
    sys.exit(main())
