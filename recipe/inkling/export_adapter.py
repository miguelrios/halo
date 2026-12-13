"""Export a saved Mini SFT adapter using Halo 1.3.1 with whitecircle/halo PR 407.

Use the training image for export. Verification of the saved and engine tensors
also runs in the pinned vLLM image without importing Halo.
"""
import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file

BASE_ID = "thinkingmachines/Inkling-2-Mini"
BASE_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
BASE_CONFIG_SHA = "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"
BASE_INDEX_SHA = "c1631065b7b00787993522dddc66a68b3abee869192977fb3dcb796e63bc5838"
HALO_TAG = "b83f48e1af56386e15018f8d3f797fb7ac3f48d7"
PR_407 = "93c3ccb49c21c49b23cb788464c787cca46fe046"
CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
RECEIPT = "export_receipt.json"
HUB_PROJECTIONS = {
    "q_proj": "wq_du",
    "k_proj": "wk_dv",
    "v_proj": "wv_dv",
    "relative_position_bias": "wr_du",
    "o_proj": "wo_ud",
}
SAVED_KEY = re.compile(
    r"base_model\.model\.model\.(?:language_model\.)?layers\.(\d+)\.self_attn\."
    r"(\w+)\.linear\.lora_([AB])\.weight"
)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(directory):
    return {name: digest(directory / name) for name in (CONFIG, WEIGHTS)}


def check_local_base(base):
    if digest(base / "config.json") != BASE_CONFIG_SHA or digest(base / "model.safetensors.index.json") != BASE_INDEX_SHA:
        raise ValueError(f"{base} config or checkpoint index differs from {BASE_ID}@{BASE_REVISION}")


def check_saved_base(config):
    name = config.get("base_model_name_or_path")
    if name != BASE_ID:
        if not name or not Path(name).is_absolute():
            raise ValueError(f"Unexpected saved base: {name!r}")
        check_local_base(Path(name))
    revision = config.get("revision")
    if revision is not None and revision != BASE_REVISION:
        raise ValueError(f"Unexpected adapter base revision: {revision}")


def verify_tensors(saved, exported):
    """Independently require one exact tensor per physical layer, projection and LoRA side."""
    cfg = json.loads((saved / CONFIG).read_text())
    rank = cfg["r"]
    if type(rank) is not int or rank <= 0 or cfg.get("peft_type") != "LORA":
        raise ValueError("Expected a positive rank PEFT LoRA")
    scale = cfg["lora_alpha"] / (math.sqrt(rank) if cfg.get("use_rslora") else rank)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid LoRA scale")
    engine_cfg = json.loads((exported / CONFIG).read_text())
    expected_cfg = {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": rank, "lora_alpha": rank,
        "target_modules": ["linear"], "use_dora": False, "use_rslora": False,
        "lora_dropout": 0.0, "bias": "none",
    }
    if engine_cfg != expected_cfg:
        raise ValueError("Unexpected engine adapter config or scaling")

    saved_state = load_file(saved / WEIGHTS)
    engine_state = load_file(exported / WEIGHTS)
    seen = set()
    sides = {}
    nonzero = set()
    layers = {}
    for key, tensor in saved_state.items():
        match = SAVED_KEY.fullmatch(key)
        if not match:
            raise ValueError(f"Unsupported saved Mini attention key: {key}")
        layer, projection, side = match.groups()
        layer = int(layer)
        if layer not in range(24) or projection not in HUB_PROJECTIONS:
            raise ValueError(f"Unsupported Mini physical layer or projection: {key}")
        name = f"base_model.model.model.llm.layers.{layer}.attn.{HUB_PROJECTIONS[projection]}.lora_{side}.weight"
        if not tensor.is_floating_point() or tensor.ndim != 2 or tensor.shape[0 if side == "A" else 1] != rank:
            raise ValueError(f"Invalid LoRA matrix: {key}")
        actual = engine_state.get(name)
        expected = (tensor.float() * scale if side == "B" else tensor).to(torch.bfloat16)
        if (name in seen or actual is None or actual.dtype != torch.bfloat16 or
                not torch.isfinite(expected).all() or not torch.equal(actual, expected)):
            raise ValueError(f"Missing, nonfinite or unequal exported tensor: {name}")
        seen.add(name)
        pair = (layer, projection)
        sides.setdefault(pair, set()).add(side)
        if torch.count_nonzero(actual):
            nonzero.add((pair, side))
        layers.setdefault(projection, set()).add(layer)
    if seen != set(engine_state) or not sides or any(pair != {"A", "B"} for pair in sides.values()):
        raise ValueError("Incomplete A/B pair, empty adapter or extra engine tensor")
    if not any((pair, "A") in nonzero and (pair, "B") in nonzero for pair in sides):
        raise ValueError("Adapter has no nonzero A/B pair")
    return {
        "rank": rank, "source_scale": scale, "tensor_count": len(seen),
        "physical_layers": {p: sorted(ls) for p, ls in layers.items()},
        "saved_files": fingerprint(saved), "engine_files": fingerprint(exported),
    }


def export(saved, output):
    from importlib.resources import files
    from halo.entrypoints.engine_adapter_export import export_engine_adapter

    # The three PR files below are the complete runtime diff from v1.3.1.
    pinned = {
        "models/moe/family_specs.py": "7e433736e9cdc458042bf5b8b877c67b76aa69e9ee00d052a6f7b9d262dac825",
        "trainers/grpo/rollout/adapter_sync.py": "d4615af3d847ec77f49a047435d8724b05fcbd85cf421868723cb9a3b9c9cd68",
        "weight_sync/clients/vllm.py": "81e43231f3c36f57e74f232bca5ec632558368ca54f01503c0fe64a570633373",
        "entrypoints/engine_adapter_export.py": "d54d5cc6b15c833a756ee26af4a383bce1f6f6905c143e61bbc912aeee5cd098",
    }
    for rel, sha in pinned.items():
        if digest(files("halo").joinpath(rel)) != sha:
            raise RuntimeError(f"Install Halo 1.3.1 with PR 407 at {PR_407}; source mismatch in {rel}")
    if os.path.lexists(output):
        raise FileExistsError(output)
    before = fingerprint(saved)
    cfg = json.loads((saved / CONFIG).read_text())
    check_saved_base(cfg)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "engine"
        export_engine_adapter(str(saved), str(staged), rollout_backend="vllm", base_revision=BASE_REVISION)
        receipt = verify_tensors(saved, staged)
        if before != receipt["saved_files"]:
            raise ValueError("Saved adapter changed during export")
        receipt.update(halo_base=HALO_TAG, halo_pr_407=PR_407, base_id=BASE_ID, base_revision=BASE_REVISION)
        (staged / RECEIPT).write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
        staged.rename(output)
    return receipt


def check_export(saved, exported):
    receipt = json.loads((exported / RECEIPT).read_text())
    expected = verify_tensors(saved, exported)
    expected.update(halo_base=HALO_TAG, halo_pr_407=PR_407, base_id=BASE_ID, base_revision=BASE_REVISION)
    if receipt != expected:
        raise ValueError("Saved adapter or export differs from its export receipt")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved", required=True, type=Path)
    parser.add_argument("--exported", required=True, type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    action = check_export if args.check_only else export
    print(json.dumps(action(args.saved, args.exported), sort_keys=True))
