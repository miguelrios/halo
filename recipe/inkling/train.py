"""Train from the released messages in the pinned Halo Hopper environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = "thinkingmachines/Inkling-2-Mini"
REV = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
PINS = {
    "sft.yaml": "7867900bcc165fcadbc2e7f1475be905f689e0dc661e69283582db21f2b59de2",
    "data/manifest.json": "f1a197d7080803333017b32ed7b1062ce4a61c731a6a5542ab065f58841c8c63",
    "data/training.jsonl": "9c871cf098568835610f9dc894e748812dfa5c8c4614044d231bb33e2650dbc5",
    "data/checks.jsonl": "3ba7bb1c607bdfba7e6fd7f45dbef764ebf1c69cea5ee199d02e28c4583e8bed",
}


def verify():
    import yaml
    for name, pin in PINS.items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != pin:
            raise ValueError(f"SHA-256 mismatch for {name}")
    cfg = yaml.safe_load((HERE / "sft.yaml").read_bytes())
    rows = (HERE / "data/training.jsonl").read_bytes().splitlines()
    if len(rows) != 563 or cfg["seed"] != 44 or cfg["data_seed"] != 44:
        raise ValueError("Training recipe disagrees with registration")
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cfg = verify()
    if a.verify:
        print("563 rows, three data digests and native configuration verified")
        return
    if a.out is None:
        p.error("--out is required to train")
    import yaml
    import torch
    from huggingface_hub import snapshot_download
    from export_adapter import export
    if torch.cuda.device_count() != 1 or "H200" not in torch.cuda.get_device_name(0):
        raise ValueError("The registered fit uses one H200")
    trainer = Path("/workspace/scripts/training/sft.py")
    if hashlib.sha256(trainer.read_bytes()).hexdigest() != "77ce469efdbdd446fb1e58dd77cf4c66588f73695d74aa0f7275aabb32b64165":
        raise ValueError("Unexpected Halo trainer")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg.update(model_name_or_path=snapshot_download(BASE, revision=REV),
               dataset=[str(HERE / "data/training.jsonl")], output_dir=str(out / "checkpoints"))
    config = out / "sft.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = dict(os.environ, HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    subprocess.run([sys.executable, str(trainer), str(config)], check=True, cwd="/workspace", env=env)
    checkpoints = [p for p in (out / "checkpoints").iterdir()
                   if p.is_dir() and p.name.startswith("checkpoint-") and p.name[11:].isdecimal()]
    if len(checkpoints) != 1:
        raise ValueError("Expected one retained checkpoint after two epochs")
    checkpoint = checkpoints[0]
    state = json.loads((checkpoint / "trainer_state.json").read_bytes())
    if state["epoch"] != 2 or state["global_step"] != state["max_steps"] or state["global_step"] != int(checkpoint.name[11:]):
        raise ValueError("Training did not finish the registered schedule")
    receipt = export(checkpoint, out / "adapter")
    if (receipt["rank"], receipt["source_scale"], receipt["tensor_count"]) != (16, 2, 96):
        raise ValueError("Unexpected exported adapter geometry")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
