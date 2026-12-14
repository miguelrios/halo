#!/usr/bin/env python
"""Halo's environmental GRPO entry point with ``agentrun_compile`` and ``agentrun_react`` registered.

    torchrun --nproc_per_node=4 halo_env/scripts/train_compile_grpo.py halo_env/configs/grpo-qwen3-8b-compile-lora.yaml

Halo resolves ``environment_type`` from its registry in the training process and hands the Ray actors the factory
itself, so registering here is enough; the actors still import ``halo_env``, ``halo_worlds`` and ``agentrun_bridge`` by
name, so PYTHONPATH must hold them on every node. Halo's script is found next to the installed ``halo`` package
(the image's checkout) or under ``$HALO_ROOT``.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for path in (HERE.parent, HERE.parent.parent / "worlds", HERE.parent.parent / "bridge"):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))
# The Ray workers start from the environment, not this sys.path.
os.environ["PYTHONPATH"] = os.pathsep.join(
    [p for p in (str(HERE.parent), str(HERE.parent.parent / "worlds"), str(HERE.parent.parent / "bridge")) if Path(p).is_dir()]
    + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
)

import halo  # noqa: E402

import halo_env.register  # noqa: E402,F401  (registers the environments)
from halo_env import fold_push  # noqa: E402

# The rollout push's fold. Nothing changes unless HALO_ENV_FOLD_SR=1 or HALO_ENV_FOLD_RNE=1 is set (every rank).
fold_push.install_from_env()


def halo_script(relative: str) -> Path:
    roots = [os.environ.get("HALO_ROOT"), str(Path(halo.__file__).resolve().parent.parent)]
    for root in filter(None, roots):
        candidate = Path(root) / relative
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{relative} not found under {roots}; set HALO_ROOT to a Halo checkout")


if __name__ == "__main__":
    script = halo_script("scripts/training/grpo/environmental.py")
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")
