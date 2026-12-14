"""The BA4 stages' first command on the stock Halo image: confirm the torch gated chunk backward is in place, install nothing.

Qwen3.8-27B's gated-delta layers reach fla 0.6.0's ``chunk_bwd_dqkwg`` in the backward pass. On Hopper under the image's
Triton 3.6.0 fla refuses its Triton kernel there (fla #640). The CW stages answer that with recipe/runtime_patch.py,
which installs tilelang, cloudpickle and z3-solver from PyPI wheels; the competition's rerun installs nothing. Halo's
competition branch fixed it in plain Python after our base commit (68ecc4b, 67a433b: halo/kernels/gated_delta_backward.py
registers a torch implementation of that one kernel as an fla backend, and halo/kernels/fla_launch.py registers it
whenever Halo loads a model). The overlay ships both files at the competition tip's bytes (d18283633), so every BA4
stage runs on the stock image as it is: ``halo launch sft`` registers the backend through finalize_loaded_model, and
modal_launch/brier_local.py registers it before the Brier fit.

    python3 recipe/gated_backward_check.py

It exits non-zero, saying why, if either file is not the pinned bytes, if fla's backend dispatch is disabled
(FLA_DISABLE_BACKEND_DISPATCH=1 leaves the torch kernel unreachable), or if registering the backend fails. It prints
one JSON line: the Triton version, whether fla will use the torch kernel on this device, and whether tilelang is
installed (it never is on the stock image; fla tries tilelang first where it is).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The competition branch tip's blobs (whitecircle/halo d18283633f241412d888c2d9a3c3858698be38bd), by sha256.
VENDORED = {
    "halo/kernels/gated_delta_backward.py": "01d330aa2971bdf4aabf682d1d72d940ab110751164c1c4388f3ac834d085941",
    "halo/kernels/fla_launch.py": "b8bff6f406d06651d4e5eea5dbb76ad37022668b567837301ef132eee66ebf90",
}


class CheckError(SystemExit):
    def __init__(self, msg: str) -> None:
        super().__init__(f"gated_backward_check: FAIL: {msg}")


def vendored_problems(root: Path = ROOT) -> list[str]:
    problems = []
    for rel, want in VENDORED.items():
        path = root / rel
        if not path.is_file():
            problems.append(f"{rel} is missing")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != want:
            problems.append(f"{rel} is not the vendored bytes (sha256 {want[:12]})")
    return problems


def main() -> int:
    problems = vendored_problems()
    if problems:
        raise CheckError("; ".join(problems))
    sys.path.insert(0, str(ROOT))
    import triton
    from fla import backends as fla_backends

    if fla_backends._DISPATCH_DISABLED:
        raise CheckError("FLA_DISABLE_BACKEND_DISPATCH=1 bypasses the torch gated backward: unset it to train")
    from halo.kernels.gated_delta_backward import register_torch_gated_backward, uses_torch_gated_backward

    register_torch_gated_backward()
    print(json.dumps({"gated_backward_check": "ok", "triton": triton.__version__,
                      "torch_gated_backward": uses_torch_gated_backward(),
                      "tilelang_installed": importlib.util.find_spec("tilelang") is not None}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
