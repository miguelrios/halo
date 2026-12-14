"""Runtime patch for the stock Halo trainer image: tilelang 0.1.16 and its two missing deps, no rebuild.

Qwen3.8-27B's gated-delta layers hit fla 0.6.0's Hopper guard (fla #640: Triton 3.4-3.7.0 gives wrong gradients) on
the first backward. fla's supported way around it is its tilelang backend. The stock image already carries every
tilelang dependency except cloudpickle and z3-solver, and a plain `pip install tilelang` would also move NCCL and
cuBLAS, so all three wheels go in with --no-deps from files whose sha256 is pinned in runtime_lock.json.

Run it with the image's own python at container start, before any trainer process:

    python3 recipe/runtime_patch.py [--wheel-dir DIR] [--check-only]

It exits non-zero, saying why, if:
- any distribution in the image differs from the lock's `held` set (before or after the install), or one is missing;
- a downloaded or supplied wheel has the wrong sha256 or size;
- pip fails, or afterwards the three packages are not at exactly the pinned versions;
- `import tilelang, cloudpickle, z3` fails in a fresh interpreter.

It prints the before/after diff of installed distributions; after a fresh install that diff must be exactly the three
wheels added. Running it again on a patched container only re-checks. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

LOCK = Path(__file__).resolve().parent / "runtime_lock.json"


class PatchError(SystemExit):
    def __init__(self, msg: str) -> None:
        super().__init__(f"runtime_patch: FAIL: {msg}")


def norm(name: str) -> str:
    return name.lower().replace("_", "-")


def installed() -> dict[str, str]:
    """name -> version for every distribution on this interpreter's path, normalized as the lock was."""
    out: dict[str, str] = {}
    for dist in md.distributions():
        name = dist.metadata["Name"]
        if name:
            out[norm(name)] = dist.version
    return out


def diff(before: dict[str, str], after: dict[str, str]) -> dict:
    """What the install changed: added, removed and changed distributions."""
    return {"added": {n: after[n] for n in sorted(set(after) - set(before))},
            "removed": {n: before[n] for n in sorted(set(before) - set(after))},
            "changed": {n: [before[n], after[n]] for n in sorted(set(before) & set(after)) if before[n] != after[n]}}


def check_added(lock: dict, change: dict, state_before: str) -> None:
    """After a fresh install the only change is the three wheels added at their pinned versions."""
    want = {w["name"]: w["version"] for w in lock["wheels"]}
    if state_before == "none" and change != {"added": want, "removed": {}, "changed": {}}:
        raise PatchError(f"the install changed more than the three wheels: {change}")
    if change["removed"] or change["changed"] or not set(change["added"]) <= set(want):
        raise PatchError(f"the install changed more than the pinned wheels: {change}")


def check_held(lock: dict, have: dict[str, str], stage: str) -> None:
    held = lock["held"]
    missing = sorted(n for n in held if n not in have)
    moved = sorted(f"{n} {held[n]} -> {have[n]}" for n in held if n in have and have[n] != held[n])
    extra = sorted(n for n in have if n not in held and n not in {w["name"] for w in lock["wheels"]})
    problems = []
    if missing:
        problems.append(f"missing {missing}")
    if moved:
        problems.append(f"moved {moved}")
    if extra:
        problems.append(f"not in the image lock {extra}")
    if problems:
        raise PatchError(f"{stage}: this container's packages differ from {LOCK.name}, which was read on "
                         f"{lock['image']}@{lock['image_digest']}; run that digest (TRAIN_IMAGE in compose.env pins it): "
                         + "; ".join(problems))


def patched_state(lock: dict, have: dict[str, str]) -> str:
    """'none', 'all' or 'partial' for the three pinned wheels; a wrong version is an error."""
    present = 0
    for w in lock["wheels"]:
        v = have.get(w["name"])
        if v is None:
            continue
        if v != w["version"]:
            raise PatchError(f"{w['name']} is installed at {v}, the lock pins {w['version']}")
        present += 1
    return "none" if present == 0 else "all" if present == len(lock["wheels"]) else "partial"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(lock: dict, wheel_dir: Path | None) -> list[Path]:
    """Return the three wheel files, each verified against the lock's sha256 and size."""
    work = wheel_dir or Path(tempfile.mkdtemp(prefix="runtime-patch-"))
    files = []
    for w in lock["wheels"]:
        path = work / w["file"]
        if not path.exists():
            if wheel_dir is not None:
                raise PatchError(f"--wheel-dir has no {w['file']}")
            tmp = path.with_suffix(".part")
            with urllib.request.urlopen(w["url"], timeout=300) as r, tmp.open("wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.rename(path)
        got, size = sha256(path), path.stat().st_size
        if got != w["sha256"] or size != w["size"]:
            raise PatchError(f"{w['file']}: sha256 {got} size {size}, the lock pins {w['sha256']} size {w['size']}")
        files.append(path)
    return files


def import_check() -> None:
    code = "import tilelang, cloudpickle, z3; print(tilelang.__version__)"
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        raise PatchError(f"import tilelang/cloudpickle/z3 failed: {p.stderr[-2000:]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wheel-dir", type=Path, help="use these wheel files (verified by sha256) instead of downloading")
    ap.add_argument("--check-only", action="store_true", help="verify image pins and patch state; install nothing")
    ap.add_argument("--lock", type=Path, default=LOCK)
    args = ap.parse_args(argv)
    lock = json.loads(args.lock.read_text())

    py = ".".join(map(str, sys.version_info[:3]))
    if py != lock["python"]:
        raise PatchError(f"python {py}, the lock was taken on {lock['python']} ({lock['image']})")

    before = have = installed()
    check_held(lock, have, "before")
    state = patched_state(lock, have)
    if args.check_only:
        print(json.dumps({"runtime_patch": "check", "image": lock["image"], "held": len(lock["held"]), "patched": state}))
        return 0 if state == "all" else 1
    if state != "all":
        files = fetch(lock, args.wheel_dir)
        cmd = [sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--no-cache-dir",
               "--disable-pip-version-check", *map(str, files)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env={**os.environ, "PIP_NO_INPUT": "1"})
        if p.returncode != 0:
            raise PatchError(f"pip install exited {p.returncode}: {(p.stdout + p.stderr)[-2000:]}")
    have = installed()
    change = diff(before, have)
    print(json.dumps({"runtime_patch": "diff", **change}))
    check_held(lock, have, "after")
    check_added(lock, change, state)
    if patched_state(lock, have) != "all":
        raise PatchError("after install the three wheels are not all present")
    import_check()
    print(json.dumps({"runtime_patch": "ok", "image": lock["image"], "held": len(lock["held"]),
                      "installed": {w["name"]: w["version"] for w in lock["wheels"]},
                      "already_patched": state == "all", "diff": change}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
