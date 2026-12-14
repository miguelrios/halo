"""Find a Node.js binary that can run the AgentRun host, downloading a pinned one when the machine has none.

The Halo image ships no Node. A rerun may download but not install, so the last resort fetches the official
Node .tar.gz for this platform, checks it against the SHA-256 pinned below, and unpacks it into a cache folder
with Python's tarfile (no apt, no npm, no root). Parallel processes share one download through a file lock.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

# The AgentRun DSL package's engines floor.
MIN_VERSION = (24, 22, 3)
PINNED_VERSION = "24.22.3"
# The .tar.gz entries of https://nodejs.org/dist/v24.22.3/SHASUMS256.txt (gzip unpacks in about 1.5 s with Python's
# zlib; the smaller .tar.xz takes 7 to 12 s with lzma).
PINNED_SHA256 = {
    "linux-x64": "061ec3e3062115705b56b51fa9cc330ab50d34b6969387d4e4b1a50c6809acc2",
    "linux-arm64": "261af2af250dfd7e9f25cf151d1b2713a0adf8f10a9ad116c4947f68627affe8",
}
DIST_URL = "https://nodejs.org/dist/v{version}/node-v{version}-{target}.tar.gz"


class NodeNotFound(RuntimeError):
    pass


def _version(node: str) -> tuple[int, int, int] | None:
    try:
        out = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", out)
    return tuple(int(part) for part in match.groups()) if match else None  # type: ignore[return-value]


def _target() -> str:
    machine = platform.machine().lower()
    arch = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(machine)
    if platform.system() != "Linux" or arch is None:
        raise NodeNotFound(f"no pinned Node download for {platform.system()} {machine}; set AGENTRUN_NODE")
    return f"linux-{arch}"


def cache_dir() -> Path:
    configured = os.environ.get("AGENTRUN_NODE_CACHE")
    if configured:
        return Path(configured)
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    try:
        base.mkdir(parents=True, exist_ok=True)
        if os.access(base, os.W_OK):
            return base / "agentrun-bridge"
    except OSError:
        pass
    return Path(tempfile.gettempdir()) / f"agentrun-bridge-{os.getuid()}"


def download_node(dest: Path | None = None) -> str:
    """The pinned Node's binary, downloaded and checked on first use, then reused."""
    target = _target()
    root = Path(dest) if dest else cache_dir()
    root.mkdir(parents=True, exist_ok=True)
    folder = root / f"node-v{PINNED_VERSION}-{target}"
    binary = folder / "bin" / "node"
    if binary.exists():
        return str(binary)
    with open(root / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if binary.exists():
            return str(binary)
        url = DIST_URL.format(version=PINNED_VERSION, target=target)
        with tempfile.TemporaryDirectory(dir=root) as scratch:
            archive = Path(scratch) / "node.tar.gz"
            digest = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=120) as response, open(archive, "wb") as out:
                while chunk := response.read(1 << 20):
                    digest.update(chunk)
                    out.write(chunk)
            if digest.hexdigest() != PINNED_SHA256[target]:
                raise NodeNotFound(f"{url} does not match its pinned SHA-256")
            # One pass over the stream, keeping only the binary and its license (the rest is npm and headers).
            wanted = {f"{folder.name}/bin/node", f"{folder.name}/LICENSE"}
            with tarfile.open(archive, "r|gz") as tar:
                for member in tar:
                    if member.name in wanted and member.isfile():
                        tar.extract(member, scratch, filter="tar")
            if not (Path(scratch) / folder.name / "bin" / "node").exists():
                raise NodeNotFound(f"{url} holds no bin/node")
            os.replace(Path(scratch) / folder.name, folder)
    return str(binary)


def find_node(download: bool = True) -> str:
    """$AGENTRUN_NODE, else `node` on PATH at or above the floor, else the pinned download (when allowed)."""
    explicit = os.environ.get("AGENTRUN_NODE")
    if explicit:
        found = _version(explicit)
        if found is None or found < MIN_VERSION:
            raise NodeNotFound(f"AGENTRUN_NODE={explicit} is Node {'.'.join(map(str, found)) if found else '(unreadable)'}; "
                               f"the host needs >= {'.'.join(map(str, MIN_VERSION))}")
        return explicit
    on_path = shutil.which("node")
    if on_path and (_version(on_path) or (0, 0, 0)) >= MIN_VERSION:
        return on_path
    cached = cache_dir() / f"node-v{PINNED_VERSION}-{_target()}" / "bin" / "node"
    if cached.exists():
        return str(cached)
    if not download:
        raise NodeNotFound(f"no Node >= {'.'.join(map(str, MIN_VERSION))}; set AGENTRUN_NODE or allow the download")
    return download_node()
