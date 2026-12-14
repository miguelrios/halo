"""Process-tree cleanup for the GRPO container (kill/resume test 041352; lead, 12-02). No Modal import, so the local
fail-first tests (test_proc_tree.py) run it as is.

torchrun starts its ranks with start_new_session=True, so os.killpg on torchrun's group leaves them running, holding
GPU memory, and they outlive the call in a warm container. Kill a tree by pid instead, collecting descendants from /proc
while the links still exist, and repeat until none is running, since ranks can fork while the kill goes on.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path


def descendants(pid: int) -> list[int]:
    """Every descendant of ``pid`` that /proc links to it now."""
    kids: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            kids.setdefault(ppid, []).append(int(d.name))
    out, todo = [], [pid]
    while todo:
        for c in kids.get(todo.pop(), []):
            out.append(c)
            todo.append(c)
    return out


def alive(pid: int) -> bool:
    """Running, not a zombie (a zombie holds no GPU memory)."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def kill_tree(pid: int | None, also: set[int] | frozenset = frozenset(), timeout_s: float = 10.0) -> dict:
    """SIGKILL ``pid``, its descendants and ``also`` (pids seen in the tree earlier, which an exited parent no longer
    links), re-collecting and re-killing until none is running or ``timeout_s`` passes. Returns the pids it killed and
    any still running at the end."""
    seen: set[int] = set()
    deadline = time.monotonic() + timeout_s
    while True:
        roots = {pid, *descendants(pid)} if pid is not None else set()
        batch = {p for p in {*roots, *also, *(c for s in list(seen) for c in descendants(s))} if alive(p)}
        if not batch:
            break
        seen |= batch
        for p in batch:
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if time.monotonic() > deadline:
            break
        time.sleep(0.2)
    return {"pids": sorted(seen), "survivors": sorted(p for p in seen if alive(p))}


def gpu_state(gpus: set[int] | None = None, max_mib: int = 1024, port: int | None = 8000) -> dict:
    """GPU memory in use (``gpus`` only, when given) and whether ``port`` is free; ok when every GPU is at most
    ``max_mib`` and the port is free."""
    import socket

    p = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=60)
    used = {int(a): int(b) for a, b in (ln.split(",") for ln in p.stdout.strip().splitlines() if "," in ln)}
    if gpus is not None:
        used = {k: v for k, v in used.items() if k in gpus}
    out = {"mib_used": used, "ok": bool(used) and all(v <= max_mib for v in used.values())}
    if port is not None:
        with socket.socket() as sk:
            out["port_free"] = sk.connect_ex(("127.0.0.1", port)) != 0
        out["ok"] = out["ok"] and out["port_free"]
    return out


def stop_server(server, timeout_s: float = 30.0) -> dict:
    """terminate, wait, then kill; then whatever of its tree still runs (vLLM's engine processes)."""
    tree = set(descendants(server.pid))
    if server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout_s)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    rest = kill_tree(server.pid, tree) if tree else {"pids": [], "survivors": []}
    return {"server_stopped": server.poll() is not None, "server_rc": server.poll(), "server_tree_killed": rest["pids"],
            "server_survivors": rest["survivors"]}


def cleanup(server, trainer, tracked: set[int]) -> dict:
    """End of a run: whatever of the trainer still runs (nothing after a clean exit), then the server."""
    out: dict = {}
    if trainer is not None:
        # A trainer that already exited and was reaped gives its pid back to the system: kill by the pids tracked while
        # it ran, not by its pid.
        k = kill_tree(trainer.pid if trainer.poll() is None else None, set(tracked))
        out["trainer_killed"] = k["pids"]
        out["trainer_survivors"] = k["survivors"]
    if server is not None:
        out.update(stop_server(server))
    return out


def wait_gpu_state(gpus: set[int] | None = None, port: int | None = 8000, timeout_s: float = 30.0) -> dict:
    """gpu_state, polled until ok or ``timeout_s`` (the driver frees a dead process's memory a moment after it dies)."""
    deadline = time.monotonic() + timeout_s
    while True:
        st = gpu_state(gpus, port=port)
        if st["ok"] or time.monotonic() > deadline:
            return st
        time.sleep(2)
