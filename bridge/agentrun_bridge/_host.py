"""One `agentrun-dsl host` child process, spoken to over JSON-RPC 2.0 lines (protocol agentrun-host/1).

A reader thread routes each line: a response settles the request that is waiting on it; a request from the
interpreter (runNode, runJudge, runEffect, runCode) goes to the handler registered for its run and is answered from a
thread pool, so concurrent runs and a map's concurrent items do not wait on one another; a notification (event,
cancel) goes to its run. If the process dies, everything waiting on it fails with HostCrashed and the next call
starts a new one.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import threading
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

PROTOCOL = "agentrun-host/1"
_hosts: "weakref.WeakSet[HostProcess]" = weakref.WeakSet()


def _drop_inherited_pipes() -> None:
    # A forked child (a Ray or multiprocessing worker) inherits the parent's pipes to its host. Holding the write end
    # would keep that host from ever seeing end of input, and the child must never write to it: close them. The
    # child starts its own host on first use (Runner checks the pid).
    for host in list(_hosts):
        for stream in (host.proc.stdin, host.proc.stdout, host.proc.stderr):
            try:
                stream.close()
            except (OSError, ValueError):
                pass


os.register_at_fork(after_in_child=_drop_inherited_pipes)


class HostCrashed(RuntimeError):
    """The host process exited (or was killed) while a request was waiting on it."""


class RpcError(RuntimeError):
    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(message)
        self.code = code
        self.data = data


Handler = Callable[[str, dict, dict], Any]
"""(method, params, message) -> result. Raising RpcError answers with that error."""


class HostProcess:
    def __init__(self, command: list[str], *, workers: int = 32, env: dict | None = None, cwd: str | None = None):
        self.command = command
        self.pid_owner = os.getpid()
        self._ids = itertools.count(1)
        self._write = threading.Lock()
        self._pending: dict[int, Future] = {}
        self._runs: dict[int, dict] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="agentrun-adapter")
        self._stderr_tail: list[str] = []
        self._kill_error: Exception | None = None  # what kill() fails the calls in flight with, when it names a reason
        self.proc = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env, cwd=cwd, bufsize=0, start_new_session=True,
        )
        _hosts.add(self)
        self._reader = threading.Thread(target=self._read, name="agentrun-host-reader", daemon=True)
        self._reader.start()
        threading.Thread(target=self._read_stderr, name="agentrun-host-stderr", daemon=True).start()
        info = self.request("initialize", {}, timeout=60)
        if info.get("protocol") != PROTOCOL:
            self.kill()
            raise RuntimeError(f"host speaks {info.get('protocol')!r}, not {PROTOCOL}")
        self.info = info

    # -- lifecycle -----------------------------------------------------------------------------------------------
    @property
    def alive(self) -> bool:
        return self.proc.poll() is None and os.getpid() == self.pid_owner

    def kill(self, error: Exception | None = None) -> None:
        """Kill the process and fail every call in flight, with ``error`` when given (why it was killed), else a
        HostCrashed. Set before the kill, so the reader, which fails them too on the closed pipe, uses the same one."""
        if error is not None:
            self._kill_error = error
        try:
            self.proc.kill()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        self._fail_all(self._kill_error or HostCrashed(self._crash_message()))
        if threading.current_thread() is not self._reader:
            self._release()

    def close(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.kill()
        self._release()

    def _release(self) -> None:
        self._reader.join(timeout=5)
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            try:
                stream.close()
            except (OSError, ValueError):
                pass
        self._pool.shutdown(wait=False, cancel_futures=True)

    def stderr_tail(self) -> str:
        return "".join(self._stderr_tail[-40:])

    def _crash_message(self) -> str:
        tail = self.stderr_tail().strip()
        return f"agentrun host exited with {self.proc.poll()}" + (f": {tail[-2000:]}" if tail else "")

    def _fail_all(self, error: Exception) -> None:
        with self._lock:
            pending, self._pending = self._pending, {}
        for future in pending.values():
            if not future.done():
                future.set_exception(error)

    # -- sending -------------------------------------------------------------------------------------------------
    def _send(self, message: dict) -> None:
        line = (json.dumps({"jsonrpc": "2.0", **message}, ensure_ascii=False, allow_nan=False) + "\n").encode()
        with self._write:
            try:
                self.proc.stdin.write(line)
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as error:
                raise HostCrashed(self._crash_message()) from error

    def start(self, method: str, params: dict, run_handlers: dict | None = None) -> tuple[int, Future]:
        """Send a request; returns its id and a future for its response. `run_handlers` answer the calls a run makes."""
        request_id = next(self._ids)
        future: Future = Future()
        with self._lock:
            self._pending[request_id] = future
            if run_handlers is not None:
                self._runs[request_id] = run_handlers
        future.add_done_callback(lambda _f: self._runs.pop(request_id, None))
        try:
            self._send({"id": request_id, "method": method, "params": params})
        except HostCrashed as error:
            with self._lock:
                self._pending.pop(request_id, None)
            future.set_exception(error)
        return request_id, future

    def request(self, method: str, params: dict, timeout: float | None = None) -> Any:
        _, future = self.start(method, params)
        return future.result(timeout=timeout)

    def notify(self, method: str, params: dict) -> None:
        self._send({"method": method, "params": params})

    # -- reading -------------------------------------------------------------------------------------------------
    def _read_stderr(self) -> None:
        for raw in iter(self.proc.stderr.readline, b""):
            self._stderr_tail.append(raw.decode(errors="replace"))
            if len(self._stderr_tail) > 200:
                del self._stderr_tail[:100]

    def _read(self) -> None:
        for raw in iter(self.proc.stdout.readline, b""):
            try:
                message = json.loads(raw)
            except ValueError:
                continue
            if "method" not in message:
                with self._lock:
                    future = self._pending.pop(message.get("id"), None)
                if future is None or future.done():
                    continue
                if "error" in message:
                    error = message["error"] or {}
                    future.set_exception(RpcError(error.get("code", -32603), error.get("message", "error"), error.get("data")))
                else:
                    future.set_result(message.get("result"))
                continue
            params = message.get("params") or {}
            handlers = self._runs.get(params.get("run")) if isinstance(params, dict) else None
            if "id" not in message:
                if message["method"] == "cancel":
                    for run_handlers in list(self._runs.values()):
                        run_handlers.get("$cancel", lambda _id: None)(params.get("id"))
                elif handlers and "$notify" in handlers:
                    handlers["$notify"](message["method"], params)
                continue
            self._pool.submit(self._answer, message, handlers)
        self._fail_all(self._kill_error or HostCrashed(self._crash_message()))

    def _answer(self, message: dict, handlers: dict | None) -> None:
        method = message["method"]
        handler = handlers.get(method) if handlers else None
        try:
            if handler is None:
                raise RpcError(-32601, f"this host does not answer {method}")
            result = handler(message.get("params") or {}, message)
            reply = {"id": message["id"], "result": result}
        except RpcError as error:
            reply = {"id": message["id"], "error": {"code": error.code, "message": str(error), **({"data": error.data} if error.data is not None else {})}}
        except Exception as error:  # the host's adapter failed: the node fails, as a thrown adapter error would
            data = getattr(error, "data", None)
            reply = {"id": message["id"], "error": {"code": -32000, "message": f"{type(error).__name__}: {error}", **({"data": data} if isinstance(data, dict) else {})}}
        try:
            self._send(reply)
        except HostCrashed:
            pass
        except (TypeError, ValueError) as error:  # the answer is not JSON
            self._send({"id": message["id"], "error": {"code": -32000, "message": f"{method} answer is not JSON: {error}"}})


def host_command(node: str, host_js: str, *, trusted: bool, confine: bool, read_paths: list[str]) -> list[str]:
    command = [node]
    if confine:
        # Node's permission model: the process may read the host's own files and nothing else, write nothing, and
        # start no child process or worker. Code nodes from an untrusted author then cannot reach the grader's files.
        command += ["--permission"] + [f"--allow-fs-read={path}" for path in read_paths]
    command += [host_js, "host"] + (["--trusted"] if trusted else [])
    return command


def read_paths_for(host_js: str) -> list[str]:
    """What the host needs to read: the vendored bundle's folder (bin/ and the schema beside it), or for a package's
    dist/cli.js the package and the node_modules folders it resolves dependencies from."""
    path = Path(host_js).resolve()
    if path.name != "cli.js":
        return [str(path.parent.parent)]
    paths = [str(path.parent.parent)]
    for parent in path.parents:
        modules = parent / "node_modules"
        if modules.is_dir():
            paths.append(str(modules))
    return paths
