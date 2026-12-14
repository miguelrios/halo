"""`Runner`: validate, dry-run and run AgentRun workflows from Python.

The interpreter is AgentRun's own (TypeScript), in one child process per Python process, reused across calls and
threads; a Ray actor is a process of its own and so gets its own. The Python side answers the run's adapters:
`run_node` for generative nodes, `run_judge` for typed questions, `run_effect` for tool calls, and optionally
`run_code` for code nodes.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, Callable

from ._host import HostCrashed, HostProcess, RpcError, host_command, read_paths_for
from ._node import find_node

Adapter = Callable[[dict], Any]

_VENDORED = Path(__file__).with_name("vendor") / "bin" / "agentrun-host.mjs"


class Reply:
    """What an adapter may return instead of a bare value, to report the tokens it spent."""

    __slots__ = ("value", "usage")

    def __init__(self, value: Any, usage: dict | None = None):
        self.value = value
        self.usage = usage or {}


class LimitExceeded(RuntimeError):
    pass


class CompilerUnavailable(RuntimeError):
    """The host bundle predates workflow mode (no checkScript / compileScript): re-vendor it."""


REFUSAL_CODE = "effect_exit"
"""The effect failure code a refused tool call answers with (one of the interpreter's EFFECT_FAILURE_CODES)."""


def tool_refusal(error: BaseException) -> dict | None:
    """The tool's own `{code, message}` when `run_effect` raised a refusal, else None.

    A refusal is an exception carrying string `code` and `message` attributes and no `data`, as halo_worlds.ToolError
    does: the tool answered no and the world is unchanged. An OSError (timeouts, lost connections) never is, whatever
    it carries: a call whose outcome is unknown must fail the run, never be collected as a failed item."""
    code, message = getattr(error, "code", None), getattr(error, "message", None)
    if not isinstance(code, str) or not isinstance(message, str) or isinstance(error, (OSError, RpcError)):
        return None
    if getattr(error, "data", None) is not None:
        return None
    return {"code": code, "message": message}


def default_host_js() -> str:
    explicit = os.environ.get("AGENTRUN_HOST_JS")
    if explicit:
        return explicit
    if _VENDORED.exists():
        return str(_VENDORED)
    raise FileNotFoundError("no AgentRun host: set AGENTRUN_HOST_JS to a built packages/dsl/dist/cli.js or vendor the bundle")


def _issues(result: dict) -> list[dict]:
    if result.get("ok"):
        return []
    issues = result.get("issues")
    if issues:
        return [{"code": i.get("code"), "path": i.get("path"), "message": i.get("message")} for i in issues]
    return [{"code": "INVALID", "path": "", "message": message} for message in result.get("errors", [])]


class Runner:
    """Validate, dry-run and run AgentRun workflows. Thread-safe: one host process for runs, multiplexed across
    threads, and a second one for validate, dry_run and inspect, so a check whose code probe never returns is
    restarted without failing runs in flight.

    trusted: code nodes run inside the host process (the workflows come from a model, so keep `confine` on).
    confine: start Node with its permission model, so the host reads only its own files, writes nothing and starts
        no process. Not a sandbox for CPU or memory: a runaway code node is caught by the timeout, which kills and
        restarts the process.
    """

    def __init__(self, host_js: str | None = None, node: str | None = None, *, trusted: bool = True,
                 confine: bool = True, timeout: float = 120.0, check_timeout: float = 30.0, workers: int = 32):
        self.host_js = host_js or default_host_js()
        self.node = node
        self.trusted = trusted
        self.confine = confine
        self.timeout = timeout
        self.check_timeout = check_timeout
        self.workers = workers
        self._hosts: dict[str, HostProcess | None] = {"run": None, "check": None}
        self._lock = threading.Lock()
        self.restarts = 0

    # -- process ---------------------------------------------------------------------------------------------------
    def _process(self, slot: str = "run") -> HostProcess:
        with self._lock:
            host = self._hosts[slot]
            if host is not None and host.alive:
                return host
            if host is not None:
                self.restarts += 1
                if os.getpid() == host.pid_owner:
                    host.kill()
            node = self.node or find_node()
            command = host_command(node, self.host_js, trusted=self.trusted, confine=self.confine, read_paths=read_paths_for(self.host_js))
            self._hosts[slot] = HostProcess(command, workers=self.workers)
            return self._hosts[slot]

    def _restart(self, host: HostProcess, by: str | None = None) -> None:
        """Kill ``host`` and start the next call on a new one. Every other call in flight on it fails with a
        HostCrashed whose ``timeout_cause`` is "host_restart" and ``restarted_by`` is ``by``, the run (or check) whose
        timeout restarted it: the host's loss, never the workflow's."""
        error = HostCrashed(f"the host was restarted because {by or 'another call'} did not end; this call was in flight on it")
        error.timeout_cause, error.restarted_by = TIMEOUT_HOST_RESTART, by  # type: ignore[attr-defined]
        with self._lock:
            for slot, current in self._hosts.items():
                if current is host:
                    host.kill(error)
                    self._hosts[slot] = None
                    self.restarts += 1

    def close(self) -> None:
        with self._lock:
            for slot, host in self._hosts.items():
                if host is not None and host.alive:
                    host.close()
                self._hosts[slot] = None

    def __enter__(self) -> "Runner":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _call(self, method: str, params: dict, timeout: float | None) -> Any:
        host = self._process("check")
        _, future = host.start(method, params)
        limit = timeout or self.check_timeout
        try:
            return future.result(timeout=limit)
        except FutureTimeout:
            # validate and dryRun run authored code on a trusted host: a code node that never returns blocks the
            # check process (never the run process), which is restarted.
            self._restart(host, f"check:{method}")
            raise _timeout(f"{method} took longer than {limit} s (a code node that never returns?); the check host was restarted",
                           TIMEOUT_SCRIPT)

    # -- static checks -----------------------------------------------------------------------------------------------
    def validate(self, workflow: dict, inputs: dict | None = None, *, tools: list[str] | None = None,
                 execute_code: bool | None = None, timeout: float | None = None) -> dict:
        params: dict = {"workflow": workflow}
        if inputs is not None:
            params["input"] = inputs
        if tools is not None:
            params["tools"] = tools
        if execute_code is not None:
            params["executeCode"] = execute_code
        try:
            result = self._call("validate", params, timeout)
        except RpcError as error:
            return {"ok": False, "errors": [{"code": "REQUEST_INVALID", "path": "", "message": str(error)}], "warnings": []}
        except TimeoutError as error:
            return {"ok": False, "errors": [_timeout_issue(error)], "warnings": []}
        return {"ok": bool(result.get("ok")), "errors": _issues(result), "warnings": result.get("warnings", [])}

    def dry_run(self, workflow: dict, inputs: dict | None = None, *, timeout: float | None = None,
                max_steps: int | None = None) -> dict:
        valid = self.validate(workflow, inputs, timeout=timeout)
        if not valid["ok"]:
            return {"ok": False, "errors": valid["errors"], "report": {"status": "invalid"}}
        params: dict = {"workflow": workflow}
        if inputs is not None:
            params["input"] = inputs
        if max_steps is not None:
            params["maxSteps"] = max_steps
        try:
            report = self._call("dryRun", params, timeout)
        except RpcError as error:
            return {"ok": False, "errors": [{"code": "REQUEST_INVALID", "path": "", "message": str(error)}], "report": {"status": "refused"}}
        except TimeoutError as error:
            return {"ok": False, "errors": [_timeout_issue(error)], "report": {"status": "timeout"}}
        errors = [{"code": "DRY_RUN_FAILED", "path": report.get("stage") or "", "message": problem} for problem in report.get("problems", [])]
        return {"ok": bool(report.get("ok")), "errors": errors, "report": report}

    def inspect(self, workflow: dict, *, timeout: float | None = None) -> dict:
        return self._call("inspect", {"workflow": workflow}, timeout)

    # -- workflow mode -----------------------------------------------------------------------------------------------
    def check(self, source: str, tools: list[dict], *, output_schema: dict | None = None,
              timeout: float | None = None) -> dict:
        """Check a workflow-mode script (a Pi codemode script) without compiling it: ``{ok, diagnostics, facts}``, each
        diagnostic ``{line, column, endLine, endColumn, code, reason, rewrite}`` with lines counted in the script.
        ``tools``: ``{name, description?, parameters, returns, effect?: "read" | "write", handover?}``; a tool without
        ``effect: "read"`` counts as a write. A refused script is a result with ``ok: False``, never an exception.
        Raises CompilerUnavailable when the host bundle has no workflow mode, RpcError when the host rejects the request
        or the compiler fails, TimeoutError past ``timeout`` and HostCrashed when the host process dies."""
        params: dict = {"source": source, "tools": tools}
        if output_schema is not None:
            params["outputSchema"] = output_schema
        return self._script("checkScript", params, timeout)

    def compile(self, source: str, tools: list[dict], *, output_schema: dict | None = None,
                input_schema: dict | None = None, name: str | None = None, timeout: float | None = None) -> dict:
        """Compile a workflow-mode script to a workflow: :meth:`check`'s result plus ``workflow`` when ``ok``. Nothing
        runs: neither the script nor any code node. Same errors as :meth:`check`."""
        params: dict = {"source": source, "tools": tools}
        if output_schema is not None:
            params["outputSchema"] = output_schema
        if input_schema is not None:
            params["inputSchema"] = input_schema
        if name is not None:
            params["name"] = name
        return self._script("compileScript", params, timeout)

    def _script(self, method: str, params: dict, timeout: float | None) -> dict:
        try:
            return self._call(method, params, timeout)
        except RpcError as error:
            if error.code == -32601:
                raise CompilerUnavailable(f"this AgentRun host has no {method}: re-vendor the bridge from a build with workflow mode") from error
            raise

    def compiler_meta(self) -> dict:
        """What compiles scripts, for run meta: the host bundle (its name from the package folder down, and its sha256),
        and the vendored source commit when the bundle is the vendored one."""
        path = Path(self.host_js)
        meta: dict = {"via": "stdio", "host": "/".join(path.parts[-3:]), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        source = path.parent.parent / "SOURCE.json"
        if source.is_file():
            vendored = json.loads(source.read_text(encoding="utf-8"))
            meta.update({"commit": vendored.get("commit"), "package": vendored.get("package")})
        return meta

    # -- runs ------------------------------------------------------------------------------------------------------
    def run(self, workflow: dict, inputs: dict, *, run_node: Adapter | None = None, run_judge: Adapter | None = None,
            run_effect: Adapter | None = None, run_code: Adapter | None = None, limits: dict | None = None) -> dict:
        """Run a workflow, answering its adapter calls with the given callables.

        Each callable gets the interpreter's request as a dict (see docs/host-integration.md) plus `cancelled`, a
        threading.Event set when the interpreter abandons the call. It returns the answer, or a `Reply(value, usage)`
        to report tokens (`prompt_tokens`, `completion_tokens`). A `run_judge` answer's own `usage`
        (`input_tokens`, `output_tokens`) is counted too. Raising fails the node; an exception with a `data` dict
        naming a `retryClass` (timeout, http_5xx, http_429, connection, exit) is retried as the call node declares. A
        refusal from run_effect (string `code` and `message`, as halo_worlds.ToolError; see `tool_refusal`) fails the
        call as an EffectFailure with code `effect_exit`, which a map with onItemFailure "collect" collects; uncaught,
        the run error keeps `code: effect_failed`, `adapter`, `label` and `exception`, plus `effect_code` and
        `tool_error`.

        limits: `timeout_s` (whole run, default the Runner's), `max_model_calls`, `max_judge_calls`, `max_effects`
        (past one, the call fails and so does the run), `events` (default True: keep the interpreter's events in the
        trace).
        """
        limits = dict(limits or {})
        timeout = float(limits.get("timeout_s", self.timeout))
        counters = {"model_calls": 0, "judge_calls": 0, "effects": 0, "code_calls": 0,
                    "prompt_tokens": 0, "completion_tokens": 0, "wall_ms": 0}
        caps = {"model_calls": limits.get("max_model_calls"), "judge_calls": limits.get("max_judge_calls"), "effects": limits.get("max_effects")}
        trace: list[dict] = []
        lock = threading.Lock()
        open_calls: dict[Any, threading.Event] = {}

        def adapter(name: str, counter: str, fn: Adapter | None):
            def answer(params: dict, message: dict) -> Any:
                with lock:
                    counters[counter] += 1
                    cap = caps.get(counter)
                    if cap is not None and counters[counter] > cap:
                        raise LimitExceeded(f"{counter} past its limit of {cap}")
                    cancelled = open_calls.setdefault(message["id"], threading.Event())
                started = time.perf_counter()
                entry = {"kind": "call", "method": name, "label": params.get("label") or (params.get("node") or {}).get("label"), "ok": False}
                try:
                    result = fn({**params, "cancelled": cancelled})  # type: ignore[misc]
                    usage = {}
                    if isinstance(result, Reply):
                        usage, result = result.usage, result.value
                    elif name == "runJudge" and isinstance(result, dict) and isinstance(result.get("usage"), dict):
                        usage = {"prompt_tokens": result["usage"].get("input_tokens", 0), "completion_tokens": result["usage"].get("output_tokens", 0)}
                    with lock:
                        counters["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                        counters["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                    entry["ok"] = True
                    return result
                except Exception as error:
                    entry["error"] = f"{type(error).__name__}: {error}"
                    entry["exception"] = type(error).__name__
                    refusal = tool_refusal(error) if name == "runEffect" else None
                    if refusal is None:
                        raise
                    # The host makes this answer an EffectFailure: the call fails, and a map that collects failures
                    # (a compiled try/catch) takes it as a failed item. No retryClass, so it is retried only when the
                    # call node lists effect_exit in retry.on.
                    entry["tool_error"] = refusal
                    tool = (params.get("node") or {}).get("tool")
                    raise RpcError(-32000, entry["error"], {"code": REFUSAL_CODE, "detail": {"tool": tool, "tool_error": refusal}}) from error
                finally:
                    entry["ms"] = round((time.perf_counter() - started) * 1000, 3)
                    with lock:
                        trace.append(entry)
                        open_calls.pop(message["id"], None)
            return answer

        handlers: dict[str, Any] = {}
        adapters: list[str] = []
        for name, counter, fn in (("runNode", "model_calls", run_node), ("runJudge", "judge_calls", run_judge),
                                  ("runEffect", "effects", run_effect), ("runCode", "code_calls", run_code)):
            if fn is not None:
                handlers[name] = adapter(name, counter, fn)
                adapters.append(name)

        def on_cancel(call_id: Any) -> None:
            event = open_calls.get(call_id)
            if event is not None:
                event.set()

        def on_notify(method: str, params: dict) -> None:
            if method == "event":
                with lock:
                    trace.append({"kind": "event", **(params.get("event") or {})})

        handlers["$cancel"] = on_cancel
        handlers["$notify"] = on_notify
        params: dict = {"workflow": workflow, "input": inputs, "adapters": adapters, "events": bool(limits.get("events", True))}
        for key in ("sop", "skill"):
            if key in limits:
                params[key] = limits[key]

        started = time.perf_counter()
        run_ref = uuid.uuid4().hex[:16]  # this call's id, named by the runs a restart it caused takes down
        result: dict = {"ok": False, "status": "error", "output": None, "state": {}, "error": None, "run_id": run_ref}
        try:
            host = self._process()
            run_id, future = host.start("run", params, handlers)
            try:
                outcome = future.result(timeout=timeout)
            except FutureTimeout:
                try:
                    host.notify("cancel", {"id": run_id})
                    outcome = future.result(timeout=5)
                except FutureTimeout:
                    # The run did not end on the cancel: either its own code spins (the host's event loop is blocked)
                    # or it still waits on a callable that ignored the cancel. A probe tells the two apart: a blocked
                    # loop answers nothing. Either way the process is restarted.
                    waiting = _answers(host)
                    self._restart(host, run_ref)
                    if waiting:
                        raise _timeout(f"run took longer than {timeout} s waiting on a callable that ignored the cancel; "
                                       "the host was restarted", TIMEOUT_ADAPTER_WAIT)
                    raise _timeout(f"run took longer than {timeout} s; the host was restarted", TIMEOUT_SCRIPT)
                except HostCrashed:
                    self._restart(host)
                    raise
                except RpcError:
                    # The host answered the cancel, so its event loop was free: the run was waiting on a callable.
                    raise _timeout(f"run took longer than {timeout} s and was cancelled", TIMEOUT_ADAPTER_WAIT)
            result.update(status=outcome["status"], state=outcome.get("state", {}))
            if outcome["status"] == "complete":
                result.update(ok=True, output=outcome.get("output"))
            else:
                result["error"] = {"name": "escalated", "message": (outcome.get("escalation") or {}).get("summary", ""), "escalation": outcome.get("escalation")}
        except RpcError as error:
            result["error"] = {"rpc_code": error.code, **(error.data if isinstance(error.data, dict) else {}), "message": str(error)}
            if result["error"].get("name") == "HostAdapterError":
                result["error"].update(_adapter_failure(trace, str(error)))
            elif result["error"].get("name") == "EffectFailure":
                result["error"].update(_refused_effect(trace, result["error"]))
        except (TimeoutError, HostCrashed) as error:
            result["error"] = {"name": type(error).__name__, "message": str(error), "run_id": run_ref}
            if getattr(error, "timeout_cause", None):
                result["error"]["timeout_cause"] = error.timeout_cause
            if getattr(error, "restarted_by", None):
                result["error"]["restarted_by"] = error.restarted_by
        counters["wall_ms"] = round((time.perf_counter() - started) * 1000, 3)
        result["counters"] = counters
        result["trace"] = trace
        return result


TIMEOUT_ADAPTER_WAIT, TIMEOUT_SCRIPT, TIMEOUT_HOST_RESTART = "adapter_wait", "script", "host_restart"


def _timeout(message: str, cause: str) -> TimeoutError:
    """A TimeoutError that says why as data, `timeout_cause`, set where the bridge decided it: "adapter_wait" when the
    host answered the run's cancel (it was waiting on a Python callable), "script" when the host did not answer and was
    restarted (the workflow's own code was spinning) and for a check (validate, dryRun, compile) that never returned,
    since a check calls no adapter. The name stays TimeoutError."""
    error = TimeoutError(message)
    error.timeout_cause = cause  # type: ignore[attr-defined]
    return error


PROBE_METHOD, PROBE_WAIT_S = "agentrun_bridge.probe", 2.0


def _answers(host: HostProcess, wait: float = PROBE_WAIT_S) -> bool:
    """Whether the host's event loop is free: it answers a method it does not have (any answer, an error included)
    within `wait`. A code node that never returns blocks the loop, so nothing comes back."""
    try:
        _, probe = host.start(PROBE_METHOD, {})
        probe.result(timeout=wait)
    except RpcError:
        return True
    except (FutureTimeout, HostCrashed):
        return False
    return True


def _timeout_issue(error: TimeoutError) -> dict:
    issue = {"code": "TIMEOUT", "path": "", "message": str(error)}
    if getattr(error, "timeout_cause", None):
        issue["timeout_cause"] = error.timeout_cause  # type: ignore[attr-defined]
    return issue


def _adapter_failure(trace: list[dict], message: str) -> dict:
    """Which Python callable failed the run. `code`: `effect_failed` when run_effect raised (the tool refused: the
    workflow's call failed), `limit_exceeded` when a limit stopped it, `adapter_error` when run_node, run_judge or
    run_code raised (the host's model or code side failed)."""
    if message.startswith("LimitExceeded:"):
        return {"code": "limit_exceeded"}
    failed = [entry for entry in trace if entry.get("kind") == "call" and not entry.get("ok")]
    entry = next((e for e in reversed(failed) if e.get("error") == message), failed[-1] if failed else None)
    if entry is None:
        return {"code": "adapter_error"}
    if entry["method"] == "runEffect":
        code = "effect_failed"
    else:
        code = "adapter_error"
    return {"code": code, "adapter": entry["method"], "label": entry.get("label"), "exception": entry.get("exception")}


def _refused_effect(trace: list[dict], error: dict) -> dict:
    """A run failed by a refused tool call nothing caught: the same `code: effect_failed`, `adapter`, `label` and
    `exception` a raising run_effect gives, with the interpreter's own code kept as `effect_code`. Only on an exact
    message match with a refused call in the trace: an EffectFailure the interpreter made itself (a deadline) is left
    as it is."""
    message = str(error.get("message") or "")
    entry = next((e for e in reversed(trace) if e.get("kind") == "call" and e.get("method") == "runEffect"
                  and e.get("tool_error") and e.get("error") == message), None)
    if entry is None:
        return {}
    return {"code": "effect_failed", "effect_code": error.get("code"), "adapter": "runEffect", "label": entry.get("label"),
            "exception": entry.get("exception"), "tool_error": entry["tool_error"]}


_default: Runner | None = None
_default_lock = threading.Lock()


def default_runner() -> Runner:
    """The process-wide Runner, started on first use."""
    global _default
    with _default_lock:
        if _default is None:
            _default = Runner()
        return _default
