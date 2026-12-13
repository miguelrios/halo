"""The ``codemode`` mode: the model writes one Pi codemode script, and the script runs as is in Pi's QuickJS sandbox.

It is the code-mode arm of the workflow-mode comparison (WORKFLOW-MODE.md, EXPLORATION.md Q1). The prompt and the
reply extraction are :mod:`halo_env.js_surface`'s, shared with ``--format js``, so both executors see the same
script. Each run of a script is one Node process (``codemode_host/runner.mjs``) running ``CodemodeSandbox`` from
``@earendil-works/pi-codemode``, with the prelude ``const input = ...;`` plus ``dates`` in front of the script, the
family's tools proxied to the instance's world, ``models.classify`` answered by the same ``run_judge`` adapter that
answers a compiled workflow's judge nodes, and the host tool ``tools.extract_fields`` by the ``run_node`` adapter that
answers its extract nodes (a model call, not an effect).

Ladder, as python mode: no script in the reply 0; a syntax error 0.05 (a repair turn answers it with ``--max_turns 2``);
otherwise 0.1 + 0.9 x pass rate on the K unseen instances, times the cost factor on a full pass.

Failures. A refused tool call rejects in the script with the world's ``code: message``, and any other exception from a
tool does the same, as an effect failure fails a call node. A judge that answers but cannot be mapped resolves the
classify call with ``stopReason: "error"`` and ``errorMessage``, as Pi does for a provider error. A judge endpoint that
cannot be reached (:data:`halo_env.backends.INFRA_ADAPTER_ERRORS`), a runner that dies or a sandbox failure ends the run
as ``infra_error``, which grades the episode as no signal. The sandbox deadline (``--codemode_timeout``) covers judge
time too; ``counters.judge_ms`` and ``node_ms`` say how much of a timed-out run was waiting on the judge and
on extract_fields.

Setup: Node 22.19 or later (``$HALO_NODE``, else ``node`` on PATH) and ``cd codemode_host && npm ci --ignore-scripts``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from halo_env import backends, judge_capture, js_surface
from halo_env.prompt import render_repair_feedback
from halo_env.python_mode import PythonCore
from halo_env.reward import STAGE_INVALID, STAGE_RAN, STAGE_UNPARSEABLE, InstanceRun

logger = logging.getLogger(__name__)

STAGE_INFRA = "infra_error"
HOST_DIR = Path(__file__).resolve().parents[1] / "codemode_host"
RUNNER = HOST_DIR / "runner.mjs"
MIN_NODE = (22, 19)
KILL_GRACE_S = 10.0


class CodemodeUnavailable(RuntimeError):
    """Node or pi-codemode is missing: the host cannot run scripts at all."""


class _Infra(Exception):
    """The run failed on the host's side."""


# --- the runner process --------------------------------------------------------------------------------------------

_NODE: dict[str, str] = {}


def resolve_node() -> str:
    """The Node binary, checked once: ``$HALO_NODE`` or ``node`` on PATH, at least :data:`MIN_NODE`."""
    node = os.environ.get("HALO_NODE") or shutil.which("node") or ""
    if node in _NODE:
        return _NODE[node]
    if not node:
        raise CodemodeUnavailable("no node on PATH; set HALO_NODE to a Node 22.19+ binary")
    try:
        version = subprocess.run([node, "-v"], capture_output=True, text=True, timeout=30, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise CodemodeUnavailable(f"{node} -v failed: {exc}") from exc
    match = re.match(r"v(\d+)\.(\d+)", version)
    if not match or (int(match.group(1)), int(match.group(2))) < MIN_NODE:
        raise CodemodeUnavailable(f"{node} is {version}; pi-codemode needs Node {MIN_NODE[0]}.{MIN_NODE[1]} or later (set HALO_NODE)")
    if not os.environ.get("HALO_PI_CODEMODE") and not (HOST_DIR / "node_modules" / "@earendil-works" / "pi-codemode").is_dir():
        raise CodemodeUnavailable(f"pi-codemode is not installed: cd {HOST_DIR.name} && npm ci --ignore-scripts")
    _NODE[node] = node
    return node


def runner_command() -> list[str]:
    return [resolve_node(), str(RUNNER)]


def _runner_env() -> dict[str, str]:
    env = {"PATH": os.environ.get("PATH", ""), "LANG": "C.UTF-8"}
    if os.environ.get("NODE_COMPILE_CACHE"):
        env["NODE_COMPILE_CACHE"] = os.environ["NODE_COMPILE_CACHE"]
    if os.environ.get("HALO_PI_CODEMODE"):  # pi-codemode's dist/index.js elsewhere
        env["PI_CODEMODE"] = Path(os.environ["HALO_PI_CODEMODE"]).resolve().as_uri()
    return env


class _Process:
    """One runner process speaking JSON lines, killed after ``kill_after_s``."""

    def __init__(self, command: Sequence[str], kill_after_s: float):
        self.proc = subprocess.Popen(list(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, env=_runner_env(), cwd=str(HOST_DIR), bufsize=1)  # fmt: skip
        self.killed = False
        self.timer = threading.Timer(kill_after_s, self.kill)
        self.timer.start()

    def kill(self) -> None:
        self.killed = True
        if self.proc.poll() is None:
            self.proc.kill()

    def send(self, obj: Any) -> None:
        self.proc.stdin.write(json.dumps(obj, default=str) + "\n")
        self.proc.stdin.flush()

    def read(self) -> dict | None:
        line = self.proc.stdout.readline()
        return json.loads(line) if line else None

    def close(self) -> str:
        self.timer.cancel()
        if self.proc.poll() is None:
            self.proc.kill()
        try:
            _, err = self.proc.communicate(timeout=10)
        except (subprocess.TimeoutExpired, ValueError, OSError):
            err = ""
        return (err or "")[-400:]


# --- error positions -------------------------------------------------------------------------------------------------

_POSITION = re.compile(r"codemode\.js:(\d+)")


def script_positions(text: str, offset: int) -> str:
    """``codemode.js:N`` in a sandbox error, as the line of the model's script (``script:N``) or of the prelude."""

    def fix(match: re.Match) -> str:
        line = int(match.group(1))
        return f"script:{line - offset}" if line > offset else f"prelude:{line}"

    return _POSITION.sub(fix, text or "")


# --- models.classify -------------------------------------------------------------------------------------------------

CLASSIFIER_CONTEXT_SHAPE = (
    '{ state: { ... }, images?: [{ type: "image", data: <base64>, mimeType }], questions: { <id>: { type: "choice", '
    "instructions, criteria: { <label>: <meaning> } } | { type: \"score\", instructions, criteria: [<lowest level>, ..., "
    '<highest level>] } | { type: "bool", instructions, criteria: { true: <meaning>, false: <meaning> } } } }'
)


def _describe(value: Any) -> str:
    """Pi's ``describeValue``: ``undefined``, ``a string``, ``an array`` or the keys of an object."""
    if value is None:
        return "undefined"
    if isinstance(value, list):
        return "an empty array" if not value else "an array"
    if isinstance(value, dict):
        keys = list(value)
        if not keys:
            return "{}"
        return "{ " + ", ".join(keys[:6]) + (", ..." if len(keys) > 6 else "") + " }"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, bool):
        return "a boolean"
    return "a number" if isinstance(value, int | float) else f"a {type(value).__name__}"


def classifier_context_problem(context: Any) -> str | None:
    """Pi's ``checkClassifierContext`` (coding-agent extensions/codemode/execute.ts): the error a malformed context
    gets in Pi, or None."""

    def fail(problem: str) -> str:
        return f"models.classify() {problem}. Expected context: {CLASSIFIER_CONTEXT_SHAPE}."

    if not isinstance(context, dict):
        return fail(f"expects a context object as its second argument, got {_describe(context)}")
    state, images, questions = context.get("state"), context.get("images"), context.get("questions")
    if not isinstance(state, dict):
        return fail(f"context.state must be an object, got {_describe(state)}")
    if images is not None:
        if not isinstance(images, list):
            return fail(f"context.images must be an array, got {_describe(images)}")
        for i, image in enumerate(images):
            if not (isinstance(image, dict) and image.get("type") == "image" and isinstance(image.get("data"), str)
                    and isinstance(image.get("mimeType"), str)):  # fmt: skip
                return fail(f"context.images[{i}] must be an image block, got {_describe(image)}")
    if not isinstance(questions, dict) or not questions:
        return fail(f"context.questions must map question IDs to questions, got {_describe(questions)}")

    def strings(values: list) -> bool:
        return bool(values) and all(isinstance(v, str) for v in values)

    for qid, question in questions.items():
        at = f"context.questions.{qid}"
        if not isinstance(question, dict):
            return fail(f"{at} must be a question object, got {_describe(question)}")
        kind, criteria = question.get("type"), question.get("criteria")
        if not isinstance(question.get("instructions"), str):
            return fail(f"{at}.instructions must be a string")
        if kind == "choice":
            if not isinstance(criteria, dict) or not strings(list(criteria.values())):
                return fail(f'{at} is a "choice" question, so criteria must map each label to its meaning')
        elif kind == "score":
            if not isinstance(criteria, list) or not strings(criteria):
                return fail(f'{at} is a "score" question, so criteria must list the levels as strings, lowest first')
        elif kind == "bool":
            if not (isinstance(criteria, dict) and isinstance(criteria.get("true"), str) and isinstance(criteria.get("false"), str)):
                return fail(f'{at} is a "bool" question, so criteria must be {{ true: string, false: string }}')
        else:
            return fail(f'{at}.type must be "choice", "score", or "bool", got {json.dumps(kind)}')
    return None


def judge_questions(questions: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Pi's classifier questions as AgentRun judge questions: ``bool`` is ``noul``; choice and score are the same."""
    out = {}
    for qid, q in questions.items():
        kind = "noul" if q["type"] == "bool" else q["type"]
        criteria = {"true": q["criteria"]["true"], "false": q["criteria"]["false"]} if kind == "noul" else q["criteria"]
        out[qid] = {"type": kind, "instructions": q["instructions"], "criteria": criteria}
    return out


def pi_answer(kind: str, answer: Mapping[str, Any]) -> dict[str, Any]:
    """An AgentRun judge answer in Pi's ``ClassifierAnswer`` shape."""
    if kind == "bool":
        return {"type": "bool", "probability": float(answer["noul"])}
    if kind == "choice":
        choice = answer["choice"]
        return {"type": "choice", "choice": choice, "probabilities": dict(answer.get("probabilities") or {choice: 1.0}),
                "confidence": float(answer.get("confidence", 1.0))}  # fmt: skip
    return {"type": "score", "score": float(answer["score"]), "confidence": float(answer.get("confidence", 1.0))}


def _is_infra(exc: BaseException) -> bool:
    names = {cls.__name__ for cls in type(exc).__mro__}
    return bool(names & set(backends.INFRA_ADAPTER_ERRORS))


def classify(run_judge: Callable[[dict], dict], args: Any, counters: dict[str, Any]) -> tuple[bool, Any]:
    """Answer one ``models.classify(model, context)`` call. ``(True, ClassifierResult)``, or ``(False, message)`` for a
    malformed context (the call rejects, as in Pi). Raises :class:`_Infra` when the judge endpoint is unreachable."""
    args = list(args) if isinstance(args, list) else [args]
    model = args[0] if args else None
    problem = classifier_context_problem(args[1] if len(args) > 1 else None)
    if problem:
        return False, problem
    context = args[1]
    named = model if isinstance(model, dict) else {}
    result: dict[str, Any] = {"provider": str(named.get("provider") or "host"), "model": str(named.get("id") or model or "")}
    counters["judge_calls"] += 1
    started = time.monotonic()
    try:
        reply = run_judge({"state": context["state"], "questions": judge_questions(context["questions"])})
    except Exception as exc:  # noqa: BLE001 - sorted below into the host's failure and the judge's
        if _is_infra(exc):
            raise _Infra(f"judge {type(exc).__name__}: {str(exc)[:200]}") from exc
        return True, {**result, "answers": {}, "stopReason": "error", "errorMessage": f"{type(exc).__name__}: {exc}"}
    finally:
        counters["judge_ms"] += (time.monotonic() - started) * 1000
    usage = reply.get("usage") or {}
    counters["prompt_tokens"] += int(usage.get("input_tokens") or 0)
    counters["completion_tokens"] += int(usage.get("output_tokens") or 0)
    try:
        answers = {qid: pi_answer(q["type"], reply["answers"][qid]) for qid, q in context["questions"].items()}
    except (KeyError, TypeError, ValueError) as exc:
        return True, {**result, "answers": {}, "stopReason": "error", "errorMessage": f"the judge's answers do not fit: {exc!r}"}
    tokens = {"input": int(usage.get("input_tokens") or 0), "output": int(usage.get("output_tokens") or 0)}
    return True, {**result, "answers": answers, "usage": {**tokens, "totalTokens": sum(tokens.values()), "cost": {"total": 0}},
                  "stopReason": "stop"}  # fmt: skip


def extract_fields(run_node: Callable[[dict], Any] | None, args: Any, counters: dict[str, Any]) -> tuple[bool, Any]:
    """Answer one ``tools.extract_fields(args)`` call through ``run_node``, the adapter that answers a compiled
    workflow's extract nodes. ``(True, value)`` or ``(False, message)``: arguments or an answer that do not fit reject the
    call, as a failed extract node fails the run. Raises :class:`_Infra` when the endpoint is unreachable."""
    if run_node is None:
        raise _Infra("extract_fields was called but this host has no run_node adapter")
    request, problem = js_surface.extract_request(args)
    if problem:
        return False, problem
    counters["model_calls"] += 1
    started = time.monotonic()
    try:
        reply = run_node(request)
    except Exception as exc:  # noqa: BLE001 - sorted below into the host's failure and the model's
        if _is_infra(exc):
            raise _Infra(f"extract_fields {type(exc).__name__}: {str(exc)[:200]}") from exc
        return False, f"extract_fields: {type(exc).__name__}: {exc}"
    finally:
        counters["node_ms"] += (time.monotonic() - started) * 1000
    value, usage = (reply.value, reply.usage or {}) if hasattr(reply, "value") and hasattr(reply, "usage") else (reply, {})
    counters["prompt_tokens"] += int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    counters["completion_tokens"] += int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    problem = js_surface.extract_value_problem(args["fields"], value)
    return (False, problem) if problem else (True, value)


# --- checking and running a script -----------------------------------------------------------------------------------


def check_script(script: str, inputs: Mapping[str, Any], *, command: Sequence[str] | None = None, timeout_s: float = 30.0) -> list[str]:
    """Syntax errors in the script with its prelude (V8's parser; nothing runs). Raises :class:`CodemodeUnavailable`
    when the checker itself fails."""
    offset = js_surface.prelude_lines(inputs)
    proc = _Process(command or runner_command(), timeout_s)
    try:
        proc.send({"check": {"source": js_surface.prelude(inputs) + script, "lineOffset": -offset}})
        msg = proc.read()
    except (BrokenPipeError, OSError, json.JSONDecodeError) as exc:
        raise CodemodeUnavailable(f"script check failed: {exc!r}") from exc
    finally:
        stderr = proc.close()
    if not msg or "checked" not in msg:
        raise CodemodeUnavailable(f"script check failed: {stderr or 'no answer'}")
    checked = msg["checked"]
    if checked.get("ok"):
        return []
    error = checked.get("error") or {}
    line = error.get("line")
    where = f" at line {line}" if isinstance(line, int) and line > 0 else ""
    return [f"{error.get('name') or 'SyntaxError'}{where}: {error.get('message') or 'the script does not parse'}"]


def _buffered_call_seq(frame: Any, last_seq: Any) -> int | None:
    if not isinstance(frame, dict) or set(frame) != {"call"}:
        return None
    if type(last_seq) is not int or last_seq < 1:
        return None
    call = frame["call"]
    if not isinstance(call, dict):
        return None
    if not ({"seq", "kind", "name"} <= set(call) <= {"seq", "kind", "name", "args"}):
        return None
    seq = call["seq"]
    if type(seq) is not int or seq <= last_seq:
        return None
    if call["kind"] not in ("tool", "classify"):
        return None
    if not isinstance(call["name"], str) or not call["name"]:
        return None
    return seq


def _terminal_after_pipe(proc: _Process, last_seq: Any = None) -> dict | None:
    """Prove a normal exit with a validated terminal frame at EOF in the pipe.

    QuickJS may emit further unawaited calls and finish before the host can send
    the answer to an earlier call. Node writes done before exiting. Only after
    proving a clean exit (not killed, rc == 0), skip already-buffered
    well-formed call frames with strictly monotonic seq (never answering or
    executing them) until the last line before EOF is a validated done frame.
    Never rescue a killed runner, a sandbox fault, a malformed frame or a
    truncated protocol stream.
    """
    if proc.killed:
        return None
    try:
        # A closed read end can precede the kernel publishing the exit status.
        if proc.proc.wait(timeout=0.25) != 0 or proc.killed:
            return None
        while True:
            line = proc.proc.stdout.readline()
            if not line.endswith("\n"):
                return None
            frame = json.loads(line)
            next_seq = _buffered_call_seq(frame, last_seq)
            if next_seq is not None:
                last_seq = next_seq
                continue
            if proc.proc.stdout.read(1):
                return None
            break
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    if not isinstance(frame, dict) or set(frame) != {"done"}:
        return None
    done = frame["done"]
    if not isinstance(done, dict) or type(done.get("ok")) is not bool:
        return None
    if type(done.get("calls")) is not int or done["calls"] < 0 or not isinstance(done.get("output"), str):
        return None
    if set(done) != {"ok", "calls", "output", "value" if done["ok"] else "error"}:
        return None
    if not done["ok"]:
        error = done["error"]
        if not isinstance(error, dict) or not isinstance(error.get("message"), str):
            return None
        kind = error.get("kind")
        if not isinstance(kind, str) or not kind or kind in ("sandbox", "aborted"):
            return None
    return None if proc.killed else frame


def run_script(script: str, inputs: Mapping[str, Any], world: Any, tools: Sequence[str], run_judge: Callable[[dict], dict],
               *, run_node: Callable[[dict], Any] | None = None, host_tools: Sequence[str] = (), timeout_s: float = 30.0, memory_mb: int = 512,
               command: Sequence[str] | None = None) -> dict[str, Any]:
    """Run ``script`` on one instance. ``{status, output, error, counters}``; status complete, failed or infra_error.
    ``tools`` are the family's (proxied to ``world``); ``host_tools`` are the host tools the family gets
    (``js_surface.host_tools_for``), and ``extract_fields`` among them goes to ``run_node``."""
    counters: dict[str, Any] = {"effects": 0, "judge_calls": 0, "model_calls": 0, "code_calls": 0, "prompt_tokens": 0,
                                "completion_tokens": 0, "judge_ms": 0.0, "node_ms": 0.0}  # fmt: skip
    offset = js_surface.prelude_lines(inputs)
    allowed = set(tools)
    started = time.monotonic()
    result: dict[str, Any] = {"status": "failed", "output": None, "error": None}
    proc = _Process(command or runner_command(), timeout_s + KILL_GRACE_S)
    try:
        hosted = [name for name in host_tools if name not in allowed]
        proc.send({"run": {"source": js_surface.prelude(inputs) + script, "tools": [*tools, *hosted], "timeoutMs": int(timeout_s * 1000),
                           "memoryLimitBytes": int(memory_mb) * 1024 * 1024}})  # fmt: skip
        terminal = None
        while True:
            msg = terminal if terminal is not None else proc.read()
            if msg is None:
                if proc.killed:
                    result["error"] = {"name": "Timeout", "kind": "timeout", "message": f"the script did not finish within {timeout_s:g} s"}
                    break
                raise _Infra("the codemode runner exited without an answer")
            if "done" in msg:
                done = msg["done"]
                if done.get("ok"):
                    result.update(status="complete", output=done.get("value"))
                else:
                    error = dict(done.get("error") or {})
                    if error.get("kind") in ("sandbox", "aborted"):
                        raise _Infra(f"sandbox {error.get('kind')}: {str(error.get('message'))[:200]}")
                    error["message"] = script_positions(str(error.get("message") or ""), offset)
                    if error.get("stack"):
                        error["stack"] = script_positions(str(error["stack"]), offset)[:1000]
                    if error.get("kind") == "timeout":
                        error["name"] = "Timeout"
                    result["error"] = error
                if done.get("output"):
                    result["console"] = done["output"]
                break
            call = msg.get("call") or {}
            answer: dict[str, Any] = {"seq": call.get("seq")}
            if call.get("kind") == "tool" and call.get("name") == js_surface.EXTRACT_FIELDS.name and call.get("name") in hosted:
                ok, value = extract_fields(run_node, call.get("args"), counters)
                answer.update(ok=ok, **({"value": value} if ok else {"message": value}))
            elif call.get("kind") == "tool":
                counters["effects"] += 1
                name = call.get("name")
                try:
                    if name not in allowed:
                        raise backends.UnknownTool(f"no tool named {name!r} for this task")
                    answer.update(ok=True, value=world.call(name, dict(call.get("args") or {})))
                except Exception as exc:  # noqa: BLE001 - a failed effect rejects the call in the script, as it fails a call node
                    code = getattr(exc, "code", None) or type(exc).__name__
                    answer.update(ok=False, message=f"{code}: {getattr(exc, 'message', None) or exc}")
            elif call.get("kind") == "classify":
                ok, value = classify(run_judge, call.get("args"), counters)
                answer.update(ok=ok, **({"value": value} if ok else {"message": value}))
            else:
                answer.update(ok=False, message=f"unknown call kind {call.get('kind')!r}")
            try:
                proc.send({"answer": answer})
            except BrokenPipeError:
                terminal = _terminal_after_pipe(proc, last_seq=call.get("seq"))
                if terminal is None:
                    raise
                counters["terminal_after_pipe"] = 1
                # Process the same done frame as on the normal read path.
    except _Infra as exc:
        result.update(status="infra_error", output=None, error={"code": "infra", "message": str(exc)})
    except (BrokenPipeError, OSError, json.JSONDecodeError) as exc:
        if proc.killed:
            result["error"] = {"name": "Timeout", "kind": "timeout", "message": f"the script did not finish within {timeout_s:g} s"}
        else:
            result.update(status="infra_error", output=None, error={"code": "infra", "message": f"runner: {exc!r}"})
    finally:
        stderr = proc.close()
    if result["status"] == "infra_error" and stderr:
        result["error"]["stderr"] = stderr
    counters["wall_ms"] = (time.monotonic() - started) * 1000
    result["counters"] = counters
    return result


# --- the episode core ----------------------------------------------------------------------------------------------


class CodemodeCore(PythonCore):
    """:class:`PythonCore`'s episode, with the JS surface and the QuickJS runner. ``run_judge`` answers classify and
    ``run_node`` answers ``tools.extract_fields`` (a script that calls it without one is a host failure)."""

    LENGTH_NUDGE = js_surface.LENGTH_NUDGE
    EMPTY_NUDGE = js_surface.EMPTY_NUDGE

    def __init__(self, worlds: str = "halo_worlds", *, run_judge: Callable[[dict], dict], run_node: Callable[[dict], Any] | None = None,
                 k_unseen: int = 4, run_target: bool = True, timeout_s: float = 30.0, memory_mb: int = 512,
                 ladder: Mapping[str, Any] | None = None, max_feedback_errors: int = 8,
                 command: Sequence[str] | None = None,
                 adapters_for: Callable[[Any, int], tuple[Callable[[dict], Any] | None, Callable[[dict], dict]]] | None = None):  # fmt: skip
        super().__init__(worlds, judge=run_judge, k_unseen=k_unseen, run_target=run_target, timeout_s=timeout_s, ladder=ladder,
                         max_feedback_errors=max_feedback_errors)  # fmt: skip
        self.run_judge = run_judge
        self.run_node = run_node
        self.adapters_for = adapters_for  # (family, seed) -> (run_node, run_judge) per seed, e.g. an instance's oracle
        self.memory_mb = int(memory_mb)
        self.command = list(command) if command else runner_command()  # fails here, before any episode, without Node

    def system_prompt(self, examples: Sequence[Any] = ()) -> str:
        return js_surface.JS_SYSTEM_PROMPT

    def task(self, family_id: str, seed: int):
        family = self.worlds.get(family_id)
        return backends.task_spec(family, family.sample(int(seed)))

    def user_prompt(self, row: Mapping[str, Any]) -> str:
        return js_surface.render_js_user_prompt(self.task(row["family_id"], row["prompt_seed"]))

    def check(self, action: str, record: Mapping[str, Any]) -> dict[str, Any]:
        script, why = js_surface.extract_script(action)
        if script is None:
            return {"stage": STAGE_UNPARSEABLE, "errors": [why], "workflow": None}
        inputs = self.task(record["family_id"], record["prompt_seed"]).inputs
        try:
            errors = check_script(script, inputs, command=self.command)
        except CodemodeUnavailable as exc:
            return {"stage": STAGE_INFRA, "errors": [str(exc)], "workflow": script}
        if errors:
            return {"stage": STAGE_INVALID, "errors": errors, "workflow": script}
        return {"stage": STAGE_RAN, "errors": [], "workflow": script}

    def repair_message(self, attempt: Mapping[str, Any]) -> str:
        """The same message ``--format js`` sends for a compile error (:func:`halo_env.prompt.render_repair_feedback`)."""
        return render_repair_feedback(attempt["errors"], max_errors=self.max_feedback_errors, footer=js_surface.REPAIR_FOOTER,
                                      header=js_surface.REPAIR_HEADER)  # fmt: skip

    def record_attempt(self, record: dict, attempt: Mapping[str, Any]) -> None:
        super().record_attempt(record, attempt)
        if attempt["stage"] == STAGE_INFRA:
            record["infra_error"] = attempt["errors"][0] if attempt["errors"] else "codemode host failure"

    def finish(self, record: dict, attempt: Mapping[str, Any]) -> None:
        super().finish(record, attempt)
        record["script"] = record.pop("program", None)  # verbatim, so the same script can be replayed or compiled

    def run_all(self, script: str, record: Mapping[str, Any]) -> list[InstanceRun]:
        """Run ``script`` on the unseen seeds (and the target): a function of script, family and seeds only."""
        family = self.worlds.get(record["family_id"])
        plan = [(seed, "unseen") for seed in record["unseen_seeds"]]
        if self.run_target:
            plan.append((record["prompt_seed"], "target"))
        tools = [t.name for t in family.tools]
        host_tools = [t.name for t in js_surface.host_tools_for(family)]
        backends.refuse_final(*(seed for seed, _ in plan))
        runs = []
        for seed, role in plan:
            instance = family.sample(seed)
            world = backends.world_of(instance)
            before = world.snapshot() if callable(getattr(world, "snapshot", None)) else None
            run_node, run_judge = self.adapters_for(family, seed) if self.adapters_for else (self.run_node, self.run_judge)
            judge_calls: list[dict[str, Any]] = []  # each classify call's request and answers (judge_capture, log only)
            if judge_capture.enabled():
                run_judge = judge_capture.recording(run_judge, judge_calls, family_id=family.id, seed=seed)
            res = run_script(script, instance.inputs, world, tools, run_judge, run_node=run_node, host_tools=host_tools,
                             timeout_s=self.timeout_s, memory_mb=self.memory_mb, command=self.command)  # fmt: skip
            if res["status"] == "infra_error":
                logger.warning("codemode host failure on %s seed %s: %s", family.id, seed, res["error"])
                runs.append(InstanceRun(seed=seed, role=role, status="infra_error", passed=False, error=res["error"], counters=res["counters"],
                                        judge_calls=judge_calls))  # fmt: skip
                continue
            check = instance.check(world, res["output"])
            runs.append(
                InstanceRun(
                    seed=seed, role=role, status=res["status"], passed=res["status"] == "complete" and bool(check.passed),
                    tests=list(getattr(check, "tests", []) or []), error=res["error"], output=res["output"],
                    counters=res["counters"], effects=backends.world_effects(instance, world, before), judge_calls=judge_calls,
                )
            )
        return runs

    def invalid_reason(self, record: Mapping[str, Any]) -> str | None:
        """No signal when the host failed: the checker, the runner or the judge endpoint."""
        if record.get("infra_error"):
            return f"codemode host failure: {record['infra_error']}"
        broken = [r for r in self.runs(record, "unseen") + self.runs(record, "target") if r.status == "infra_error"]
        if broken:
            return f"codemode host failure on seed {broken[0].seed}: {broken[0].error}"
        return None


def adapters_for(args: Any) -> tuple[Callable[[dict], Any], Callable[[dict], dict]]:
    """The eval's ``(run_node, run_judge)``: the adapters (``--node_adapters``) that answer a compiled workflow's
    extract and judge nodes, against the policy endpoint, so both arms of the comparison share them."""
    from halo_env.eval import node_adapter_kwargs

    return backends.load_node_adapters(args.node_adapters, base_url=args.base_url, model=args.model,
                                       **(node_adapter_kwargs(args) or {}))  # fmt: skip


def codemode_episode(core: CodemodeCore, client: Any, sampling: Any, row: Mapping[str, Any], *, max_turns: int = 1):
    """One codemode episode: the compile episode's turn logic over :class:`CodemodeCore`, with the JS prompt."""
    from halo_env import lite

    return lite.compile_episode(core, client, sampling, {**row, "prompt": core.user_prompt(row)}, max_turns=max_turns)
