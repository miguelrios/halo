"""The ``python`` baseline: the model writes one Python function instead of a workflow.

The question it answers is "why not just write Python?". Same task, same run shown, same tools and schemas, same
graded instances, same reward ladder; the program is the compiled artifact, run once per instance in a child process
(:mod:`halo_env.py_sandbox`) with the instance's world behind ``call`` and the policy endpoint behind ``judge``::

    def run(inputs, call, judge):
        order = call("get_order", {"order_id": inputs["order_id"]})   # tool result as a dict; ToolError on refusal
        label = judge("Is the item damaged?", text, [True, False])    # one of the given answers, by a model
        return {...}                                                   # matches the output schema

Ladder: no program in the reply 0; a syntax error or no ``run`` 0.05; otherwise 0.1 + 0.9 x pass rate on the K
unseen instances, times the cost factor (judge calls and tokens) on a full pass. A repair turn (``--max_turns 2``)
answers a syntax error. There is no dry run.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from halo_env import backends
from halo_env.prompt import PY_JUDGE_SYSTEM_PROMPT, TaskSpec, _schema_line, compact_json, render_tools
from halo_env.reward import STAGE_INVALID, STAGE_RAN, STAGE_UNPARSEABLE, InstanceRun, LadderResult, RewardConfig, ladder

logger = logging.getLogger(__name__)

SANDBOX = Path(__file__).with_name("py_sandbox.py")

PYTHON_SYSTEM_PROMPT = """\
You write one Python function that performs a recurring task. The user describes the task, the tools of the system it \
runs against and one run's input. Reply with only the Python code (one ```python block is fine): a function

def run(inputs, call, judge):

that handles every run of the task, not only the one shown. Read run-specific values from inputs and from tool \
results; never copy them from the example into the code.
- inputs: this run's input, a dict matching the input schema.
- call(tool, args): calls one listed tool with a dict of arguments and returns its result as a dict shaped as the \
tool's returns. A refused call raises ToolError (attributes code and message) and changes nothing.
- judge(question, text, answers): a judge model answers one question about a text with exactly one item of the list \
answers (strings, or [True, False]). Use it for meaning in free text; include an answer such as "unclear" when the \
task says what to do with a text that does not settle the question.
- Return a dict matching the output schema.
Rules: perform every write the task asks for through call (an escalation or hand-off too, through its tool), and never \
report a write you did not perform. Some listed tools are not needed. Exact work (lookups, arithmetic, dates, \
comparisons) is plain Python; judgment about free text goes to judge. You may import only json, math, re, datetime, \
collections, itertools, functools, statistics, decimal, fractions, string, operator, copy, typing, dataclasses, enum. \
No files, no network, no printing needed. Each judge call costs a model call each time the function runs.\
"""

REPAIR_HEADER = "The code you returned was rejected, so nothing ran:"
REPAIR_FOOTER = "Reply with the corrected complete Python code."
LENGTH_NUDGE = "Your previous reply was cut off before the code was complete, so nothing was recorded. Reply with the complete code now."
EMPTY_NUDGE = "Your previous reply contained no code, so nothing was recorded. Reply with the complete code now."

_FENCE = re.compile(r"```(?:python|py)?\s*\n(?P<body>.*?)```", re.DOTALL)
_THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


def render_python_user_prompt(task: TaskSpec) -> str:
    return "\n".join(
        [
            f"Task: {task.request.strip()}",
            "",
            f"This run's input (each run passes its own input as inputs): {compact_json(task.inputs)}",
            _schema_line("Input schema", task.input_schema),
            _schema_line("Output schema (run's return value must match it)", task.output_schema),
            "",
            "Tools:",
            render_tools(task.tools),
        ]
    )


def extract_program(reply: str) -> tuple[str | None, str | None]:
    """``(code, None)`` or ``(None, why)``: the first fenced block, else the whole reply."""
    body = _THINK.sub("", reply or "", count=1).strip()
    fenced = _FENCE.search(body)
    code = fenced.group("body") if fenced else body
    if not code.strip():
        return None, "empty reply: no code"
    return code, None


def check_program(code: str) -> list[str]:
    """Static errors: syntax, and a missing top-level ``run`` taking three arguments."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError at line {exc.lineno}: {exc.msg}"]
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run":
            if len(node.args.args) < 3 and node.args.vararg is None:
                return ["run must take three arguments: run(inputs, call, judge)"]
            return []
    return ["no top-level function run(inputs, call, judge)"]


# --- the judge behind judge() --------------------------------------------------------------------------------------


def _match(reply: str, answers: Sequence[Any]) -> Any:
    text = _THINK.sub("", reply or "", count=1).strip().strip("`\"'.").strip()
    low = text.lower()
    for a in answers:
        if isinstance(a, bool):
            if low in (("true", "yes") if a else ("false", "no")):
                return a
        elif str(a).lower() == low:
            return a
    for a in answers:  # an answer stated inside a short sentence
        if not isinstance(a, bool) and re.search(rf"\b{re.escape(str(a).lower())}\b", low):
            return a
    raise ValueError(f"the judge answered {text[:80]!r}, not one of {list(answers)!r}")


def make_judge(client: Any, model: str, *, extra_body: Mapping[str, Any] | None = None, max_tokens: int = 1024) -> Callable:
    """``judge(question, text, answers) -> (answer, usage)`` against the policy endpoint, temperature 0."""

    def judge(question: str, text: str, answers: Sequence[Any]) -> tuple[Any, dict]:
        shown = " | ".join(json.dumps(a) if isinstance(a, bool) else str(a) for a in answers)
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": PY_JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {question}\nText: {text}\nAllowed answers: {shown}"},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            **dict(extra_body or {}),
        }
        response = client.create(**body)
        usage = response.get("usage") or {}
        content = ((response.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        tokens = {"prompt_tokens": int(usage.get("prompt_tokens") or 0), "completion_tokens": int(usage.get("completion_tokens") or 0)}
        return _match(content, answers), tokens

    return judge


def judge_for(args: Any, client: Any) -> Callable:
    return make_judge(client, args.model, extra_body=json.loads(args.node_extra_body or "{}"))


# --- running a program on an instance ------------------------------------------------------------------------------


def _sandbox_command() -> list[str]:
    cmd = [sys.executable, "-I", "-S", str(SANDBOX)]
    if os.environ.get("HALO_ENV_PY_NO_UNSHARE") != "1" and _unshare_works():
        return ["unshare", "-rn", *cmd]
    return cmd


_UNSHARE: bool | None = None


def _unshare_works() -> bool:
    global _UNSHARE
    if _UNSHARE is None:
        _UNSHARE = False
        if shutil.which("unshare"):
            try:
                _UNSHARE = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10).returncode == 0
            except (OSError, subprocess.SubprocessError):
                _UNSHARE = False
    return _UNSHARE


def run_program(code: str, inputs: Mapping[str, Any], world: Any, allowed_tools: Sequence[str], judge: Callable,
                *, timeout_s: float = 30.0, memory_mb: int = 1024) -> dict[str, Any]:
    """Run ``code`` on one instance. Returns ``{status, output, error, counters}``; status complete or failed."""
    counters = {"effects": 0, "judge_calls": 0, "model_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    started = time.monotonic()
    proc = subprocess.Popen(
        _sandbox_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        env={"PATH": os.environ.get("PATH", ""), "LANG": "C.UTF-8"}, cwd="/",
    )

    def send(obj: Any) -> None:
        proc.stdin.write(json.dumps(obj, default=str) + "\n")
        proc.stdin.flush()

    import threading

    timer = threading.Timer(timeout_s, proc.kill)
    timer.start()
    result: dict[str, Any] = {"status": "failed", "output": None, "error": None}
    try:
        send({"code": code, "inputs": dict(inputs), "cpu_s": int(timeout_s), "memory_mb": memory_mb})
        while True:
            line = proc.stdout.readline()
            if not line:
                timed_out = time.monotonic() - started >= timeout_s
                result["error"] = {"name": "Timeout" if timed_out else "Exited", "message": f"the program {'timed out' if timed_out else 'exited'} without an answer"}
                break
            msg = json.loads(line)
            op = msg.get("op")
            if op == "call":
                counters["effects"] += 1
                tool = msg.get("tool")
                if tool not in allowed_tools:
                    send({"ok": False, "code": "unknown_tool", "message": f"no tool named {tool!r} for this task"})
                    continue
                try:
                    send({"ok": True, "result": world.call(tool, dict(msg.get("args") or {}))})
                except Exception as exc:  # halo_worlds.ToolError: code and message; the world is unchanged
                    send({"ok": False, "code": getattr(exc, "code", type(exc).__name__), "message": getattr(exc, "message", str(exc))})
            elif op == "judge":
                counters["judge_calls"] += 1
                try:
                    answer, usage = judge(msg.get("question", ""), msg.get("text", ""), msg.get("answers") or [])
                    counters["prompt_tokens"] += usage.get("prompt_tokens", 0)
                    counters["completion_tokens"] += usage.get("completion_tokens", 0)
                    send({"ok": True, "result": answer})
                except ValueError as exc:  # an answer outside the list: the program sees a refused judge
                    send({"ok": False, "code": "judge_failed", "message": str(exc)})
            elif op == "done":
                result.update(status="complete", output=msg.get("output"))
                break
            else:
                result["error"] = {"name": msg.get("kind", "error"), "message": msg.get("message", "")}
                break
    except (BrokenPipeError, json.JSONDecodeError, OSError) as exc:
        result["error"] = {"name": type(exc).__name__, "message": str(exc)}
    finally:
        timer.cancel()
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    counters["wall_ms"] = (time.monotonic() - started) * 1000
    result["counters"] = counters
    return result


# --- the episode core, the interface lite.compile_episode drives -----------------------------------------------------


class PythonCore:
    LENGTH_NUDGE = LENGTH_NUDGE
    EMPTY_NUDGE = EMPTY_NUDGE

    def __init__(self, worlds: str = "halo_worlds", *, judge: Callable, k_unseen: int = 4, run_target: bool = True,
                 timeout_s: float = 30.0, ladder: Mapping[str, Any] | None = None, max_feedback_errors: int = 8):
        self.worlds = backends.load_worlds(worlds)
        self.judge = judge
        self.k_unseen = int(k_unseen)
        self.run_target = bool(run_target)
        self.timeout_s = float(timeout_s)
        self.reward_config = RewardConfig.from_mapping(ladder)
        self.reward_config.check(self.k_unseen)
        self.max_feedback_errors = int(max_feedback_errors)

    def system_prompt(self, examples: Sequence[Any] = ()) -> str:
        return PYTHON_SYSTEM_PROMPT

    def user_prompt(self, row: Mapping[str, Any]) -> str:
        family = self.worlds.get(row["family_id"])
        return render_python_user_prompt(backends.task_spec(family, family.sample(int(row["prompt_seed"]))))

    def new_record(self, family_id: str, prompt_seed: int, unseen_seeds: Sequence[int] | None = None) -> tuple[dict, list]:
        family = self.worlds.get(family_id)
        unseen = [int(s) for s in unseen_seeds][: self.k_unseen] if unseen_seeds else backends.derive_unseen_seeds(prompt_seed, self.k_unseen, family=family)
        backends.refuse_final(prompt_seed, *unseen)
        record = {"family_id": family_id, "prompt_seed": int(prompt_seed), "unseen_seeds": unseen, "attempts": [],
                  "ambiguous": backends.is_ambiguous(family.sample(int(prompt_seed))),
                  **backends.null_fields(family, int(prompt_seed), unseen)}  # fmt: skip
        return record, []

    def check(self, action: str, record: Mapping[str, Any]) -> dict[str, Any]:
        code, why = extract_program(action)
        if code is None:
            return {"stage": STAGE_UNPARSEABLE, "errors": [why], "workflow": None}
        errors = check_program(code)
        if errors:
            return {"stage": STAGE_INVALID, "errors": errors, "workflow": code}
        return {"stage": STAGE_RAN, "errors": [], "workflow": code}

    def wants_repair(self, attempt: Mapping[str, Any]) -> bool:
        return attempt["stage"] in (STAGE_UNPARSEABLE, STAGE_INVALID)

    def repair_message(self, attempt: Mapping[str, Any]) -> str:
        lines = [REPAIR_HEADER, *(f"- {e}" for e in attempt["errors"][: self.max_feedback_errors]), REPAIR_FOOTER]
        return "\n".join(lines)

    def record_attempt(self, record: dict, attempt: Mapping[str, Any]) -> None:
        record["attempts"].append({k: v for k, v in attempt.items() if k != "workflow"})

    def finish(self, record: dict, attempt: Mapping[str, Any]) -> None:
        record["final_stage"] = attempt["stage"]
        record["program"] = attempt.get("workflow")
        if attempt["stage"] == STAGE_RAN:
            record["runs"] = [r.to_record() for r in self.run_all(attempt["workflow"], record)]

    def run_all(self, code: str, record: Mapping[str, Any]) -> list[InstanceRun]:
        family = self.worlds.get(record["family_id"])
        plan = [(seed, "unseen") for seed in record["unseen_seeds"]]
        if self.run_target:
            plan.append((record["prompt_seed"], "target"))
        backends.refuse_final(*(seed for seed, _ in plan))
        runs = []
        for seed, role in plan:
            instance = family.sample(seed)
            world = backends.world_of(instance)
            before = world.snapshot()
            res = run_program(code, instance.inputs, world, [t.name for t in family.tools], self.judge, timeout_s=self.timeout_s)
            check = instance.check(world, res["output"])
            runs.append(
                InstanceRun(
                    seed=seed, role=role, status=res["status"], passed=res["status"] == "complete" and bool(check.passed),
                    tests=list(getattr(check, "tests", []) or []), error=res["error"], output=res["output"],
                    counters=res["counters"], effects=backends.world_effects(instance, world, before),
                )
            )
        return runs

    @staticmethod
    def runs(record: Mapping[str, Any], role: str) -> list[InstanceRun]:
        return [InstanceRun(**r) for r in record.get("runs", []) if r["role"] == role]

    def invalid_reason(self, record: Mapping[str, Any]) -> str | None:
        return None

    def grade(self, record: dict, *, completed: bool = True) -> LadderResult:
        if not completed or "final_stage" not in record:
            result = ladder(STAGE_UNPARSEABLE, [], self.reward_config)
        else:
            repairs = max(0, len(record.get("attempts", [])) - 1)
            result = ladder(record["final_stage"], self.runs(record, "unseen"), self.reward_config, repairs=repairs)
        record["ladder"] = asdict(result)
        return result

    def metrics(self, record: Mapping[str, Any]) -> dict[str, float]:
        result = record.get("ladder") or {}
        metrics = {f"outcome/{k}": float(result[k]) for k in ("parse", "valid", "pass_rate", "cost_factor") if k in result}
        target = self.runs(record, "target")
        if self.run_target and target:
            metrics["outcome/solve_rate"] = 1.0 if target[0].passed else 0.0
        elif result:
            metrics["outcome/solve_rate"] = 1.0 if result.get("solved") else 0.0
        return metrics


def python_episode(core: PythonCore, client: Any, sampling: Any, row: Mapping[str, Any], *, max_turns: int = 1):
    """One python-mode episode: the compile episode's turn logic over :class:`PythonCore`, with the python prompt."""
    from halo_env import lite

    return lite.compile_episode(core, client, sampling, {**row, "prompt": core.user_prompt(row)}, max_turns=max_turns)
