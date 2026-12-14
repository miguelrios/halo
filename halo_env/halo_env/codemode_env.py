"""``AgentRunCodemodeEnv``: :class:`halo_env.compile_env.AgentRunCompileEnv` with one thing changed, the executor.

The policy sees the same prompts and its reply is read by the same extractor (``js_surface``). The script then runs as
written in Pi's QuickJS code mode (:mod:`halo_env.codemode_mode`, the path of ``halo_env.eval --mode codemode``); it
is never compiled to a workflow, validated or dry-run. Everything else is the compile env's own code, inherited: the
turn logic, the repair turn's header and footer, the cut-off and empty-reply nudges, the K unseen instances, the
reward ladder, the grading and the metric names.

What follows from the executor and nothing else:

- a repair turn carries the QuickJS checker's errors (the script does not parse), where the compile env's carries the
  compiler's diagnostics. A script the compiler would refuse and QuickJS accepts gets no repair turn: it runs;
- there is no dry run, so ``outcome/dry_run`` is never logged and the ``dry_run_passed`` fact is never set;
- ``models.classify`` and ``tools.extract_fields`` are answered by the same ``node_adapters`` pair the compile env
  gives a compiled workflow's judge and extract nodes (the policy's own vLLM server in training, so no key).

The constructor takes the compile env's ``environment_kwargs`` unchanged, so a config differs from the compile one in
``environment_type`` alone. ``runner``, ``runner_kwargs`` and ``run_limits`` configure the AgentRun bridge, which this
env never starts; they are accepted and unused. The script's limits are ``codemode_timeout`` seconds and
``codemode_memory_mb`` per run.

The deadline. ``codemode_timeout`` defaults to 120 s, the compile recipe's bridge timeout, and QuickJS counts the time
a script waits on a classify or extract answer against it. A run that passes the deadline because of that wait is a
host failure (``infra_error``: the episode carries no signal), as a bridge timeout is in the compile env; it is never
graded as a run the script failed. A script that uses up the deadline on its own is a failed run.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import Any

from halo.environments.environment_base import AsyncEnvironmentBase

from halo_env import backends, codemode_mode
from halo_env.compile_core import CompileCore
from halo_env.compile_env import AgentRunCompileEnv
from halo_env.emission import get_format
from halo_env.python_mode import PythonCore

FORMAT = "js"
KNOWN_GOOD = "return { ok: true };\n"
RUN_TIMEOUT_S = 120.0  # = runner_kwargs.timeout in recipe/qwen3.8-27b/env_grpo.yaml (tests hold the two together)


def deadline_host_failure(run: Mapping[str, Any], timeout_s: float) -> dict[str, Any] | None:
    """The ``infra_error`` error for a run (an ``InstanceRun`` record) that passed its deadline while waiting on judge
    or model answers, or None. Such a run ends one of two ways, by timing: QuickJS reports the timeout (a failed run),
    or the runner is gone when the late answer is sent back (already a host failure, with a pipe error for a message).
    The script is charged only when its own time, the wall time less the waits, reaches the deadline."""
    error, counters = run.get("error") or {}, run.get("counters") or {}
    timed_out = run.get("status") == "failed" and error.get("name") == "Timeout"
    pipe = run.get("status") == "infra_error" and "BrokenPipe" in str(error.get("message"))
    waited_ms = float(counters.get("judge_ms") or 0.0) + float(counters.get("node_ms") or 0.0)
    wall_ms = float(counters.get("wall_ms") or 0.0)
    if not (timed_out or pipe) or waited_ms <= 0 or wall_ms < timeout_s * 1000 or wall_ms - waited_ms >= timeout_s * 1000:
        return None
    return {"code": "infra", "message": f"the run passed its {timeout_s:g} s deadline after waiting {waited_ms / 1000:.1f} s on judge or "
                                        "model answers: the endpoint was slow, not the script"}  # fmt: skip


class CodemodeGrpoCore(codemode_mode.CodemodeCore):
    """:class:`CodemodeCore` behind the compile env. The record, the grading, the metrics and the episode facts are
    :class:`CompileCore`'s own functions, so the two envs cannot drift apart there. Node and the adapters are resolved
    on first use, as the compile core's bridge is: a config check builds the env with neither."""

    def __init__(self, worlds: str = "halo_worlds", *, node_adapters: str = "openai", node_base_url: str | None = None,
                 node_model: str | None = None, node_adapter_kwargs: Mapping[str, Any] | None = None, k_unseen: int = 3,
                 run_target: bool = False, ladder: Mapping[str, Any] | None = None, max_feedback_errors: int = 8,
                 timeout_s: float = RUN_TIMEOUT_S, memory_mb: int = 512, command: Sequence[str] | None = None):  # fmt: skip
        PythonCore.__init__(self, worlds, judge=None, k_unseen=k_unseen, run_target=run_target, timeout_s=timeout_s,
                            ladder=ladder, max_feedback_errors=max_feedback_errors)  # fmt: skip
        self.format_spec = FORMAT
        self.format = get_format(FORMAT)
        self.few_shot, self.fewshot_library = 0, []
        self.memory_mb = int(memory_mb)
        self.adapters_for = None  # (family, seed) -> (run_node, run_judge) per seed, e.g. an instance's oracle
        self._command = list(command) if command else None
        self._node_spec = node_adapters
        self._node_base_url = node_base_url
        self._node_model = node_model
        self._node_kwargs = dict(node_adapter_kwargs or {})
        self._adapters = None
        self._build_lock = threading.Lock()

    @property
    def command(self) -> list[str]:
        with self._build_lock:
            if self._command is None:
                self._command = codemode_mode.runner_command()
            return self._command

    @property
    def adapters(self):
        with self._build_lock:
            if self._adapters is None:
                self._adapters = backends.load_node_adapters(
                    self._node_spec, base_url=self._node_base_url, model=self._node_model, **self._node_kwargs
                )
            return self._adapters

    def run_node(self, request: dict) -> Any:
        return self.adapters[0](request)

    def run_judge(self, request: dict) -> dict:
        return self.adapters[1](request)

    def verify(self) -> None:
        """QuickJS on a known-good script, then the node model endpoint."""
        errors = codemode_mode.check_script(KNOWN_GOOD, {}, command=self.command)
        if errors:
            raise RuntimeError(f"the QuickJS checker refused a known-good script: {errors}")
        ran = codemode_mode.run_script(KNOWN_GOOD, {}, None, [], self.run_judge, timeout_s=self.timeout_s,
                                       memory_mb=self.memory_mb, command=self.command)  # fmt: skip
        if ran["status"] != "complete" or ran["output"] != {"ok": True}:
            raise RuntimeError(f"QuickJS failed a known-good script: {ran['status']} {ran['error']}")
        if self._node_spec in ("openai", "text-match"):
            backends.probe_openai_endpoint(self._node_base_url, self._node_model)

    def finish(self, record: dict, attempt: Mapping[str, Any]) -> None:
        super().finish(record, attempt)
        for run in record.get("runs", []):
            error = deadline_host_failure(run, self.timeout_s)
            if error:
                run.update(status="infra_error", passed=False, error=error)

    # The compile core's own functions, on this core's record.
    new_record = CompileCore.new_record
    grade = CompileCore.grade
    metrics = CompileCore.metrics
    facts = CompileCore.facts


class AgentRunCodemodeEnv(AgentRunCompileEnv):
    def __init__(
        self,
        worlds: str = "halo_worlds",
        runner: str = "agentrun_bridge:Runner",
        runner_kwargs: Mapping[str, Any] | None = None,
        node_adapters: str = "openai",
        node_base_url: str | None = None,
        node_model: str | None = None,
        node_adapter_kwargs: Mapping[str, Any] | None = None,
        k_unseen: int = 3,
        run_target: bool = False,
        few_shot: int = 0,
        ladder: Mapping[str, Any] | None = None,
        run_limits: Mapping[str, Any] | None = None,
        max_feedback_errors: int = 8,
        format: str = FORMAT,
        reward_guard: bool = True,
        codemode_timeout: float = RUN_TIMEOUT_S,
        codemode_memory_mb: int = 512,
        **kwargs: Any,
    ):
        """The compile env's arguments (see :class:`AgentRunCompileEnv`). ``format`` must be ``js`` and ``few_shot``
        0: code mode has one prompt. ``runner``, ``runner_kwargs`` and ``run_limits`` are unused (module docstring)."""
        if format != FORMAT:
            raise ValueError(f"agentrun_codemode runs scripts: format must be {FORMAT!r}, got {format!r}")
        if int(few_shot):
            raise ValueError("agentrun_codemode takes no few-shot examples (few_shot=0)")
        AsyncEnvironmentBase.__init__(self, **kwargs)
        self.core = CodemodeGrpoCore(
            worlds,
            node_adapters=node_adapters,
            node_base_url=node_base_url,
            node_model=node_model,
            node_adapter_kwargs=node_adapter_kwargs,
            k_unseen=k_unseen,
            run_target=run_target,
            ladder=ladder,
            max_feedback_errors=max_feedback_errors,
            timeout_s=codemode_timeout,
            memory_mb=codemode_memory_mb,
        )
        if reward_guard:
            self.core.reward_config.check(self.core.k_unseen, max_repairs=self.max_turns - 1)
        self.system_prompt = self.core.system_prompt()

    @property
    def runner(self):
        """The QuickJS runner's command line; this env has no AgentRun bridge."""
        return self.core.command

    def _reset_single(self, prompt, context=None):
        if not (context or {}).get("family_id"):
            raise ValueError("an agentrun_codemode row needs a family_id context field (see halo_env.dataset)")
        return super()._reset_single(prompt, context)
