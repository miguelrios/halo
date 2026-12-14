"""``AgentRunReactEnv``: the baseline the compile task is measured against. A plain tool-calling agent gets the same
request and run input as the compiler and the family's tools as native tool schemas, acts for up to ``max_turns``
turns, and ends with one JSON object matching the output schema. It is graded by the same world check the compiled
workflow's runs face, on the same instance, so the two success rates compare.

Halo serves tool schemas per environment, not per episode, so one environment instance covers one family.
"""

from __future__ import annotations

import json
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_SLICES_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment, NativeToolUseEnvironment
from halo.environments.tools.accounting import TOTAL_TOOL_CALLS_KEY, initial_tool_counters
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from halo_env import backends
from halo_env.prompt import REACT_SYSTEM_PROMPT
from halo_env.reward import parse_workflow

INFO_KEY = "react"
_INSTANCE_KEY = "_instance"  # dropped by Halo after grading: a live world never crosses a process boundary
_BEFORE_KEY = "_world_before"  # the world's snapshot at reset, for the effects record (dropped like the instance)


def _parameters(schema: dict[str, Any]) -> list[ToolParameter]:
    """Admission checks for a tool's JSON Schema; the model is shown the schema itself (``input_schema``)."""
    required = set(schema.get("required") or [])
    params = []
    for name, prop in (schema.get("properties") or {}).items():
        kind = prop.get("type") if isinstance(prop.get("type"), str) else None
        params.append(
            ToolParameter(
                name=name,
                type=kind,
                description=prop.get("description", ""),
                enum=prop.get("enum") if kind == "string" else None,
                required=name in required,
            )
        )
    return params


def _handler(tool_name: str):
    def call(**arguments: Any) -> str:
        trajectory = NativeToolUseEnvironment.active_trajectory()
        if trajectory is None or _INSTANCE_KEY not in trajectory.info:
            raise RuntimeError(f"{tool_name} called outside an episode")
        # A ToolError raised here reaches the model as the tool's error result, like a failed effect in a workflow.
        return json.dumps(trajectory.info[_INSTANCE_KEY].world.call(tool_name, arguments), ensure_ascii=False)

    return call


def build_registry(family: Any) -> NativeToolRegistry:
    registry = NativeToolRegistry()
    for tool in family.tools:
        spec = backends.tool_spec(tool)
        description = spec.description
        if spec.returns is not None:
            description = f"{description} Returns: {json.dumps(spec.returns, separators=(',', ':'))}"
        registry.register(
            NativeTool(
                name=spec.name,
                description=description,
                parameters=_parameters(dict(spec.parameters)),
                handler=_handler(spec.name),
                input_schema=dict(spec.parameters),
            )
        )
    return registry


class AgentRunReactEnv(AsyncNativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 12

    def __init__(self, family_id: str, worlds: str = "halo_worlds", system_prompt: str | None = None, **kwargs: Any):
        self._worlds = backends.load_worlds(worlds)
        self.family = self._worlds.get(family_id)
        kwargs.setdefault("requires_answer", False)  # graded by the world check, not an answer column
        super().__init__(
            tool_registry=build_registry(self.family), system_prompt=system_prompt or REACT_SYSTEM_PROMPT, **kwargs
        )

    def _reset_single(self, prompt, context=None) -> Trajectory:
        ctx = dict(context or {})
        if ctx.get("family_id", self.family.id) != self.family.id:
            raise ValueError(f"row of family {ctx['family_id']!r} sent to the {self.family.id!r} react environment")
        seed = int(ctx.get("prompt_seed", 0))
        backends.refuse_final(seed)
        instance = self.family.sample(seed)
        extra: dict[str, Any] = {
            **initial_tool_counters(self.tool_budgets),
            INFO_KEY: {"family_id": self.family.id, "seed": seed},
            _INSTANCE_KEY: instance,
            _BEFORE_KEY: instance.world.snapshot(),
        }
        if ctx.get("split"):
            extra[EPISODE_SLICES_KEY] = {"split": str(ctx["split"])}
        return self._init_trajectory(prompt, ctx, system_prompt=self.system_prompt, extra_info=extra)

    def _grade_episode(self, trajectory: Trajectory, context=None) -> EpisodeGrade:
        record = trajectory.info[INFO_KEY]
        instance = trajectory.info[_INSTANCE_KEY]
        output = None
        if trajectory.info.get(COMPLETED_KEY):
            output, why = parse_workflow(trajectory.info.get("final_response") or "")
            record["parse_error"] = why
        # The world is checked even without an answer: a write the agent made still counts against no_other_* tests.
        check = instance.check(instance.world, output)
        record["passed"] = bool(trajectory.info.get(COMPLETED_KEY)) and output is not None and bool(check.passed)
        record["tests"] = list(getattr(check, "tests", []) or [])
        record["output"] = output
        # No pre-check in react: a failure is caught before any tool call only when the agent made none.
        record["effects"] = {"stage": None, **backends.world_effects(instance, instance.world, trajectory.info.get(_BEFORE_KEY))}
        return EpisodeGrade(1.0 if record["passed"] else 0.0)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        record = trajectory.info.get(INFO_KEY) or {}
        metrics["outcome/solve_rate"] = 1.0 if record.get("passed") else 0.0
        metrics["outcome/answered"] = 1.0 if trajectory.info.get(COMPLETED_KEY) else 0.0
        metrics["outcome/tool_calls"] = float(trajectory.info.get(TOTAL_TOOL_CALLS_KEY, 0))
        return metrics
