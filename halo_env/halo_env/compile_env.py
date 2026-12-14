"""``AgentRunCompileEnv``: the policy reads one run of a recurring task and replies with an AgentRun workflow; the
environment validates it, runs it on K unseen instances of the same family and grades it with the reward ladder in
:mod:`halo_env.reward`. The episode logic lives in :class:`halo_env.compile_core.CompileCore`, which the standalone
eval shares; this class adapts it to Halo's environment protocol.

Single turn with ``max_turns: 1``. With ``max_turns: 2`` the episode gets one repair turn: a workflow that fails to
parse or validate is answered with the validator's own errors (never anything about the unseen instances) and the
second reply is graded, discounted by ``ladder.repair_discount``.

All work happens in ``_step_single_async`` (the bridge calls run in worker threads, so the actor's event loop keeps
serving other episodes); ``_grade_episode`` only prices what the step recorded under ``trajectory.info["compile"]``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Any

from halo.environments.environment_base import AsyncEnvironmentBase
from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_SLICES_KEY, LAST_TURN_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

from halo_env.compile_core import STAGE_INFRA, CompileCore

logger = logging.getLogger(__name__)

INFO_KEY = "compile"


class AgentRunCompileEnv(AsyncEnvironmentBase):
    DEFAULT_MAX_TURNS = 1

    # Stated as facts with the action asked for; trained on wherever a recovery succeeds.
    LENGTH_CUTOFF_NUDGE = (
        "Your previous reply was cut off before the workflow JSON was complete, so nothing was recorded. Reply with "
        "the complete workflow JSON now."
    )
    EMPTY_TURN_NUDGE = (
        "Your previous reply contained no workflow (text inside your reasoning is not read), so nothing was recorded. "
        "Reply with the complete workflow JSON now."
    )
    EMPTY_TURN_NUDGE_NO_REASONING = (
        "Your previous reply contained no workflow, so nothing was recorded. Reply with the complete workflow JSON now."
    )

    # What a judge check may stand exempt under (``unless``), established per finished episode.
    EPISODE_FACTS = ("workflow_parsed", "workflow_valid", "dry_run_passed", "all_unseen_passed")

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
        few_shot_files: list[str] | None = None,
        few_shot_source: str = "composed",
        ladder: Mapping[str, Any] | None = None,
        run_limits: Mapping[str, Any] | None = None,
        max_feedback_errors: int = 8,
        format: str = "json",
        reward_guard: bool = True,
        diag_uncalled: bool = False,
        writer_cue: str | None = None,
        **kwargs: Any,
    ):
        """``worlds``/``runner``/``node_adapters`` are import specs, so the same class runs on the real packages or the
        fakes. ``k_unseen``: graded instances per episode. ``run_target``: also run the instance shown in the prompt
        and report it as the solve verdict (eval only; never in the reward). ``ladder``: :class:`RewardConfig` fields
        (named apart from the config's top-level ``rewards``, the Halo reward terms).
        ``node_adapter_kwargs``: passed to both node adapters (``extra_body`` to turn a judge model's thinking off).
        ``format``: the emission format (:mod:`halo_env.emission`), ``json`` or a module under ``formats/``.
        ``reward_guard``: refuse a ladder that pays any partial success at or above any full one at the repair counts
        ``max_turns`` allows (:meth:`RewardConfig.check`). Off only where the ladder is reported and never trained on
        (eval.py), so eval records keep the numbers they were scored with.
        ``diag_uncalled``, ``writer_cue``: FS-2's flags, off by default (:class:`CompileCore`).
        The bridge runner is thread-safe and shared by every episode of this env instance."""
        super().__init__(**kwargs)
        self.core = CompileCore(
            worlds=worlds,
            runner=runner,
            runner_kwargs=runner_kwargs,
            node_adapters=node_adapters,
            node_base_url=node_base_url,
            node_model=node_model,
            node_adapter_kwargs=node_adapter_kwargs,
            k_unseen=k_unseen,
            run_target=run_target,
            few_shot=few_shot,
            few_shot_files=few_shot_files,
            few_shot_source=few_shot_source,
            ladder=ladder,
            run_limits=run_limits,
            max_feedback_errors=max_feedback_errors,
            format=format,
            diag_uncalled=diag_uncalled,
            writer_cue=writer_cue,
        )
        if reward_guard:
            self.core.reward_config.check(self.core.k_unseen, max_repairs=self.max_turns - 1)
        self.system_prompt = self.core.system_prompt()

    def _unproductive_turn_nudge(self, nudge_attr: str, *, reasoned: bool) -> str | None:
        """The class texts are the JSON format's; another emission format names its own reply."""
        fmt = self.core.format
        if fmt.name == "json":
            return super()._unproductive_turn_nudge(nudge_attr, reasoned=reasoned)
        if nudge_attr == "LENGTH_CUTOFF_NUDGE":
            return fmt.length_nudge()
        if nudge_attr == "EMPTY_TURN_NUDGE":
            return fmt.empty_nudge(reasoning_note=reasoned)
        return super()._unproductive_turn_nudge(nudge_attr, reasoned=reasoned)

    @property
    def reward_config(self):
        return self.core.reward_config

    @property
    def k_unseen(self) -> int:
        return self.core.k_unseen

    @property
    def worlds(self):
        return self.core.worlds

    @property
    def runner(self):
        return self.core.runner

    def verify_backend(self) -> None:
        """Launch preflight (rank 0, before the model load): the reward terms, then the interpreter on a known-good
        workflow, then the node model endpoint. A missing Node or a dead endpoint would otherwise mark every episode
        invalid and train on nothing."""
        super().verify_backend()
        self.core.verify()

    # --- episode -----------------------------------------------------------------------------------------------

    def _reset_single(self, prompt, context=None) -> Trajectory:
        ctx = dict(context or {})
        family_id = ctx.get("family_id")
        if not family_id:
            raise ValueError("an agentrun_compile row needs a family_id context field (see halo_env.dataset)")
        record, examples = self.core.new_record(family_id, int(ctx.get("prompt_seed", 0)), ctx.get("unseen_seeds"))
        extra: dict[str, Any] = {INFO_KEY: record}
        if ctx.get("split"):
            extra[EPISODE_SLICES_KEY] = {"split": str(ctx["split"])}
        return self._init_trajectory(prompt, ctx, system_prompt=self.core.system_prompt(examples), extra_info=extra)

    async def _step_single_async(self, trajectory: Trajectory, action: str, context=None) -> StepOutcome:
        ctx = context or {}
        last_turn = bool(ctx.get(LAST_TURN_KEY))
        if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(trajectory, last_turn=last_turn)
        if not action.strip():
            return self._recover_empty_turn(trajectory, last_turn=last_turn)

        record = trajectory.info[INFO_KEY]
        attempt = await asyncio.to_thread(self.core.check, action, record)
        self.core.record_attempt(record, attempt)
        if attempt["stage"] == STAGE_INFRA:
            return self._finish(trajectory)
        turns_left = trajectory.num_turns < self.max_turns and not last_turn
        if self.core.wants_repair(attempt) and turns_left:
            trajectory.add_message(Message.user(self.core.repair_message(attempt)))
            return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})
        await asyncio.to_thread(self.core.finish, record, attempt)
        return self._finish(trajectory)

    def _step_single(self, trajectory: Trajectory, action: str, context=None) -> StepOutcome:
        """The sync path (``env.step``) for scripts and tests; the rollout drivers call ``step_async``."""
        return asyncio.run(self._step_single_async(trajectory, action, context))

    def _finish(self, trajectory: Trajectory) -> StepOutcome:
        trajectory.info[COMPLETED_KEY] = True
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

    # --- grading -------------------------------------------------------------------------------------------------

    def _grade_episode(self, trajectory: Trajectory, context=None) -> EpisodeGrade:
        record = trajectory.info.get(INFO_KEY) or {}
        reason = self.core.invalid_reason(record)
        if reason:
            return self._invalid_grade(trajectory, reason)
        result = self.core.grade(record, completed=bool(trajectory.info.get(COMPLETED_KEY)))
        return EpisodeGrade(result.objective)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        record = trajectory.info.get(INFO_KEY) or {}
        metrics.update(self.core.metrics(record))
        if "outcome/solve_rate" not in metrics and not trajectory.episode_invalid:
            metrics["outcome/solve_rate"] = 0.0
        return metrics

    # --- what a judge or White Circle term reads -----------------------------------------------------------------

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        if not trajectory.info.get(COMPLETED_KEY):
            return None
        last = next((m for m in reversed(trajectory.messages) if m.role == "assistant"), None)
        return last.content if last is not None else None

    def _episode_facts(self, trajectory: Trajectory) -> frozenset[str]:
        return self.core.facts(trajectory.info.get(INFO_KEY) or {})
