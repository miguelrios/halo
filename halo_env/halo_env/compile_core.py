"""The compile episode without Halo: check a reply, decide on a repair turn, run on the unseen instances, grade.

``AgentRunCompileEnv`` (the Halo environment) and the standalone eval (:mod:`halo_env.lite`, for machines without
Halo or torch) both drive this class, so the episode logic and the reward exist once.

An episode's record (``trajectory.info["compile"]`` in Halo) holds everything the grade needs::

    {family_id, app, prompt_seed, unseen_seeds, few_shot, attempts: [...], final_stage, diagnostics, runs, ladder}
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, replace
from typing import Any

from halo_env import backends, uncalled
from halo_env.emission import DEFAULT_FORMAT, get_format
from halo_env.prompt import FewShotExample, build_compile_system_prompt, load_fewshot, render_repair_feedback, select_fewshot
from halo_env.reward import (
    STAGE_INVALID,
    STAGE_RAN,
    STAGE_UNPARSEABLE,
    InstanceRun,
    LadderResult,
    RewardConfig,
    diagnostics,
    ladder as price_ladder,
)

logger = logging.getLogger(__name__)

STAGE_INFRA = "infra_error"

# Writer-prompt cues (FS-2, ``--writer_cue``), appended to the system prompt after a blank line. ``toplevel`` is a peer review's
# R16 sentence verbatim (probe 2).
WRITER_CUES = {
    "toplevel": "The host supplies the async function. Start with the first executable statement and return the result at top level.",
}


class CompileCore:
    @property
    def LENGTH_NUDGE(self) -> str:  # noqa: N802 - the lite loop reads core.LENGTH_NUDGE / core.EMPTY_NUDGE
        return self.format.length_nudge()

    @property
    def EMPTY_NUDGE(self) -> str:  # noqa: N802
        return self.format.empty_nudge()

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
        few_shot_library: Sequence[FewShotExample] | None = None,
        few_shot_source: str = "composed",
        ladder: Mapping[str, Any] | None = None,
        run_limits: Mapping[str, Any] | None = None,
        max_feedback_errors: int = 8,
        format: str = DEFAULT_FORMAT,
        adapters_for: Callable[[Any, int], tuple[Callable[[dict], Any], Callable[[dict], Any]]] | None = None,
        diag_uncalled: bool = False,
        writer_cue: str | None = None,
    ):
        """``format``: the emission format (:mod:`halo_env.emission`): ``json`` or a module under ``formats/``.
        ``diag_uncalled`` (FS-2, off by default): a compiled script that declares a top-level function, never calls it
        and does nothing else (:mod:`halo_env.uncalled`) is an invalid attempt with one compile diagnostic, so the
        repair turn answers it; the attempt records the names under ``uncalled_diag``. A compiling format only.
        ``writer_cue`` (FS-2, off by default): a :data:`WRITER_CUES` key, that sentence appended to the system prompt."""
        self.format_spec = format
        self.format = get_format(format)  # fail at construction on an unknown format, not on the first episode
        if diag_uncalled and self.format.compile is None:
            raise ValueError(f"diag_uncalled checks a compiled script; the {self.format.name} format compiles nothing")
        if writer_cue is not None and writer_cue not in WRITER_CUES:
            raise ValueError(f"unknown writer_cue {writer_cue!r}; known: {sorted(WRITER_CUES)}")
        self.diag_uncalled = bool(diag_uncalled)
        self.writer_cue = writer_cue
        if int(few_shot) and self.format.encode is None:
            raise ValueError(f"the {self.format.name} format has no encoder, so it takes no few-shot examples (few_shot=0)")
        self.reward_config = RewardConfig.from_mapping(ladder)
        self.reward_config.check(k_unseen)
        self.k_unseen = int(k_unseen)
        self.run_target = bool(run_target)
        self.few_shot = int(few_shot)
        self.max_feedback_errors = int(max_feedback_errors)
        self.run_limits = dict(run_limits) if run_limits else None
        self._worlds_spec = worlds
        self._runner_spec = runner
        self._runner_kwargs = dict(runner_kwargs or {})
        self._node_spec = node_adapters
        self._node_base_url = node_base_url
        self._node_model = node_model
        self._node_kwargs = dict(node_adapter_kwargs or {})
        self.adapters_for = adapters_for  # (family, seed) -> (run_node, run_judge) per seed, e.g. an instance's oracle
        if few_shot_library is not None:
            self.fewshot_library = list(few_shot_library)
        elif not self.few_shot:
            self.fewshot_library = []
        elif few_shot_files or few_shot_source == "library":
            self.fewshot_library = load_fewshot(few_shot_files)
        else:
            from halo_env.fewshot_gold import load_library

            self.fewshot_library = load_library(worlds, source=few_shot_source)
        if self.few_shot > len(self.fewshot_library):
            raise ValueError(f"few_shot={self.few_shot} but the library holds {len(self.fewshot_library)} examples")
        # Built on first use: a Halo env is cloudpickled to the Ray actors and constructed there.
        self._worlds = None
        self._runner = None
        self._adapters = None
        self._build_lock = threading.Lock()

    # --- lazily built backends ---------------------------------------------------------------------------------

    @property
    def worlds(self):
        if self._worlds is None:
            self._worlds = backends.load_worlds(self._worlds_spec)
        return self._worlds

    @property
    def runner(self):
        with self._build_lock:  # first use may come from several worker threads at once
            if self._runner is None:
                self._runner = backends.load_runner(self._runner_spec, **self._runner_kwargs)
            return self._runner

    @property
    def adapters(self):
        with self._build_lock:
            if self._adapters is None:
                self._adapters = backends.load_node_adapters(
                    self._node_spec, base_url=self._node_base_url, model=self._node_model, **self._node_kwargs
                )
            return self._adapters

    def require_compiler(self) -> None:
        """For a format that compiles its reply (``js``): the runner must have ``compile``. Call it before the first
        request, so a run without the compiler fails instead of spending model calls on host failures."""
        if self.format.compile is not None:
            from halo_env.js_format import require_compiler

            require_compiler(self.runner)

    def verify(self) -> None:
        """The interpreter on a known-good workflow, then the node model endpoint."""
        self.require_compiler()
        example = load_fewshot()[0]
        workflow = backends.attach_result_schemas(example.workflow, {t.name: t.returns for t in example.task.tools})
        inputs, tools = dict(example.task.inputs), [t.name for t in example.task.tools]
        checked = self.runner.validate(workflow, inputs, tools=tools)
        if not checked.get("ok"):
            raise RuntimeError(f"interpreter refused a known-good workflow: {checked.get('errors')}")
        dry = self.runner.dry_run(workflow, inputs)
        if not dry.get("ok"):
            # The dry run's own errors and report status, so a refused preflight is a one-line diagnosis (an untrusted
            # host refusing code nodes once read only "failed the dry run").
            errors = [f"{e.get('code')}: {e.get('message')}" if isinstance(e, Mapping) else str(e)
                      for e in dry.get("errors") or []]
            status = (dry.get("report") or {}).get("status")
            raise RuntimeError(f"interpreter failed the dry run of a known-good workflow ({example.task.family_id}, "
                               f"status {status}): {errors}")
        if self._node_spec in ("openai", "text-match"):
            backends.probe_openai_endpoint(self._node_base_url, self._node_model)

    # --- episode -----------------------------------------------------------------------------------------------

    def system_prompt(self, examples: Sequence[FewShotExample] = ()) -> str:
        base = build_compile_system_prompt(examples, self.format)
        return f"{base}\n\n{WRITER_CUES[self.writer_cue]}" if self.writer_cue else base

    def new_record(self, family_id: str, prompt_seed: int, unseen_seeds: Sequence[int] | None = None) -> tuple[dict, list[FewShotExample]]:
        """The episode record and the few-shot examples its system prompt shows."""
        family = self.worlds.get(family_id)
        prompt_seed = int(prompt_seed)
        if unseen_seeds:
            unseen = [int(s) for s in unseen_seeds][: self.k_unseen]
        else:
            unseen = backends.derive_unseen_seeds(prompt_seed, self.k_unseen, family=family)
        backends.refuse_final(prompt_seed, *unseen)
        if len(unseen) < self.k_unseen or prompt_seed in unseen:
            raise ValueError(f"row needs {self.k_unseen} unseen seeds distinct from prompt_seed {prompt_seed}, got {unseen}")
        examples = select_fewshot(self.fewshot_library, self.few_shot, family_id=family_id, app=getattr(family, "app", None))
        record = {
            "family_id": family_id,
            "app": getattr(family, "app", None),
            "prompt_seed": prompt_seed,
            "unseen_seeds": unseen,
            "few_shot": [ex.task.family_id for ex in examples],
            "attempts": [],
            "ambiguous": backends.is_ambiguous(family.sample(prompt_seed)),
            **backends.null_fields(family, prompt_seed, unseen),
        }
        return record, examples

    def prompt_inputs(self, record: Mapping[str, Any]) -> dict:
        return dict(self.worlds.get(record["family_id"]).sample(record["prompt_seed"]).inputs)

    def check(self, action: str, record: Mapping[str, Any]) -> dict[str, Any]:
        """Parse, attach the tools' result schemas, validate, and dry-run as a diagnostic. Returns
        ``{stage, errors, workflow, dry_run, dry_run_errors}`` with stage unparseable, invalid, ran or infra_error. A
        format that compiles its reply adds ``script`` and ``facts``, and validator failures after compilation are infrastructure
        unless a syntax rejection is reproducible in the writer source."""
        inputs = self.prompt_inputs(record)
        family = self.worlds.get(record["family_id"])
        extra: dict[str, Any] = {}
        if self.format.compile is not None:
            try:
                compiled = self.format.compile(action, {"runner": self.runner, "family": family, "inputs": inputs})
            except Exception as exc:  # the compiler, not the script
                logger.warning("compile failed: %r", exc)
                return {"stage": STAGE_INFRA, "errors": [f"compiler: {exc!r}"[:600]], "workflow": None, "dry_run": None}
            extra = {"script": compiled.get("script"), "facts": compiled.get("facts")}
            if compiled["stage"] != STAGE_RAN:
                return {"stage": compiled["stage"], "errors": list(compiled.get("errors") or []), "workflow": None, "dry_run": None, **extra}
            if self.diag_uncalled and extra["script"]:
                try:
                    flagged = uncalled.check(extra["script"])
                except Exception as exc:  # the checker, not the script
                    logger.warning("uncalled check failed: %r", exc)
                    return {"stage": STAGE_INFRA, "errors": [f"uncalled check: {exc!r}"[:600]], "workflow": None, "dry_run": None, **extra}
                if flagged:
                    return {"stage": STAGE_INVALID, "errors": [uncalled.diagnostic(flagged)], "workflow": None, "dry_run": None, **extra,
                            "uncalled_diag": uncalled.uncalled_names(flagged)}  # fmt: skip
            workflow = compiled["workflow"]
        else:
            workflow, why = self.format.parse(action)
            if workflow is None:
                return {"stage": STAGE_UNPARSEABLE, "errors": [why], "workflow": None, "dry_run": None}
        family_tools = family.tools
        tools = [t.name for t in family_tools]
        workflow = backends.attach_result_schemas(workflow, {t.name: getattr(t, "returns", None) for t in family_tools})
        try:
            checked = self.runner.validate(workflow, inputs, tools=tools)
        except TimeoutError as exc:
            return {"stage": STAGE_INVALID, "errors": [f"validation timed out: {exc}"], "workflow": workflow, "dry_run": None, **extra}
        except Exception as exc:  # the bridge, not the workflow
            logger.warning("bridge validate failed: %r", exc)
            return {"stage": STAGE_INFRA, "errors": [repr(exc)], "workflow": workflow, "dry_run": None, **extra}
        if not checked.get("ok"):
            errors = list(checked.get("errors") or ["invalid workflow"])
            spun = [e for e in errors if isinstance(e, Mapping) and e.get("timeout_cause") == backends.TIMEOUT_SCRIPT]
            if spun:
                # The check runs only the script's own code, no model or tool call: a check that never returns is a
                # loop the student wrote. An invalid reply, sent to repair; never the compiler's fault.
                return {"stage": STAGE_INVALID, "errors": [f"TIMEOUT: {spun[0].get('message', '')}"[:600]], "workflow": workflow, "dry_run": None, **extra}
            if self.format.compile is not None:
                if self.format.name == "js":
                    from halo_env.writer_syntax import writer_location

                    location = writer_location(self.runner, workflow, inputs, tools, extra["script"], checked)
                    if location:
                        return {"stage": STAGE_INVALID, "errors": errors, "workflow": workflow, "dry_run": None,
                                "terminal_model_error": "transform_syntax", "writer_location": location,
                                "checked_turn": len(record.get("attempts", [])) + 1, **extra}
                why = "; ".join(e if isinstance(e, str) else f"{e.get('code', 'error')}: {e.get('message', '')}" for e in errors[:4])
                return {"stage": STAGE_INFRA, "errors": [f"compiled workflow failed validation: {why}"[:600]], "workflow": workflow,
                        "dry_run": None, "compiler_fault": True, **extra}  # fmt: skip
            return {"stage": STAGE_INVALID, "errors": errors, "workflow": workflow, "dry_run": None}
        try:
            dry = self.runner.dry_run(workflow, inputs)
            dry_ok, dry_errors = bool(dry.get("ok")), list(dry.get("errors") or [])
        except TimeoutError as exc:  # a code node that never returns; the real runs will time out the same way
            dry_ok, dry_errors = False, [f"timed out: {exc}"]
        except Exception as exc:
            logger.warning("bridge dry_run failed: %r", exc)
            return {"stage": STAGE_INFRA, "errors": [repr(exc)], "workflow": workflow, "dry_run": None, **extra}
        return {"stage": STAGE_RAN, "errors": [], "workflow": workflow, "dry_run": dry_ok, "dry_run_errors": dry_errors[:8], **extra}

    def wants_repair(self, attempt: Mapping[str, Any]) -> bool:
        """A repair turn answers parse and validation errors only. Dry-run errors are no grounds: the dry run fails
        some correct workflows."""
        return not attempt.get("terminal_model_error") and attempt["stage"] in (STAGE_UNPARSEABLE, STAGE_INVALID)

    def repair_message(self, attempt: Mapping[str, Any]) -> str:
        return render_repair_feedback(attempt["errors"], max_errors=self.max_feedback_errors, footer=self.format.repair_footer,
                                      header=self.format.repair_header)  # fmt: skip

    def record_attempt(self, record: dict, attempt: Mapping[str, Any]) -> None:
        record["attempts"].append({k: v for k, v in attempt.items() if k != "workflow"})
        if attempt["stage"] == STAGE_INFRA:
            record["infra_error"] = attempt["errors"][0] if attempt["errors"] else "bridge failure"

    def finish(self, record: dict, attempt: Mapping[str, Any]) -> None:
        """The final attempt: diagnostics, and the runs on the unseen instances (and the target in eval)."""
        record["final_stage"] = attempt["stage"]
        record["dry_run"] = attempt.get("dry_run")
        if self.format.compile is not None:  # the script as codemode keeps it, so either arm can replay it
            record["script"] = attempt.get("script")
            record["compile_facts"] = attempt.get("facts")
        record["diagnostics"] = diagnostics(attempt.get("workflow"), self.prompt_inputs(record))
        if attempt["stage"] == STAGE_RAN:
            record["runs"] = [r.to_record() for r in self.run_all(attempt["workflow"], record)]

    def run_all(self, workflow: dict, record: Mapping[str, Any]) -> list[InstanceRun]:
        family = self.worlds.get(record["family_id"])
        plan = [(seed, "unseen") for seed in record["unseen_seeds"]]
        if self.run_target:
            plan.append((record["prompt_seed"], "target"))
        runs = []
        for seed, role in plan:
            run_node, run_judge = self.adapters_for(family, seed) if self.adapters_for else self.adapters
            runs.append(backends.run_on_instance(self.runner, workflow, family, seed, role=role, run_node=run_node,
                                                 run_judge=run_judge, limits=self.run_limits))  # fmt: skip
        return runs

    # --- grading -------------------------------------------------------------------------------------------------

    @staticmethod
    def runs(record: Mapping[str, Any], role: str) -> list[InstanceRun]:
        return [InstanceRun(**r) for r in record.get("runs", []) if r["role"] == role]

    def invalid_reason(self, record: Mapping[str, Any]) -> str | None:
        """Why the episode carries no signal (the host failed, not the policy), or None."""
        if record.get("infra_error"):
            return f"bridge failure: {record['infra_error']}"
        broken = [r for r in self.runs(record, "unseen") if r.status == "infra_error"]
        if broken:
            return f"bridge failure on seed {broken[0].seed}: {broken[0].error}"
        return None

    def grade(self, record: dict, *, completed: bool = True) -> LadderResult:
        """Price the record; ``completed`` is False for an episode cut off or empty past every recovery."""
        if not completed or "final_stage" not in record:
            result = price_ladder(STAGE_UNPARSEABLE, [], self.reward_config)
        else:
            repairs = max(0, len(record.get("attempts", [])) - 1)
            result = price_ladder(
                record["final_stage"], self.runs(record, "unseen"), self.reward_config, repairs=repairs,
                dry_run=record.get("dry_run"),
            )
        if record.get("attempts") and record["attempts"][-1].get("terminal_model_error") == "transform_syntax":
            result = replace(result, objective=0.0)
        record["ladder"] = asdict(result)
        return result

    def metrics(self, record: Mapping[str, Any]) -> dict[str, float]:
        metrics: dict[str, float] = {}
        result = record.get("ladder")
        if result is not None:
            metrics.update(
                {
                    "outcome/parse": result["parse"],
                    "outcome/valid": result["valid"],
                    "outcome/pass_rate": result["pass_rate"],
                    "outcome/cost_factor": result["cost_factor"],
                    "outcome/repairs": float(result["repairs"]),
                    "outcome/ladder": result["objective"],
                }
            )
            if result.get("dry_run") is not None:  # logged on valid workflows only: dry-run pass rate among them
                metrics["outcome/dry_run"] = result["dry_run"]
        metrics.update(record.get("diagnostics") or {})
        target = self.runs(record, "target")
        if self.run_target and target:
            metrics["outcome/target_passed"] = 1.0 if target[0].passed else 0.0
            metrics["outcome/solve_rate"] = metrics["outcome/target_passed"]
        elif result is not None:
            metrics["outcome/solve_rate"] = 1.0 if result["solved"] else 0.0
        return metrics

    def facts(self, record: Mapping[str, Any]) -> frozenset[str]:
        stage = record.get("final_stage")
        facts = set()
        if stage in (STAGE_INVALID, STAGE_RAN):
            facts.add("workflow_parsed")
        if stage == STAGE_RAN:
            facts.add("workflow_valid")
            if record.get("dry_run"):
                facts.add("dry_run_passed")
        unseen = self.runs(record, "unseen")
        if unseen and all(r.passed for r in unseen):
            facts.add("all_unseen_passed")
        return frozenset(facts)


def fs2_kwargs(args: Any) -> dict[str, Any]:
    """FS-2's eval flags (``--diag_uncalled``, ``--writer_cue``) as :class:`CompileCore` kwargs, only those set: with
    both off, the core, the run's meta and its file stem are what they were before the flags existed."""
    out: dict[str, Any] = {}
    if getattr(args, "diag_uncalled", False):
        out["diag_uncalled"] = True
    if getattr(args, "writer_cue", None):
        out["writer_cue"] = args.writer_cue
    return out


def eval_fields(record: Mapping[str, Any]) -> dict[str, Any]:
    """The aggregate record's ``workflow`` and ``compile`` fields from an episode record (see :mod:`halo_env.aggregate`):
    the workflow's own cost on the target instance, and the ladder's rungs."""
    out: dict[str, Any] = {"workflow": {"llm_calls": 0, "tokens": 0, "wall_s": 0.0}, "compile": None}
    target = [InstanceRun(**r) for r in record.get("runs", []) if r.get("role") == "target"]
    if target:
        out["workflow"] = {
            "llm_calls": target[0].llm_calls,
            "tokens": target[0].tokens,
            "wall_s": float(target[0].counters.get("wall_ms", 0.0)) / 1000.0,
        }
    ladder = record.get("ladder") or {}
    out["compile"] = {k: ladder.get(k) for k in ("objective", "pass_rate", "parse", "valid", "dry_run")}
    out["compile"]["stage"] = record.get("final_stage")
    out["compile"]["excl_null"] = unseen_excl_null(record)
    out["effects"] = episode_effects(record, target[0] if target else None)
    for key in ("null_passable", "noop", "constant_passable", "judged"):
        out[key] = record.get(key)
    return out


def unseen_excl_null(record: Mapping[str, Any]) -> dict[str, int] | None:
    """The graded unseen items that a do-nothing script can't pass, and how many of them passed: ``{items, passed,
    excluded}``, where ``excluded`` counts the null-passable unseen items left out. An episode that never ran passes
    none of its items, as in ``pass_rate``. None for an ungraded record, or one that predates the flag."""
    null = record.get("null_passable_seeds")
    if null is None or record.get("ladder") is None:
        return None
    null = {int(s) for s in null}
    keep = [int(s) for s in record.get("unseen_seeds", []) if int(s) not in null]
    passed = {int(r["seed"]) for r in record.get("runs", []) if r.get("role") == "unseen" and r.get("passed")}
    return {"items": len(keep), "passed": sum(1 for s in keep if s in passed), "excluded": len(record["unseen_seeds"]) - len(keep)}


def episode_effects(record: Mapping[str, Any], target: InstanceRun | None) -> dict[str, Any]:
    """The episode's effects on its target world (see :func:`halo_env.backends.world_effects`) and the stage it ended
    at. A program refused before running (unparseable, invalid, or cut off) made no tool call and changed nothing."""
    stage = record.get("final_stage") or "cut_off"  # no final attempt: the reply hit the token cap or stayed empty
    out = {"stage": stage, "tool_calls": None, "changed": None, "state_correct": None, "ambiguous": record.get("ambiguous")}
    if stage != STAGE_RAN:
        out.update(tool_calls=0, changed=False)
    elif target is not None and target.effects:
        out.update({k: target.effects.get(k) for k in ("tool_calls", "changed", "state_correct")})
        if out["ambiguous"] is None:
            out["ambiguous"] = target.effects.get("ambiguous")
    return out
