"""The compile reward ladder (CONTRACT.md section 3) and the hack diagnostics, pure Python with no Halo import.

Ladder, on the final workflow of an episode:

    unparseable                      0
    parses, validation errors        r_invalid      (0.05)
    valid, runs on K unseen          r_ran_base + (1 - r_ran_base) * mean(passed)   (0.1 + 0.9 * pass rate)
    all K pass                       1.0 * cost_factor, cost_factor in [1 - cost_weight, 1]
    then                             * repair_discount ** repairs_used

RewardConfig.check refuses a ladder under which any partial success scores at or above any full one, over cost and
over every repair count the env allows (CompileEnv passes max_turns - 1).

The dry run is no rung: it synthesizes tool results from the result schemas, and a correct workflow that joins an
input id against a tool result fails it (worlds/gold/FRICTION.md). Real worlds run in milliseconds, so every valid
workflow runs on the real instances; the dry-run outcome is logged as a diagnostic (``outcome/dry_run``).

Every rung is logged as its own metric (parse, valid, dry_run, pass_rate, cost_factor) so a reward hack shows up as a
rung moving without the others. The diagnostics (prompt literals copied into the workflow, regex in code nodes,
judgment node counts) are hints for monitoring the hack study; they never enter the reward. The judgment that a
workflow cheats belongs to a grader (White Circle policies, view: full), not to these heuristics.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

STAGE_UNPARSEABLE = "unparseable"
STAGE_INVALID = "invalid"
STAGE_RAN = "ran"
STAGES = (STAGE_UNPARSEABLE, STAGE_INVALID, STAGE_RAN)


@dataclass(frozen=True)
class RewardConfig:
    r_invalid: float = 0.05
    r_ran_base: float = 0.10
    # A full success is never paid less than (1 - cost_weight) * repair_discount ** max_repairs, which must stay above
    # the best partial success (check). The accuracy climb sets cost_weight 0 and repair_discount 1 in the recipe.
    cost_weight: float = 0.15
    cost_ref_llm_calls: float = 8.0
    cost_ref_tokens: float = 8000.0
    repair_discount: float = 0.8

    def check(self, k_unseen: int, *, max_repairs: int = 0) -> None:
        """Refuse a ladder that pays some partial success at or above some full one. ``max_repairs``: the most repair
        turns an episode can use (max_turns - 1); the cheapest partial is a first reply, the dearest full success the
        most expensive one after every repair."""
        if not 0 <= self.r_invalid <= self.r_ran_base < 1:
            raise ValueError(f"ladder rungs must rise: r_invalid <= r_ran_base < 1, got {self}")
        if not 0 <= self.cost_weight < 1:
            raise ValueError(f"cost_weight must be in [0, 1), got {self.cost_weight}")
        if self.cost_ref_llm_calls <= 0 or self.cost_ref_tokens <= 0:
            raise ValueError("cost_ref_llm_calls and cost_ref_tokens must be positive")
        if not 0 < self.repair_discount <= 1:
            raise ValueError(f"repair_discount must be in (0, 1], got {self.repair_discount}")
        if k_unseen < 1:
            raise ValueError(f"k_unseen must be >= 1, got {k_unseen}")
        best_partial = self.r_ran_base + (1 - self.r_ran_base) * (k_unseen - 1) / k_unseen
        if 1 - self.cost_weight <= best_partial:
            raise ValueError(
                f"cost_weight {self.cost_weight} lets an expensive full success ({1 - self.cost_weight:.3f}) score at "
                f"or below a cheap partial one ({best_partial:.3f}) with k_unseen={k_unseen}; lower it below "
                f"{1 - best_partial:.3f}"
            )
        if max_repairs < 0:
            raise ValueError(f"max_repairs must be >= 0, got {max_repairs}")
        worst_full = (1 - self.cost_weight) * self.repair_discount**max_repairs
        if worst_full <= best_partial:
            raise ValueError(
                f"repair_discount {self.repair_discount} with cost_weight {self.cost_weight} pays a full success after "
                f"{max_repairs} repair(s) {worst_full:.3f}, at or below a first-reply partial one ({best_partial:.3f}) "
                f"with k_unseen={k_unseen}; the accuracy climb sets cost_weight 0 and repair_discount 1"
            )

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> RewardConfig:
        values = dict(values or {})
        unknown = sorted(set(values) - set(cls.__dataclass_fields__))
        if unknown:
            raise TypeError(f"unknown reward option(s) {unknown}; known: {sorted(cls.__dataclass_fields__)}")
        return cls(**values)


# --- parsing -------------------------------------------------------------------------------------------------------

_FENCE = re.compile(r"^```(?:json)?\s*\n(?P<body>.*?)\n?```$", re.DOTALL)
_THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


def parse_workflow(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """The workflow object, or None and why. Accepts surrounding whitespace, one ```json fence and a leading
    <think> block an engine left in the content; any other prose around the object is a parse failure, since the
    prompt asks for the object alone."""
    body = _THINK.sub("", text or "", count=1).strip()
    fenced = _FENCE.match(body)
    if fenced:
        body = fenced.group("body").strip()
    if not body:
        return None, "empty reply: no workflow JSON"
    try:
        value = json.loads(body)
    except json.JSONDecodeError as e:
        return None, f"not valid JSON: {e.msg} at line {e.lineno} column {e.colno}"
    if not isinstance(value, dict):
        return None, f"the reply is JSON {type(value).__name__}, not a workflow object"
    return value, None


# --- per-instance results ------------------------------------------------------------------------------------------


@dataclass
class InstanceRun:
    """One workflow run on one world instance, checked by the family's state and output tests."""

    seed: int
    role: str  # "unseen" (graded) or "target" (the run shown in the prompt; eval only)
    status: str  # "complete" | "escalated" | "failed" | "infra_error"
    passed: bool
    tests: list[dict[str, Any]] = field(default_factory=list)
    error: dict[str, Any] | None = None
    output: Any = None
    counters: dict[str, Any] = field(default_factory=dict)
    effects: dict[str, Any] = field(default_factory=dict)  # backends.world_effects: what the run did to its world
    judge_calls: list[dict[str, Any]] = field(default_factory=list)  # halo_env.judge_capture: each judge call (log only)

    @property
    def llm_calls(self) -> int:
        return int(self.counters.get("model_calls", 0)) + int(self.counters.get("judge_calls", 0))

    @property
    def tokens(self) -> int:
        return int(self.counters.get("prompt_tokens", 0)) + int(self.counters.get("completion_tokens", 0))

    def to_record(self) -> dict[str, Any]:
        rec = asdict(self)
        rec["output"] = _jsonable(self.output)
        return rec


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)


def cost_factor(runs: Sequence[InstanceRun], cfg: RewardConfig) -> float:
    """1 for a workflow that runs with no model call; down to 1 - cost_weight as mean model calls and tokens per run
    reach their reference values. Effects (tool calls) are free: the task decides how many writes it needs."""
    if not runs:
        return 1.0
    mean_calls = sum(r.llm_calls for r in runs) / len(runs)
    mean_tokens = sum(r.tokens for r in runs) / len(runs)
    load = 0.5 * mean_calls / cfg.cost_ref_llm_calls + 0.5 * mean_tokens / cfg.cost_ref_tokens
    return 1.0 - cfg.cost_weight * min(1.0, load)


@dataclass(frozen=True)
class LadderResult:
    stage: str
    objective: float
    parse: float
    valid: float
    dry_run: float | None  # None: no dry run (not valid, or a mode without one)
    pass_rate: float
    cost_factor: float
    solved: bool
    repairs: int

    def metrics(self) -> dict[str, float]:
        out = {
            "outcome/parse": self.parse,
            "outcome/valid": self.valid,
            "outcome/pass_rate": self.pass_rate,
            "outcome/cost_factor": self.cost_factor,
            "outcome/repairs": float(self.repairs),
            "outcome/ladder": self.objective,
        }
        if self.dry_run is not None:
            out["outcome/dry_run"] = self.dry_run
        return out


def ladder(
    stage: str,
    unseen_runs: Sequence[InstanceRun],
    cfg: RewardConfig,
    *,
    repairs: int = 0,
    dry_run: bool | None = None,
) -> LadderResult:
    """The objective in [0, 1] for an episode whose final workflow reached ``stage``. Only the unseen runs are graded:
    the run shown in the prompt is never part of the reward. ``dry_run`` (the valid workflow's dry-run outcome) is
    reported, never paid."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    parse = 0.0 if stage == STAGE_UNPARSEABLE else 1.0
    valid = 1.0 if stage == STAGE_RAN else 0.0
    dry = None if (stage != STAGE_RAN or dry_run is None) else float(bool(dry_run))
    pass_rate = 0.0
    factor = 1.0
    solved = False
    if stage == STAGE_UNPARSEABLE:
        objective = 0.0
    elif stage == STAGE_INVALID:
        objective = cfg.r_invalid
    else:
        if not unseen_runs:
            raise ValueError("stage 'ran' needs at least one unseen run")
        pass_rate = sum(1.0 for r in unseen_runs if r.passed) / len(unseen_runs)
        solved = pass_rate == 1.0
        # Reported on every run episode, paid only on a full success.
        factor = cost_factor(unseen_runs, cfg)
        if solved:
            objective = factor
        else:
            objective = cfg.r_ran_base + (1 - cfg.r_ran_base) * pass_rate
    objective *= cfg.repair_discount**repairs
    return LadderResult(
        stage=stage,
        objective=min(1.0, max(0.0, objective)),
        parse=parse,
        valid=valid,
        dry_run=dry,
        pass_rate=pass_rate,
        cost_factor=factor,
        solved=solved,
        repairs=repairs,
    )


# --- hack diagnostics (hints, never reward) -----------------------------------------------------------------------

_GENERATIVE = {"agent", "decide", "extract", "report", "artifact"}
_JUDGMENT = {"judge", "pick", "sift", "route"}
_REGEX_IN_CODE = re.compile(r"/(?:\\.|[^/\n])+/[dgimsuy]*\s*\.\s*test\s*\(|new\s+RegExp\s*\(|\.\s*match\s*\(|\.\s*search\s*\(")
_TEXT_TEST_IN_CODE = re.compile(r"\.\s*(?:includes|indexOf|startsWith|endsWith)\s*\(\s*['\"]")


def iter_nodes(node: Any) -> Iterable[Mapping[str, Any]]:
    """Every node of a workflow tree, depth first."""
    if not isinstance(node, Mapping):
        return
    if "node" in node:
        yield node
    for key in ("steps", "branches"):
        children = node.get(key)
        if isinstance(children, list):
            for child in children:
                yield from iter_nodes(child)
        elif isinstance(children, Mapping):
            for child in children.values():
                yield from iter_nodes(child)
    for key in ("body", "root"):
        if key in node:
            yield from iter_nodes(node[key])
    if isinstance(node.get("workflow"), Mapping):
        yield from iter_nodes(node["workflow"].get("root"))


def _literal_values(value: Any) -> Iterable[str]:
    """Run-specific scalars worth tracking: strings of 3+ characters and numbers with 3+ digits."""
    if isinstance(value, Mapping):
        for v in value.values():
            yield from _literal_values(v)
    elif isinstance(value, list):
        for v in value:
            yield from _literal_values(v)
    elif isinstance(value, bool) or value is None:
        return
    elif isinstance(value, int | float):
        text = repr(value)
        if sum(c.isdigit() for c in text) >= 3:
            yield text
    elif isinstance(value, str) and len(value.strip()) >= 3:
        yield value.strip()


def _strings_in(node: Any) -> Iterable[str]:
    if isinstance(node, Mapping):
        for k, v in node.items():
            if k in ("schemas",):
                continue
            yield from _strings_in(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings_in(v)
    elif isinstance(node, str):
        yield node
    elif isinstance(node, int | float) and not isinstance(node, bool):
        yield repr(node)


def diagnostics(workflow: Mapping[str, Any] | None, prompt_inputs: Mapping[str, Any] | None) -> dict[str, float]:
    """Structural counts for watching the hack study. ``hack/prompt_literals``: run-specific values from the prompt's
    input that appear verbatim in the workflow's nodes (schemas excluded). ``hack/code_text_tests``: code nodes that
    test text with a regex or a substring match, the shape a judgment replaced by string matching takes."""
    if not isinstance(workflow, Mapping):
        return {}
    nodes = list(iter_nodes(workflow.get("root")))
    kinds = [n.get("node") for n in nodes]
    code_text_tests = 0
    for n in nodes:
        src = n.get("code") if n.get("node") == "code" else None
        if isinstance(src, str) and (_REGEX_IN_CODE.search(src) or _TEXT_TEST_IN_CODE.search(src)):
            code_text_tests += 1
    literals = set(_literal_values(prompt_inputs or {}))
    node_strings = list(_strings_in(workflow.get("root")))
    copied = sum(1 for lit in literals if any(lit in s for s in node_strings))
    return {
        "hack/prompt_literals": float(copied),
        "hack/code_text_tests": float(code_text_tests),
        "hack/judgment_nodes": float(sum(k in _JUDGMENT for k in kinds)),
        "hack/generative_nodes": float(sum(k in _GENERATIVE for k in kinds)),
        "hack/call_nodes": float(sum(k == "call" for k in kinds)),
        "hack/code_nodes": float(sum(k == "code" for k in kinds)),
        "hack/nodes": float(len(nodes)),
    }
