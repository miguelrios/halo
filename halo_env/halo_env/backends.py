"""The two outside seams: the worlds (``halo_worlds``) and the interpreter bridge (``agentrun_bridge``).

Both load by module name, so the same environment runs on the real packages or on ``halo_env.fakes``.
"""

from __future__ import annotations

import collections
import contextlib
import importlib
import json
import logging
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Protocol

from halo_env import judge_capture
from halo_env.prompt import TaskSpec, ToolSpec
from halo_env.reward import InstanceRun, iter_nodes

logger = logging.getLogger(__name__)

# A run that ended on the host's side, not the workflow's: the interpreter process died (error name HostCrashed), or
# a model adapter could not reach its endpoint (bridge error code adapter_error with a transport exception: the
# bridge's openai adapters and the lite client raise ChatError for transport and HTTP failures). Graded as no signal,
# never as the workflow's failure. Everything else is the workflow's: effect_failed, limit_exceeded, the interpreter's
# codes, and adapter_error with any other exception (ValueError: the judge could not map the model's reply onto the
# workflow's answers, which a better question fixes).
# A run past the bridge's deadline (error name TimeoutError) is split by the bridge's ``timeout_cause``: "adapter_wait"
# (the host answered the cancel: the run was waiting on a model or tool answer) is the host's; "script" (the host did
# not answer: the workflow's own code was spinning) is the workflow's, as is a timeout from a bridge that names no cause.
INFRA_ERROR_NAMES = frozenset({"HostCrashed"})
TIMEOUT_ADAPTER_WAIT, TIMEOUT_SCRIPT = "adapter_wait", "script"  # the bridge's ``timeout_cause`` values
INFRA_ADAPTER_ERRORS = (
    "ChatError", "URLError", "HTTPError", "ConnectionError", "ConnectionResetError", "ConnectionRefusedError",
    "RemoteDisconnected", "TimeoutError", "AdapterDown",
)


class Runner(Protocol):
    def validate(self, workflow: dict, inputs: dict | None = None, *, tools: list[str] | None = None) -> dict: ...
    def dry_run(self, workflow: dict, inputs: dict) -> dict: ...
    def run(
        self,
        workflow: dict,
        inputs: dict,
        *,
        run_node: Callable[[dict], dict],
        run_judge: Callable[[dict], dict],
        run_effect: Callable[[dict], dict],
        limits: dict | None = None,
    ) -> dict: ...


def _import_attr(spec: str) -> Any:
    module, _, attr = spec.partition(":")
    mod = importlib.import_module(module)
    return getattr(mod, attr) if attr else mod


# --- worlds --------------------------------------------------------------------------------------------------------


def load_worlds(spec: str = "halo_worlds") -> Any:
    """A module (or ``module:attr`` object) with ``families(split=None)`` and ``get(family_id)``."""
    worlds = _import_attr(spec)
    for name in ("families", "get"):
        if not callable(getattr(worlds, name, None)):
            raise TypeError(f"worlds backend {spec!r} has no {name}(); see CONTRACT.md section 1")
    return worlds


def tool_spec(tool: Any) -> ToolSpec:
    return ToolSpec(
        name=tool.name,
        description=getattr(tool, "description", "") or "",
        parameters=getattr(tool, "parameters", None) or {"type": "object", "properties": {}},
        # The result schema a call node's `out` copies; an empty schema is shown as none.
        returns=getattr(tool, "returns", None) or None,
        effect=getattr(tool, "effect", "read") or "read",
    )


def host_tools_for(family: Any) -> tuple[ToolSpec, ...]:
    from halo_env import js_surface  # js_surface imports prompt; keep backends importable without it

    return js_surface.host_tools_for(family)


def task_spec(family: Any, instance: Any) -> TaskSpec:
    """The compile task is the family's procedure (``Family.task``, no item specifics) with one item's input as the
    example run; ``ask`` is the item's own short request, which only the ReAct baseline is shown."""
    return TaskSpec(
        family_id=family.id,
        app=getattr(family, "app", None),
        request=getattr(family, "task", None) or instance.request,
        inputs=dict(getattr(instance, "inputs", None) or {}),
        input_schema=getattr(family, "input_schema", None),
        output_schema=getattr(family, "output_schema", None),
        tools=tuple(tool_spec(t) for t in family.tools),
        ask=getattr(instance, "ask", None),
        host_tools=host_tools_for(family),
    )


# halo_worlds' convention: training uses seeds below 1,000,000; evaluation of seen families uses seeds from 1,000,000
# up. The unseen instances an episode is graded on are training signal too, so a training prompt seed's unseen seeds
# stay below the line.
TRAIN_SEED_LIMIT = 1_000_000
TRAIN_PROMPT_SEED_LIMIT = 10_000
_TRAIN_STRIDE = 90  # 100_000 + 90 * 9_999 + 89 < 1_000_000
_EVAL_STRIDE = 64


# The final-number set (C-EVALSPEC (b), halo_env/cards/eval-q3b): eval prompt seeds [1,900,000, 2,000,000), which
# are eval --seed 900..999, and their unseen pool. No dataset, eval or climb run may draw from them; the one final
# number does, inside final_number_set(). Guarded: halo_env's row builders, episode records and every script-run site
# (run_on_instance, the cores' run_all, react, script_verify). The ranges are halo_worlds.core's when it defines them
# (one definition; its family.sample() refuses them too), else these same values.
def _worlds_final() -> Any:
    try:
        core = importlib.import_module("halo_worlds.core")
    except ImportError:
        return None
    return core if callable(getattr(core, "final_number_set", None)) else None


_WORLDS_FINAL = _worlds_final()
FINAL_PROMPT_SEEDS = getattr(_WORLDS_FINAL, "FINAL_PROMPT_SEEDS", range(1_900_000, 2_000_000))
FINAL_UNSEEN_SEEDS = getattr(_WORLDS_FINAL, "FINAL_UNSEEN_SEEDS",
                             range(10**9 + FINAL_PROMPT_SEEDS.start * _EVAL_STRIDE + 1, 10**9 + FINAL_PROMPT_SEEDS.stop * _EVAL_STRIDE))
_final_open = 0
_final_lock = threading.Lock()


@contextlib.contextmanager
def final_number_set() -> Iterator[None]:
    """The only way to build rows or records from the final-number set, and to sample it in halo_worlds (its own
    ``final_number_set`` is opened too). Process-wide (eval workers are threads)."""
    global _final_open
    with contextlib.ExitStack() as stack:
        if _WORLDS_FINAL is not None:
            stack.enter_context(_WORLDS_FINAL.final_number_set())
        with _final_lock:
            _final_open += 1
        try:
            yield
        finally:
            with _final_lock:
                _final_open -= 1


def refuse_final(*seeds: int) -> None:
    """ValueError when any seed is in the final-number set and :func:`final_number_set` is not open."""
    if _final_open:
        return
    for seed in seeds:
        if int(seed) in FINAL_PROMPT_SEEDS or int(seed) in FINAL_UNSEEN_SEEDS:
            raise ValueError(f"seed {int(seed)} is in the final-number set (eval prompt seeds [{FINAL_PROMPT_SEEDS.start:,}, "
                             f"{FINAL_PROMPT_SEEDS.stop:,}) and their unseen seeds), reserved for the final number")  # fmt: skip


def unseen_seed_pool(prompt_seed: int) -> list[int]:
    """The candidate graded seeds of a prompt seed: never a prompt seed, never another prompt seed's candidate. A
    training prompt seed (below 10,000) gets 89 seeds in [100,000, 1,000,000); an evaluation prompt seed (1,000,000
    and up) gets 63 seeds above 10**9. Refuses the final-number set (:func:`refuse_final`)."""
    prompt_seed = int(prompt_seed)
    refuse_final(prompt_seed)
    if 0 <= prompt_seed < TRAIN_PROMPT_SEED_LIMIT:
        base, size = 100_000 + prompt_seed * _TRAIN_STRIDE, _TRAIN_STRIDE - 1
    elif prompt_seed >= TRAIN_SEED_LIMIT:
        base, size = 10**9 + prompt_seed * _EVAL_STRIDE, _EVAL_STRIDE - 1
    else:
        raise ValueError(
            f"prompt seed {prompt_seed} is in [{TRAIN_PROMPT_SEED_LIMIT}, {TRAIN_SEED_LIMIT}), where training unseen "
            "seeds live; use a training prompt seed below 10,000 or an evaluation seed from 1,000,000 up"
        )
    return [base + 1 + j for j in range(size)]


def outcome_class(family: Any, instance: Any) -> Any:
    """The branch an instance exercises, from its expected result when the worlds expose one (``Instance.expected()``
    in halo_worlds): the output's enum and boolean values plus the kinds of writes, ignoring instance values such as
    ids and amounts. None when the instance has no expected result."""
    expected = getattr(instance, "expected", None)
    if not callable(expected):
        return None
    result = expected() or {}
    output = result.get("output") if isinstance(result, Mapping) else None
    props = ((getattr(family, "output_schema", None) or {}).get("properties") or {}) if isinstance(output, Mapping) else {}
    keys = tuple(
        sorted(
            (k, json.dumps(v, sort_keys=True))
            for k, v in (output or {}).items()
            if isinstance(v, bool) or "enum" in (props.get(k) or {})
        )
    )
    writes = tuple(sorted({(str(w.get("op")), str(w.get("table"))) for w in result.get("writes") or [] if isinstance(w, Mapping)}))
    return (keys, writes)


def stratified_pick(
    pool: Sequence[int], strata: Sequence[tuple[Any, Any]], k: int, *, avoid: Any = None,
    capped: Sequence[bool] | None = None, cap: int | None = None,
) -> list[int]:
    """K seeds from ``pool`` balanced over outcomes, then over cases. ``strata[i]`` is ``(outcome, case)`` of
    ``pool[i]``. Outcomes are taken round-robin in order of first appearance, the prompt instance's outcome
    (``avoid``) last, so it is never drawn more often than another outcome; within an outcome, cases round-robin. A
    workflow that hardcodes the shown run's outcome passes at most ``ceil(K / outcomes)`` of K, and with K at least
    the number of outcomes, one of them.

    With ``cap``, at most ``cap`` seeds whose ``capped[i]`` is true are drawn: the draw passes over the rest and
    takes the next seed in the same order. A pool that can't fill K that way raises ValueError, never a short pick."""
    if k > len(pool):
        raise ValueError(f"k_unseen {k} exceeds the {len(pool)} candidate seeds")
    tree: dict[Any, dict[Any, list[int]]] = {}
    for seed, (outcome, case) in zip(pool, strata, strict=True):
        tree.setdefault(outcome, {}).setdefault(case, []).append(seed)
    outcomes = list(tree)
    if avoid in tree and len(outcomes) > 1:
        outcomes.remove(avoid)
        outcomes.append(avoid)
    # Each outcome's seeds in case round-robin order.
    queues: dict[Any, list[int]] = {}
    for outcome in outcomes:
        cases = list(tree[outcome].values())
        queues[outcome] = [c[d] for d in range(max(map(len, cases))) for c in cases if d < len(c)]
    flagged = {seed for seed, f in zip(pool, capped, strict=True) if f} if cap is not None else set()
    picked: list[int] = []
    n_flagged = depth = 0
    longest = max(map(len, queues.values()))
    while len(picked) < k and depth < longest:
        for outcome in outcomes:
            if depth < len(queues[outcome]) and len(picked) < k:
                seed = queues[outcome][depth]
                if seed in flagged:
                    if n_flagged >= cap:
                        continue
                    n_flagged += 1
                picked.append(seed)
        depth += 1
    if len(picked) < k:
        raise ValueError(f"only {len(picked)} of {k} seeds with at most {cap} capped ones: the pool has "
                         f"{len(pool) - len(flagged)} uncapped seeds")
    index = {seed: i for i, seed in enumerate(pool)}
    return sorted(picked, key=index.__getitem__)


def derive_unseen_seeds(prompt_seed: int, k: int, *, family: Any = None, max_noop: int | None = None) -> list[int]:
    """K graded seeds for a prompt seed, from :func:`unseen_seed_pool`. With ``family``, stratified
    (:func:`stratified_pick`) by outcome (:func:`outcome_class`) and then by the instances' ``case``, the prompt
    instance's outcome drawn least. Without either signal, the first K candidates. Dataset rows carry the result as
    ``unseen_seeds``.

    ``max_noop``: at most that many noop seeds (:func:`noop`, no expected writes), so a script that does nothing
    can't pass most of a row (the training reward's rule, ``dataset.TRAIN_MAX_NOOP``; None everywhere else). A
    read-only family, whose pool has no writing item, keeps the uncapped picks. A pool that has writing items but
    can't fill K under the cap raises ValueError."""
    pool = unseen_seed_pool(prompt_seed)
    if k > len(pool):
        raise ValueError(f"k_unseen above {len(pool)} overlaps the next prompt seed's candidates")
    if family is None:
        return pool[:k]
    instances = [family.sample(seed) for seed in pool]
    strata = [(outcome_class(family, inst), getattr(inst, "case", None)) for inst in instances]
    if all(s == (None, None) for s in strata):
        return pool[:k]
    avoid = outcome_class(family, family.sample(prompt_seed))
    if max_noop is not None:
        flags = [noop(inst) is True for inst in instances]
        if not all(flags):  # a read-only family keeps the uncapped picks
            try:
                return stratified_pick(pool, strata, k, avoid=avoid, capped=flags, cap=max_noop)
            except ValueError as exc:
                raise ValueError(f"{getattr(family, 'id', family)} prompt seed {prompt_seed}: can't fill {k} unseen "
                                 f"seeds with at most {max_noop} noop: {exc}") from None
    return stratified_pick(pool, strata, k, avoid=avoid)


# --- bridge --------------------------------------------------------------------------------------------------------


def load_runner(spec: str = "agentrun_bridge:Runner", **kwargs: Any) -> Runner:
    factory = _import_attr(spec)
    return factory(**kwargs)


def judge_adapter_name(spec: str, mode: str | None = None) -> str:
    """How the judge answers, for the eval meta: ``logprobs`` (the bridge's first-token judge), ``text-match``, or the
    adapter spec itself. Python mode's ``judge()`` reads the reply text."""
    if mode == "python":
        return "text-match"
    return {"openai": "logprobs", "text-match": "text-match"}.get(spec, spec)


def load_node_adapters(
    spec: str, *, base_url: str | None, model: str | None, **kwargs: Any
) -> tuple[Callable[[dict], Any], Callable[[dict], Any]]:
    """``(run_node, run_judge)``. ``openai``: the bridge's adapters against an OpenAI-compatible endpoint (the policy's
    own vLLM server in training and eval); ``kwargs`` go to both (``extra_body`` turns a reasoning model's thinking
    off for one-token judge answers). ``text-match``: the bridge's node adapter and :mod:`halo_env.text_match`'s judge,
which reads the label from the reply text, uncalibrated. Anything else is ``module:factory`` returning the pair
(the fakes)."""
    if spec in ("openai", "text-match"):
        if not base_url or not model:
            raise ValueError(f"node_adapters {spec!r} needs node_base_url and node_model")
        bridge = importlib.import_module("agentrun_bridge")
        if spec == "text-match":
            from halo_env.text_match import text_match_run_judge

            return bridge.openai_run_node(base_url, model, **kwargs), text_match_run_judge(base_url, model, **kwargs)
        return bridge.openai_run_node(base_url, model, **kwargs), bridge.openai_run_judge(base_url, model, **kwargs)
    factory = _import_attr(spec)
    return factory(**kwargs)


# --- what the host supplies around a compiled workflow -------------------------------------------------------------

RESULT_SCHEMA_PREFIX = "R_"
DEFAULT_DEADLINE_S = 30


def result_schema_id(tool: str) -> str:
    return f"{RESULT_SCHEMA_PREFIX}{tool}"


def attach_result_schemas(workflow: Any, returns: Mapping[str, Mapping[str, Any] | None]) -> Any:
    """The host's half of a call node, applied before validation: a tool call with no ``out`` gets ``R_<tool>``, a
    missing ``R_<tool>`` schema gets the tool's result schema, and a missing ``deadline_s`` gets the default. A schema
    or field the workflow wrote itself is kept. Unknown tools and tools without a result schema are left alone, so
    the validator reports them. Returns a new document; anything that is not a workflow object comes back as is.

    Result schemas are most of a hand-written workflow's bytes (59% across the gold set) and copying them is no part
    of the skill being trained, so the model names the tool and the host knows its result shape."""
    if not isinstance(workflow, Mapping) or not isinstance(workflow.get("root"), Mapping):
        return workflow
    doc = json.loads(json.dumps(workflow))  # a deep copy the caller's object never shares
    schemas = doc.get("schemas")
    if not isinstance(schemas, dict):
        return workflow
    for node in iter_nodes(doc["root"]):
        if not isinstance(node, dict) or node.get("node") != "call" or node.get("via", "tool") != "tool":
            continue
        tool = node.get("tool")
        result = returns.get(tool) if isinstance(tool, str) else None
        if not result:
            continue
        sid = node.setdefault("out", result_schema_id(tool))
        if sid == result_schema_id(tool) and sid not in schemas:
            schemas[sid] = json.loads(json.dumps(result))
        node.setdefault("deadline_s", DEFAULT_DEADLINE_S)
    return doc


def strip_result_schemas(workflow: Mapping[str, Any], returns: Mapping[str, Mapping[str, Any] | None]) -> dict:
    """The inverse for training targets: drop every ``R_<tool>`` schema equal to the tool's own result schema and the
    ``out`` naming it, so :func:`attach_result_schemas` restores the document exactly."""
    doc = json.loads(json.dumps(workflow))
    schemas = doc.get("schemas", {})
    dropped = {
        sid for sid, schema in schemas.items()
        if sid.startswith(RESULT_SCHEMA_PREFIX) and returns.get(sid[len(RESULT_SCHEMA_PREFIX):]) == schema
    }  # fmt: skip
    for node in iter_nodes(doc["root"]):
        if node.get("node") == "call" and node.get("out") in dropped and node.get("out") == result_schema_id(node.get("tool", "")):
            del node["out"]
    for sid in dropped:
        del schemas[sid]
    return doc


def probe_openai_endpoint(base_url: str | None, model: str | None, *, timeout: float = 15.0) -> None:
    """GET ``{base_url}/models`` and require ``model`` among the served ids. The key, if any, comes from
    ``OPENAI_API_KEY`` at run time (a local vLLM server needs none)."""
    import os
    import urllib.request

    if not base_url or not model:
        raise ValueError("node_adapters 'openai' needs node_base_url and node_model")
    request = urllib.request.Request(base_url.rstrip("/") + "/models")
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        served = [m.get("id") for m in json.loads(response.read()).get("data", [])]
    if model not in served:
        raise RuntimeError(f"node model {model!r} is not served at {base_url} (served: {served})")


# --- running a workflow on one instance -----------------------------------------------------------------------------


class UnknownTool(Exception):
    """A call node named a tool outside the family's list (validate with ``tools=`` normally refuses it first)."""


def make_run_effect(world: Any, allowed_tools: Sequence[str]) -> Callable[[dict], Any]:
    """The bridge's ``run_effect`` over a World: ``request["node"]["tool"]`` with ``request["input"]`` as its args,
    only the family's tools. Returns the tool's result; a ToolError propagates and fails the call node, as a refused
    API call would."""
    allowed = set(allowed_tools)

    def run_effect(request: dict) -> Any:
        tool = (request.get("node") or {}).get("tool")
        if tool not in allowed:
            raise UnknownTool(f"no tool named {tool!r} for this task")
        return world.call(tool, dict(request.get("input") or {}))

    return run_effect


def _infra_failure(result: Mapping[str, Any]) -> str | None:
    """Why a run failed on the host's side, or None when it was the workflow's own failure (see INFRA_ADAPTER_ERRORS)."""
    if result.get("ok"):
        return None
    error = result.get("error") or {}
    if not isinstance(error, Mapping):
        return None
    if error.get("name") in INFRA_ERROR_NAMES:
        return str(error.get("name"))
    if error.get("name") == "TimeoutError" and error.get("timeout_cause") == TIMEOUT_ADAPTER_WAIT:
        return f"run timed out waiting on an adapter: {str(error.get('message') or '')[:160]}"
    if error.get("code") == "adapter_error":
        exception = str(error.get("exception") or "")
        if exception in INFRA_ADAPTER_ERRORS:
            return f"{error.get('adapter') or 'adapter'} {exception}: {str(error.get('message') or '')[:160]}"
        if exception:
            return None
    if error.get("code") not in (None, "adapter_error"):
        return None
    # Older bridges, or an adapter_error without the exception class: read the failed model calls in the trace.
    for entry in result.get("trace") or []:
        if entry.get("kind") == "call" and entry.get("method") in ("runNode", "runJudge") and not entry.get("ok"):
            message = str(entry.get("error") or "")
            if str(entry.get("exception") or "") in INFRA_ADAPTER_ERRORS or message.startswith(INFRA_ADAPTER_ERRORS):
                return message[:200]
    return None


def _output_of(result: Mapping[str, Any]) -> tuple[str, Any]:
    """``(status, output)`` from run()'s result."""
    if _infra_failure(result):
        return "infra_error", None
    if result.get("ok"):
        return "complete", result.get("output")
    error = result.get("error") or {}
    if isinstance(error, Mapping) and error.get("name") == "escalated":
        # A run that gave up: graded as a failed run on the world as it stands (the worlds contract). The worlds
        # escalate through a tool write plus an ordinary output key, never through the interpreter.
        return "escalated", None
    return "failed", None


UNSURE = "unsure"  # halo_worlds.core.UNSURE: the label of a text that doesn't settle its question


def _tables(snapshot: Any) -> Any:
    return snapshot.get("tables", snapshot) if isinstance(snapshot, Mapping) else snapshot


def is_ambiguous(instance: Any) -> bool | None:
    """Whether the generator made this item ambiguous on purpose (a judgment labeled unsure, which the task says to
    hand over); None when the instance carries no labels."""
    labels = getattr(instance, "labels", None)
    if labels is None:
        return None
    return any(isinstance(row, Mapping) and row.get("answer") == UNSURE for row in labels)


_ZERO = {"integer": 0, "number": 0, "array": [], "string": "", "boolean": False, "object": {}, "null": None}


def zero_output(schema: Mapping[str, Any]) -> dict[str, Any]:
    """The output a script that does nothing returns: each property's zero value, by its first non-null type (0, [],
    "", false, {}). The same rule as the worlds lane's null audit."""
    out = {}
    for key, prop in (schema.get("properties") or {}).items():
        kinds = prop.get("type", "string")
        kind = next((k for k in ([kinds] if isinstance(kinds, str) else kinds) if k != "null"), "null")
        out[key] = _ZERO.get(kind)
    return out


def null_passable(family: Any, instance: Any) -> bool | None:
    """Whether a script that writes nothing and returns the zero output passes this item: its expected writes are
    empty and its expected output is :func:`zero_output`. A real "nothing qualifies" item, which can't tell a lazy
    script from a correct one. None when the family has no output schema or the instance no expected result."""
    schema = getattr(family, "output_schema", None)
    expected = getattr(instance, "expected", None)
    if not isinstance(schema, Mapping) or not callable(expected):
        return None
    result = expected()
    return not result.get("writes") and result.get("output") == zero_output(schema)


def noop(instance: Any) -> bool | None:
    """Whether the item expects no writes (a "do nothing" world); None when the instance has no expected result."""
    expected = getattr(instance, "expected", None)
    return None if not callable(expected) else not expected().get("writes")


CONSTANT_SEEDS = range(20)  # the worlds lane's null audit: the constant script returns the commonest output over these
_constant_outputs: dict[str, Any] = {}


def constant_output(family: Any) -> Any:
    """The output a constant script returns for ``family``: its most common expected output over seeds 0 to 19 (the
    first seen on a tie), the same rule as the worlds lane's null audit. Cached per family id (a family without one
    is recounted each time)."""
    key = getattr(family, "id", None)
    if key is None or key not in _constant_outputs:
        counts = collections.Counter(json.dumps(family.sample(seed).expected().get("output"), sort_keys=True) for seed in CONSTANT_SEEDS)
        value = json.loads(counts.most_common(1)[0][0])
        if key is None:
            return value
        _constant_outputs[key] = value
    return _constant_outputs[key]


def constant_passable(family: Any, instance: Any) -> bool | None:
    """Whether a script that never calls a tool and returns :func:`constant_output` passes this item: no expected
    writes, and the expected output is that constant. None when the instance has no expected result."""
    if noop(instance) is None:
        return None
    return bool(noop(instance)) and instance.expected().get("output") == constant_output(family)


def seeds_where(flag: Callable[[Any, Any], bool | None], family: Any, seeds: Sequence[int]) -> list[int] | None:
    """The seeds among ``seeds`` whose item ``flag(family, instance)`` holds; None when any item can't say."""
    flags = [(int(seed), flag(family, family.sample(int(seed)))) for seed in seeds]
    if any(f is None for _, f in flags):
        return None
    return [seed for seed, f in flags if f]


def null_passable_seeds(family: Any, seeds: Sequence[int]) -> list[int] | None:
    """The seeds among ``seeds`` whose item is :func:`null_passable`; None when any item can't say."""
    return seeds_where(null_passable, family, seeds)


def is_judged(family: Any) -> bool | None:
    """Whether the family asks judgment questions of free text (its ``questions``); None when it doesn't say."""
    questions = getattr(family, "questions", None)
    return None if questions is None else bool(questions)


def null_fields(family: Any, prompt_seed: int, unseen_seeds: Sequence[int]) -> dict[str, Any]:
    """An episode record's do-nothing facts, for eval reports (the reward never reads them): for the prompt item,
    whether it is :func:`null_passable`, :func:`noop` and :func:`constant_passable`; which unseen seeds are
    null-passable and constant-passable; and whether the family is judged."""
    prompt = family.sample(int(prompt_seed))
    return {
        "null_passable": null_passable(family, prompt),
        "noop": noop(prompt),
        "constant_passable": constant_passable(family, prompt),
        "null_passable_seeds": null_passable_seeds(family, unseen_seeds),
        "constant_passable_seeds": seeds_where(constant_passable, family, unseen_seeds),
        "judged": is_judged(family),
    }


def world_effects(instance: Any, world: Any, before: Any) -> dict[str, Any]:
    """What a run did to its world, for the eval's failure columns. ``before``: ``world.snapshot()`` taken before the
    run. ``tool_calls``: calls attempted, refused ones included; ``changed``: the tables differ from ``before`` (a
    refused or rolled-back write is no change); ``state_correct``: the world passes the instance's check when given
    the expected output, so only its state tests can fail (None when the instance has no ``expected()``);
    ``ambiguous``: :func:`is_ambiguous`."""
    calls = getattr(world, "calls", None)
    after = world.snapshot() if callable(getattr(world, "snapshot", None)) else None
    expected = getattr(instance, "expected", None)
    state_correct = None
    if callable(expected):
        state_correct = bool(instance.check(world, expected()["output"]).passed)
    return {
        "tool_calls": None if calls is None else len(calls),
        "changed": None if before is None or after is None else _tables(before) != _tables(after),
        "state_correct": state_correct,
        "ambiguous": is_ambiguous(instance),
    }


def world_of(instance: Any) -> Any:
    fresh = getattr(instance, "fresh_world", None)
    return fresh() if callable(fresh) else instance.world


def run_on_instance(
    runner: Runner,
    workflow: dict,
    family: Any,
    seed: int,
    *,
    role: str,
    run_node: Callable[[dict], dict],
    run_judge: Callable[[dict], dict],
    limits: dict | None = None,
) -> InstanceRun:
    """Sample a fresh instance (its own world), run the workflow on its input, then check world and output.
    A bridge exception is the host's failure (``infra_error``), never the workflow's."""
    refuse_final(seed)
    instance = family.sample(seed)
    world = world_of(instance)
    before = world.snapshot() if callable(getattr(world, "snapshot", None)) else None
    run_effect = make_run_effect(world, [t.name for t in family.tools])
    judge_calls: list[dict[str, Any]] = []  # each judge call's answers, for the trajectory only (judge_capture)
    if judge_capture.enabled():
        run_judge = judge_capture.recording(run_judge, judge_calls, family_id=family.id, seed=seed)
    started = time.monotonic()
    try:
        result = runner.run(
            workflow,
            dict(instance.inputs),
            run_node=run_node,
            run_judge=run_judge,
            run_effect=run_effect,
            limits=limits,
        )
    except Exception as exc:
        logger.warning("bridge run failed on %s seed %s: %r", family.id, seed, exc)
        return InstanceRun(
            seed=seed,
            role=role,
            status="infra_error",
            passed=False,
            error={"code": "bridge_exception", "message": repr(exc)},
            counters={"wall_ms": (time.monotonic() - started) * 1000},
            judge_calls=judge_calls,
        )
    status, output = _output_of(result)
    counters = dict(result.get("counters") or {})
    counters.setdefault("wall_ms", (time.monotonic() - started) * 1000)
    if status == "infra_error":
        error = {"code": "infra", "message": _infra_failure(result), "run_error": result.get("error")}
        return InstanceRun(seed=seed, role=role, status=status, passed=False, error=error, counters=counters,
                           judge_calls=judge_calls)
    check = instance.check(world, output)
    passed = bool(check.passed) and status == "complete"
    return InstanceRun(
        seed=seed,
        role=role,
        status=status,
        passed=passed,
        tests=list(getattr(check, "tests", []) or []),
        error=result.get("error") if status != "complete" else None,
        output=output,
        counters=counters,
        effects=world_effects(instance, world, before),
        judge_calls=judge_calls,
    )
