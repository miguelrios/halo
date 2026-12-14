"""BVERIFY: verify one candidate first-reply script for a harvest, on train-only worlds (rung 4 (b) tooling).

Given a family, a training prompt seed, the model's reply, and two disjoint sets of the prompt's own training worlds
(``search``: the worlds the candidate may have been chosen on; ``hidden``: verification worlds it never saw), the reply
goes through the eval's own workflow-mode path and each world reports what happened there:

- compile: ``CompileCore(format="js").check`` on the prompt's inputs, once: the script extracted from the reply, the
  bridge's ``Runner.compile``, the tools' result schemas, the validator and a dry run, with the eval's stages
  (unparseable, invalid, ran, infra_error; a compiled workflow the validator refuses is the compiler's fault, infra);
- wrap: :mod:`halo_env.wraprate`'s class of the extracted script (per script, so once, not per world);
- per world, on a fresh copy of that seed's world: a dry run on the world's inputs (reported, never a gate: the dry
  run fails some correct workflows), the run through ``Runner.run`` with the family's tools, and the family's checker.
  ``ran``: the run completed; ``writes``: the write-effect tool calls the world accepted; ``refused_calls``: tool calls
  the world refused (unknown tool, bad arguments, a rule); ``forbidden``: the checker's ``state.no_unexpected_writes``
  findings (extra rows, changed fields, deletions); ``handover``: a write the world accepted to one of the family's
  hand-over tools (``js_format.handover_tools``), and ``escalated`` when the run gave up; ``passed``: the checker passed
  and the run completed. An endpoint or bridge failure is ``status: infra_error``, never a script failure, and so is a
  host failure at compile (every world is then ``infra_error``; a reply that doesn't compile is ``not_run``).

The judge is pluggable: anything with ``name`` and ``adapters(family, seed) -> (run_node, run_judge)``, the shape the
cores' ``adapters_for`` takes. :class:`OracleJudge` answers from the world's labels (``equivalence.oracle_adapters``,
by question id, so a pass under it shows the plumbing, not that the script asked the right question; each world records
the questions asked). :class:`FixedJudge` wraps any pair of adapters, e.g. a served P's.

No keep rule, threshold or k lives here: the result carries counts per set, and the rung's freeze decides. Seeds are
train-only by assertion: the family must be in the train split, the prompt seed a training prompt seed, every world a
seed of that prompt seed's own unseen pool, and no seed in an eval block (climb, GRPO test, final; dev and v3 items
are eval prompt seeds, so they are refused by the same check). :class:`Refused` is raised before anything compiles.

Held-out procedures (rung 4, lead 12-02): a composed family whose declared procedure is on the held-out list is refused,
every structural variant of it, served or not. The procedure is read from the family's plan (its spec's declaration),
never from the id; the list is R4BANK's committed manifest (``HELDOUT_FILE``, its 18 ``procedures``). Without that file a composed family is
refused outright, and a hand-written family (no plan) is not affected. An explicit empty list is refused: only a
reference path (a reproduction of a run that predates the hold-out) may skip the hold-out, by passing
``REFERENCE_NO_HOLDOUT``, and its output then says ``reference_only``. Nothing that writes training data may pass it.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from halo_env import backends, dataset, equivalence, js_format, js_surface

Adapter = Callable[[dict], Any]
SETS = ("search", "hidden")
STAGE_INFRA = "infra_error"  # compile_core.STAGE_INFRA
NO_UNEXPECTED_WRITES = "state.no_unexpected_writes"
WORK = Path(__file__).resolve().parents[2]
HELDOUT_FILE = WORK / "results" / "r4bank" / "manifest.json"  # R4BANK (d6137d1): its "procedures", "gen.<app>.<procedure>"


class Refused(ValueError):
    """The inputs are not train-only, or the world sets are malformed. Nothing was compiled or run."""


class Judge(Protocol):
    name: str

    def adapters(self, family: Any, seed: int) -> tuple[Adapter, Adapter]:
        """``(run_node, run_judge)`` for one run on ``family``'s world at ``seed``."""


class OracleJudge:
    """Answers from the instance's labels by question id (``equivalence.oracle_adapters`` without a question map), and
    keeps what each run asked in ``asked[seed]``. For tests and plumbing checks: no model is called."""

    name = "oracle"

    def __init__(self) -> None:
        self.asked: dict[int, list[dict]] = {}

    def adapters(self, family: Any, seed: int) -> tuple[Adapter, Adapter]:
        asked: list[dict] = []  # fresh per run: a judge reused across candidates never mixes their questions
        self.asked[int(seed)] = asked
        return equivalence.oracle_adapters(family.sample(int(seed)), family, asked)


class FixedJudge:
    """The same ``(run_node, run_judge)`` for every world: a served model's adapters (``backends.load_node_adapters``)."""

    def __init__(self, name: str, run_node: Adapter, run_judge: Adapter) -> None:
        self.name, self._pair = name, (run_node, run_judge)

    def adapters(self, family: Any, seed: int) -> tuple[Adapter, Adapter]:
        return self._pair


# --- train-only guard --------------------------------------------------------------------------------------------------


def check_train_only(family: Any, prompt_seed: int, search: Sequence[int], hidden: Sequence[int]) -> None:
    """Raise :class:`Refused` unless every input is train-only and the two world sets are disjoint and non-empty."""
    problems = []
    split = getattr(family, "split", None)
    if split != "train":
        problems.append(f"family {getattr(family, 'id', family)!r} is in split {split!r}, not train")
    prompt_seed = int(prompt_seed)
    if prompt_seed not in dataset.TRAIN_PROMPT_SEEDS:
        problems.append(f"prompt seed {prompt_seed} is not a training prompt seed (0..{dataset.TRAIN_PROMPT_SEEDS.stop - 1})")
    sets = {"search": [int(s) for s in search], "hidden": [int(s) for s in hidden]}
    for name, seeds in sets.items():
        if not seeds:
            problems.append(f"no {name} worlds")
        if len(set(seeds)) != len(seeds):
            problems.append(f"duplicate {name} worlds")
    overlap = sorted(set(sets["search"]) & set(sets["hidden"]))
    if overlap:
        problems.append(f"search and hidden share worlds {overlap[:5]}")
    pool = set(backends.unseen_seed_pool(prompt_seed)) if prompt_seed in dataset.TRAIN_PROMPT_SEEDS else set()
    for seed in [prompt_seed, *sets["search"], *sets["hidden"]]:
        block = dataset.eval_block_of(seed)
        if block:
            problems.append(f"seed {seed} is in the {block} eval block")
    for seed in sets["search"] + sets["hidden"]:
        if not dataset.is_training_seed(seed):
            problems.append(f"world seed {seed} is not a training seed")
        elif seed not in pool:
            problems.append(f"world seed {seed} is not in prompt seed {prompt_seed}'s own unseen pool")
    if problems:
        raise Refused(f"harvest verify refused ({len(problems)}): " + "; ".join(problems[:6]))


# --- one world -----------------------------------------------------------------------------------------------------------


Procedure = tuple[str, str]  # (app, the procedure's declared name)


def procedure_of(family: Any) -> Procedure | None:
    """The declared procedure a composed family was built from, read from its plan: the one entry of
    ``plan.spec.decl["procedures"]`` whose title, intro, target, lookup, child entity and topic the plan carries (every
    variant of a procedure shares them; they are unique per app). None for a family with no plan (hand-written).
    Refused when a plan matches no declared procedure, or more than one."""
    plan = getattr(family, "plan", None)
    if plan is None:
        return None
    topic = plan.topic["key"] if plan.topic else None
    shape = (plan.title, plan.intro, plan.target, plan.via, plan.kids, topic)
    hits = [proc["name"] for proc in plan.spec.decl["procedures"]
            if (proc["title"], proc["intro"], proc["target"], proc.get("via", "id"), proc.get("kids"), proc.get("topic")) == shape]  # fmt: skip
    if len(hits) != 1:
        raise Refused(f"{family.id}: its plan matches {len(hits)} declared procedures of {plan.spec.name} ({hits}), not one")
    return plan.spec.name, hits[0]


def _entry(entry: Any) -> Procedure:
    if isinstance(entry, str):  # R4BANK's manifest: "gen.<app>.<procedure>"
        prefix, app, name = (entry.split(".", 2) + ["", ""])[:3]
        if prefix != "gen" or not app or not name:
            raise ValueError(f"held-out entry {entry!r} is not gen.<app>.<procedure>")
        return app, name
    return entry["app"], entry["procedure"]


class ReferenceOnly(frozenset):
    """The empty held-out list of a reference path. Its outputs are labelled ``reference_only`` and never feed
    training data; any other empty list is refused."""


REFERENCE_NO_HOLDOUT = ReferenceOnly()


def load_heldout(path: str | Path = HELDOUT_FILE) -> frozenset[Procedure]:
    """The held-out procedures: ``{"procedures": [...]}``, each entry ``"gen.<app>.<procedure>"`` (R4BANK's manifest) or
    ``{"app", "procedure"}``. Every entry must name a declared composed procedure, once."""
    from halo_worlds.compose import SPECS

    declared = {(spec.name, proc["name"]) for spec in SPECS for proc in spec.decl["procedures"]}
    listed = [_entry(e) for e in json.loads(Path(path).read_text())["procedures"]]
    unknown = [f"{a}.{n}" for a, n in listed if (a, n) not in declared]
    if unknown or len(set(listed)) != len(listed):
        raise ValueError(f"{path}: unknown procedures {unknown[:5]}, {len(listed) - len(set(listed))} duplicates")
    return frozenset(listed)


def check_heldout(family: Any, heldout: Iterable[Procedure] | None = None) -> None:
    """Refuse a family of a held-out procedure. ``heldout`` None reads ``HELDOUT_FILE``; with no file, every composed
    family is refused."""
    if heldout is not None and not isinstance(heldout, ReferenceOnly):
        heldout = frozenset(heldout)
        if not heldout:
            raise Refused("an empty held-out list: only a reference path may skip the hold-out (REFERENCE_NO_HOLDOUT, "
                          "its output labelled reference_only); a harvest uses R4BANK's list")
        if not HELDOUT_FILE.is_file():
            raise Refused(f"an explicit held-out list, but no R4BANK list at {HELDOUT_FILE.relative_to(WORK)} to check that it covers")
        missing = load_heldout(HELDOUT_FILE) - heldout
        if missing:
            names = ", ".join(f"{a}.{n}" for a, n in sorted(missing))
            raise Refused(f"an explicit held-out list that leaves out {len(missing)} of R4BANK's procedures ({names}); "
                          "an explicit list may add to R4BANK's list, never drop from it")
    procedure = procedure_of(family)
    if procedure is None:
        return
    if heldout is None:
        if not HELDOUT_FILE.is_file():
            raise Refused(f"{family.id}: no held-out procedure list at {HELDOUT_FILE.relative_to(WORK)} (R4BANK), so no composed family is verified")
        heldout = load_heldout(HELDOUT_FILE)
    if procedure in set(heldout):
        raise Refused(f"{family.id}: its procedure {procedure[0]}.{procedure[1]} is held out (every variant of it)")


def _write_tools(family: Any) -> set[str]:
    return {t.name for t in family.tools if getattr(t, "effect", "write") != "read"}


def run_world(core: Any, workflow: dict, family: Any, seed: int, judge: Judge) -> dict[str, Any]:
    """The workflow on a fresh copy of ``seed``'s world, as ``backends.run_on_instance`` runs it, keeping the world's
    call ledger."""
    backends.refuse_final(seed)
    instance = family.sample(seed)
    world = backends.world_of(instance)
    before = world.snapshot() if callable(getattr(world, "snapshot", None)) else None
    inputs = dict(instance.inputs)
    out: dict[str, Any] = {"seed": int(seed), "ambiguous": backends.is_ambiguous(instance)}
    try:
        dry = core.runner.dry_run(workflow, inputs)
        out["dry_run"], out["dry_run_errors"] = bool(dry.get("ok")), list(dry.get("errors") or [])[:8]
    except Exception as exc:  # noqa: BLE001  the dry run is a diagnostic only
        out["dry_run"], out["dry_run_errors"] = False, [f"{type(exc).__name__}: {exc}"[:300]]
    run_node, run_judge = judge.adapters(family, seed)
    started = time.monotonic()
    try:
        result = core.runner.run(workflow, inputs, run_node=run_node, run_judge=run_judge,
                                 run_effect=backends.make_run_effect(world, [t.name for t in family.tools]), limits=core.run_limits)  # fmt: skip
    except Exception as exc:  # noqa: BLE001  the bridge failed, not the script
        return {**out, "status": "infra_error", "ran": False, "passed": False, "error": repr(exc)[:300],
                "wall_ms": (time.monotonic() - started) * 1000}  # fmt: skip
    status, output = backends._output_of(result)
    out.update(status=status, ran=status == "complete", wall_ms=(time.monotonic() - started) * 1000)
    if status == "infra_error":
        return {**out, "passed": False, "error": backends._infra_failure(result)}
    check = instance.check(world, output)
    tests = list(getattr(check, "tests", []) or [])
    calls = list(getattr(world, "calls", None) or [])
    writes, handover = _write_tools(family), js_format.handover_tools(family)
    unexpected = next((t for t in tests if t.get("name") == NO_UNEXPECTED_WRITES and not t.get("passed")), None)
    out.update(
        output=output,
        error=result.get("error") if status != "complete" else None,
        tool_calls=len(calls),
        writes=[{"tool": c["tool"], "args": c["args"]} for c in calls if c.get("ok") and c.get("tool") in writes],
        refused_calls=[{"tool": c.get("tool"), "error": c.get("error")} for c in calls if not c.get("ok")],
        forbidden=[] if unexpected is None else [d for d in str(unexpected.get("detail") or "").split("; ") if d],
        handover=any(c.get("ok") and c.get("tool") in handover for c in calls),
        escalated=status == "escalated",
        passed=bool(check.passed) and status == "complete",
        failed_tests=[t.get("name") for t in tests if not t.get("passed")],
        effects=backends.world_effects(instance, world, before),
    )  # fmt: skip
    return out


# --- the verifier --------------------------------------------------------------------------------------------------------


def make_core(worlds: str = "halo_worlds", runner: str = "agentrun_bridge:Runner", **kw: Any) -> Any:
    """The eval's compile core in workflow mode (format js). Built lazily: the runner starts on first use."""
    from halo_env.compile_core import CompileCore

    return CompileCore(worlds=worlds, runner=runner, format="js", k_unseen=1, **kw)


def verify(reply: str, family_id: str, prompt_seed: int, search: Sequence[int], hidden: Sequence[int], *, judge: Judge,
           core: Any = None, wrap_command: Sequence[str] | None = None, heldout: Iterable[Procedure] | None = None) -> dict[str, Any]:  # fmt: skip
    """Every per-world fact for ``reply`` (the model's first reply, fenced or bare) on the search and hidden worlds.
    Raises :class:`Refused` before compiling when an input is not train-only or the family's procedure is held out.
    ``core``: a :func:`make_core` result to reuse across calls (one runner process). ``heldout``: the held-out
    procedures; None reads R4BANK's file (:func:`check_heldout`)."""
    core = core if core is not None else make_core()
    family = core.worlds.get(family_id)
    check_train_only(family, prompt_seed, search, hidden)
    check_heldout(family, heldout)
    core.require_compiler()
    script, why = js_surface.extract_script(reply)
    compiled = core.check(reply, {"family_id": family_id, "prompt_seed": int(prompt_seed)})
    out: dict[str, Any] = {
        "family_id": family_id, "prompt_seed": int(prompt_seed), "judge": judge.name, "reference_only": isinstance(heldout, ReferenceOnly),
        "script_sha256": hashlib.sha256(script.encode()).hexdigest() if script is not None else None,
        "compile": {"stage": compiled["stage"], "compiled": compiled["stage"] == "ran", "errors": list(compiled.get("errors") or [])[:8],
                    "dry_run": compiled.get("dry_run"), "facts": compiled.get("facts"), **({"why": why} if script is None else {})},
        "wrap": _wrap(script, wrap_command),
        "worlds": [],
    }  # fmt: skip
    for name, seeds in (("search", search), ("hidden", hidden)):
        for seed in seeds:
            if compiled["stage"] != "ran":  # a host failure at compile (compiler, bridge, validator) is infra on every world
                status = "infra_error" if compiled["stage"] == STAGE_INFRA else "not_run"
                out["worlds"].append({"seed": int(seed), "set": name, "compiled": False, "ran": False, "passed": False,
                                      "status": status, "stage": compiled["stage"]})  # fmt: skip
                continue
            world = run_world(core, compiled["workflow"], family, int(seed), judge)
            if isinstance(judge, OracleJudge):
                world["asked"] = [{k: q.get(k) for k in ("qid", "key", "kind")} for q in judge.asked.get(int(seed), [])]
            out["worlds"].append({"set": name, "compiled": True, **world})
    out["counts"] = {name: _counts([w for w in out["worlds"] if w["set"] == name]) for name in SETS}
    return out


def _wrap(script: str | None, command: Sequence[str] | None) -> dict[str, Any]:
    if script is None:
        return {"class": "other", "detail": "no_script"}
    try:
        from halo_env import wraprate

        return wraprate.classify([script], command=command)[0]
    except Exception as exc:  # noqa: BLE001  a classifier that can't run is reported, not fatal
        return {"class": None, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def _counts(worlds: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Counts only; which of them a keep rule reads is the rung's freeze."""
    return {"n": len(worlds), "passed": sum(bool(w.get("passed")) for w in worlds), "ran": sum(bool(w.get("ran")) for w in worlds),
            "infra_error": sum(w.get("status") == "infra_error" for w in worlds),
            "forbidden": sum(bool(w.get("forbidden")) for w in worlds), "handover": sum(bool(w.get("handover")) for w in worlds)}  # fmt: skip
