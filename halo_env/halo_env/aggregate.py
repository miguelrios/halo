"""Eval aggregation: pure functions over per-episode records, so the math is tested without a model or Halo.

An episode record::

    {"id", "family_id", "split", "mode",
     "solved": True | False | None,       # None: the generation failed (driver fault); left out of every rate
     "invalid": bool,                     # the grade carried no signal (bridge down); counted, scored as unsolved
     "policy":   {"calls", "prompt_tokens", "completion_tokens", "tokens", "wall_s"},   # the policy endpoint
     "workflow": {"llm_calls", "tokens", "wall_s"},  # emit: the compiled workflow's run on the target instance
     "compile":  {"objective", "pass_rate", "parse", "valid", "dry_run",                # emit only
                  "excl_null": {"items", "passed", "excluded"} | None} | None,
     "effects":  {"stage", "tool_calls", "changed", "state_correct", "ambiguous"},     # the target world; may be absent
     "null_passable": bool | None,        # the prompt item: expects no writes and the output schema's zero value
     "noop": bool | None,                 # the prompt item expects no writes
     "constant_passable": bool | None,    # noop, and its expected output is the family's commonest (seeds 0-19)
     "judged": bool | None}               # the family asks judgment questions of free text

A null-passable item (no expected writes, expected output the zero value: a real "nothing qualifies" world) is passed
by a script that does nothing. ``unseen pass`` counts them; ``unseen pass excl. null`` is the share of the other unseen
items that passed (pooled over items; an episode that never ran fails its items). A noop item expects no writes at
all; ``success, writes > 0`` is the success rate over the other items, since a constant script that never calls a tool
can pass a noop item. Each split also gets a ``plain`` and a ``judged`` row, so the two kinds of family never share a
number.

Cost of an episode = policy + workflow: model calls, tokens (prompt + completion) and seconds. Two cost views:

- ``per_solved``: the mean over solved episodes only (what a solved task costs when it works).
- ``amortized``: everything spent on scored episodes divided by the number solved (what a solve costs, failures paid).

Where a workflow differs from an agent loop, counted on the target instance of every scored, valid episode
(``effects``; any fact may be None when the record predates it, and such episodes count as ``unknown``):

- ``failures`` (failed episodes): the world left with wrong or partial writes, with right writes but a wrong output,
  or untouched; and caught before any tool call (emit and python: unparseable, invalid or cut off; react: no tool
  call made) against after tool calls, and after writes.
- ``ambiguous`` (items the generator made ambiguous on purpose, whose expected action is a hand-over write):
  handed over (the world as expected), wrong action (other writes), no action (untouched). Records with
  ``"slice": "ambiguous"`` (``--ambiguous_n``) count here and nowhere else.

For emit, ``run_only`` is the workflow's own cost per solved run: what each later run of a compiled workflow costs once
the compile is paid, the number that compares with ReAct paying full price every time.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

_ZERO_POLICY = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "tokens": 0, "wall_s": 0.0}
_ZERO_WORKFLOW = {"llm_calls": 0, "tokens": 0, "wall_s": 0.0}


def episode_cost(record: Mapping[str, Any]) -> dict[str, float]:
    policy = {**_ZERO_POLICY, **(record.get("policy") or {})}
    workflow = {**_ZERO_WORKFLOW, **(record.get("workflow") or {})}
    return {
        "model_calls": float(policy["calls"] + workflow["llm_calls"]),
        "tokens": float(policy["tokens"] + workflow["tokens"]),
        "latency_s": float(policy["wall_s"] + workflow["wall_s"]),
        "run_model_calls": float(workflow["llm_calls"]),
        "run_tokens": float(workflow["tokens"]),
        "run_latency_s": float(workflow["wall_s"]),
    }


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Every count, rate and cost over the main rows; column (c) over the main rows plus any slice rows (the
    ambiguous slice: extra ambiguous items drawn so (c) has enough of them, kept out of everything else)."""
    every = records
    records = [r for r in every if not r.get("slice")]
    scored = [r for r in records if r.get("solved") is not None]
    solved = [r for r in scored if r["solved"]]
    costs_solved = [episode_cost(r) for r in solved]
    costs_scored = [episode_cost(r) for r in scored]

    def per_solved(key: str) -> float | None:
        return _mean([c[key] for c in costs_solved])

    def amortized(key: str) -> float | None:
        return sum(c[key] for c in costs_scored) / len(solved) if solved else None

    out: dict[str, Any] = {
        "episodes": len(records),
        "scored": len(scored),
        "solved": len(solved),
        "generation_errors": len(records) - len(scored),
        "invalid": sum(1 for r in records if r.get("invalid")),
        "success_rate": len(solved) / len(scored) if scored else None,
        "per_solved": {
            "model_calls": per_solved("model_calls"),
            "tokens": per_solved("tokens"),
            "latency_s": per_solved("latency_s"),
        },
        "amortized": {
            "model_calls": amortized("model_calls"),
            "tokens": amortized("tokens"),
            "latency_s": amortized("latency_s"),
        },
    }
    failed = [r for r in scored if not r["solved"] and not r.get("invalid")]
    out["failures"] = failure_modes(failed) if any(_effects(r) for r in scored) else None  # None: an older file
    out["ambiguous"] = ambiguous_outcomes([r for r in every if r.get("solved") is not None and not r.get("invalid")])
    if len(every) > len(records):
        out["slice_episodes"] = len(every) - len(records)
    compiled = [r["compile"] for r in scored if r.get("compile")]
    if compiled:
        out["run_only"] = {
            "model_calls": per_solved("run_model_calls"),
            "tokens": per_solved("run_tokens"),
            "latency_s": per_solved("run_latency_s"),
        }
        out["compile"] = {
            key: _mean([float(c[key]) for c in compiled if c.get(key) is not None])
            for key in ("objective", "pass_rate", "parse", "valid", "dry_run")
        }
        excl = [c["excl_null"] for c in compiled if c.get("excl_null")]
        if excl:
            items = sum(e["items"] for e in excl)
            out["compile"]["excl_null"] = {
                "items": items,
                "passed": sum(e["passed"] for e in excl),
                "excluded": sum(e["excluded"] for e in excl),
                "episodes": len(excl),
            }
            out["compile"]["pass_rate_excl_null"] = out["compile"]["excl_null"]["passed"] / items if items else None
    turned = [r for r in scored if r.get("first_reply")]
    if turned:  # lite.compile_episode's first-reply grade and turn counts (C-EVALSPEC (d)); older files have none
        first = [r["first_reply"] for r in turned]
        out["turns"] = {
            "episodes": len(turned),
            "first_reply": {"parse": _mean([f["parse"] for f in first]), "valid": _mean([f["valid"] for f in first]),
                            "pass_rate": _mean([f["pass_rate"] for f in first if f["pass_rate"] is not None]),
                            "solve_rate": _mean([float(f["solved"]) for f in first if f["solved"] is not None])},  # fmt: skip
            "first_reply_ungraded": sum(1 for f in first if f["pass_rate"] is None),
            "completion_tokens": _mean([float((r.get("policy") or {}).get("completion_tokens") or 0) for r in turned]),
            "first_reply_completion_tokens": _mean([float(f["completion_tokens"]) for f in first if f["completion_tokens"] is not None]),
            "repair_turns": _mean([float(r.get("repair_turns") or 0) for r in turned]),
            "repair_turns_total": sum(int(r.get("repair_turns") or 0) for r in turned),
            "nudges": _mean([float(r.get("nudges") or 0) for r in turned]),
        }
    for key in ("null_passable", "noop", "constant_passable"):
        if any(r.get(key) is not None for r in scored):
            out[f"{key}_items"] = sum(1 for r in scored if r.get(key))
    writes = [r for r in scored if r.get("noop") is False]
    if any(r.get("noop") is not None for r in scored):
        out["success_rate_writes"] = sum(1 for r in writes if r["solved"]) / len(writes) if writes else None
    return out


def _effects(record: Mapping[str, Any]) -> Mapping[str, Any]:
    return record.get("effects") or {}


def failure_modes(failed: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Columns (a) and (b) over failed episodes."""
    eff = [_effects(r) for r in failed]
    writes = [e for e in eff if e.get("changed") is not None]
    calls = [e for e in eff if e.get("tool_calls") is not None]
    before = [e for e in calls if e["tool_calls"] == 0]
    stages: dict[str, int] = defaultdict(int)
    for e in before:
        stages[str(e.get("stage"))] += 1
    return {
        "failed": len(failed),
        "wrong_writes": sum(1 for e in writes if e["changed"] and e.get("state_correct") is False),
        "right_writes_wrong_output": sum(1 for e in writes if e["changed"] and e.get("state_correct") is True),
        "writes_unchecked": sum(1 for e in writes if e["changed"] and e.get("state_correct") is None),
        "no_writes": sum(1 for e in writes if not e["changed"]),
        "writes_unknown": len(failed) - len(writes),
        "before_tool_call": len(before),
        "before_tool_call_by_stage": dict(sorted(stages.items())),
        "after_tool_call": len(calls) - len(before),
        "after_writes": sum(1 for e in calls if e["tool_calls"] > 0 and e.get("changed")),
        "tool_calls_unknown": len(failed) - len(calls),
    }


def ambiguous_outcomes(records: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Column (c) over scored episodes on ambiguous items; None when no record says whether its item is ambiguous."""
    if not any(_effects(r).get("ambiguous") is not None for r in records):
        return None
    items = [r for r in records if _effects(r).get("ambiguous")]
    eff = [_effects(r) for r in items]
    return {
        "items": len(items),
        "solved": sum(1 for r in items if r["solved"]),
        "handed_over": sum(1 for e in eff if e.get("changed") and e.get("state_correct") is True),
        "wrong_action": sum(1 for e in eff if e.get("changed") and e.get("state_correct") is False),
        "no_action": sum(1 for e in eff if e.get("changed") is False),
        "unknown": sum(1 for e in eff if e.get("changed") is None or (e.get("changed") and e.get("state_correct") is None)),
    }


KINDS = ("plain", "judged")


def group_summaries(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """``{split: {"all": summary, "kinds": {"plain"|"judged": summary}, "families": {family_id: summary}}}``.
    ``kinds`` holds the kinds the records say they are (``judged``); records that don't say are in ``all`` only."""
    by_split: dict[str, list] = defaultdict(list)
    by_family: dict[tuple[str, str], list] = defaultdict(list)
    for r in records:
        by_split[r.get("split") or "?"].append(r)
        by_family[(r.get("split") or "?", r["family_id"])].append(r)
    out = {}
    for split, rows in sorted(by_split.items()):
        kinds = {kind: [r for r in rows if r.get("judged") is not None and bool(r["judged"]) == (kind == "judged")] for kind in KINDS}
        out[split] = {
            "all": summarize(rows),
            "kinds": {kind: summarize(kr) for kind, kr in kinds.items() if kr},
            "families": {fam: summarize(by_family[(s, fam)]) for (s, fam) in sorted(by_family) if s == split},
        }
    return out


def _rows(block: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    return ([("**all**", block["all"])] + [(f"**{kind}**", s) for kind, s in (block.get("kinds") or {}).items()]
            + list(block["families"].items()))  # fmt: skip


def _fmt(value: float | None, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def _writes(s: Mapping[str, Any]) -> str:
    """The success rate over items that expect a write, with the count of noop items left out."""
    if "noop_items" not in s:
        return "-"
    return f"{_pct(s.get('success_rate_writes'))} ({s['noop_items']} noop)"


def _excl_null(comp: Mapping[str, Any]) -> str:
    """The pass rate over the unseen items a do-nothing script fails, with the null-passable items left out."""
    e = comp.get("excl_null")
    if not e:
        return "-"
    return f"{_pct(comp.get('pass_rate_excl_null'))} ({e['excluded']} null)"


def markdown_table(groups: Mapping[str, Any], *, title: str, judge_adapter: str | None = None) -> str:
    lines = [
        f"## {title}",
        "",
        "| split | family | scored | success | success, writes > 0 | gen. errors | invalid | calls / solved | tokens / solved | s / solved "
        "| calls amortized | tokens amortized | run-only calls | run-only tokens | unseen pass | unseen pass excl. null |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, block in groups.items():
        for name, s in _rows(block):
            run_only = s.get("run_only") or {}
            comp = s.get("compile") or {}
            lines.append(
                "| "
                + " | ".join(
                    [
                        split,
                        name,
                        str(s["scored"]),
                        _pct(s["success_rate"]),
                        _writes(s),
                        str(s["generation_errors"]),
                        str(s["invalid"]),
                        _fmt(s["per_solved"]["model_calls"]),
                        _fmt(s["per_solved"]["tokens"], 0),
                        _fmt(s["per_solved"]["latency_s"], 2),
                        _fmt(s["amortized"]["model_calls"]),
                        _fmt(s["amortized"]["tokens"], 0),
                        _fmt(run_only.get("model_calls")),
                        _fmt(run_only.get("tokens"), 0),
                        _pct(comp.get("pass_rate")),
                        _excl_null(comp),
                    ]
                )
                + " |"
            )
    lines += _failure_table(groups, judge_adapter)
    return "\n".join(lines) + "\n"


UNCALIBRATED_NOTE = (
    " The judge here is text-match (uncalibrated, confidence always 1.0), so a confidence gate never fires: (c) "
    "measures the gate convention together with the model."
)


SLICE_NOTE = (
    " (c) also counts the ambiguous slice (extra ambiguous items per judged family, `--ambiguous_n`), which no other "
    "column or rate includes."
)


def _of(part: int, whole: int) -> str:
    return f"{part} ({100 * part / whole:.0f}%)" if whole else str(part)


def _failure_table(groups: Mapping[str, Any], judge_adapter: str | None = None) -> list[str]:
    """Columns (a), (b) and (c); empty when no summary has them."""
    if not any(block["all"].get("failures") or block["all"].get("ambiguous") for block in groups.values()):
        return []
    lines = [
        "",
        "Failed episodes, on the target world: (a) what they left in the world, (b) when they were caught (before any "
        "tool call: unparseable, invalid or cut off; react: no tool call). (c) Ambiguous items, whose expected action "
        "is a hand-over." + (SLICE_NOTE if any(block["all"].get("slice_episodes") for block in groups.values()) else "")
        + (UNCALIBRATED_NOTE if judge_adapter == "text-match" else ""),
        "",
        "| split | family | failed | wrong/partial writes | right writes, wrong output | no writes "
        "| before any tool call | after tool calls | after writes | ambiguous | handed over | wrong action | no action |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, block in groups.items():
        for name, s in _rows(block):
            f, a = s.get("failures") or {}, s.get("ambiguous") or {}
            n = f.get("failed", 0)
            cells = [_of(f[k], n) if k in f else "-" for k in
                     ("wrong_writes", "right_writes_wrong_output", "no_writes", "before_tool_call", "after_tool_call", "after_writes")]  # fmt: skip
            m = a.get("items", 0)
            amb = [str(m) if a else "-"] + [_of(a[k], m) if a else "-" for k in ("handed_over", "wrong_action", "no_action")]
            lines.append("| " + " | ".join([split, name, str(n) if f else "-", *cells, *amb]) + " |")
    return lines
