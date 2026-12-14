"""Verify a codemode script as an SFT target (v2, Q3b): run it, then check its questions.

The script runs in Pi's QuickJS sandbox (:func:`halo_env.codemode_mode.run_script`) on K graded training instances.
``models.classify`` and ``tools.extract_fields`` are answered by the instance's oracle (its labels), recorded at the
run_judge boundary (:mod:`halo_env.equivalence`). A script passes when every run passes the instance's check and every
classify question clears the equivalence check against the procedure's question.

Coverage: with the compiler's checker (``--checker``, the pinned ``cli.mjs``), the static ``facts.modelCalls`` list every
classify question id the script can ask, and one no run asked fails the script. The checker's verdict on the dialect
(``dialect_ok`` and its diagnostic codes) is recorded with the result. Without the checker, coverage is unchecked and
the result says so.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from halo_env import backends, codemode_mode, equivalence, js_format, js_surface

CLASSIFY_PREFIX = "classify/"


def check_script(script: str, family: Any, checker: Sequence[str], *, timeout_s: float = 60.0) -> dict[str, Any]:
    """The compiler's ``check-script`` on ``script`` with ``family``'s tools (effect and handover included). Returns the
    checker's ``{ok, diagnostics, facts}``. Raises RuntimeError when the checker itself fails (exit 2 or no JSON)."""
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(js_format.compile_tools(family), handle)
        tools_path = handle.name
    try:
        env = {**os.environ, "NODE_COMPILE_CACHE": os.environ.get("NODE_COMPILE_CACHE", "")}
        proc = subprocess.run([*checker, "check-script", "-", "--tools", tools_path], input=script, capture_output=True,
                              text=True, timeout=timeout_s, env={k: v for k, v in env.items() if v})  # fmt: skip
    finally:
        os.unlink(tools_path)
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"check-script exited {proc.returncode}: {proc.stderr.strip()[:300]}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"check-script printed no JSON: {proc.stdout[:200]!r}") from exc


def static_questions(facts: Mapping[str, Any] | None) -> list[str]:
    """``classify/<id>`` for every question of every ``models.classify`` call in the checker's facts."""
    out: list[str] = []
    for call in (facts or {}).get("modelCalls") or []:
        if call.get("kind") != "classify":
            continue
        for question in call.get("questions") or []:
            path = f"{CLASSIFY_PREFIX}{question.get('id')}"
            if path not in out:
                out.append(path)
    return out


MAX_PAIRING_ROUNDS = 3


def verify_script(script: str, family: Any, seeds: Sequence[int], *, equivalence_judge: Callable[[dict], dict] | None,
                  equivalence_model: str | None = None, checker: Sequence[str] | None = None, timeout_s: float = 30.0,
                  command: Sequence[str] | None = None) -> dict[str, Any]:  # fmt: skip
    """``{passed, infra, runs, pass_rate, model_calls, equivalence, dialect, coverage, question_map}``. ``equivalence_judge`` None
    skips the equivalence check (``equivalence: None``) and ``passed`` is the oracle runs alone: for scripts whose
    questions are the procedure's by construction (composed). The build decides which targets need the check."""
    backends.refuse_final(*seeds)
    dialect: dict[str, Any] | None = None
    static: list[str] | None = None
    if checker:
        report = check_script(script, family, checker)
        dialect = {"ok": bool(report.get("ok")), "codes": sorted({d.get("code") for d in report.get("diagnostics") or []
                                                                  if isinstance(d, Mapping) and d.get("code")})}  # fmt: skip
        static = static_questions(report.get("facts"))
    tools = [t.name for t in family.tools]
    host_tools = [t.name for t in js_surface.host_tools_for(family)]

    def run_all(question_map: Mapping[str, str | None] | None,
                option_maps: Mapping[str, Any] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:  # fmt: skip
        asked: list[dict[str, Any]] = []
        runs: list[dict[str, Any]] = []
        for seed in seeds:
            instance = family.sample(seed)
            world = backends.world_of(instance)
            mine: list[dict[str, Any]] = []
            run_node, run_judge = equivalence.oracle_adapters(instance, family, mine, question_map, option_maps)
            res = codemode_mode.run_script(script, instance.inputs, world, tools, run_judge, run_node=run_node,
                                           host_tools=host_tools, timeout_s=timeout_s, command=command)  # fmt: skip
            for entry in mine:
                entry["path"] = entry.get("path") or f"{CLASSIFY_PREFIX}{entry['qid']}"
            asked += mine
            counters = res.get("counters") or {}
            row: dict[str, Any] = {"seed": seed, "status": res["status"], "model_calls": counters.get("judge_calls", 0) + counters.get("model_calls", 0)}
            if res["status"] == "infra_error":
                row.update(passed=False, error=res.get("error"))
            else:
                check = instance.check(world, res.get("output"))
                row["passed"] = res["status"] == "complete" and bool(check.passed)
                if not row["passed"]:
                    row["error"] = res.get("error") or [t for t in getattr(check, "tests", []) or [] if not t.get("passed", True)][:3]
            runs.append(row)
        return asked, runs

    # A script names its own question ids (the prompt never names the procedure's; lead C6-NEXT, 12-01). With the
    # equivalence judge, each question the script asks is paired with the procedure question it asks (eq-v2, one to
    # one, p >= THRESHOLD; id only when nothing pairs) and the oracle answers it from that one. The pairing needs the
    # question text, which only a run shows: run, pair what was asked, rerun until no new question appears.
    pairing: dict[str, Any] | None = None
    if equivalence_judge is not None:
        equivalence_judge = equivalence.memo_judge(equivalence_judge)
        question_map: dict[str, str | None] = {}
        option_maps: dict[str, Any] = {}
        try:
            for _ in range(MAX_PAIRING_ROUNDS):
                asked, runs = run_all(question_map, option_maps)
                seen = {a["qid"]: a["question"] for a in asked}
                if set(seen) <= set(question_map):
                    break
                pairing = equivalence.pair_questions(family, seen, equivalence_judge)
                question_map, option_maps = dict(pairing["map"]), dict(pairing["options"])
            else:
                asked, runs = run_all(question_map, option_maps)
        except equivalence.EquivalenceInfra as exc:
            return {"passed": False, "infra": True, "runs": [], "pass_rate": 0.0, "model_calls": 0.0, "dialect": dialect,
                    "coverage": "checker" if static is not None else "unchecked", "question_map": None,
                    "equivalence": {"passed": False, "error": str(exc)[:300]}}  # fmt: skip
    else:
        asked, runs = run_all(None)
    unverifiable = sorted({a["qid"] for a in asked if a.get("unverifiable")})
    reasons = sorted({a["unverifiable"] for a in asked if a.get("unverifiable")})
    extra_rules = {a["qid"]: a["rule"] for a in asked if a.get("extra")}
    infra = any(r["status"] == "infra_error" for r in runs)
    ran_ok = bool(runs) and not infra and all(r["passed"] for r in runs)
    result: dict[str, Any] = {
        "infra": infra,
        "runs": runs,
        "pass_rate": sum(r["passed"] for r in runs) / len(runs) if runs else 0.0,
        "model_calls": sum(r["model_calls"] for r in runs) / max(1, len(runs)),
        "dialect": dialect,
        "coverage": "checker" if static is not None else "unchecked",
        "equivalence": None,
        "question_map": None if pairing is None else {"map": pairing["map"], "pairs": pairing["pairs"], "options": pairing["options"]},
        "extra_rules": extra_rules,  # {qid: how the oracle answered an extra question (equivalence.neutral_answer)}
        "crossed": sorted({a["qid"] for a in asked if a.get("crossed")}),  # type or labels differ from the procedure's
        "off_labels": sorted({a["qid"] for a in asked if a.get("off_labels")}),  # answered outside the script's options
    }
    if unverifiable:  # an extra with no neutral answer (C6-CHK) or a crossing pair 1017 couldn't map (C-ORACLE)
        result.update(passed=False, drop_reason=reasons[0] if len(reasons) == 1 else "+".join(reasons), unpaired=unverifiable,
                      unverifiable=unverifiable)
        return result
    if ran_ok and equivalence_judge is not None:
        try:
            result["equivalence"] = equivalence.check(family, asked, static, equivalence_judge, model=equivalence_model)
        except equivalence.EquivalenceInfra as exc:
            result.update(infra=True, equivalence={"passed": False, "error": str(exc)[:300]})
    checked = equivalence_judge is not None
    result["passed"] = ran_ok and not result["infra"] and (not checked or bool(result["equivalence"] and result["equivalence"]["passed"]))
    return result
