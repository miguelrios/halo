"""Question equivalence for verified SFT targets (v2).

The oracle judge answers a candidate's typed question by its id: the id names a ``family.questions`` key (or the
family has one question), and the oracle returns that key's ground truth whatever the candidate actually asked. So
an oracle-judge pass shows the plumbing is right, not that the question is. This module closes that gap:

1. :func:`oracle_adapters` answers judge requests (and ``extract`` / ``extract_fields`` requests) from one instance's
   labels, and records each judge request as the interpreter or the codemode host sent it.
2. :func:`judging_nodes` lists the nodes that ask a question (judge, pick, and routes without ``valuePath``), from
   ``Runner.inspect`` and the workflow, so a node no seed reached is reported, not skipped.
3. :func:`check` asks a judge model one bool question per distinct pair: question A, as the candidate asked it
   (instructions plus criteria or options), and question B, the procedure's question for the same key. A pair clears
   at a yes-probability of at least :data:`THRESHOLD`. A judge without logprobs (text match) answers 1.0 or 0.0.

A judge endpoint failure raises :class:`EquivalenceInfra`: the host failed, so the target is neither passed nor
dropped as not equivalent, and the verdict is not cached.
"""

from __future__ import annotations

import copy
import json
import re
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

# Bump on any change to the question below or to how A and B are rendered: cached verdicts carry it.
# eq-v2 (lead 12-01): one added option for a text that does not settle the question ("unclear" or close to it) is
# not a difference, because the js-v2 prompt asks scripts to add one. Any other extra, missing or renamed option is.
WORDING_VERSION = "eq-v2"
THRESHOLD = 0.5
QUESTION_ID = "same_question"
INSTRUCTIONS = "Does question A ask for the same fact as question B, with the same answer options?"
CRITERIA = {
    "true": "A and B ask for the same fact about the same text, and their answer options mean the same things "
    "(wording, order and option names may differ). One difference is allowed: A may add a single option for a text "
    "that does not settle the question, labelled \"unclear\" or something that means the same.",
    "false": "A asks for a different fact or about a different text, or its answer options differ in any other way: an "
    "added option that is a real answer rather than \"the text does not settle it\", a missing option, or an option "
    "that means something else.",
}
JUDGING_KINDS = ("judge", "pick", "route")
UNSURE_SPLIT = 0.47  # a text labeled unsure: a calibrated judge torn between two options (as worlds/gold/harness.py)


class EquivalenceInfra(RuntimeError):
    """The equivalence judge could not be reached or gave no usable answer."""


# --- the procedure's questions ---------------------------------------------------------------------------------------


def procedure_key(family: Any, qid: str) -> str | None:
    """The ``family.questions`` key a question id is answered from: the id itself, else the family's only question
    (a route asks its one question under its own id). None when neither holds. The oracle and the equivalence check
    both use this, so the B recorded for a question is the one the oracle answered."""
    known = getattr(family, "questions", None) or {}
    if qid in known:
        return qid
    if len(known) == 1:
        return next(iter(known))
    return None


def _flat(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return "\n".join(_flat(v) for v in value.values())
    if isinstance(value, list):
        return "\n".join(_flat(v) for v in value)
    return json.dumps(value, ensure_ascii=False, default=str)


def _label(instance: Any, family: Any, key: str, seen: str) -> Mapping[str, Any]:
    question = family.questions[key]["question"]
    rows = [r for r in instance.labels if r["question"] == question]
    if len(rows) > 1:  # several texts carry this question: take the one the node was shown
        rows = [r for r in rows if r["text"] in seen] or rows
    if not rows:
        raise KeyError(f"{family.id} seed {getattr(instance, 'seed', '?')}: no label for {key!r}")
    return rows[0]


# --- oracle adapters that record what was asked ----------------------------------------------------------------------


def oracle_adapters(instance: Any, family: Any, asked: list[dict[str, Any]],
                    question_map: Mapping[str, str | None] | None = None,
                    option_maps: Mapping[str, Mapping[str, Any] | None] | None = None) -> tuple[Callable[[dict], Any], Callable[[dict], dict]]:  # fmt: skip
    """``(run_node, run_judge)`` answering from ``instance``'s labels. Every judge question is appended to ``asked``
    as ``{path, kind, label, qid, key, question, extra}`` (``question`` as sent).

    Without ``question_map`` a question is answered by its id (:func:`procedure_key`), and an id with no procedure key
    is a workflow fault: the judge raises and the run fails. With ``question_map`` (``{qid: key or None}``, from
    :func:`pair_questions`) a question is answered from the key it was paired with; a question the map leaves out or
    maps to None is an extra question the procedure does not ask, answered neutrally (:func:`neutral_answer`) and recorded with ``extra: True`` and the ``rule`` used. An extra
    with no neutral answer is recorded with ``unverifiable: "unpaired-question"`` and the verifier drops the script.

    A paired question whose type or labels cross the procedure's (:func:`crosses`) is answered in its own type and
    labels through ``option_maps[qid]`` (from :func:`pair_questions`, 1017's typed answers); with no usable map it is
    recorded with ``unverifiable: "unmapped-options"``. Entries record ``crossed: True`` for such a pair, and ``off_labels`` when an
    answer falls outside the script's options (the id path has no map)."""
    from halo_worlds import UNSURE

    def run_judge(request: dict) -> dict:
        answers: dict[str, Any] = {}
        seen = _flat(request.get("state"))
        for qid, question in (request.get("questions") or {}).items():
            key = procedure_key(family, qid) if question_map is None else question_map.get(qid)
            extra = question_map is not None and key is None
            asked.append({"path": request.get("executionPath"), "kind": request.get("kind"), "label": request.get("label"),
                          "qid": qid, "key": key, "question": copy.deepcopy(dict(question)), **({"extra": True} if extra else {})})  # fmt: skip
            if extra:
                rule, neutral = neutral_answer(question)
                asked[-1]["rule"] = rule
                if neutral is None:  # the run goes on (any answer will do), the verifier drops the script
                    asked[-1]["unverifiable"] = UNPAIRED
                    if question.get("type") == "score":
                        neutral = {"type": "score", "score": 0, "confidence": 0.0}
                    else:
                        options = list(question.get("criteria") or [])
                        neutral = {"type": "choice", "choice": options[0] if options else None, "confidence": 0.0,
                                   "probabilities": {o: 1 / len(options) for o in options}}  # fmt: skip
                answers[qid] = neutral
                continue
            if key is None:
                raise KeyError(f"question {qid!r} names no question of {family.id} ({sorted(family.questions)})")
            row = _label(instance, family, key, seen)
            truth = row["answer"]
            spec = family.questions[key]
            crossed = crosses(question, spec)
            if crossed:
                asked[-1]["crossed"] = True
            if crossed and option_maps is not None:
                option_map = option_maps.get(qid)
                if option_map is None:  # 1017 could not map every option: the run goes on, the verifier drops it
                    asked[-1]["unverifiable"] = UNMAPPED_OPTIONS
                    rule, neutral = neutral_answer(question)
                    if neutral is None:
                        opts = list(question.get("criteria") or []) if question.get("type") == "choice" else []
                        neutral = {"type": "score", "score": 0, "confidence": 0.0} if not opts else \
                            {"type": "choice", "choice": opts[0], "confidence": 0.0, "probabilities": {o: 1 / len(opts) for o in opts}}
                    answers[qid] = neutral
                else:
                    answers[qid] = mapped_answer(option_map, truth, spec, question, UNSURE)
                continue
            answers[qid] = _id_answer(question, spec, truth, row, UNSURE)
            if _off_labels(answers[qid], question):
                asked[-1]["off_labels"] = True
        return {"answers": answers, "model": "oracle", "calibrated": True}

    def run_node(request: dict) -> dict:
        props = (request.get("schema") or {}).get("properties") or {}
        seen = _flat(request.get("user"))
        out = {}
        for name in props:
            truth = _label(instance, family, name, seen)["answer"]
            if truth == UNSURE:
                raise ValueError(f"{family.id}: an extract cannot say that {name!r} is unclear; ask it as a typed question")
            out[name] = truth
        return out

    return run_node, run_judge


LABELED = {True: "yes", False: "no", "unsure": "unclear"}
BOOL_TYPES = ("noul", "bool")
UNSURE_OPTION = "unclear"


UNPAIRED = "unpaired-question"
UNMAPPED_OPTIONS = "unmapped-options"
MAP_UNSURE = "text_does_not_settle"  # an option meaning the text does not settle question B
MAP_NONE = "no_match"  # an option with no counterpart in question B


def procedure_values(spec: Mapping[str, Any]) -> list[str]:
    """Question B's answers as labels: yes / no for a boolean, its options for a choice."""
    if spec.get("type") == "boolean":
        return ["yes", "no"]
    return [str(o) for o in spec.get("options") or []]


def crosses(question: Mapping[str, Any], spec: Mapping[str, Any]) -> bool:
    """Whether a script question's answer type or labels differ from the procedure question it asks, so the oracle
    can't answer it with the procedure's labels: a choice over a boolean, a yes/no over a choice, a choice whose
    options (an added "unclear" aside) aren't the procedure's (lead C-ORACLE, 12-02)."""
    kind = question.get("type")
    if kind in BOOL_TYPES:
        return spec.get("type") != "boolean"
    if kind == "choice":
        criteria = question.get("criteria")
        options = set(criteria or []) if not isinstance(criteria, str) else set()
        return spec.get("type") != "choice" or options - {UNSURE_OPTION} != set(procedure_values(spec))
    return True  # a score: no procedure question is a score


def mapping_questions(question: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The typed questions, asked in the same 1017 call as the eq question, that map a crossing pair's answers: for a
    choice, which answer to B each of A's options means; for a yes/no A, what A's answer is for each answer to B. A
    score gets none (it can't be mapped)."""
    values = procedure_values(spec)
    if question.get("type") in BOOL_TYPES:
        return {f"maps_{i}": {"type": "choice", "instructions": f'If the answer to question B is "{v}", what is the answer to question A?',
                              "criteria": {"yes": "Question A's answer is yes.", "no": "Question A's answer is no.",
                                           MAP_NONE: "Question A has no answer that follows from it."}}  # fmt: skip
                for i, v in enumerate(values)}
    if question.get("type") != "choice" or not values:
        return {}
    criteria = {v: f'Question B\'s answer "{v}".' for v in values}
    criteria[MAP_UNSURE] = "The text does not settle question B."
    criteria[MAP_NONE] = "No answer to question B means the same."
    return {f"maps_{i}": {"type": "choice", "instructions": f'Question A\'s answer "{o}" means which answer to question B?',
                          "criteria": dict(criteria)}  # fmt: skip
            for i, o in enumerate(question.get("criteria") or [])}


def read_option_map(question: Mapping[str, Any], spec: Mapping[str, Any], answers: Mapping[str, Any]) -> dict[str, Any] | None:
    """The answer map from the mapping questions' typed answers, or None when an answer is missing, an option (or a
    procedure answer) has no counterpart, or a procedure answer is left with no option. ``{kind, to_script, unsure}``:
    ``to_script`` maps each procedure label to the script's option(s) (choice) or to yes / no (a yes/no question)."""
    values = procedure_values(spec)
    asked = mapping_questions(question, spec)
    if not asked or not values:
        return None
    picks = {mid: ((answers.get(mid) or {}).get("choice")) for mid in asked}
    if any(p is None or p == MAP_NONE for p in picks.values()):
        return None
    if question.get("type") in BOOL_TYPES:
        return {"kind": "bool", "to_script": {v: picks[f"maps_{i}"] for i, v in enumerate(values)}, "unsure": []}
    options = list(question.get("criteria") or [])
    to_script = {v: [o for i, o in enumerate(options) if picks[f"maps_{i}"] == v] for v in values}
    if any(not opts for opts in to_script.values()):
        return None
    return {"kind": "choice", "to_script": to_script, "unsure": [o for i, o in enumerate(options) if picks[f"maps_{i}"] == MAP_UNSURE]}


def _truth_label(truth: Any, spec: Mapping[str, Any]) -> str:
    return LABELED[bool(truth)] if spec.get("type") == "boolean" else str(truth)


def mapped_answer(option_map: Mapping[str, Any], truth: Any, spec: Mapping[str, Any], question: Mapping[str, Any], unsure: Any) -> dict[str, Any]:
    """The oracle's answer in the script's own type and labels, through ``option_map`` (:func:`read_option_map`)."""
    if option_map["kind"] == "bool":
        if truth == unsure:
            return {"type": "noul", "noul": 0.5}
        return {"type": "noul", "noul": 0.97 if option_map["to_script"][_truth_label(truth, spec)] == "yes" else 0.03}
    options = list(question.get("criteria") or [])
    if truth == unsure:
        if option_map["unsure"]:
            choice, sure = option_map["unsure"][0], 0.9
        else:  # torn between the options its two candidate answers map to
            torn = [o for opts in option_map["to_script"].values() for o in opts[:1]][:2]
            share = {o: (UNSURE_SPLIT if o in torn else (1 - UNSURE_SPLIT * len(torn)) / max(1, len(options) - len(torn))) for o in options}
            return {"type": "choice", "choice": torn[0], "confidence": UNSURE_SPLIT, "probabilities": share}
    else:
        choice, sure = option_map["to_script"][_truth_label(truth, spec)][0], 0.96
    rest = (1 - sure) / max(1, len(options) - 1)
    return {"type": "choice", "choice": choice, "confidence": sure, "probabilities": {o: sure if o == choice else rest for o in options}}


def _off_labels(answer: Mapping[str, Any], question: Mapping[str, Any]) -> bool:
    """An answer the script's question can't hold: a choice outside its options (the C-ORACLE fault)."""
    if question.get("type") != "choice":
        return False
    options = set(question.get("criteria") or [])
    return answer.get("choice") not in options or not set(answer.get("probabilities") or {}) <= options


def neutral_answer(question: Mapping[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """The oracle's answer to an extra question, one the procedure does not ask (lead C6-CHK2, 12-01), as
    ``(rule, answer)``: ``bool-no`` (a yes/no question: no), ``choice-unclear`` ("unclear" at 0.9 when a choice
    offers it), ``choice-no`` (a literal "no" option: a yes/no question in disguise). Every other choice and every
    score has no neutral answer: ``(UNPAIRED, None)``, and the verifier drops the script."""
    kind = question.get("type")
    if kind in BOOL_TYPES:
        return "bool-no", {"type": "noul", "noul": 0.03}
    criteria = question.get("criteria")
    options = list(criteria or []) if kind == "choice" and isinstance(criteria, Mapping | Sequence) and not isinstance(criteria, str) else []
    pick = next((o for o in (UNSURE_OPTION, "no") if o in options), None)
    if pick is None:
        return UNPAIRED, None
    rest = 0.1 / max(1, len(options) - 1)
    return f"choice-{pick}", {"type": "choice", "choice": pick, "confidence": 0.9,
                              "probabilities": {o: 0.9 if o == pick else rest for o in options}}  # fmt: skip


def _id_answer(question: Mapping[str, Any], spec: Mapping[str, Any], truth: Any, row: Mapping[str, Any], unsure: Any) -> dict[str, Any]:
    """The oracle's answer in the procedure's labels (a pair that doesn't cross, or the id path)."""
    if question.get("type") in BOOL_TYPES:
        return {"type": "noul", "noul": 0.5 if truth == unsure else 0.97 if truth else 0.03}
    options = list(question.get("criteria") or spec.get("options") or [])
    if spec.get("type") == "boolean" and question.get("type") == "choice" and set(options) <= set(LABELED.values()) \
            and {"yes", "no"} <= set(options):  # a yes / no (/ unclear) choice over a boolean question
        return _labeled_choice(truth, options, unsure)
    if "unclear" in options:  # an offered "unclear" is taken for an unsure text (the vet_scripts convention)
        choice, sure = ("unclear", 0.9) if truth == unsure else (truth, 0.96)
        rest = (1 - sure) / max(1, len(options) - 1)
        return {"type": "choice", "choice": choice, "confidence": sure, "probabilities": {o: sure if o == choice else rest for o in options}}
    if truth == unsure:
        first, second = row["between"]
        rest = max(1, len(options) - 2)
        share = {o: UNSURE_SPLIT if o in (first, second) else (1 - 2 * UNSURE_SPLIT) / rest for o in options}
        return {"type": "choice", "choice": first, "confidence": UNSURE_SPLIT, "probabilities": share}
    low = 0.04 / max(1, len(options) - 1)
    return {"type": "choice", "choice": truth, "confidence": 0.96, "probabilities": {o: 0.96 if o == truth else low for o in options}}


def _labeled_choice(truth: Any, options: Sequence[str], unsure: Any) -> dict[str, Any]:
    """The oracle's answer to a labeled choice over a boolean question (compiler/pairs/check.py's convention): the
    truth's label at 0.96, or "unclear" at 0.9 for an unsure text. Without an "unclear" option an unsure text splits
    evenly over yes and no."""
    if truth == unsure and "unclear" not in options:
        return {"type": "choice", "choice": "yes", "confidence": 0.5, "probabilities": {o: 0.5 for o in options}}
    choice = "unclear" if truth == unsure else LABELED[bool(truth)]
    sure = 0.9 if truth == unsure else 0.96
    rest = (1 - sure) / max(1, len(options) - 1)
    return {"type": "choice", "choice": choice, "confidence": sure, "probabilities": {o: sure if o == choice else rest for o in options}}


# --- which nodes ask a question --------------------------------------------------------------------------------------


def _at(document: Any, pointer: str) -> Any:
    node = document
    for part in pointer.strip("/").split("/") if pointer.strip("/") else []:
        if isinstance(node, list):
            node = node[int(part)]
        else:
            node = node[part]
    return node


def judging_nodes(runner: Any, workflow: Mapping[str, Any]) -> list[str]:
    """Execution paths of the nodes that ask a typed question: judge, pick, and a route that has no ``valuePath``
    (a valuePath route branches on a value the workflow already holds and asks nothing)."""
    report = runner.inspect(dict(workflow))
    paths = []
    for node in report.get("nodes") or []:
        if node.get("kind") not in JUDGING_KINDS or node.get("workflow") not in (None, workflow.get("name")):
            continue
        path = node.get("path") or ""
        if node["kind"] == "route":
            try:
                if "valuePath" in _at(workflow, path):
                    continue
            except (KeyError, IndexError, ValueError, TypeError):
                pass  # cannot read it back: count it, so an unread node is never silently skipped
        paths.append(path)
    return paths


_ITERATION = re.compile(r"/items/\d+(?=/|$)")


def _shape(path: str | None) -> str:
    """A run's execution path without its map iterations (``/root/steps/0/items/3/body`` is the node
    ``/root/steps/0/body``), so a node inside a map matches its static path."""
    return _ITERATION.sub("", path or "")


def unreached(static_paths: Iterable[str], asked: Iterable[Mapping[str, Any]]) -> list[str]:
    """The judging nodes no recorded request came from."""
    hit = {a.get("path") for a in asked} | {_shape(a.get("path")) for a in asked}
    return [p for p in static_paths if p not in hit and _shape(p) not in hit]


# --- rendering A and B -----------------------------------------------------------------------------------------------


def render_asked(question: Mapping[str, Any]) -> str:
    """Question A as the candidate asked it: its type, instructions, and criteria or options."""
    kind = question.get("type")
    lines = [str(question.get("instructions") or question.get("question") or "").strip()]
    criteria = question.get("criteria")
    if kind == "noul":
        lines.append("Answer: yes or no.")
        if isinstance(criteria, Mapping):
            lines += [f"Yes means: {criteria['true']}"] if criteria.get("true") else []
            lines += [f"No means: {criteria['false']}"] if criteria.get("false") else []
    elif kind == "choice" and isinstance(criteria, Mapping):
        lines.append("Answer: one of")
        lines += [f"- {o}" + (f": {d}" if d else "") for o, d in criteria.items()]
    elif kind == "score" and isinstance(criteria, Sequence):
        lines.append("Answer: a level")
        lines += [f"{i}. {d}" for i, d in enumerate(criteria)]
    else:
        lines.append(f"Answer type: {kind}")
    return "\n".join(line for line in lines if line)


def render_procedure(question: Mapping[str, Any]) -> str:
    """Question B, the procedure's: its text, then its answer set."""
    kind = question.get("type")
    lines = [str(question.get("question") or "").strip()]
    if kind == "boolean":
        lines.append("Answer: yes or no.")
    elif question.get("options"):
        lines.append("Answer: one of")
        lines += [f"- {o}" for o in question["options"]]
    else:
        lines.append(f"Answer type: {kind}")
    return "\n".join(line for line in lines if line)


# --- the check -------------------------------------------------------------------------------------------------------


def _yes_probability(answer: Mapping[str, Any]) -> float:
    if answer.get("type") == "noul" and isinstance(answer.get("noul"), int | float):
        return float(answer["noul"])
    if isinstance(answer.get("probability"), int | float):
        return float(answer["probability"])
    raise EquivalenceInfra(f"the equivalence judge gave no yes-probability: {json.dumps(answer, default=str)[:200]}")


def _ask(run_judge: Callable[[dict], dict], text_a: str, text_b: str,
         more: Mapping[str, Mapping[str, Any]] | None = None) -> tuple[float, dict]:  # fmt: skip
    """One eq question through ``run_judge``, with ``more`` typed questions in the same call (the option mapping of a
    crossing pair): ``(yes-probability, reply)``. Raises :class:`EquivalenceInfra`."""
    request = {"state": {"question_a": text_a, "question_b": text_b},
               "questions": {QUESTION_ID: {"type": "noul", "instructions": INSTRUCTIONS, "criteria": dict(CRITERIA)},
                             **{k: dict(v) for k, v in (more or {}).items()}}}  # fmt: skip
    try:
        reply = run_judge(request)
    except EquivalenceInfra:
        raise
    except Exception as exc:  # noqa: BLE001 - any adapter failure is the host's, never a verdict
        raise EquivalenceInfra(f"equivalence judge {type(exc).__name__}: {str(exc)[:200]}") from exc
    answer = ((reply or {}).get("answers") or {}).get(QUESTION_ID)
    if not isinstance(answer, Mapping):
        raise EquivalenceInfra(f"the equivalence judge returned no answer for {QUESTION_ID}")
    return _yes_probability(answer), reply


def memo_judge(run_judge: Callable[[dict], dict]) -> Callable[[dict], dict]:
    """``run_judge`` asked once per distinct (A, B): pairing and the check ask the same pairs. The key is the
    request's ``state`` (``question_a``, ``question_b``) as sorted JSON. Thread-safe: one lock per key, so threads on
    the same (A, B) wait for one call and all get its answer (one answer per pair for every seed in a run), while
    distinct pairs are asked concurrently. A call that raises caches nothing; the next caller on that key asks."""
    cache: dict[str, dict] = {}
    locks: dict[str, threading.Lock] = {}
    guard = threading.Lock()

    def ask(request: dict) -> dict:
        key = json.dumps(request.get("state"), sort_keys=True)
        with guard:
            lock = locks.setdefault(key, threading.Lock())
        with lock:
            have = (cache.get(key) or {}).get("answers") or {}
            missing = {q: v for q, v in (request.get("questions") or {}).items() if q not in have}
            if key not in cache or missing:  # ask only what this (A, B) hasn't answered yet
                reply = run_judge({**request, "questions": missing} if key in cache else request)
                merged = dict(cache.get(key) or {}) | dict(reply or {})
                merged["answers"] = {**have, **((reply or {}).get("answers") or {})}
                cache[key] = merged
            return cache[key]

    return ask


def pair_questions(family: Any, questions: Mapping[str, Mapping[str, Any]], run_judge: Callable[[dict], dict]) -> dict[str, Any]:
    """Which procedure question each script question asks (lead C6-NEXT, 12-01: the prompt does not name the
    procedure's question ids, so a script names its own). Every (question, procedure key) pair goes through the eq
    question; pairs at p >= :data:`THRESHOLD` are matched one to one, highest first. A question left unpaired keeps
    its own id when that id is a procedure key nobody took; otherwise it maps to None (an extra question). Never the
    family's only question by position. A pair whose type or labels cross (:func:`crosses`) also asks, in the same
    call, how its answers map (:func:`mapping_questions`). ``{map: {qid: key or None}, pairs: [{qid, key, p_yes,
    crosses, options?}], options: {qid: answer map or None}}`` (``options`` only for the crossing pairs in ``map``)."""
    known = getattr(family, "questions", None) or {}
    scored = []
    for qid, question in questions.items():
        text_a = render_asked(question)
        for key, spec in known.items():
            cross = crosses(question, spec)
            p, reply = _ask(run_judge, text_a, render_procedure(spec), mapping_questions(question, spec) if cross else None)
            entry = {"qid": qid, "key": key, "p_yes": p, "crosses": cross}
            if cross:
                entry["options"] = read_option_map(question, spec, (reply or {}).get("answers") or {})
            scored.append(entry)
    mapping: dict[str, str | None] = {}
    taken: set[str] = set()
    for pair in sorted(scored, key=lambda x: (-x["p_yes"], x["qid"] != x["key"], x["qid"], x["key"])):
        if pair["p_yes"] >= THRESHOLD and pair["qid"] not in mapping and pair["key"] not in taken:
            mapping[pair["qid"]] = pair["key"]
            taken.add(pair["key"])
    for qid in questions:
        if qid not in mapping:
            mapping[qid] = qid if qid in known and qid not in taken else None
            taken |= {qid} if mapping[qid] else set()
    # A crossing pair's answer map (None: 1017 could not map every option, so the oracle can't answer it).
    options = {pair["qid"]: pair["options"] for pair in scored if pair["crosses"] and mapping.get(pair["qid"]) == pair["key"]}
    return {"map": mapping, "pairs": scored, "options": options}


def check(family: Any, asked: Sequence[Mapping[str, Any]], static_paths: Sequence[str] | None,
          run_judge: Callable[[dict], dict], *, model: str | None = None) -> dict[str, Any]:  # fmt: skip
    """Every distinct (A, B) pair in ``asked`` through ``run_judge``, plus coverage of ``static_paths`` (None for a
    script, whose questions have no static paths). ``{passed, checks, unreached, unmapped, extra, model, calibrated,
    wording}``. Raises :class:`EquivalenceInfra` when the judge fails."""
    pairs: dict[tuple[str, str], dict[str, Any]] = {}
    extra = sorted({a["qid"] for a in asked if a.get("extra")})
    unmapped = sorted({a["qid"] for a in asked if a.get("key") is None and not a.get("extra")})
    for a in asked:
        if a.get("key") is None:
            continue
        text_a, text_b = render_asked(a["question"]), render_procedure(family.questions[a["key"]])
        entry = pairs.setdefault((text_a, text_b), {"paths": [], "qid": a["qid"], "key": a["key"], "a": text_a, "b": text_b})
        if a.get("path") and _shape(a["path"]) not in entry["paths"]:
            entry["paths"].append(_shape(a["path"]))
    calibrated: set[Any] = set()
    for entry in pairs.values():
        p, reply = _ask(run_judge, entry["a"], entry["b"])
        entry.update(p_yes=p, passed=p >= THRESHOLD,
                     confidence_source=((reply.get("confidence_source") or {}).get(QUESTION_ID)))  # fmt: skip
        calibrated.add(reply.get("calibrated"))
    missing = unreached(static_paths, asked) if static_paths is not None else []
    checks = list(pairs.values())
    return {
        "passed": not missing and not unmapped and all(c["passed"] for c in checks),
        "checks": checks,
        "unreached": missing,
        "unmapped": unmapped,
        "extra": extra,  # questions the procedure does not ask, answered no / "unclear" by the oracle; not a failure
        "model": model,
        "calibrated": None if not calibrated else (calibrated.pop() if len(calibrated) == 1 else "mixed"),
        "wording": WORDING_VERSION,
        "threshold": THRESHOLD,
    }
