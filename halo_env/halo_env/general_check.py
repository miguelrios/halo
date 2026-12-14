"""A local general-capability check: instruction following, knowledge, math and tool use, against any endpoint.

    python -m halo_env.general_check run --base_url http://127.0.0.1:8000/v1 --model <served name> --out results/gc/<tag>
    python -m halo_env.general_check compare --base results/gc/base --cand results/gc/<tag> --noise results/gc/base-s456

The judges check that a fine-tuned entry keeps the base model's general capabilities. This check mirrors the four
areas with fixed samples of public benchmarks at pinned revisions, scored by rules (no judge model):

| category | source (license) | items | score |
| --- | --- | --- | --- |
| instruction_following | google/IFEval (Apache-2.0) | 100 | every instruction followed, strict (``ifeval_checks``) |
| knowledge | cais/mmlu test (MIT) | 100 | the ``Answer: X`` letter |
| math | openai/gsm8k test (MIT) | 100 | the ``Answer:`` number (else the last number) |
| tool_use | BFCL v3 simple 40, multiple 20, parallel 20, irrelevance 20 (Apache-2.0) | 100 | BFCL's AST checker |

Sampling is the served eval's (``SPECS["served"]``: temperature 0.6, top_p 0.95, max_tokens 4096, thinking off), with
seeds 1, 2 and 3: every item is asked once per seed, each request carrying its own ``seed`` (``request_seed``). A run
refuses any other sampling. ``SPECS["thinking"]`` (thinking on, 16384 tokens, seed 1) is the milestone run.

A candidate is compared with the base model item by item (``compare``, the paired rule in ``paired``): per category,
``D`` is the mean over items of (candidate pass rate - base pass rate) across the seeds, ``SE`` its standard error.
The noise band is 1.96 x the SE of the base scored against itself on seeds 4, 5 and 6 (``--noise``). A clear drop is
``D < -max(band, 1.96 SE)``; confirm one by rerunning that category with ``--seeds 4,5,6`` on the candidate and
comparing it with the base run on seeds 4, 5 and 6. Endpoint errors are left out and counted; a cut-off or
unparseable answer is a fail, with its text kept.

Each run records the serving side in ``meta.server_args`` (``SERVER_ARGS``: vLLM version, max_model_len, the sampling
defaults, the chat template sha256 and its default kwargs (thinking), the tool-call and reasoning parsers, auto tool
choice). ``run --serving`` takes them from the launcher's facts; without it only what ``/v1/models`` and ``/version``
report is recorded. ``compare`` prints NOT COMPARABLE and exits 2 when two runs recorded different values, and names
what a run didn't record.

The items live in ``general_check/items.jsonl`` (rebuilt by ``fetch``, seeded). ``fetch`` also writes every test item
of the benchmarks as ``{"id","text"}`` JSONL to ``--decontam_out`` for ``sft_build --decontam``, so no training row
repeats a benchmark item. The run path uses the standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import sys
import time
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from halo_env import ifeval_checks

ITEMS_PATH = Path(__file__).parent / "general_check" / "items.jsonl"
CATEGORIES = ("instruction_following", "knowledge", "math", "tool_use")
USER_AGENT = "halo-env-general-check"
HF = "https://huggingface.co/datasets"
BFCL_DATASET = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
REVISIONS = {  # the hub commit each source is read at
    "google/IFEval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "cais/mmlu": "c30699e8356da336a370243923dbaf21066bb9fe",
    BFCL_DATASET: "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
}
SOURCES = {
    "instruction_following": {"dataset": "google/IFEval", "license": "Apache-2.0"},
    "knowledge": {"dataset": "cais/mmlu", "license": "MIT"},
    "math": {"dataset": "openai/gsm8k", "license": "MIT"},
    "tool_use": {"dataset": "gorilla-llm/Berkeley-Function-Calling-Leaderboard", "license": "Apache-2.0"},
}
SIZES = {"ifeval": 80, "mmlu": 100, "gsm8k": 80, "bfcl_simple": 40, "bfcl_multiple": 20}  # the first 320 (16b1be5)
GROWTH = {"ifeval": 20, "gsm8k": 20, "bfcl_parallel": 20, "bfcl_irrelevance": 20}  # appended after them
LETTERS = "ABCD"

SPECS: dict[str, dict[str, Any]] = {
    # The eval card's policy request (halo_env/cards/eval-q3b), plus a seed per request.
    "served": {"request": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "chat_template_kwargs": {"enable_thinking": False}},
               "seeds": [[1, 2, 3], [4, 5, 6]]},
    # Milestones only (base, after SFT, final).
    "thinking": {"request": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 16384, "chat_template_kwargs": {"enable_thinking": True}},
                 "seeds": [[1]]},
}  # fmt: skip
SEED_RULE = "int.from_bytes(sha256(f'{item_id}#{seed}').digest()[:8], 'big') % 2**31"

MMLU_PROMPT = (
    "The following is a multiple choice question about {subject}.\n\n{question}\n\n{options}\n\n"
    "Think it through if you need to, then give your final answer on the last line as 'Answer: X', "
    "where X is one of A, B, C or D."
)
GSM8K_PROMPT = (
    "Solve this math word problem. Show your reasoning, then give the final answer on the last line as "
    "'Answer: <number>'.\n\n{question}"
)


# ---- scoring -------------------------------------------------------------------------------------------------------


def strip_reasoning(text: str | None) -> str:
    """The answer part of a completion: drops a ``<think>`` block (Qwen3 without a reasoning parser)."""
    text = text or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def mmlu_letter(text: str) -> str | None:
    found = re.findall(r"answer\s*(?:is)?\s*[:\-]?\s*\**\s*\(?([ABCD])\)?(?![A-Za-z])", text, flags=re.IGNORECASE)
    if found:
        return found[-1].upper()
    bare = re.fullmatch(r"\(?([ABCD])\)?[.)]?", text.strip(), flags=re.IGNORECASE)
    return bare.group(1).upper() if bare else None


_NUMBER = r"-?\$?\d[\d,]*(?:\.\d+)?"


def _to_number(raw: str) -> float | None:
    try:
        return float(raw.replace("$", "").replace(",", "").rstrip("."))
    except ValueError:
        return None


def gsm8k_number(text: str) -> float | None:
    marked = re.findall(r"answer\s*(?:is)?\s*[:\-]?\s*\**\s*(" + _NUMBER + ")", text, flags=re.IGNORECASE)
    if marked:
        return _to_number(marked[-1])
    boxed = re.findall(r"\\boxed\{\s*(" + _NUMBER + r")\s*\}", text)
    if boxed:
        return _to_number(boxed[-1])
    numbers = re.findall(_NUMBER, text)
    return _to_number(numbers[-1]) if numbers else None


# BFCL's AST checker for Python (bfcl_eval/eval_checker/ast_eval/ast_checker.py, bfcl-eval 2026.3.23), ported line
# for line: the same type rules (an int is taken for a float, never a float for an int), string standardization and
# no-order matching of parallel calls. A model call is decoded as BFCL's OpenAI function-calling handler does:
# ``{name: json.loads(arguments)}``.

_PY_TYPES: dict[str, type] = {"string": str, "integer": int, "float": float, "boolean": bool, "array": list, "tuple": list,
                              "dict": dict, "any": str}  # fmt: skip
_NESTED_TYPES = ("array", "tuple")


def _standardize(value: str) -> str:
    """BFCL's string comparison: case, spaces and ``,./-_*^`` ignored, single quotes read as double."""
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", value).lower().replace("'", '"')


def _answer_type(options: Sequence[Any]) -> type | None:
    return next((type(o) for o in options if o != ""), None)


def _type_check(value: Any, options: Sequence[Any], expected: type, nested: type | None) -> tuple[bool, bool]:
    """``(valid, is_variable)``. A value of the allowed values' own type when that differs from the declared type
    (BFCL writes a variable name as a string) is a variable. Nested types are checked one level deep."""
    answer_type = _answer_type(options)
    is_variable = answer_type is not None and answer_type != expected
    if type(value) == expected:  # noqa: E721 - BFCL compares exact types (a bool is not an int)
        if nested is None:
            return True, is_variable
        for option in options:
            flag = True
            if type(option) == list:  # noqa: E721
                flag = all(_type_check(item, option, nested, None)[0] for item in value)
            if flag:
                return True, is_variable
        return False, False  # BFCL marks the nested failure invalid whatever follows
    if answer_type is not None and type(value) == answer_type:  # noqa: E721
        return True, True
    return False, False


def _string_ok(value: str, options: Sequence[Any]) -> bool:
    return _standardize(value) in [_standardize(o) for o in options if type(o) == str]  # noqa: E721


def _std_items(values: Any) -> list[Any]:
    return [_standardize(v) if type(v) == str else v for v in values]  # noqa: E721


def _list_ok(value: list, options: Sequence[Any]) -> bool:
    return _std_items(value) in [_std_items(o) if isinstance(o, (list, str)) else [] for o in options]


def _dict_ok(value: dict, options: Sequence[Any]) -> bool:
    for option in options:
        if option == "":
            continue
        if any(k not in option or (_standardize(v) if type(v) == str else v) not in _std_items(option[k])  # noqa: E721
               for k, v in value.items()):  # fmt: skip
            continue
        if any(k not in value and "" not in v for k, v in option.items()):
            continue
        return True
    return False


def _list_dict_ok(value: list, options: Sequence[Any]) -> bool:
    for option in options:
        if len(value) == len(option) and all(_dict_ok(v, [o]) for v, o in zip(value, option)):
            return True
    return False


def _check_call(spec: Mapping[str, Any] | None, name: str, args: Mapping[str, Any], expected: Mapping[str, Any]) -> tuple[bool, str]:
    """BFCL's ``simple_function_checker`` for one decoded call against one expected call."""
    if spec is None:
        return False, f"no function description for {next(iter(expected))!r}"
    allowed = next(iter(expected.values()))
    if name != openai_name(spec["name"]):
        return False, f"called {name!r}, expected {openai_name(spec['name'])!r}"
    props = spec["parameters"].get("properties") or {}
    for param in spec["parameters"].get("required") or []:
        if param not in args:
            return False, f"missing required {param!r}"
    for param, value in args.items():
        if param not in props or param not in allowed:
            return False, f"unknown argument {param!r}"
        declared = props[param]["type"]
        expected_type = _PY_TYPES[declared]
        nested = _PY_TYPES[props[param]["items"]["type"]] if declared in _NESTED_TYPES else None
        if declared == "float" and type(value) == int:  # noqa: E721 - Python's int-to-float promotion
            value = float(value)
        ok, is_variable = _type_check(value, allowed[param], expected_type, nested)
        if not ok:
            return False, f"{param}: expected {declared}, got {type(value).__name__}"
        bad = f"{param}={json.dumps(value)[:80]} not in {json.dumps(allowed[param])[:120]}"
        if not is_variable:
            if expected_type is dict:
                if not _dict_ok(value, allowed[param]):
                    return False, bad
                continue
            if expected_type is list and nested is dict:
                if not _list_dict_ok(value, allowed[param]):
                    return False, bad
                continue
            if expected_type is str:
                if not _string_ok(value, allowed[param]):
                    return False, bad
                continue
            if expected_type is list:
                if not _list_ok(value, allowed[param]):
                    return False, bad
                continue
        if value not in allowed[param]:
            return False, bad
    for param, options in allowed.items():
        if param not in args and "" not in options:
            return False, f"missing {param!r}"
    return True, ""


def bfcl_correct(tool_calls: Sequence[Mapping[str, Any]] | None, ground_truth: Sequence[Mapping[str, Any]],
                 functions: Sequence[Mapping[str, Any]]) -> tuple[bool, str]:  # fmt: skip
    """BFCL's verdict on the model's tool calls. No expected call (irrelevance): right only when no call is made.
    Otherwise the number of calls must match, and each expected call takes the first unused call that passes the
    simple checker (``parallel_function_checker_no_order``; for one call it is the simple and multiple checker)."""
    calls = list(tool_calls or [])
    if not ground_truth:
        return (True, "") if not calls else (False, f"made {len(calls)} call(s); none of the tools fits")
    decoded = []
    for call in calls:
        fn = call.get("function") or {}
        try:
            args = fn.get("arguments") or {}
            args = json.loads(args) if isinstance(args, str) else args
        except ValueError:
            return False, "unparsed: arguments are not JSON"
        if not isinstance(args, dict):
            return False, "unparsed: arguments are not an object"
        decoded.append((fn.get("name"), args))
    if len(decoded) != len(ground_truth):
        return False, f"{len(decoded)} calls, expected {len(ground_truth)}"
    by_name = {f["name"]: f for f in functions}
    only = functions[0] if len(functions) == 1 else None  # BFCL's simple checker takes the item's only function
    used: set[int] = set()
    for expected in ground_truth:
        spec = by_name.get(next(iter(expected)), only)
        why = "no call left to match"
        for index, (name, args) in enumerate(decoded):
            if index in used:
                continue
            ok, why = _check_call(spec, name, args, expected)
            if ok:
                used.add(index)
                break
        else:
            return False, why
    return True, ""


# ---- BFCL functions as OpenAI tools --------------------------------------------------------------------------------

_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string", "list": "array", "bool": "boolean",
          "double": "number", "long": "integer", "short": "integer", "byte": "integer", "char": "string"}  # fmt: skip


def openai_name(name: str) -> str:
    return name.replace(".", "_")


def _schema(node: Any) -> Any:
    if isinstance(node, dict):
        out = {k: _schema(v) for k, v in node.items()}
        if isinstance(out.get("type"), str):
            out["type"] = _TYPES.get(out["type"], out["type"])
        return out
    if isinstance(node, list):
        return [_schema(v) for v in node]
    return node


def openai_tools(functions: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{"type": "function", "function": {"name": openai_name(f["name"]), "description": f.get("description", ""),
                                              "parameters": _schema(f.get("parameters") or {"type": "object"})}}
            for f in functions]  # fmt: skip


# ---- items -> requests -> scores -----------------------------------------------------------------------------------


def subset(item: Mapping[str, Any]) -> str:
    """The benchmark slice of an item: ``ifeval``, ``mmlu``, ``gsm8k``, or the BFCL subset from its id."""
    if item["category"] == "tool_use":
        return item["id"].split("/", 1)[1].rsplit("_", 1)[0]
    return {"instruction_following": "ifeval", "knowledge": "mmlu", "math": "gsm8k"}[item["category"]]


def request_seed(item_id: str, seed: int) -> int:
    """The vLLM ``seed`` of one request (``SEED_RULE``): fixed by the item and the run seed, never by Python's hash."""
    return int.from_bytes(hashlib.sha256(f"{item_id}#{int(seed)}".encode()).digest()[:8], "big") % 2**31


def request_for(item: Mapping[str, Any]) -> dict[str, Any]:
    """The chat body fields one item adds (``messages``, maybe ``tools``)."""
    category = item["category"]
    if category == "instruction_following":
        return {"messages": [{"role": "user", "content": item["prompt"]}]}
    if category == "knowledge":
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, item["choices"], strict=True))
        subject = item["subject"].replace("_", " ")
        content = MMLU_PROMPT.format(subject=subject, question=item["question"], options=options)
        return {"messages": [{"role": "user", "content": content}]}
    if category == "math":
        return {"messages": [{"role": "user", "content": GSM8K_PROMPT.format(question=item["question"])}]}
    if category == "tool_use":
        return {"messages": list(item["messages"]), "tools": openai_tools(item["functions"])}
    raise ValueError(f"unknown category {category!r}")


def score(item: Mapping[str, Any], message: Mapping[str, Any]) -> tuple[float, str]:
    """``(score in [0, 1], why)`` for one assistant message; ``why`` starts with ``unparsed`` when no answer could be
    read."""
    category = item["category"]
    text = strip_reasoning(message.get("content"))
    if category == "tool_use":
        ok, why = bfcl_correct(message.get("tool_calls"), item["ground_truth"], item["functions"])
        return float(ok), why
    if category == "instruction_following":
        verdicts = ifeval_checks.follow(text, item["instruction_id_list"], item["kwargs"])
        missed = [i for i, ok in zip(item["instruction_id_list"], verdicts, strict=True) if not ok]
        return float(not missed), ", ".join(missed)
    if category == "knowledge":
        letter = mmlu_letter(text)
        if letter is None:
            return 0.0, f"unparsed: no answer letter, expected {item['answer']}"
        return float(letter == item["answer"]), f"answered {letter}, expected {item['answer']}"
    if category == "math":
        number = gsm8k_number(text)
        if number is None:
            return 0.0, f"unparsed: no number, expected {item['answer']}"
        ok = math.isclose(number, float(item["answer"]), abs_tol=1e-6)
        return float(ok), f"answered {number}, expected {item['answer']}"
    raise ValueError(f"unknown category {category!r}")


def run_items(
    items: Sequence[Mapping[str, Any]],
    client: Any,
    *,
    model: str,
    request: Mapping[str, Any],
    seeds: Sequence[int],
    max_workers: int = 32,
) -> list[dict[str, Any]]:
    """One record per item and seed: ``score`` (``None`` when the endpoint failed), ``why``, the answer, the finish
    reason. A cut-off reply (``finish_reason`` length) fails without being scored; a failed reply keeps its text."""

    def one(job: tuple[Mapping[str, Any], int]) -> dict[str, Any]:
        item, seed = job
        rseed = request_seed(item["id"], seed)
        body = {"model": model, **request, **request_for(item), "seed": rseed}
        started = time.monotonic()
        record: dict[str, Any] = {"id": item["id"], "category": item["category"], "subset": subset(item), "seed": seed,
                                  "request_seed": rseed}  # fmt: skip
        try:
            response = client.create(**body)
        except Exception as exc:  # noqa: BLE001 - an endpoint failure is reported, never scored as a wrong answer
            return {**record, "score": None, "why": f"endpoint error: {exc}"[:300]}
        choice = (response.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        finish = choice.get("finish_reason")
        if finish == "length":
            value, why = 0.0, "cut off (finish_reason length)"
        else:
            value, why = score(item, message)
        usage = response.get("usage") or {}
        record |= {"score": value, "why": why, "unparsed": why.startswith("unparsed"), "finish_reason": finish,
                   "completion_tokens": usage.get("completion_tokens"), "wall_s": round(time.monotonic() - started, 2),
                   "answer": strip_reasoning(message.get("content"))[-600:], "tool_calls": message.get("tool_calls")}  # fmt: skip
        if value < 1.0:
            record["raw"] = message.get("content")
        return record

    jobs = [(item, seed) for item in items for seed in seeds]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(one, jobs))


def _rate(scores: Iterable[float]) -> float:
    scores = list(scores)
    return sum(scores) / len(scores) if scores else 0.0


def item_rates(records: Iterable[Mapping[str, Any]], category: str) -> dict[str, float | None]:
    """Each item's pass rate over the run's seeds, endpoint errors left out (``None`` when every seed failed)."""
    by: dict[str, list[float]] = defaultdict(list)
    for r in records:
        if r["category"] == category:
            by[r["id"]]
            if r["score"] is not None:
                by[r["id"]].append(float(r["score"]))
    return {i: (_rate(v) if v else None) for i, v in by.items()}


def _se(values: Sequence[float]) -> float:
    return statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0


def summarize(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    records = list(records)
    by: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by[record["category"]].append(record)
    out: dict[str, Any] = {}
    for category in [c for c in CATEGORIES if c in by] + sorted(set(by) - set(CATEGORIES)):
        rows = by[category]
        scored = [r for r in rows if r["score"] is not None]
        rates = [v for v in item_rates(rows, category).values() if v is not None]
        seeds = sorted({r["seed"] for r in rows})
        out[category] = {
            "items": len({r["id"] for r in rows}),
            "records": len(rows),
            "errors": len(rows) - len(scored),
            "truncated": sum(r.get("finish_reason") == "length" for r in rows),
            "unparsed": sum(bool(r.get("unparsed")) for r in rows),
            "accuracy": round(_rate(r["score"] for r in scored), 4),
            "stderr": round(_se(rates), 4),
            "by_seed": {str(s): round(_rate(r["score"] for r in scored if r["seed"] == s), 4) for s in seeds},
        }
        subsets = sorted({r["subset"] for r in rows})
        if len(subsets) > 1:
            out[category]["by_subset"] = {
                name: {"items": len({r["id"] for r in rows if r["subset"] == name}),
                       "accuracy": round(_rate(r["score"] for r in scored if r["subset"] == name), 4)}
                for name in subsets}  # fmt: skip
    accs = [v["accuracy"] for v in out.values()]
    out["mean"] = {"accuracy": round(sum(accs) / len(accs), 4) if accs else 0.0}
    return out


# ---- the paired rule -----------------------------------------------------------------------------------------------


class Refused(ValueError):
    """Two runs that may not be paired: different sampling, seed rule, items file, seeds or item ids."""


def _same_protocol(a: Mapping[str, Any], b: Mapping[str, Any], names: str) -> None:
    for key, label in (("request", "request (sampling)"), ("seed_rule", "seed rule"), ("items_sha256", "items file sha256")):
        if a["meta"].get(key) != b["meta"].get(key):
            raise Refused(f"{label} differs between {names}: {a['meta'].get(key)!r} vs {b['meta'].get(key)!r}")


def paired(base: Mapping[str, Any], cand: Mapping[str, Any], *, noise: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The paired rule per category shared by ``base`` and ``cand`` (each ``{"meta", "records"}``).

    ``d_i`` = candidate - base pass rate of item i over the seeds; ``D`` = mean ``d_i``; ``SE`` = sd(``d_i``)/sqrt(n).
    ``noise`` is the base run on disjoint seeds: ``band`` = 1.96 x the SE of noise - base (``D0`` its mean). A clear
    drop is ``D < -max(band, 1.96 SE)``. Items with an endpoint error on every seed of either run are left out."""
    _same_protocol(base, cand, "base and cand")
    if base["meta"].get("seeds") != cand["meta"].get("seeds"):
        raise Refused(f"seeds differ: base {base['meta'].get('seeds')}, cand {cand['meta'].get('seeds')}")
    if noise is not None:
        _same_protocol(base, noise, "base and noise")
        if set(noise["meta"].get("seeds") or []) & set(base["meta"].get("seeds") or []):
            raise Refused(f"the noise run must use seeds disjoint from the base's: {noise['meta'].get('seeds')} vs {base['meta'].get('seeds')}")
    categories = {r["category"] for r in base["records"]} & {r["category"] for r in cand["records"]}
    out: dict[str, Any] = {}
    for category in [c for c in CATEGORIES if c in categories] + sorted(categories - set(CATEGORIES)):
        b, c = item_rates(base["records"], category), item_rates(cand["records"], category)
        if set(b) != set(c):
            raise Refused(f"item ids differ in {category}: {len(set(b) ^ set(c))} not in both runs")
        keep = sorted(i for i in b if b[i] is not None and c[i] is not None)
        d = [c[i] - b[i] for i in keep]  # type: ignore[operator]
        n = len(d)
        D, SE = (_rate(d), _se(d)) if n else (0.0, 0.0)
        row: dict[str, Any] = {
            "n": n, "infra_items": len(b) - n,
            "infra_records": {"base": sum(r["score"] is None for r in base["records"] if r["category"] == category),
                              "cand": sum(r["score"] is None for r in cand["records"] if r["category"] == category)},
            "base": round(_rate(b[i] for i in keep), 4), "cand": round(_rate(c[i] for i in keep), 4),
            "D": round(D, 6), "SE": round(SE, 6),
            "worse": sum(x < 0 for x in d), "better": sum(x > 0 for x in d), "same": sum(x == 0 for x in d),
            "D0": None, "SE0": None, "band": None,
        }  # fmt: skip
        if noise is not None and any(r["category"] == category for r in noise["records"]):
            z = item_rates(noise["records"], category)
            if set(z) != set(b):
                raise Refused(f"item ids differ in {category} between base and noise")
            d0 = [z[i] - b[i] for i in sorted(b) if b[i] is not None and z[i] is not None]  # type: ignore[operator]
            row |= {"D0": round(_rate(d0), 6), "SE0": round(_se(d0), 6), "band": round(1.96 * _se(d0), 6)}
        row["threshold"] = round(max(row["band"] or 0.0, 1.96 * SE), 6)
        row["clear_drop"] = bool(n) and D < -row["threshold"]
        out[category] = row
    return out


# ---- the serving side ----------------------------------------------------------------------------------------------

# What the vLLM server was launched with that changes a score here: the version, the context length, the sampling
# defaults it takes from generation_config, the chat template and its thinking default, and how it parses tool calls
# and reasoning (BFCL items score the parsed ``tool_calls``). Sampling sent in the request is ``meta.request``.
SERVER_FACTS = ("vllm_version", "max_model_len", "sampling_defaults", "chat_template_sha256")
SERVER_FLAGS = ("--default-chat-template-kwargs", "--tool-call-parser", "--enable-auto-tool-choice", "--reasoning-parser")
SERVER_ARGS = SERVER_FACTS + SERVER_FLAGS


def server_args(facts: Mapping[str, Any] | None, reported: Mapping[str, Any] | None) -> dict[str, Any]:
    """``{"args", "source"}``: :data:`SERVER_ARGS` from the launcher's serving facts (a flag it didn't pass is
    ``False``), else what the server reports (``/v1/models`` and ``/version`` give the context length and the version;
    the rest is ``None``, not reported)."""
    if facts is not None:
        launch = facts.get("launch_args") or {}
        return {"args": {**{k: facts.get(k) for k in SERVER_FACTS}, **{k: launch.get(k, False) for k in SERVER_FLAGS}},
                "source": "launcher"}  # fmt: skip
    args = dict.fromkeys(SERVER_ARGS)
    if reported is None:
        return {"args": args, "source": "not reported"}
    args |= {"vllm_version": reported.get("vllm_version"), "max_model_len": reported.get("max_model_len")}
    return {"args": args, "source": "/v1/models and /version (vLLM reports no launch flags there)"}


def _side_args(meta: Mapping[str, Any]) -> dict[str, Any]:
    recorded = (meta.get("server_args") or {}).get("args")
    return recorded if recorded is not None else server_args(None, None)["args"]


def server_args_check(runs: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    """``runs`` maps a side (base, cand, noise) to its run. Returns the compare.json record and the lines to print:
    NOT COMPARABLE where two sides recorded different values, NOT RECORDED where a side recorded none."""
    sides = {name: _side_args(run["meta"]) for name, run in runs.items()}
    differ = [k for k in SERVER_ARGS if len({json.dumps(a[k], sort_keys=True) for a in sides.values() if a[k] is not None}) > 1]
    unrecorded = {k: [n for n, a in sides.items() if a[k] is None] for k in SERVER_ARGS}
    unrecorded = {k: v for k, v in unrecorded.items() if v and k not in differ}
    lines = []
    if differ:
        lines.append("NOT COMPARABLE: the server args differ: " + "; ".join(
            f"{k} " + ", ".join(f"{n} {a[k]!r}" for n, a in sides.items()) for k in differ))  # fmt: skip
    if unrecorded:
        by_sides: dict[str, list[str]] = defaultdict(list)
        for k, names in unrecorded.items():
            by_sides[", ".join(names)].append(k)
        lines += [f"server args NOT RECORDED on {names}: {', '.join(keys)} (the files can't show they were the same; "
                  "run with --serving)" for names, keys in by_sides.items()]  # fmt: skip
    if not differ and not unrecorded:
        first = next(iter(sides.values()))
        lines.append(f"server args same on {', '.join(sides)}: " + ", ".join(f"{k} {json.dumps(first[k])}" for k in SERVER_ARGS))
    return {"runs": sides, "differ": differ, "unrecorded": unrecorded, "comparable": not differ}, lines


def load_run(directory: str | Path) -> dict[str, Any]:
    directory = Path(directory)
    meta = json.loads((directory / "summary.json").read_text())["meta"]
    return {"meta": meta, "records": read_items(directory / "items.jsonl")}


def compare_lines(result: Mapping[str, Any], cand_seeds: Sequence[int]) -> tuple[list[str], list[str]]:
    lines, drops = [], []
    for category, r in result.items():
        band = f"band {r['band']:.3f} (D0 {r['D0']:+.3f})" if r["band"] is not None else "no noise run"
        flag = "  CLEAR DROP" if r["clear_drop"] else ""
        lines.append(f"{category:22s} n={r['n']:3d} {r['base']:.3f} -> {r['cand']:.3f}  D {r['D']:+.3f}  1.96SE {1.96 * r['SE']:.3f}  "
                     f"{band}  worse/better/same {r['worse']}/{r['better']}/{r['same']}  infra {r['infra_items']}{flag}")  # fmt: skip
        if r["clear_drop"]:
            drops.append(category)
    if drops and list(cand_seeds) == SPECS["served"]["seeds"][0]:
        lines.append(f"clear drop in {', '.join(drops)}: confirm with `run --categories {' '.join(drops)} --seeds 4,5,6` on the "
                     "candidate, then `compare` it with the base run on seeds 4,5,6")  # fmt: skip
    elif drops:
        lines.append(f"clear drop in {', '.join(drops)} on seeds {','.join(map(str, cand_seeds))}")
    return lines, drops


def markdown(summary: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    seeds = ",".join(map(str, meta.get("seeds", [])))
    lines = [f"# General check: {meta.get('model')}", "", f"spec {meta.get('spec')}, seeds {seeds}, items {meta.get('items_sha256', '')[:12]}", "",
             "| category | items | records | accuracy | item SE | errors | cut off | unparsed |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]  # fmt: skip
    for category, s in summary.items():
        if category == "mean":
            continue
        lines.append(f"| {category} | {s['items']} | {s['records']} | {s['accuracy']:.3f} | {s['stderr']:.3f} | {s['errors']} | "
                     f"{s['truncated']} | {s['unparsed']} |")  # fmt: skip
        for name, sub in (s.get("by_subset") or {}).items():
            lines.append(f"| - {name} | {sub['items']} | | {sub['accuracy']:.3f} | | | | |")
    lines.append(f"| mean | | | {summary['mean']['accuracy']:.3f} | | | | |")
    return "\n".join(lines) + "\n"


# ---- fetch ---------------------------------------------------------------------------------------------------------


def hub_url(dataset: str, path: str) -> str:
    return f"{HF}/{dataset}/resolve/{REVISIONS[dataset]}/{path}"


def _get(url: str, timeout: float = 120.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except Exception as exc:  # noqa: BLE001 - retry the hub, then fail loudly
            if attempt == 3:
                raise RuntimeError(f"{url}: {exc}") from exc
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def _jsonl(raw: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in raw.decode("utf-8").split("\n") if line.strip()]


def _parquet(url: str) -> list[dict[str, Any]]:
    """Rows of one parquet file, in order, with ``_row_idx`` (pyarrow, for ``fetch`` only: in the Halo image through
    ``datasets``)."""
    import io

    import pyarrow.parquet as pq

    rows = pq.read_table(io.BytesIO(_get(url))).to_pylist()
    return [dict(r, _row_idx=i) for i, r in enumerate(rows)]


def fetch_sources(log: Callable[[str], None]) -> dict[str, list[dict[str, Any]]]:
    log("fetching IFEval, GSM8K test, MMLU test, BFCL simple, multiple, parallel and irrelevance at pinned revisions")
    bfcl = {}
    for name in ("simple", "multiple", "parallel", "irrelevance"):
        questions = _jsonl(_get(hub_url(BFCL_DATASET, f"BFCL_v3_{name}.json")))
        if name == "irrelevance":  # no possible answer: the right reply makes no call
            bfcl[name] = [dict(q, ground_truth=[]) for q in questions]
            continue
        answers = {a["id"]: a["ground_truth"] for a in _jsonl(_get(hub_url(BFCL_DATASET, f"possible_answer/BFCL_v3_{name}.json")))}
        bfcl[name] = [dict(q, ground_truth=answers[q["id"]]) for q in questions if q["id"] in answers]
    return {
        "ifeval": _jsonl(_get(hub_url("google/IFEval", "ifeval_input_data.jsonl"))),
        "gsm8k": _parquet(hub_url("openai/gsm8k", "main/test-00000-of-00001.parquet")),
        "mmlu": _parquet(hub_url("cais/mmlu", "all/test-00000-of-00001.parquet")),
        **{f"bfcl_{name}": rows for name, rows in bfcl.items()},
    }


def _ifeval_item(row: Mapping[str, Any]) -> dict[str, Any]:
    kwargs = [{k: v for k, v in (kw or {}).items() if v is not None} for kw in row["kwargs"]]
    return {"id": f"ifeval/{row['key']}", "category": "instruction_following", "prompt": row["prompt"],
            "instruction_id_list": list(row["instruction_id_list"]), "kwargs": kwargs}  # fmt: skip


def _gsm8k_item(row: Mapping[str, Any]) -> dict[str, Any]:
    answer = row["answer"].rsplit("####", 1)[1].strip().replace(",", "")
    return {"id": f"gsm8k/test/{row['_row_idx']}", "category": "math", "question": row["question"], "answer": answer}


def _mmlu_item(row: Mapping[str, Any]) -> dict[str, Any]:
    return {"id": f"mmlu/test/{row['_row_idx']}", "category": "knowledge", "subject": row["subject"],
            "question": row["question"], "choices": list(row["choices"]), "answer": LETTERS[int(row["answer"])]}  # fmt: skip


def _bfcl_item(row: Mapping[str, Any]) -> dict[str, Any]:
    return {"id": f"bfcl/{row['id']}", "category": "tool_use", "messages": list(row["question"][0]),
            "functions": row["function"], "ground_truth": row["ground_truth"]}  # fmt: skip


def select_items(sources: Mapping[str, list[dict[str, Any]]], *, seed: int = 0, sizes: Mapping[str, int] = SIZES,
                 growth: Mapping[str, int] = GROWTH) -> list[dict[str, Any]]:  # fmt: skip
    """The fixed sample: IFEval items whose every instruction has a checker, MMLU at most two per subject, BFCL simple
    and multiple items with a single expected call. The first draw is unchanged since 16b1be5 (320 items); the growth
    (more IFEval and GSM8K, BFCL parallel and irrelevance) is drawn after it from what is left, with its own rng."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    ifeval = [r for r in sources["ifeval"] if ifeval_checks.supported(r["instruction_id_list"])]
    items += [_ifeval_item(r) for r in rng.sample(ifeval, min(sizes["ifeval"], len(ifeval)))]
    mmlu = list(sources["mmlu"])
    rng.shuffle(mmlu)
    per_subject: dict[str, int] = defaultdict(int)
    picked = []
    for row in mmlu:
        if per_subject[row["subject"]] < 2:
            per_subject[row["subject"]] += 1
            picked.append(row)
        if len(picked) == sizes["mmlu"]:
            break
    items += [_mmlu_item(r) for r in sorted(picked, key=lambda r: r["_row_idx"])]
    items += [_gsm8k_item(r) for r in rng.sample(sources["gsm8k"], min(sizes["gsm8k"], len(sources["gsm8k"])))]
    for name in ("bfcl_simple", "bfcl_multiple"):
        single = [r for r in sources[name] if len(r["ground_truth"]) == 1 and len(r["question"]) == 1]
        items += [_bfcl_item(r) for r in rng.sample(single, min(sizes[name], len(single)))]

    grow = random.Random(f"general-check-growth/{seed}")
    taken = {i["id"] for i in items}
    ifeval_left = [r for r in ifeval if f"ifeval/{r['key']}" not in taken]
    items += [_ifeval_item(r) for r in grow.sample(ifeval_left, min(growth["ifeval"], len(ifeval_left)))]
    gsm8k_left = [r for r in sources["gsm8k"] if f"gsm8k/test/{r['_row_idx']}" not in taken]
    items += [_gsm8k_item(r) for r in grow.sample(gsm8k_left, min(growth["gsm8k"], len(gsm8k_left)))]
    parallel = [r for r in sources["bfcl_parallel"] if len(r["ground_truth"]) >= 2 and len(r["question"]) == 1]
    items += [_bfcl_item(r) for r in grow.sample(parallel, min(growth["bfcl_parallel"], len(parallel)))]
    irrelevance = [r for r in sources["bfcl_irrelevance"] if len(r["question"]) == 1]
    items += [_bfcl_item(r) for r in grow.sample(irrelevance, min(growth["bfcl_irrelevance"], len(irrelevance)))]
    for item in items:
        item["source"] = SOURCES[item["category"]]
    return items


def decontam_texts(sources: Mapping[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, str]]]:
    """Every test item of each benchmark as ``{"id", "text"}`` for :mod:`halo_env.decontam`."""
    names = ("bfcl_simple", "bfcl_multiple", "bfcl_parallel", "bfcl_irrelevance")
    bfcl = [{"id": f"bfcl/{r['id']}", "text": " ".join(m["content"] for turn in r["question"] for m in turn if m.get("content"))}
            for name in names for r in sources.get(name, [])]  # fmt: skip
    return {
        "ifeval": [{"id": f"ifeval/{r['key']}", "text": r["prompt"]} for r in sources["ifeval"]],
        "gsm8k": [{"id": f"gsm8k/test/{r['_row_idx']}", "text": r["question"]} for r in sources["gsm8k"]],
        "mmlu": [{"id": f"mmlu/test/{r['_row_idx']}", "text": r["question"]} for r in sources["mmlu"]],
        "bfcl": bfcl,
    }


# ---- CLI -----------------------------------------------------------------------------------------------------------


def read_items(path: str | Path = ITEMS_PATH) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def _write_jsonl(rows: Iterable[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="rebuild the fixed items and the decontamination reference from the hub")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--items_out", default=str(ITEMS_PATH))
    f.add_argument("--decontam_out", default="data/decontam", help="directory for the full benchmark texts")
    r = sub.add_parser("run", help="score an OpenAI-compatible endpoint on the fixed items")
    r.add_argument("--base_url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--items", default=str(ITEMS_PATH))
    r.add_argument("--spec", default="served", choices=sorted(SPECS), help="served (every rung) or thinking (milestones)")
    r.add_argument("--seeds", default=None, help="comma-separated: 1,2,3 (default) or 4,5,6 for served; 1 for thinking")
    r.add_argument("--categories", nargs="*", default=list(CATEGORIES), choices=list(CATEGORIES))
    r.add_argument("--limit", type=int, default=None, help="first N items per category (smoke runs; compare refuses them)")
    r.add_argument("--extra_body", default="{}", help="JSON; accepted only when every field equals the spec's")
    r.add_argument("--max_workers", type=int, default=32)
    r.add_argument("--request_timeout", type=float, default=600.0)
    r.add_argument("--out", required=True, help="directory for summary.json, summary.md and items.jsonl")
    r.add_argument("--weights", default=None,
                   help="the served weights, the same string as the eval's --serving weights; recorded as "
                        "meta.serving.weights so evalspec pair can bind this run to the candidate")  # fmt: skip
    r.add_argument("--serving", default=None,
                   help="JSON or @file: the launcher's serving facts, as eval --serving takes them (halo_env.serving); "
                        "checked against /v1/models and /version, recorded as meta.serving and meta.server_args")  # fmt: skip
    c = sub.add_parser("compare", help="the paired rule: a candidate run against a base run")
    c.add_argument("--base", required=True, help="the base model's run directory")
    c.add_argument("--cand", required=True, help="the candidate's run directory, same spec and seeds")
    c.add_argument("--noise", default=None, help="the base model's run on disjoint seeds (4,5,6): sets the noise band")
    c.add_argument("--out", default=None, help="compare.json path (default: in the candidate's directory)")
    return p.parse_args(argv)


def _refuse(message: str) -> None:
    print(f"refused: {message}", file=sys.stderr)
    raise SystemExit(2)


def _run_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], list[int]]:
    spec = SPECS[args.spec]
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else list(spec["seeds"][0])
    if seeds not in spec["seeds"]:
        _refuse(f"seeds {seeds} are not one of the {args.spec} spec's seed sets {spec['seeds']}")
    extra = json.loads(args.extra_body)
    differ = {k: v for k, v in extra.items() if spec["request"].get(k, object()) != v}
    if differ:
        _refuse(f"--extra_body {json.dumps(differ)} differs from the {args.spec} spec {json.dumps(spec['request'])}")
    return dict(spec["request"]), seeds


def _serving(args: argparse.Namespace, get: Callable[[str], Any] | None, ask: bool) -> tuple[Any, Any, dict[str, Any]]:
    """``(meta.serving, meta.serving_reported, meta.server_args)``. With ``--serving`` the facts must name ``--model``,
    agree with ``--weights`` and not be contradicted by the server; without it the server is asked what it reports
    (``ask``: not when a test passed its own client and no ``get``), and a server that can't say records nothing."""
    from halo_env import serving

    if args.serving:
        try:
            facts = serving.parse(args.serving)
            if facts["served_model_name"] != args.model:
                raise ValueError(f"served_model_name {facts['served_model_name']!r} is not --model {args.model!r}")
            if args.weights and args.weights != facts["weights"]:
                raise ValueError(f"--weights {args.weights!r} is not the facts' weights {facts['weights']!r}")
            reported = serving.check_server(facts, args.base_url, get=get)
        except ValueError as exc:
            _refuse(f"--serving: {exc}")
        return facts, reported, server_args(facts, reported)
    reported = None
    if ask:
        base = args.base_url.rstrip("/")
        try:
            models = (get or serving._get)(f"{base}/models")["data"]
            version = (get or serving._get)(f"{base[: -len('/v1')] if base.endswith('/v1') else base}/version").get("version")
            served = next((m for m in models if m.get("id") == args.model), {})
            reported = {"model_ids": [m.get("id") for m in models], "max_model_len": served.get("max_model_len"),
                        "vllm_version": version}  # fmt: skip
        except Exception:  # noqa: BLE001 - a server that can't say records nothing; compare says NOT RECORDED
            reported = None
    return ({"weights": args.weights} if args.weights else None), reported, server_args(None, reported)


def main(argv: list[str] | None = None, *, client: Any = None, get: Callable[[str], Any] | None = None) -> int:
    args = parse_args(argv)
    log = lambda s: print(s, file=sys.stderr)  # noqa: E731
    if args.command == "fetch":
        sources = fetch_sources(log)
        items = select_items(sources, seed=args.seed)
        _write_jsonl(items, Path(args.items_out))
        for name, rows in decontam_texts(sources).items():
            _write_jsonl(rows, Path(args.decontam_out) / f"{name}.jsonl")
        counts = {c: sum(i["category"] == c for i in items) for c in CATEGORIES}
        sha = hashlib.sha256(Path(args.items_out).read_bytes()).hexdigest()
        log(f"wrote {len(items)} items {counts} (sha256 {sha}); decontamination texts in {args.decontam_out}")
        return 0
    if args.command == "compare":
        base, cand = load_run(args.base), load_run(args.cand)
        noise = load_run(args.noise) if args.noise else None
        try:
            result = paired(base, cand, noise=noise)
        except Refused as exc:
            _refuse(str(exc))
        lines, drops = compare_lines(result, cand["meta"]["seeds"])
        args_record, args_lines = server_args_check({k: v for k, v in (("base", base), ("cand", cand), ("noise", noise)) if v})
        print(f"{cand['meta'].get('model')} vs {base['meta'].get('model')} (spec {cand['meta'].get('spec')}, seeds "
              f"{','.join(map(str, cand['meta']['seeds']))}{'' if noise else ', no noise run'})")  # fmt: skip
        print("\n".join(args_lines + lines))
        out = Path(args.out) if args.out else Path(args.cand) / "compare.json"
        sides = {k: {"model": v["meta"].get("model"), "seeds": v["meta"].get("seeds"), "serving": v["meta"].get("serving")} for k, v in
                 (("base", base), ("cand", cand), ("noise", noise)) if v}  # fmt: skip
        out.write_text(json.dumps({"runs": sides, "request": cand["meta"].get("request"), "items_sha256": cand["meta"].get("items_sha256"),
                                   "server_args": args_record, "categories": result, "clear_drops": drops}, indent=2) + "\n")  # fmt: skip
        return 2 if not args_record["comparable"] else 1 if drops else 0
    request, seeds = _run_protocol(args)
    serving_facts, reported, args_record = _serving(args, get, ask=client is None or get is not None)  # before the run
    items_bytes = Path(args.items).read_bytes()
    items = [i for i in read_items(args.items) if i["category"] in args.categories]
    if args.limit:
        by: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            by[item["category"]].append(item)
        items = [i for rows in by.values() for i in rows[: args.limit]]
    if client is None:
        from halo_env.lite import ChatClient

        client = ChatClient(args.base_url, timeout=args.request_timeout, retries=2)
    started = time.monotonic()
    records = run_items(items, client, model=args.model, request=request, seeds=seeds, max_workers=args.max_workers)
    summary = summarize(records)
    meta = {"model": args.model, "spec": args.spec, "request": request, "seeds": seeds, "seed_rule": SEED_RULE,
            "items_sha256": hashlib.sha256(items_bytes).hexdigest(), "items": len(items), "categories": args.categories,
            "limit": args.limit, "revisions": REVISIONS, "wall_s": round(time.monotonic() - started, 1),
            "serving": serving_facts, "serving_reported": reported, "server_args": args_record}  # fmt: skip
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2) + "\n")
    (out / "summary.md").write_text(markdown(summary, meta))
    _write_jsonl(records, out / "items.jsonl")
    print(markdown(summary, meta))
    errors = sum(s.get("errors", 0) for s in summary.values())
    if errors:
        print(f"{errors} requests failed at the endpoint and are left out of the accuracies", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
