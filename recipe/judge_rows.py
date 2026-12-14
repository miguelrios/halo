#!/usr/bin/env python3
"""The judge_sft rows: one row schema for both inputs, the self-replay row builder, and the file judge_sft trains on.

judge_sft trains on two inputs: the judge rows (inputs.json ``judge_rows``) and the replay rows the parent writes by
answering the pinned general replay prompts (``self_replay``). Every row of both has the shape in
recipe/judge_sft_row.schema.json; ``row_problems`` checks it, plus the rules JSON Schema can't state (turn order, the
offered tool names, arguments that parse).

Halo can't load the two as two files. Its loader infers each file's column types from its rows and only bridges a
column that is entirely null, so judge rows (``tool_calls`` always null) beside replay rows (``tool_calls`` typed on
the tool-call replies) are refused. ``combine`` writes them as one file, the replay rows first: Halo's JSON reader also
fails when a typed value first appears after its first ~10 MB chunk.

    python3 recipe/judge_rows.py check JUDGE_ROWS REPLAY_ROWS [--out FILE]   # every row, then Halo's loader on combine()

``check`` needs Halo importable (the training image, or HALO_ROOT on PYTHONPATH). The rest is standard library, so
run_stage.py and the Modal launcher share it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

SCHEMA = Path(__file__).resolve().with_name("judge_sft_row.schema.json")
INPUTS = Path(__file__).resolve().with_name("qwen3.8-27b") / "inputs.json"
WORK = Path(__file__).resolve().parents[1]  # the tree inputs.json's paths are relative to
ROW_KEYS = ("id", "source", "messages", "tools")
MESSAGE_KEYS = ("role", "content", "thinking", "tool_calls", "tool_call_id")
REPLAY_SOURCE = "self-replay"
# The sources a judge_sft row may name (lead, 12-02): the composed choice rows, the yes/no/unclear rows, the replay.
# Each is registered in halo_env/configs/sft-sources.json.
SOURCES = ("oracle-label", "brief-label", REPLAY_SOURCE)
# halo_env/halo_env/general_check.py SEED_RULE, with the replay prompt's id as the item id.
SEED_RULE = "int.from_bytes(sha256(f'{item_id}#{seed}').digest()[:8], 'big') % 2**31"
SERVE_KWARGS = {"enable_thinking": False}
# Qwen3 tool-call markup (qwen3_xml and hermes forms). Left in a reply's content, the server's parser didn't read it.
CALL_MARKUP = ("<tool_call>", "</tool_call>", "<function=", "<parameter=")
FINISH = ("stop", "tool_calls", "length")
# Flags each launcher sets itself (compose: VLLM_CHAT_TEMPLATE, VLLM_GPU_MEM, the order's --revision or
# --served-model-name), so ``serve`` never repeats one on the command line.
LAUNCHER_FLAGS = {"--chat-template", "--revision", "--served-model-name", "--gpu-memory-utilization"}


class ParseFailure(ValueError):
    """A reply the server's parsers didn't read cleanly. It is dropped and counted with its reason, never stored or
    repaired."""


class ReplayRefused(ValueError):
    """The replay as a whole is refused and nothing is written: bad prompts, or more drops than the pinned limits.

    ``counts`` is None for bad prompts (nothing was asked). Past the drop limits it holds what build_rows counted before
    it refused: ``finish_reasons``, ``dropped_truncated``, ``dropped_parse``, ``by_stratum`` (per stratum: prompts,
    truncated, parse, rows) and ``tool_call_rows``. It holds no rows."""

    def __init__(self, message: str, counts: dict | None = None):
        super().__init__(message)
        self.counts = counts


def request_seed(item_id: str, seed: int) -> int:
    """general_check.request_seed: the vLLM ``seed`` of one request, fixed by the row id and the run seed."""
    return int.from_bytes(hashlib.sha256(f"{item_id}#{int(seed)}".encode()).digest()[:8], "big") % 2**31


def message(role: str, content: str, tool_calls: list | None = None) -> dict:
    return {"role": role, "content": content, "thinking": None, "tool_calls": tool_calls, "tool_call_id": None}


def offered(tools: Any) -> list:
    """A row's tools as a list ([] for none), from the stored JSON string or a prompt's list."""
    if isinstance(tools, str):
        tools = json.loads(tools)
    return list(tools or [])


def tool_names(tools: Iterable[Mapping]) -> set[str]:
    return {t["function"]["name"] for t in tools if isinstance(t, Mapping) and isinstance(t.get("function"), Mapping)}


# ---- the row schema ----------------------------------------------------------------------------------------------


def _call_problems(call: Any, names: set[str], where: str) -> list[str]:
    if not isinstance(call, dict) or set(call) != {"id", "type", "function"}:
        return [f"{where}: a tool call has exactly the keys id, type, function"]
    out = []
    if not isinstance(call["id"], str) or not call["id"]:
        out.append(f"{where}: tool call id must be a non-empty string")
    if call["type"] != "function":
        out.append(f"{where}: tool call type must be 'function'")
    fn = call["function"]
    if not isinstance(fn, dict) or set(fn) != {"name", "arguments"}:
        return [*out, f"{where}: function has exactly the keys name, arguments"]
    if not isinstance(fn["name"], str) or fn["name"] not in names:
        out.append(f"{where}: calls {fn['name']!r}, which the row's tools don't offer")
    try:
        if not isinstance(json.loads(fn["arguments"]), dict):
            raise ValueError
    except (TypeError, ValueError):
        out.append(f"{where}: arguments must be a JSON object as a string")
    return out


def row_problems(row: Any) -> list[str]:
    """Every way ``row`` breaks recipe/judge_sft_row.schema.json and the turn rules; [] when it is a valid row."""
    if not isinstance(row, dict):
        return ["a row is a JSON object"]
    if set(row) != set(ROW_KEYS):
        return [f"keys {sorted(row)}: a row has exactly {list(ROW_KEYS)}"]
    out = []
    if not isinstance(row["id"], str) or not row["id"]:
        out.append("id must be a non-empty string")
    if row["source"] not in SOURCES:
        out.append(f"source {row['source']!r}: one of {list(SOURCES)}")
    names: set[str] = set()
    if not isinstance(row["tools"], str):
        out.append("tools must be a JSON string ('null' when none)")
    else:
        try:
            tools = json.loads(row["tools"])
            if tools is not None and not (isinstance(tools, list) and tools and all(
                    isinstance(t, dict) and t.get("type") == "function" and isinstance(t.get("function"), dict)
                    and isinstance(t["function"].get("name"), str) for t in tools)):  # fmt: skip
                raise ValueError
            names = tool_names(tools or [])
        except ValueError:
            out.append("tools must be 'null' or a JSON array of function tools")
    msgs = row["messages"]
    if not isinstance(msgs, list) or len(msgs) < 2:
        return [*out, "messages must be a list of at least two turns"]
    for i, m in enumerate(msgs):
        where = f"messages[{i}]"
        if not isinstance(m, dict) or set(m) != set(MESSAGE_KEYS):
            out.append(f"{where}: a message has exactly the keys {list(MESSAGE_KEYS)}")
            continue
        if m["role"] not in ("system", "user", "assistant"):
            out.append(f"{where}: role {m['role']!r} (system, user or assistant)")
        if m["role"] == "system" and i != 0:
            out.append(f"{where}: a system turn comes first or not at all")
        if not isinstance(m["content"], str):
            out.append(f"{where}: content must be a string")
        for key in ("thinking", "tool_call_id"):
            if m[key] is not None:
                out.append(f"{where}: {key} must be null")
        calls = m["tool_calls"]
        if calls is not None:
            if m["role"] != "assistant" or not isinstance(calls, list) or not calls:
                out.append(f"{where}: tool_calls is null, or a non-empty list on an assistant turn")
            else:
                for call in calls:
                    out += _call_problems(call, names, where)
        elif isinstance(m["content"], str) and not m["content"].strip():
            out.append(f"{where}: empty content and no tool calls")
    if isinstance(msgs[-1], dict) and msgs[-1].get("role") != "assistant":
        out.append("the last turn must be the assistant's")
    return out


def lines_of(path: Path) -> list[str]:
    """A JSONL file's lines, split on "\\n" only: str.splitlines() also splits on U+2028 and the other separators a
    JSON string may hold raw (dumps writes them unescaped), and would cut a row in two."""
    text = path.read_text()
    return (text[:-1] if text.endswith("\n") else text).split("\n") if text else []


def file_problems(path: Path, what: str) -> list[str]:
    """Each line of a rows file is a valid row, and the ids are unique; problems name the line."""
    out, seen = [], set()
    for n, line in enumerate(lines_of(path), 1):
        try:
            row = json.loads(line)
        except ValueError as e:
            out.append(f"{what} line {n}: not JSON ({e})")
            continue
        out += [f"{what} line {n}: {p}" for p in row_problems(row)]
        rid = row.get("id") if isinstance(row, dict) else None
        if rid in seen:
            out.append(f"{what} line {n}: id {rid!r} repeats")
        seen.add(rid)
    if not seen:
        out.append(f"{what}: no rows")
    return out


# ---- self-replay ---------------------------------------------------------------------------------------------------


def pins_problems(spec: Mapping) -> list[str]:
    """inputs.json ``replay_prompts``: everything the replay needs, pinned."""
    out = []
    dec = spec.get("decoding")
    if not isinstance(dec, dict) or set(dec) != {"temperature", "top_p", "max_tokens"} or any(
            not isinstance(v, (int, float)) or isinstance(v, bool) for v in dec.values()):  # fmt: skip
        out.append(f"decoding {dec!r}: temperature, top_p and max_tokens, each a number")
    if spec.get("chat_template_kwargs") != SERVE_KWARGS:
        out.append(f"chat_template_kwargs {spec.get('chat_template_kwargs')!r}: must be {SERVE_KWARGS}")
    seed = spec.get("seed")
    if not isinstance(seed, dict) or not isinstance(seed.get("run_seed"), int) or seed.get("rule") != SEED_RULE:
        out.append(f"seed {seed!r}: {{'run_seed': <int>, 'rule': {SEED_RULE!r}}}")
    lim = spec.get("drop_limits")
    if not isinstance(lim, dict) or set(lim) != {"total", "stratum_fraction"} or not isinstance(lim["total"], int) \
            or isinstance(lim["total"], bool) or not isinstance(lim["stratum_fraction"], float):
        out.append(f"drop_limits {lim!r}: {{'total': <int>, 'stratum_fraction': <float>}}")
    strata = spec.get("strata")
    if not isinstance(strata, list) or not strata or not all(isinstance(x, str) and x for x in strata) \
            or len(set(strata)) != len(strata):
        out.append(f"strata {strata!r}: the strata a replay prompt may be in, a non-empty list of distinct names")
    conc = spec.get("concurrency")
    if not isinstance(conc, int) or isinstance(conc, bool) or conc < 1:
        out.append(f"concurrency {conc!r}: a positive int")
    if spec.get("on_truncated") != "drop":
        out.append(f"on_truncated {spec.get('on_truncated')!r}: truncated replies are always dropped ('drop')")
    serve = spec.get("serve")
    if not isinstance(serve, list) or not serve or not all(isinstance(a, str) for a in serve):
        out.append(f"serve {serve!r}: the extra vllm serve args, a list of strings")
    elif LAUNCHER_FLAGS & set(serve):
        out.append(f"serve: {sorted(LAUNCHER_FLAGS & set(serve))} are set by the launcher, not in serve")
    mem = spec.get("gpu_memory_utilization")
    if not isinstance(mem, float) or not 0 < mem <= 1:
        out.append(f"gpu_memory_utilization {mem!r}: a fraction")
    return [f"inputs.json replay_prompts: {p}" for p in out]


def prompt_problems(row: Any) -> list[str]:
    """A replay prompt: an id, a stratum (the drop limits are per stratum), then system/user turns with string content
    ending on a user turn, and optional tools."""
    if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
        return ["a prompt has a non-empty string id"]
    if not isinstance(row.get("stratum"), str) or not row["stratum"]:
        return [f"prompt {row['id']}: a non-empty string stratum"]
    msgs = row.get("messages")
    if not isinstance(msgs, list) or not msgs or not all(
            isinstance(m, dict) and m.get("role") in ("system", "user") and isinstance(m.get("content"), str)
            for m in msgs) or msgs[-1]["role"] != "user":  # fmt: skip
        return [f"prompt {row['id']}: messages are system/user turns with string content, ending on a user turn"]
    try:
        offered(row.get("tools"))
    except (TypeError, ValueError):
        return [f"prompt {row['id']}: tools must be a list or a JSON string"]
    return []


def request_body(prompt: Mapping, model: str, spec: Mapping) -> dict:
    """The chat request for one prompt: general_check's served request (decoding, thinking off), its seed rule."""
    body = {"model": model, "messages": [{"role": m["role"], "content": m["content"]} for m in prompt["messages"]],
            **spec["decoding"], "chat_template_kwargs": dict(SERVE_KWARGS),
            "seed": request_seed(prompt["id"], spec["seed"]["run_seed"])}
    tools = offered(prompt.get("tools"))
    if tools:
        body["tools"] = tools
    return body


def reply_row(prompt: Mapping, choice: Mapping) -> dict | None:
    """The row for one prompt and the server's choice, or None when the reply hit the token limit (dropped, never
    stored). Raises ParseFailure when the server's parsers didn't read the reply cleanly."""
    pid, finish, msg = prompt["id"], choice.get("finish_reason"), choice.get("message") or {}
    if finish not in FINISH:
        raise ParseFailure(f"prompt {pid}: finish_reason {finish!r}")
    if finish == "length":
        return None
    tools = offered(prompt.get("tools"))
    content = msg.get("content") or ""
    if not isinstance(content, str):
        raise ParseFailure(f"prompt {pid}: content is {type(content).__name__}")
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if reasoning:
        raise ParseFailure(f"prompt {pid}: the reasoning parser split off {len(str(reasoning))} chars with thinking off")
    markup = [m for m in CALL_MARKUP if m in content]
    if markup:
        raise ParseFailure(f"prompt {pid}: tool-call markup {markup} left in content")
    calls = None
    if msg.get("tool_calls"):
        calls = []
        for k, call in enumerate(msg["tool_calls"]):
            fn = (call or {}).get("function") or {}
            calls.append({"id": f"call_{k}", "type": "function",
                          "function": {"name": fn.get("name"), "arguments": fn.get("arguments")}})
    row = {"id": pid, "source": REPLAY_SOURCE,
           "messages": [*(message(m["role"], m["content"]) for m in prompt["messages"]),
                        message("assistant", content, calls)],
           "tools": json.dumps(tools or None, ensure_ascii=False)}
    problems = row_problems(row)
    if problems:
        raise ParseFailure(f"prompt {pid}: " + "; ".join(problems))
    return row


def build_rows(prompts: list[dict], ask: Callable[[dict], Mapping], model: str, spec: Mapping) -> dict:
    """Ask every prompt (``ask(body) -> choices[0]``), ``spec["concurrency"]`` at a time, and build the rows in prompt
    order. A reply that hit the token limit or didn't parse is dropped and counted with its reason, never stored or
    repaired. Raises ReplayRefused (write nothing) on bad prompts (a prompt in a stratum ``spec["strata"]`` doesn't
    name among them, asking nothing), or when the drops pass ``spec["drop_limits"]``: more than ``total`` in all, or
    more than ``stratum_fraction`` of any stratum's prompts.

    Returns ``{"rows", "finish_reasons", "dropped_truncated", "dropped_parse", "by_stratum", "tool_call_rows"}``."""
    problems = [p for row in prompts for p in prompt_problems(row)]
    pinned = spec.get("strata") or []
    problems += [f"prompt {row['id']}: stratum {row['stratum']!r} is not one inputs.json replay_prompts.strata names "
                 f"({', '.join(pinned)})" for row in prompts
                 if not prompt_problems(row) and row["stratum"] not in pinned]  # fmt: skip
    ids = [row["id"] for row in prompts if isinstance(row, dict)]
    if len(set(ids)) != len(ids):
        problems.append("prompt ids repeat")
    if problems:
        raise ReplayRefused("replay prompts: " + "; ".join(problems[:20]))
    bodies = [request_body(p, model, spec) for p in prompts]
    with ThreadPoolExecutor(max_workers=spec["concurrency"]) as pool:
        choices = list(pool.map(ask, bodies))
    rows, finish, truncated, parse = [], {}, [], []
    strata: dict[str, dict[str, int]] = {}
    for prompt, choice in zip(prompts, choices, strict=True):
        finish[str(choice.get("finish_reason"))] = finish.get(str(choice.get("finish_reason")), 0) + 1
        count = strata.setdefault(prompt["stratum"], {"prompts": 0, "truncated": 0, "parse": 0, "rows": 0})
        count["prompts"] += 1
        try:
            row = reply_row(prompt, choice)
        except ParseFailure as e:
            parse.append({"id": prompt["id"], "stratum": prompt["stratum"], "reason": str(e)})
            count["parse"] += 1
            continue
        if row is None:
            truncated.append(prompt["id"])
            count["truncated"] += 1
        else:
            rows.append(row)
            count["rows"] += 1
    got = {"rows": rows, "finish_reasons": dict(sorted(finish.items())), "dropped_truncated": truncated,
           "dropped_parse": parse, "by_stratum": dict(sorted(strata.items())),
           "tool_call_rows": sum(1 for r in rows if r["messages"][-1]["tool_calls"])}
    lim = spec["drop_limits"]
    over = [f"{len(truncated) + len(parse)} dropped in all (limit {lim['total']})"] \
        if len(truncated) + len(parse) > lim["total"] else []
    over += [f"stratum {name}: {c['truncated'] + c['parse']} of {c['prompts']} dropped (limit "
             f"{lim['stratum_fraction']:.0%})" for name, c in got["by_stratum"].items()
             if c["truncated"] + c["parse"] > lim["stratum_fraction"] * c["prompts"]]  # fmt: skip
    if over:
        raise ReplayRefused("too many replies dropped: " + "; ".join(over) + f"; truncated {truncated}; parse "
                            + "; ".join(f"{d['id']}: {d['reason']}" for d in parse[:10]),
                            counts={k: v for k, v in got.items() if k != "rows"})
    return got


def dumps(rows: Iterable[Mapping]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()


# ---- the file judge_sft trains on ----------------------------------------------------------------------------------


def combine(replay: bytes, judge: bytes) -> bytes:
    """The replay rows, then the judge rows, as one JSONL file (each part ends with a newline)."""
    parts = [p if p.endswith(b"\n") else p + b"\n" for p in (replay, judge) if p.strip()]
    return b"".join(parts)


def halo_load(paths: list[str], conversation_field: str = "messages", tools_field: str = "tools",
              test_size: float | None = 0.01) -> dict:
    """Halo's own loader on ``paths``, as judge_sft.yaml configures it. Returns the split sizes; raises on a refusal."""
    from halo.data.sources.loading import load_datasets

    ds = load_datasets(paths, test_size, None, conversation_field=conversation_field,
                       template_columns={"tools_field": tools_field})
    return {"train": len(ds["train"]), "test": len(ds["test"]), "messages": str(ds["train"].features[conversation_field])}


def pinned_prompts() -> tuple[Path, str, list[str]]:
    """inputs.json ``replay_prompts``: the prompts file's path in the work tree, its sha256 and the pinned strata."""
    spec = json.loads(INPUTS.read_text())["replay_prompts"]
    return WORK / spec["path"], spec["sha256"], spec["strata"]


def replay_binding_problems(replay: Path, prompts: Path, strata: Iterable[str]) -> list[str]:
    """A replay rows file carries the prompt id, not the stratum: each row must be a prompt of ``prompts`` whose stratum
    is one of ``strata``, so a row from another prompt set (the 320 file's math) is refused."""
    stratum = {}
    for line in lines_of(prompts):
        if line.strip():
            row = json.loads(line)
            stratum[row.get("id")] = row.get("stratum")
    strata, out = set(strata), []
    for n, line in enumerate(lines_of(replay), 1):
        rid = json.loads(line).get("id")
        if rid not in stratum:
            out.append(f"replay rows line {n}: id {rid!r} is not a prompt of the replay prompts file")
        elif stratum[rid] not in strata:
            out.append(f"replay rows line {n}: id {rid!r} is a prompt in stratum {stratum[rid]!r}, not one inputs.json "
                       "replay_prompts.strata names")
    return out


def check(judge: Path, replay: Path, out: Path | None = None, *, prompts: Path | None = None,
          strata: Iterable[str] | None = None) -> dict:
    """Both inputs row by row, the replay rows bound to ``prompts`` and ``strata`` (:func:`replay_binding_problems`),
    then Halo's loader on combine(replay, judge). The command line always binds (to inputs.json's pinned file by
    default); a library call without ``prompts`` skips the binding and its result says so (``prompts_sha256`` null)."""
    problems = file_problems(judge, "judge rows") + file_problems(replay, "replay rows")
    if not problems and prompts is not None:
        problems += replay_binding_problems(replay, prompts, strata or [])
    result: dict = {"schema_sha256": hashlib.sha256(SCHEMA.read_bytes()).hexdigest(),
                    "prompts_sha256": hashlib.sha256(prompts.read_bytes()).hexdigest() if prompts else None,
                    "problems": problems}
    if problems:
        return result
    data = combine(replay.read_bytes(), judge.read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        path = out or Path(tmp) / "messages.jsonl"
        path.write_bytes(data)
        try:
            result["halo"] = halo_load([str(path)])
        except Exception as e:  # noqa: BLE001  (Halo's refusal, reported as is)
            problems.append(f"Halo's loader refuses the combined file: {type(e).__name__}: {str(e)[:1500]}")
    result["combined_sha256"] = hashlib.sha256(data).hexdigest()
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="check both inputs against the schema, then load combine() under Halo")
    c.add_argument("judge", type=Path)
    c.add_argument("replay", type=Path)
    c.add_argument("--out", type=Path, default=None, help="also keep the combined file here")
    c.add_argument("--prompts", type=Path, default=None,
                   help="the replay prompts file the rows came from (default: inputs.json's, checked against its pin)")
    args = ap.parse_args(argv)
    path, sha, strata = pinned_prompts()
    if args.prompts is None and hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        print(json.dumps({"problems": [f"{path.name}: not the replay prompts inputs.json pins ({sha[:12]})"]}))
        return 1
    result = check(args.judge, args.replay, args.out, prompts=args.prompts or path, strata=strata)
    print(json.dumps(result))  # one line, the last: Halo's loader logs to stdout before it
    return 1 if result["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
