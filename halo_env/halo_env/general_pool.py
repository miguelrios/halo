"""General-capability rows for the SFT mix: prompts and answers from permissively licensed open datasets.

    python -m halo_env.general_pool fetch --per_category 80 --out data/general-pool.jsonl
    python -m halo_env.general_pool harmony --pool data/general-pool.jsonl --base_url URL --model gpt-oss-120b \
        --out data/general-pool.harmony.jsonl

The compile rows alone would move the model toward answering everything with workflow JSON; the judges re-run a
general-capability check (instruction following, knowledge, math, tool use) and disqualify a large drop. These rows
replay ordinary behaviour in each of those four areas.

Sources (every response written by an open-weights model; no closed model's output is in the set):

| category | dataset | license | responses by |
| --- | --- | --- | --- |
| instruction_following | HuggingFaceTB/smoltalk, smol-constraints | Apache-2.0 | Qwen2.5-72B-Instruct (decontaminated against IFEval upstream) |
| math | nvidia/Nemotron-Post-Training-Dataset-v1, math | CC-BY-4.0 | DeepSeek-R1-0528 / Qwen3-235B-A22B |
| knowledge | nvidia/Nemotron-Post-Training-Dataset-v1, stem | CC-BY-4.0 | DeepSeek-R1-0528 / Qwen3-235B-A22B |
| tool_use | nvidia/Nemotron-Post-Training-Dataset-v1, tool_calling | CC-BY-4.0 | Qwen3-235B-A22B |

``fetch`` reads rows through the Hugging Face dataset viewer API (standard library, no token) at seeded random
offsets and keeps single-question rows that fit the length budget. Reasoning (``<think>``) is split off: the Qwen
rows are trained thinking-off, so they keep the final answer only. Nemotron's chat split is not used: most of its
prompts are left empty for the user to fetch from lmsys-chat-1m, whose license does not allow redistribution.

``harmony`` re-answers each prompt with a gpt-oss model at low reasoning effort, for the gpt-oss SFT render. The
harmony template puts an assistant turn in the final channel (the one trained on) only when it carries reasoning, and
gpt-oss's own low-effort reasoning and answer style is the closest replay of the behaviour to keep. A tool-use row
keeps the upstream conversation up to the last tool result and re-answers the final turn only.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

VIEWER = "https://datasets-server.huggingface.co/rows"
USER_AGENT = "halo-env-general-pool"

NEMOTRON = "nvidia/Nemotron-Post-Training-Dataset-v1"
SMOLTALK = "HuggingFaceTB/smoltalk"

# category -> (dataset, config, split, row count at the time of writing, converter name)
SOURCES: dict[str, tuple[str, str, str, int, str]] = {
    "instruction_following": (SMOLTALK, "smol-constraints", "train", 34_424, "smoltalk"),
    "math": (NEMOTRON, "default", "math", 2_044_407, "nemotron"),
    "knowledge": (NEMOTRON, "default", "stem", 20_662_167, "nemotron"),
    "tool_use": (NEMOTRON, "default", "tool_calling", 310_051, "nemotron_tools"),
}
LICENSES = {SMOLTALK: "Apache-2.0", NEMOTRON: "CC-BY-4.0"}
GENERATORS = {SMOLTALK: "Qwen/Qwen2.5-72B-Instruct"}

MAX_PROMPT_CHARS = 6_000
MAX_ANSWER_CHARS = 6_000
MIN_ANSWER_CHARS = 20
MAX_TOTAL_CHARS = 16_000  # ~4k tokens: fits the 8k SFT window beside the gpt-oss reasoning

_THINK = re.compile(r"^\s*<think>(.*?)</think>\s*", re.DOTALL)


def split_think(text: str | None) -> tuple[str, str]:
    """``(reasoning, answer)`` of a reply that may open with a ``<think>`` block."""
    text = text or ""
    match = _THINK.match(text)
    if not match:
        return "", text.strip()
    return match.group(1).strip(), text[match.end() :].strip()


def _clean_assistant(message: Mapping[str, Any]) -> dict[str, Any]:
    _, answer = split_think(message.get("content"))
    out: dict[str, Any] = {"role": "assistant", "content": answer}
    calls = message.get("tool_calls") or []
    if calls:
        out["tool_calls"] = [
            {"id": c.get("id") or f"call_{i}", "type": "function",
             "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
            for i, c in enumerate(calls)
        ]  # fmt: skip
    return out


def _sized(messages: list[dict[str, Any]], tools: Any = None) -> bool:
    users = [m for m in messages if m["role"] == "user"]
    final = messages[-1]
    if not users or not users[0]["content"].strip() or len(users[0]["content"]) > MAX_PROMPT_CHARS:
        return False
    if final["role"] != "assistant" or final.get("tool_calls"):
        return False
    if not (MIN_ANSWER_CHARS <= len(final["content"]) <= MAX_ANSWER_CHARS):
        return False
    total = sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or "")) for m in messages)
    return total + len(json.dumps(tools or "")) <= MAX_TOTAL_CHARS


def convert_smoltalk(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """One user turn and its answer; smol-constraints rows are single-turn."""
    msgs = row.get("messages") or []
    if len(msgs) < 2 or msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant":
        return None
    messages = [{"role": "user", "content": msgs[0]["content"]}, _clean_assistant(msgs[1])]
    return {"messages": messages, "tools": None, "generator": GENERATORS[SMOLTALK], "license": LICENSES[SMOLTALK]} if _sized(messages) else None


def _row_license(row: Mapping[str, Any]) -> str | None:
    text = str(row.get("license") or "").replace(" ", "").upper()
    return "CC-BY-4.0" if text in ("CCBY4.0", "CC-BY-4.0") else None


def convert_nemotron(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """The first question and its answer (reasoning split off)."""
    license_ = _row_license(row)
    msgs = [m for m in row.get("messages") or [] if m["role"] != "system"]
    if not license_ or len(msgs) < 2 or msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant" or msgs[1].get("tool_calls"):
        return None
    messages = [{"role": "user", "content": msgs[0]["content"]}, _clean_assistant(msgs[1])]
    if not _sized(messages):
        return None
    return {"messages": messages, "tools": None, "generator": row.get("generator"), "license": license_}


def convert_nemotron_tools(row: Mapping[str, Any], *, keep_direct_answers: bool = False) -> dict[str, Any] | None:
    """The first user request through its tool calls and results, up to the first answer after a tool result.

    A row whose first assistant turn answers without calling a tool (it declines the tools, or asks for what a call
    would need) is refused unless ``keep_direct_answers``; then it is kept as that request and answer, with the tools
    offered. Off by default, so the pool the default build samples is unchanged."""
    license_ = _row_license(row)
    try:
        tools = json.loads(row.get("metadata") or "{}").get("tools")
    except json.JSONDecodeError:
        return None
    msgs = [m for m in row.get("messages") or [] if m["role"] != "system"]
    if not license_ or not tools or not msgs or msgs[0]["role"] != "user":
        return None
    out: list[dict[str, Any]] = [{"role": "user", "content": msgs[0]["content"]}]
    saw_tool = False
    for message in msgs[1:]:
        if message["role"] == "user":
            return None  # a second user turn before the first answer that used a tool result
        if message["role"] == "tool":
            saw_tool = True
            out.append({"role": "tool", "content": message.get("content") or "", "tool_call_id": message.get("tool_call_id")})
            continue
        assistant = _clean_assistant(message)
        out.append(assistant)
        if not assistant.get("tool_calls"):
            if not saw_tool and not (keep_direct_answers and len(out) == 2):
                return None
            break
    else:
        return None
    if not _sized(out, tools):
        return None
    _link_tool_results(out)
    return {"messages": out, "tools": tools, "generator": row.get("generator"), "license": license_}


def _link_tool_results(messages: list[dict[str, Any]]) -> None:
    """Give each tool result the id of the call it answers (in order), where the upstream row left it out."""
    pending: list[str] = []
    for message in messages:
        if message.get("tool_calls"):
            pending = [c["id"] for c in message["tool_calls"]]
        elif message["role"] == "tool":
            if not message.get("tool_call_id") and pending:
                message["tool_call_id"] = pending[0]
            if pending:
                pending.pop(0)
            if not message.get("tool_call_id"):
                message.pop("tool_call_id", None)


CONVERTERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any] | None]] = {
    "smoltalk": convert_smoltalk,
    "nemotron": convert_nemotron,
    "nemotron_tools": convert_nemotron_tools,
}


def fetch_rows(dataset: str, config: str, split: str, offset: int, length: int = 100, timeout: float = 90.0) -> list[dict]:
    query = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    request = urllib.request.Request(f"{VIEWER}?{query}", headers={"User-Agent": USER_AGENT})
    attempts = 7
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.load(response)
            return [dict(r["row"], _row_idx=r["row_idx"]) for r in body.get("rows", [])]
        except Exception as exc:  # noqa: BLE001 - the viewer API is flaky under load; retry, then give up loudly
            if attempt == attempts - 1:
                raise RuntimeError(f"dataset viewer: {dataset}/{split}@{offset}: {exc}") from exc
            wait = 2.0 * (attempt + 1)
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:  # rate limited: back off for real
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait = float(retry_after) if retry_after and retry_after.isdigit() else 30.0 * (attempt + 1)
            time.sleep(min(wait, 300.0))
    return []


def build_pool(
    per_category: int,
    *,
    seed: int = 0,
    categories: Iterable[str] = tuple(SOURCES),
    fetch: Callable[..., list[dict]] = fetch_rows,
    max_pages: int = 80,
    per_page: int = 8,
    log: Callable[[str], None] = lambda s: print(s, file=sys.stderr),
    keep_direct_answers: bool = False,
) -> list[dict[str, Any]]:
    """``per_category`` converted rows per category from seeded random 100-row pages: at most ``per_page`` from one page
    (neighbouring rows of a split often share a source or topic) and one row per prompt."""
    pool: list[dict[str, Any]] = []
    for category in categories:
        dataset, config, split, total, converter = SOURCES[category]
        rng = random.Random(f"{seed}/{category}")
        kept: list[dict[str, Any]] = []
        prompts: set[str] = set()
        for page in range(max_pages):
            if len(kept) >= per_category:
                break
            offset = rng.randrange(max(1, total - 100))
            from_page = 0
            for row in fetch(dataset, config, split, offset):
                if from_page >= per_page:
                    break
                if keep_direct_answers and converter == "nemotron_tools":
                    converted = convert_nemotron_tools(row, keep_direct_answers=True)
                else:
                    converted = CONVERTERS[converter](row)
                if converted is None:
                    continue
                prompt = converted["messages"][0]["content"]
                if prompt in prompts:
                    continue
                prompts.add(prompt)
                kept.append({
                    "id": f"{category}/{split}/{row['_row_idx']}",
                    "category": category,
                    "source": {"dataset": dataset, "config": config, "split": split, "row_idx": row["_row_idx"],
                               "uuid": row.get("uuid"), "license": converted["license"], "generator": converted["generator"]},
                    "messages": converted["messages"],
                    "tools": converted["tools"],
                })  # fmt: skip
                from_page += 1
                if len(kept) >= per_category:
                    break
            log(f"{category}: page {page + 1}, {len(kept)}/{per_category}")
        if len(kept) < per_category:
            log(f"{category}: only {len(kept)} rows after {max_pages} pages")
        pool += kept
    return pool


# --- harmony re-answers ----------------------------------------------------------------------------------------------


def _reasoning_of(message: Mapping[str, Any]) -> str:
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def reanswer(row: Mapping[str, Any], client: Any, *, model: str, reasoning_effort: str = "low", max_tokens: int = 4096,
             extra_body: Mapping[str, Any] | None = None) -> dict[str, Any] | None:  # fmt: skip
    """The row with its final assistant turn re-answered by ``model``: ``content`` plus ``thinking``. None when the
    model answers with a tool call, no text, no reasoning, or text over the answer budget."""
    prefix = [dict(m) for m in row["messages"][:-1]]
    body: dict[str, Any] = {"model": model, "messages": prefix, "max_tokens": max_tokens, "reasoning_effort": reasoning_effort}
    if row.get("tools"):
        body["tools"] = row["tools"]
    body.update(extra_body or {})
    reply = client.create(**body)
    message = (reply.get("choices") or [{}])[0].get("message") or {}
    content = (message.get("content") or "").strip()
    thinking = _reasoning_of(message)
    if message.get("tool_calls") or not content or not thinking or len(content) > MAX_ANSWER_CHARS:
        return None
    out = dict(row)
    out["messages"] = [*prefix, {"role": "assistant", "content": content, "thinking": thinking}]
    out["source"] = dict(row["source"], answer_generator=model, reasoning_effort=reasoning_effort)
    return out


def reanswer_pool(pool: list[dict[str, Any]], client: Any, *, model: str, max_workers: int = 8, **kwargs: Any) -> list[dict[str, Any]]:
    from concurrent.futures import ThreadPoolExecutor

    def one(row):
        try:
            return reanswer(row, client, model=model, **kwargs)
        except Exception as exc:  # noqa: BLE001 - one failed request drops one row, recorded by the caller's count
            print(f"{row['id']}: {exc}", file=sys.stderr)
            return None

    with ThreadPoolExecutor(max_workers=max_workers) as pool_exec:
        answers = list(pool_exec.map(one, pool))
    return [a for a in answers if a is not None]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    # "\n" only: str.splitlines also breaks at U+2028, U+0085 and others, which json.dumps leaves raw in strings.
    path = Path(path)
    if path.suffix == ".gz":
        import gzip

        text = gzip.decompress(path.read_bytes()).decode("utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.split("\n") if line.strip()]


def write_jsonl(rows: Iterable[Mapping[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="sample the pool from the dataset viewer API")
    f.add_argument("--per_category", type=int, default=80)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--categories", nargs="*", default=list(SOURCES), choices=list(SOURCES))
    f.add_argument("--keep_direct_answers", action="store_true",
                   help="tool_use: also keep rows whose first reply answers without a tool call (off by default)")
    f.add_argument("--out", required=True)
    h = sub.add_parser("harmony", help="re-answer the pool with a gpt-oss model (reasoning + final answer)")
    h.add_argument("--pool", required=True)
    h.add_argument("--base_url", required=True)
    h.add_argument("--model", required=True)
    h.add_argument("--reasoning_effort", default="low")
    h.add_argument("--max_workers", type=int, default=8)
    h.add_argument("--extra_body", default="{}", help="JSON merged into every request")
    h.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        pool = build_pool(args.per_category, seed=args.seed, categories=args.categories,
                          keep_direct_answers=args.keep_direct_answers)
        write_jsonl(pool, args.out)
        counts = {c: sum(r["category"] == c for r in pool) for c in args.categories}
        print(f"wrote {len(pool)} rows to {args.out}: {counts}")
        return
    from halo_env.lite import ChatClient

    pool = read_jsonl(args.pool)
    client = ChatClient(args.base_url, timeout=300.0)
    rows = reanswer_pool(pool, client, model=args.model, max_workers=args.max_workers,
                         reasoning_effort=args.reasoning_effort, extra_body=json.loads(args.extra_body))  # fmt: skip
    write_jsonl(rows, args.out)
    print(f"re-answered {len(rows)}/{len(pool)} rows with {args.model} to {args.out}")


if __name__ == "__main__":
    main()
