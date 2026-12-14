"""Render SFT rows with Halo's chat templates and check what the trainer will see.

    HALO_ROOT=<halo checkout> python scripts/check_sft_render.py data/sft-v1

For each render (``qwen.jsonl`` with the Qwen3 reasoning-effort template, ``gptoss.jsonl`` with harmony) every row
must render, contain the config's assistant marker, and end its last marked span with the row's final answer; the
rendered length (characters / 3.5 as a token estimate, or the tokenizer's count with --tokenizer) must fit
``--max_tokens``. Prints a summary and the first problems; exits non-zero on any problem.

Needs jinja2 (and transformers for --tokenizer); reads the templates from $HALO_ROOT/jinja-templates.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

RENDERS = {
    "qwen": ("qwen3/qwen3-reasoning-effort.jinja", "<|im_start|>assistant\n", {}),
    "gptoss": ("gpt-oss/gpt-oss-harmony.jinja", "<|start|>assistant<|channel|>final<|message|>", {}),
}


def environment():
    from jinja2.ext import loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])

    def raise_exception(message):
        raise ValueError(message)

    env.filters["tojson"] = lambda value, indent=None, ensure_ascii=False: json.dumps(value, indent=indent, ensure_ascii=ensure_ascii)
    env.globals.update(raise_exception=raise_exception, strftime_now=lambda fmt: "2026-12-01")
    return env


def conversation(row: dict) -> list[dict]:
    out = []
    for m in row["messages"]:
        message = {"role": m["role"], "content": m.get("content") or ""}
        if m.get("thinking"):
            message["thinking"] = m["thinking"]
            message["reasoning_content"] = m["thinking"]
        if m.get("tool_calls"):
            message["tool_calls"] = [
                {**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"] or "{}")}} for c in m["tool_calls"]
            ]
        if m.get("tool_call_id"):
            message["tool_call_id"] = m["tool_call_id"]
        out.append(message)
    return out


def check(rows: list[dict], template, marker: str, *, max_tokens: int, count) -> tuple[list[str], list[int]]:
    problems, lengths = [], []
    for row in rows:
        kwargs = {"messages": conversation(row), "add_generation_prompt": False}
        tools = json.loads(row.get("tools") or "null")
        if tools:
            kwargs["tools"] = tools
        if row.get("reasoning_effort"):
            kwargs["reasoning_effort"] = row["reasoning_effort"]
        try:
            text = template.render(**kwargs)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{row['id']}: render failed: {exc}")
            continue
        if marker not in text:
            problems.append(f"{row['id']}: no assistant marker {marker!r}: nothing would be trained")
            continue
        final = row["messages"][-1]["content"].strip()
        if final[:200] not in text.rsplit(marker, 1)[1]:
            problems.append(f"{row['id']}: the last marked span does not hold the final answer")
        tokens = count(text)
        lengths.append(tokens)
        if tokens > max_tokens:
            problems.append(f"{row['id']}: {tokens} tokens > {max_tokens}")
    return problems, lengths


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("dir")
    p.add_argument("--max_tokens", type=int, default=8192)
    p.add_argument("--tokenizer", default=None, help="HF tokenizer id for exact counts (default: chars / 3.5)")
    args = p.parse_args(argv)
    root = Path(os.environ.get("HALO_ROOT", "")) / "jinja-templates"
    if not root.is_dir():
        raise SystemExit("set HALO_ROOT to a Halo checkout (its jinja-templates/ holds the chat templates)")
    count = lambda text: int(len(text) / 3.5)  # noqa: E731
    if args.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        count = lambda text: len(tok(text, add_special_tokens=False)["input_ids"])  # noqa: E731
    env = environment()
    failed = False
    for name, (template_path, marker, _) in RENDERS.items():
        path = Path(args.dir) / f"{name}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
        template = env.from_string((root / template_path).read_text(encoding="utf-8"))
        problems, lengths = check(rows, template, marker, max_tokens=args.max_tokens, count=count)
        lengths.sort()
        p50 = lengths[len(lengths) // 2] if lengths else 0
        print(f"{name}: {len(rows)} rows, {len(problems)} problems, tokens p50 {p50} max {lengths[-1] if lengths else 0}")
        for line in problems[:10]:
            print(f"  {line}")
        failed |= bool(problems)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
