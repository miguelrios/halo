#!/usr/bin/env python
"""Real token counts of the compile prompt with each model's tokenizer (offline: tokenizers must be in the HF cache).

    python halo_env/scripts/measure_prompt_tokens.py Qwen/Qwen3-8B unsloth/gpt-oss-20b-BF16

Prints, per tokenizer: the system prompt alone, with two few-shot examples, the largest and median user prompt over
every real family, and the SFT targets (gold workflows as the model writes them).
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for path in (HERE.parent, HERE.parent.parent / "worlds", HERE.parent.parent / "bridge"):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

from halo_env import backends  # noqa: E402
from halo_env.prompt import (  # noqa: E402
    COMPILE_SYSTEM_PROMPT,
    build_compile_system_prompt,
    estimate_tokens,
    load_fewshot,
    render_compile_user_prompt,
    select_fewshot,
)


def main(names: list[str]) -> None:
    import halo_worlds
    from transformers import AutoTokenizer

    from halo_env.sft_data import compact_target, default_gold_dir

    families = halo_worlds.families()
    users = {f.id: render_compile_user_prompt(backends.task_spec(f, f.sample(0))) for f in families}
    gold_dir = default_gold_dir(halo_worlds)
    targets = [
        json.dumps(compact_target(f, json.loads((gold_dir / f"{f.id}.json").read_text())), separators=(",", ":"))
        for f in families
        if (gold_dir / f"{f.id}.json").exists()
    ]
    few = build_compile_system_prompt(select_fewshot(load_fewshot(), 2, family_id=None, app=None))
    rows = [("estimate (chars/3)", estimate_tokens)]
    for name in names:
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        rows.append((name, lambda text, tok=tok: len(tok.encode(text, add_special_tokens=False))))
    print("| tokenizer | system | system + 2 examples | user median | user max (family) | zero-shot max | few-shot max | target median | target max |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, count in rows:
        user_counts = {fid: count(text) for fid, text in users.items()}
        worst = max(user_counts, key=user_counts.get)
        sys_n, few_n = count(COMPILE_SYSTEM_PROMPT), count(few)
        t = [count(x) for x in targets] or [0]
        print(
            f"| {name} | {sys_n} | {few_n} | {int(statistics.median(user_counts.values()))} | {user_counts[worst]} ({worst}) "
            f"| {sys_n + user_counts[worst]} | {few_n + user_counts[worst]} | {int(statistics.median(t))} | {max(t)} |"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
