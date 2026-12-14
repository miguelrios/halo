"""Helpers shared with :mod:`halo_env.sft_build` (target compaction, the label plan) and a gold-row builder kept for
local replay checks only.

Curated gold was written with a closed model, so it is never training data: ``python -m halo_env.sft_data`` refuses
to write rows, and the SFT set comes from :mod:`halo_env.sft_build` (composed families, verified open-teacher
workflows, general rows). What follows describes the row shape both builders share.

The gold workflows are the hand-compiled references (one per train and dev family; none exist for the held-out
families). Only ``train`` families are used, so dev stays a model-selection set and held-out stays unseen. Each target
is written the way the compile prompt asks the model to write it: the result schemas the host attaches (``R_<tool>``,
equal to the tool's ``returns``) are stripped, and :func:`halo_env.backends.attach_result_schemas` restores the exact
gold document, so a target earns what the gold earns.

For gpt-oss under its harmony template (``--thinking plan --reasoning_effort low``), an assistant turn renders in the
final channel only when it carries reasoning: the row then carries ``thinking``, a one-line plan made from the
workflow's own node labels. It sits before the completion marker, so it conditions the answer and is never trained on;
it only makes the SFT render match the served one (developer instructions, analysis then final).

Every row of one family has the same target and differs only in the run's input values, so the rows teach the format
and the decomposition, not item-specific values (the gold carries none). With 20 families this is a small corpus:
a warm start for GRPO, not a substitute for it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from halo_env import backends
from halo_env.dataset import prompt_seeds, write_jsonl
from halo_env.reward import iter_nodes
from halo_env.prompt import PROMPT_VERSION, build_compile_system_prompt, compact_json, render_compile_user_prompt

SFT_SPLITS = ("train",)
# Prompt seeds from the last training block, so the default GRPO rows (--seed 0) show other instances.
DEFAULT_SFT_SEED = 9


def default_gold_dir(worlds: Any) -> Path:
    """``gold/`` beside the ``halo_worlds`` package, where the worlds keep it."""
    return Path(worlds.__file__).resolve().parent.parent / "gold"


def compact_target(family: Any, gold: dict) -> dict:
    """The gold workflow as the model writes it; raises when the host's attach step would not restore it."""
    returns = {t.name: getattr(t, "returns", None) for t in family.tools}
    compact = backends.strip_result_schemas(gold, returns)
    if backends.attach_result_schemas(compact, returns) != gold:
        raise ValueError(f"{family.id}: the stripped gold does not round-trip through attach_result_schemas")
    return compact


def label_plan(workflow: dict) -> str:
    """The workflow's node labels in execution order, as a one-line plan."""
    labels = [n["label"] for n in iter_nodes(workflow["root"]) if n.get("label")]
    return "Plan: " + "; ".join(labels) + "."


def build_sft_rows(
    worlds: Any,
    gold_dir: Path,
    n: int,
    *,
    seed: int = DEFAULT_SFT_SEED,
    thinking: str | None = None,
    reasoning_effort: str | None = None,
) -> list[dict[str, Any]]:
    """One row per (train family with a gold file, prompt seed): ``messages`` [system, user, assistant].
    ``thinking="plan"`` adds :func:`label_plan` as the assistant turn's ``thinking``; ``reasoning_effort`` adds that
    column (a config names it in ``reasoning_effort_field``)."""
    if thinking not in (None, "plan"):
        raise ValueError(f"thinking must be None or 'plan', got {thinking!r}")
    system = build_compile_system_prompt()
    rows = []
    for family in worlds.families("train"):
        path = Path(gold_dir) / f"{family.id}.json"
        if not path.exists():
            continue
        compact = compact_target(family, json.loads(path.read_text(encoding="utf-8")))
        target = compact_json(compact)
        assistant = {"role": "assistant", "content": target}
        if thinking == "plan":
            assistant["thinking"] = label_plan(compact)
        for prompt_seed in prompt_seeds(seed, n, purpose="train"):
            user = render_compile_user_prompt(backends.task_spec(family, family.sample(prompt_seed)))
            row = {
                "id": f"{family.id}/{prompt_seed}",
                "family_id": family.id,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}, dict(assistant)],
                "prompt_version": PROMPT_VERSION,
            }
            if reasoning_effort:
                row["reasoning_effort"] = reasoning_effort
            rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--worlds", default="halo_worlds")
    parser.add_argument("--gold_dir", default=None, help="default: gold/ beside the halo_worlds package")
    parser.add_argument("--n", type=int, default=24, help="prompt seeds per family")
    parser.add_argument("--seed", type=int, default=DEFAULT_SFT_SEED, help="training seed block (0..9)")
    parser.add_argument("--thinking", choices=("plan",), default=None, help="gpt-oss harmony: a label plan as reasoning")
    parser.add_argument("--reasoning_effort", default=None, help="a reasoning_effort column (gpt-oss: low)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    raise SystemExit("curated gold is not training data (it was written with a closed model); build SFT rows with "
                     "python -m halo_env.sft_build, which uses composed families and verified open-teacher workflows")
    worlds = backends.load_worlds(args.worlds)
    gold_dir = Path(args.gold_dir) if args.gold_dir else default_gold_dir(worlds)
    rows = build_sft_rows(worlds, gold_dir, args.n, seed=args.seed, thinking=args.thinking, reasoning_effort=args.reasoning_effort)
    if not rows:
        raise SystemExit(f"no gold workflows for train families under {gold_dir}")
    write_jsonl(rows, args.out)
    families = len({r["family_id"] for r in rows})
    print(f"wrote {len(rows)} rows ({families} families x {args.n}) to {args.out}")


if __name__ == "__main__":
    main()
