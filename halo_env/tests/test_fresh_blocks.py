"""The fresh blocks a grader may draw the held-out eval at (eval_command --fresh_block, GRADERPATH gap 8) hold no seed
any eval, training set or teacher tool has used: their prompt seeds and unseen pools are disjoint from every spec eval
item, the climb, GRPO-test and dev blocks, the teachers' ranges, the final-number set and every training seed."""
from __future__ import annotations

import json
import re
from pathlib import Path

from halo_env import backends, dataset
from halo_env.eval_command import FRESH_BLOCKS

SPEC = Path(__file__).resolve().parents[1] / "cards" / "eval-q3b" / "spec.json"
TEACHER_RANGES = (range(1_500_000, 1_503_000), range(1_600_000, 1_604_000))  # gold_judge.py, judge_confidence.py


def _span(blocks: range) -> tuple[range, range]:
    first, last = dataset._eval_block_ranges(blocks.start), dataset._eval_block_ranges(blocks.stop - 1)
    return range(first[0].start, last[0].stop), range(first[1].start, last[1].stop)


PROMPTS, UNSEEN = _span(FRESH_BLOCKS)


def test_the_fresh_blocks_are_700_to_899():
    assert (FRESH_BLOCKS.start, FRESH_BLOCKS.stop) == (700, 900)
    assert (PROMPTS.start, PROMPTS.stop) == (1_700_000, 1_900_000)


def test_no_spec_eval_item_has_a_seed_in_a_fresh_block():
    spec = json.loads(SPEC.read_text())
    for name, ev in spec["evals"].items():
        for item in ev["items"]:
            assert item["prompt_seed"] not in PROMPTS, (name, item["id"])
            assert not any(int(u) in UNSEEN for u in item["unseen_seeds"]), (name, item["id"])


def test_the_fresh_blocks_miss_every_other_named_range():
    named = [dataset._eval_block_ranges(b) for b in (dataset.CLIMB_EVAL_SEED, dataset.GRPO_TEST_SEED, 400)]
    named += [(r, range(backends.unseen_seed_pool(r.start)[0], backends.unseen_seed_pool(r.stop - 1)[-1] + 1)) for r in TEACHER_RANGES]
    named += [(backends.FINAL_PROMPT_SEEDS, backends.FINAL_UNSEEN_SEEDS), (dataset.TRAIN_PROMPT_SEEDS, dataset.TRAIN_UNSEEN_SEEDS)]
    for prompts, unseen in named:
        for a, b in ((prompts, PROMPTS), (unseen, UNSEEN), (prompts, UNSEEN), (unseen, PROMPTS)):
            assert a.stop <= b.start or b.stop <= a.start, (a, b)


def test_the_card_lists_every_spent_block_with_its_purpose():
    from halo_env.eval_command import SPENT_BLOCKS

    card = (SPEC.parent / "README.md").read_text()
    head = "Spent blocks (`eval_command.SPENT_BLOCKS`; the command refuses them):"
    assert card.count(head) == 1
    table = card.split(head, 1)[1].lstrip("\n").split("\n\n", 1)[0].splitlines()  # the table under its heading only
    assert table[0].startswith("| block | spent on |") and set(table[1]) <= set("|-")
    rows = {}
    for line in table[2:]:
        block, purpose = (c.strip() for c in line.strip("|").split("|")[:2])
        rows[int(block)] = purpose
    assert set(SPENT_BLOCKS) <= set(FRESH_BLOCKS)
    assert rows == {b: f"spent: {s['purpose']}" for b, s in SPENT_BLOCKS.items()}
