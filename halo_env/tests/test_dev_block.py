"""The expanded dev eval (keep rule v2, lead 12-02): 20 prompt seeds per dev family at eval block 400, disjoint from every
other eval block, the final-number set, the gold probe and every training seed. The items come from spec.json, so the
test reads what pair compares, not a recomputation."""
from __future__ import annotations

import json
from pathlib import Path

from halo_env import backends, dataset

SPEC = Path(__file__).resolve().parents[1] / "cards" / "eval-q3b" / "spec.json"
DEV_BLOCK = 400
# Blocks other tools draw instances from: (prompt or instance seeds, whether their unseen pools count too).
CLIMB = dataset.CLIMB_EVAL_SEED  # 0: the climb eval and its ambiguous slice
GRPO_TEST = dataset.GRPO_TEST_SEED  # 300: the GRPO in-run test split
TEACHER_RANGES = {
    "gold_judge": range(1_500_000, 1_503_000),  # results/teachers/tools/gold_judge.py samples instances here
    "judge_confidence": range(1_600_000, 1_604_000),  # results/teachers/tools/judge_confidence.py
}


def block(b: int) -> tuple[range, range]:
    """An eval block's prompt seeds (main rows and the ambiguous slice) and the span of their unseen pools."""
    lo = dataset.EVAL_SEED_BASE + b * dataset.SEED_BLOCK
    return range(lo, lo + dataset.SEED_BLOCK), range(backends.unseen_seed_pool(lo)[0], backends.unseen_seed_pool(lo + dataset.SEED_BLOCK - 1)[-1] + 1)


def dev_eval():
    return json.loads(SPEC.read_text())["evals"]["dev"]


def test_the_dev_eval_is_twenty_prompt_seeds_per_dev_family_at_block_400():
    ev = dev_eval()
    assert ev["meta_fixed"]["seed"] == DEV_BLOCK and ev["splits"] == ["dev"] and ev["meta_fixed"]["ambiguous_n"] == 0
    fams = {}
    for item in ev["items"]:
        assert item["split"] == "dev" and item["slice"] is None
        fams.setdefault(item["family_id"], []).append(item["prompt_seed"])
    assert len(fams) == 4 and all(len(s) == 20 for s in fams.values()) and len(ev["items"]) == 80
    curated = json.loads(SPEC.read_text())["evals"]["curated"]
    assert set(fams) == {i["family_id"] for i in curated["items"] if i["split"] == "dev"}


def test_every_block_400_seed_lies_outside_every_other_block_and_training():
    """Item by item, and the whole block: no prompt or unseen seed of block 400 lies in the climb block, the GRPO test
    block, the teacher tools' instance ranges, the gold probe's seeds, the final-number set or a training range."""
    spec = json.loads(SPEC.read_text())
    prompts, unseen = block(DEV_BLOCK)
    seeds = {s for i in dev_eval()["items"] for s in (i["prompt_seed"], *i["unseen_seeds"])}
    assert seeds and all(s in prompts or s in unseen for s in seeds)
    others = {
        "climb": block(CLIMB),
        "grpo_test": block(GRPO_TEST),
        **{name: (r, range(0)) for name, r in TEACHER_RANGES.items()},
        "gold_probe": (range(min(spec["gold_probe"]["seeds"]), max(spec["gold_probe"]["seeds"]) + 1), range(0)),
        "final": (backends.FINAL_PROMPT_SEEDS, backends.FINAL_UNSEEN_SEEDS),
        "training": (range(0, backends.TRAIN_SEED_LIMIT), range(0)),  # prompt seeds < 10,000, unseen in [100,000, 1M)
    }
    for name, (p, u) in others.items():
        for r in (p, u):
            hit = sorted(s for s in seeds if s in r)
            assert not hit, f"block {DEV_BLOCK} seeds {hit[:5]} lie in {name}"
            for mine in (prompts, unseen):
                assert mine.stop <= r.start or r.stop <= mine.start or not len(r), f"block {DEV_BLOCK} overlaps {name}"
    # the climb items themselves, by value
    climb_seeds = {s for i in spec["evals"]["curated"]["items"] for s in (i["prompt_seed"], *i["unseen_seeds"])}
    assert not seeds & climb_seeds
    assert all(dataset.eval_block_of(s) is None for s in seeds)  # none of the named reserved blocks
