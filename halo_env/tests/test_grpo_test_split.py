"""The GRPO test split (the in-run eval that picks a checkpoint) never holds a climb item: dev families at their own
eval seed block, apart from the climb eval (seed 0, halo_env/cards/eval-q3b) and the final-number set (900..999)."""
from __future__ import annotations

import pytest

from halo_env import backends, dataset

worlds = pytest.importorskip("halo_worlds")


def _seeds(rows):
    return {r["prompt_seed"] for r in rows} | {s for r in rows for s in r["unseen_seeds"]}


def test_the_test_split_is_disjoint_from_the_climb_items():
    splits = dataset.build_grpo_splits(worlds, 1, 2, k_unseen=4, format="js")
    climb, _ = dataset.eval_rows(worlds, ["dev", "train"], 5, seed=dataset.CLIMB_EVAL_SEED, k_unseen=4, ambiguous_n=6, format="js")
    assert climb and not _seeds(splits["test"]) & _seeds(climb)
    block = dataset.EVAL_SEED_BASE + dataset.GRPO_TEST_SEED * dataset.SEED_BLOCK
    assert {r["prompt_seed"] for r in splits["test"]} == {block, block + 1}
    assert dataset.GRPO_TEST_SEED not in (dataset.CLIMB_EVAL_SEED, *range(900, 1000))


def test_the_train_rows_do_not_move():
    splits = dataset.build_grpo_splits(worlds, 1, 1, k_unseen=4, format="js")
    assert splits["train"] == dataset.build_rows(worlds, "train", 1, seed=0, k_unseen=4, purpose="train", format="js",
                                                 max_noop=dataset.TRAIN_MAX_NOOP)  # fmt: skip


@pytest.mark.parametrize("test_seed", [0, 950])
def test_a_test_block_on_climb_or_final_seeds_is_refused(test_seed):
    with pytest.raises(ValueError, match="climb|final-number"):
        dataset.build_grpo_splits(worlds, 1, 1, k_unseen=4, test_seed=test_seed)
    assert backends.FINAL_PROMPT_SEEDS  # the final block is refused by the builders themselves
