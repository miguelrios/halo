"""Judged texts: the hand-written ones are for evaluation only, and items that training may see draw model-written ones.

Nothing here calls a model. The train files are read as committed.
"""

import json
import os
import pathlib
import random
import sys
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]

import halo_worlds  # noqa: E402
from halo_worlds import bank, compose  # noqa: E402
from halo_worlds.core import TRAIN_SEED_LIMIT  # noqa: E402

compose.composed(vetted=False)  # every declared app registers its questions
PROVENANCE = {"question", "intended", "between", "text", "blind", "model", "prompt_hash", "seed", "brief"}


def file_rows() -> list[dict]:
    return [json.loads(line) for file in sorted(bank.ROOT.glob(f"*/{bank.FILE}")) for line in file.read_text().splitlines()]


def plain(item) -> str:
    return item[1] if isinstance(item, tuple) else item


class Files(unittest.TestCase):
    def test_no_text_is_in_both_splits(self):
        hand = {bank.norm(t) for spec in bank.SPECS.values() for t in bank.eval_texts(spec)}
        written = {bank.norm(row["text"]) for row in file_rows()}
        self.assertGreater(len(hand), 1000)
        self.assertGreater(len(written), 1000)
        self.assertEqual(sorted(hand & written), [])

    def test_no_train_text_contains_a_hand_written_one(self):
        hand = [bank.norm(t) for spec in bank.SPECS.values() for t in bank.eval_texts(spec) if "{" not in t]
        hits = [(h, row["text"]) for row in file_rows() for h in hand if len(h) >= 20 and h in bank.norm(row["text"])]
        self.assertEqual(hits, [])

    def test_every_registered_label_has_train_texts(self):
        self.assertEqual(bank.missing(), [])

    def test_rows_carry_provenance_and_the_blind_label_agrees(self):
        seen = set()
        for row in file_rows():
            self.assertEqual(set(row) - {"examples"}, PROVENANCE, row)
            if "examples" in row:  # a top-up row: the writer was shown kept texts by the same open model, never hand-written ones
                self.assertEqual(row["examples"]["written_by"], row["model"])
                self.assertGreater(row["examples"]["shown"], 0)
            spec = bank.SPECS[row["question"]]
            self.assertIn(row["intended"], bank.labels(spec))
            answer = spec.get("extra", {}).get(row["intended"], {}).get("as", row["intended"])
            self.assertEqual(row["blind"]["answer"], answer, row)
            for question, yes_label in spec.get("also", {}).items():
                if row["intended"] != bank.UNCLEAR:
                    self.assertEqual(row["blind"][question], "yes" if row["intended"] == yes_label else "no", row)
            self.assertTrue(row["model"] and row["prompt_hash"] and isinstance(row["seed"], int))
            if row["intended"] == bank.UNCLEAR:
                self.assertEqual(len(row["between"]), 2)
                self.assertTrue(set(row["between"]) <= set(spec["options"]), row)
            key = (row["question"], bank.norm(row["text"]))
            self.assertNotIn(key, seen)
            seen.add(key)

    def test_slots_survive_in_template_texts(self):
        for row in file_rows():
            slots = bank.SPECS[row["question"]].get("slots")
            if slots:
                row["text"].format(**slots)  # no stray braces, no unknown placeholder
            else:
                self.assertNotIn("{", row["text"])


class Draws(unittest.TestCase):
    def sources(self, family, seeds) -> set:
        """Which source each drawn text of these items came from: 'train', 'hand', or 'both' for a text found in both."""
        got = set()
        real = bank.draw

        def spy(b, rng, question, label, pool):
            item = real(b, rng, question, label, pool)
            written = bank.rows().get(question, {}).get(label, [])
            got.add("both" if item in written and item in pool else "train" if item in written else "hand")
            return item

        with mock.patch.object(bank, "draw", spy):
            for seed in seeds:
                family.sample(seed)
        return got

    def judged(self, split):
        """Every family of the split with a judged text in its items, hand-written and composed alike."""
        every = [f for f in halo_worlds.families() if f.split == split] + [f for f in compose.composed(vetted=False) if f.split == split]
        return [f for f in every if any(f.sample(seed).labels for seed in range(8))]

    def test_every_judged_text_of_a_train_family_goes_through_the_bank(self):
        """A train family that picks its judged text some other way would train on hand-written texts unnoticed."""
        for f in self.judged("train"):
            for seed in range(20):
                drawn, real = [], bank.draw
                with mock.patch.object(bank, "draw", lambda *a: drawn.append(1) or real(*a)):
                    texts = {row["text"] for row in f.sample(seed).labels}
                self.assertGreaterEqual(len(drawn), len(texts), f"{f.id}#{seed}: {len(texts)} judged texts, {len(drawn)} draws")

    def test_train_items_draw_only_model_written_texts(self):
        families = self.judged("train")
        self.assertGreater(len(families), 30)
        for f in families:
            self.assertEqual(self.sources(f, range(60)), {"train"}, f.id)

    def test_eval_items_of_a_train_family_draw_only_hand_written_texts(self):
        for f in self.judged("train"):
            self.assertEqual(self.sources(f, range(TRAIN_SEED_LIMIT, TRAIN_SEED_LIMIT + 60)), {"hand"}, f.id)

    def test_dev_and_held_out_families_never_read_the_train_files(self):
        with mock.patch.object(bank, "rows", side_effect=AssertionError("an evaluation family read the train texts")):
            for f in halo_worlds.families():
                if f.split != "train":
                    for seed in (0, 1, 2, TRAIN_SEED_LIMIT):
                        f.sample(seed)

    def test_the_source_does_not_change_the_rest_of_an_item(self):
        """One rng.choice either way: the same seed has the same world apart from the judged text."""
        f = next(f for f in compose.composed(vetted=False) if f.plan.topic and f.plan.topic["on"][0] == "input")
        for seed in range(20):  # the hand-written path is reachable only by reproducing a record (a trainable bank never falls back)
            with mock.patch.object(bank, "rows", return_value={}), \
                    mock.patch.dict(os.environ, {"HALO_TEXT_BANK": "1017", "HALO_REPRODUCE_RECORD": "1"}):
                hand = f.sample(seed)
            written = f.sample(seed)
            self.assertEqual({k: v for k, v in hand.inputs.items() if k != "message"}, {k: v for k, v in written.inputs.items() if k != "message"})

    def test_expense_description_tails_of_training_items_share_no_wording_with_the_evaluation_ones(self):
        from halo_worlds.apps import billing

        words = lambda tails: {w for t in tails for w in bank.norm(t).split()}  # noqa: E731
        self.assertEqual(len(billing._DESC_TAIL_TRAIN), len(billing._DESC_TAIL))
        self.assertEqual(billing._DESC_TAIL_TRAIN.count(""), billing._DESC_TAIL.count(""))
        self.assertEqual(words(billing._DESC_TAIL_TRAIN) & words(billing._DESC_TAIL), set())
        drawn, real = [], billing._tail
        with mock.patch.object(billing, "_tail", lambda b: drawn.append(real(b)) or drawn[-1]):
            for seed in range(200):
                halo_worlds.get("billing.expense_approval").sample(seed)
            self.assertEqual(set(drawn), set(billing._DESC_TAIL_TRAIN))
            drawn.clear()
            for seed in range(TRAIN_SEED_LIMIT, TRAIN_SEED_LIMIT + 200):
                halo_worlds.get("billing.expense_approval").sample(seed)
            self.assertEqual(set(drawn), set(billing._DESC_TAIL))

    def test_a_missing_label_is_recorded_not_hidden(self):
        """Reproducing a 1017-era record, a missing label falls back to the hand-written text and is recorded; on a
        trainable writer's bank it stops: training never falls back to the evaluation texts."""
        class B:
            texts, notes = "train", {}
        with mock.patch.object(bank, "rows", return_value={}), \
                mock.patch.dict(os.environ, {"HALO_TEXT_BANK": "1017", "HALO_REPRODUCE_RECORD": "1"}):
            self.assertEqual(bank.draw(B, random.Random(0), "q.none", "yes", ["only"]), "only")
        self.assertEqual(B.notes["hand_written_texts"], [("q.none", "yes")])
        with mock.patch.object(bank, "rows", return_value={}), mock.patch.dict(os.environ, {"HALO_TEXT_BANK": "qwen38"}):
            with self.assertRaisesRegex(SystemExit, "never falls back to the hand-written evaluation texts"):
                bank.draw(B, random.Random(0), "q.none", "yes", ["only"])


if __name__ == "__main__":
    unittest.main()
