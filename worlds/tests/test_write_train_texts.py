"""The bank writer keeps no text that shares wording with a judged text. The model is scripted; nothing is called."""
import itertools
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))

import judged_text_check as check  # noqa: E402
import write_train_texts as writer  # noqa: E402
from halo_worlds import bank  # noqa: E402

SPEC = {"id": "toy.kind", "about": "A shop.", "source": "a note", "question": "Is it a complaint?",
        "options": {"yes": "It complains.", "no": "It does not."}, "eval": {"yes": ("Hand-written yes.",), "no": ("Hand-written no.",)}, "only": ["yes"]}
JUDGED = "The parcel came late and the lid was cracked when we finally opened it today."
SHARING = "I am sorry to say the lid was cracked when we looked inside the box."
FINE = ("The handle snapped off on the second day of use.", "Nobody answered the three emails I sent about the dent.",
        "The colour is nothing like the one in the picture.", "It arrived with two screws missing from the bag.",
        "The zip jammed the first time I closed the bag.", "One wheel of the trolley does not turn at all.")


def row(text: str) -> dict:
    return {"question": "toy.kind", "intended": "yes", "between": None, "text": text, "blind": {"answer": "yes"}, "model": "scripted",
            "prompt_hash": "0" * 16, "seed": 1, "brief": {"length": "one sentence", "voice": "curt", "detail": "gives no specifics"}}


class Writer(unittest.TestCase):
    def run_writer(self, batches, argv, rows=()):
        """Run the writer on a one-question bank in a temp folder; `batches` are the texts each write call returns."""
        script = itertools.chain(batches, itertools.repeat([]))

        def chat(args, messages, temperature, seed):
            if messages[0]["role"] == "system":
                return json.dumps(next(script))
            return json.dumps({"answer": "yes"})

        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            if rows:
                (root / "toy").mkdir()
                (root / "toy" / bank.FILE).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
            judged = {f: {"fam.one/kind"} for f in check.fragments(JUDGED, run_words=check.BANK_RUN_WORDS, run_real_words=check.BANK_RUN_REAL_WORDS)}
            with mock.patch.object(bank, "ROOT", root), mock.patch.object(bank, "SPECS", {"toy.kind": SPEC}), \
                    mock.patch.object(writer, "chat", chat), mock.patch.object(check, "judged_for_bank", lambda: judged), \
                    mock.patch.object(sys, "argv", ["write_train_texts.py", "--base_url", "http://none", "--model", "scripted", "--jobs", "1", *argv]), \
                    mock.patch("builtins.print"):
                self.assertEqual(writer.main(), 0)
            kept = [json.loads(line) for line in (root / "toy" / bank.FILE).read_text().splitlines()]
            stats = json.loads((root / "toy" / bank.FILE).with_suffix(".stats.json").read_text())
        return [r["text"] for r in kept], stats["toy.kind|yes"]

    def test_a_candidate_sharing_a_six_word_run_with_a_judged_text_is_refused(self):
        texts, stats = self.run_writer([[SHARING, *FINE[:5]]], ["--target", "5"])
        self.assertEqual(sorted(texts), sorted(FINE[:5]))
        self.assertEqual(stats["shared_with_judged"], 1)

    def test_a_refill_drops_a_kept_text_that_shares_and_writes_the_label_back_up(self):
        texts, stats = self.run_writer([list(FINE[2:])], ["--refill"], rows=[row(SHARING), row(FINE[0]), row(FINE[1])])
        self.assertNotIn(SHARING, texts)
        self.assertEqual(len(texts), 3)  # the count the label had
        self.assertEqual(texts[:2], [FINE[0], FINE[1]])
        self.assertEqual(stats["shared_with_judged"], 1)

    def test_a_rewrite_discards_the_question_first(self):
        texts, _ = self.run_writer([list(FINE)], ["--target", "2", "--rewrite", "toy.kind"], rows=[row("An older text that passed before."), row("Another older text that passed.")])
        self.assertEqual(sorted(texts), sorted(FINE[:2]))


class BankRule(unittest.TestCase):
    def test_a_template_is_read_with_its_example_slot_values(self):
        judged = {"returns within 0 days of delivery": {"fam/q"}}
        spec = {"slots": {"window": "30"}}
        self.assertEqual(check.bank_shared("We accept returns within {window} days of delivery.", spec, judged), ["returns within 0 days of delivery"])
        self.assertEqual(check.bank_shared("You have {window} days to send it back.", spec, judged), [])

    def test_family_filler_counts_for_the_bank_and_not_for_the_gate(self):
        text, filler = "Let me know if you need anything else from me.", frozenset({"let me know if you need anything else from me"})
        self.assertEqual(check.fragments(text, skip=filler), set())
        self.assertIn("let me know if you need", check.fragments(text, run_words=check.BANK_RUN_WORDS, run_real_words=check.BANK_RUN_REAL_WORDS))


if __name__ == "__main__":
    unittest.main()
