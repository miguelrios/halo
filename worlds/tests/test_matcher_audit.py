"""The matcher audit lists what six-word runs flag and eight-word runs do not."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))

import matcher_audit as audit  # noqa: E402

JUDGED = [("The parcel came late and the lid was cracked when we finally opened it today.", "fam.one/kind"),
          ("Let me know if you need anything else from me.", "fam.two/kind")]


class Compare(unittest.TestCase):
    def test_a_six_word_share_is_listed_as_dropped_with_both_sentences(self):
        units = [("u1", "body", "Sadly the lid was cracked when we got round to it.")]
        result = audit.compare(units, JUDGED, frozenset())
        self.assertEqual((result["flagged_at_six"], result["flagged_at_eight"]), (1, 0))
        (cell,) = result["dropped"]
        self.assertEqual((cell["train_field"], cell["judged_in"], cell["units_at_six"]), ("body", "fam.one/kind", 1))
        (match,) = cell["matches"]
        self.assertEqual(match["shared"], "the lid was cracked when we")
        self.assertEqual(match["longest_shared_run"], 6)
        self.assertIn("got round to it", match["train_sentence"])
        self.assertIn("opened it today", match["judged_sentence"])

    def test_an_eight_word_share_is_kept_and_its_shorter_units_are_counted(self):
        units = [("u1", "body", "We saw the lid was cracked when we finally opened it today, sadly."),
                 ("u2", "body", "And the lid was cracked when we looked.")]
        result = audit.compare(units, JUDGED, frozenset())
        self.assertEqual(result["dropped"], [])
        (cell,) = result["kept"]
        self.assertEqual((cell["units_at_six"], cell["units_at_eight"], cell["units_only_at_six"]), (2, 1, 1))
        self.assertEqual([m["shared"] for m in cell["matches_only_at_six"]], ["and the lid was cracked when", "the lid was cracked when we"])

    def test_family_filler_is_flagged_at_six_only(self):
        filler = frozenset({"let me know if you need anything else from me"})
        units = [("u1", "body", "Please let me know if you need anything else from me, thanks.")]
        result = audit.compare(units, JUDGED, filler)
        self.assertEqual((result["flagged_at_six"], result["flagged_at_eight"]), (1, 0))
        self.assertTrue(all(m["family_filler"] for m in result["dropped"][0]["matches"]))

    def test_longest_shared_run_counts_words(self):
        self.assertEqual(audit.longest_shared_run("Items from books and toys are final.", "Sadly items from books and toys are not returnable."), 6)
        self.assertEqual(audit.longest_shared_run("nothing here", "at all"), 0)


if __name__ == "__main__":
    unittest.main()
