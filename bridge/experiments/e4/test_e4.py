"""The +U mapping and the scorer's arithmetic, on stub judges (no model). Run from bridge/:
PYTHONPATH=.:experiments/e4 python -m unittest experiments/e4/test_e4.py"""

from __future__ import annotations

import unittest

import run as e4
import score


def stub(answer_for):
    def judge(request):
        return {"answers": {qid: answer_for(q) for qid, q in request["questions"].items()}}
    return judge


def choice(probabilities):
    chosen = max(probabilities, key=probabilities.get)
    return {"type": "choice", "choice": chosen, "probabilities": probabilities, "confidence": 0.5}


EXPENSE_Q = {"category": {"type": "choice", "instructions": "?", "criteria": {"travel": "t", "meals": "m"}}}
VIDEO_Q = {"video": {"type": "noul", "instructions": "?", "criteria": {"true": "remote", "false": "in person"}}}
CHURN_Q = {"churn": {"type": "choice", "instructions": "?", "criteria": {"yes": "", "no": "", "unclear": "hints"}}}


class WithUnclearTest(unittest.TestCase):
    def test_unclear_is_added_and_maps_to_confidence_zero(self):
        seen = []
        judge = e4.with_unclear(stub(lambda q: seen.append(q) or choice({"travel": 0.2, "meals": 0.3, "unclear": 0.5})))
        out = judge({"state": {}, "questions": EXPENSE_Q})
        self.assertEqual(list(seen[0]["criteria"]), ["travel", "meals", "unclear"])
        self.assertEqual(seen[0]["criteria"]["unclear"], e4.UNCLEAR_MEANING)
        a = out["answers"]["category"]
        self.assertEqual((a["choice"], a["confidence"]), ("meals", 0.0))
        self.assertAlmostEqual(sum(a["probabilities"].values()), 1.0)
        self.assertNotIn("unclear", a["probabilities"])

    def test_a_label_answer_keeps_renormalized_probabilities(self):
        judge = e4.with_unclear(stub(lambda q: choice({"travel": 0.6, "meals": 0.2, "unclear": 0.2})))
        a = judge({"state": {}, "questions": EXPENSE_Q})["answers"]["category"]
        self.assertEqual(a["choice"], "travel")
        self.assertAlmostEqual(a["probabilities"]["travel"], 0.75)
        self.assertAlmostEqual(a["confidence"], 0.5)  # (0.75 - 1/2) / (1 - 1/2)

    def test_a_yes_no_question_becomes_a_choice_and_unclear_maps_to_half(self):
        seen = []
        judge = e4.with_unclear(stub(lambda q: seen.append(q) or choice({"yes": 0.1, "no": 0.2, "unclear": 0.7})))
        out = judge({"state": {}, "questions": VIDEO_Q})
        self.assertEqual(seen[0]["criteria"], {"yes": "remote", "no": "in person", "unclear": e4.UNCLEAR_MEANING})
        self.assertEqual(out["answers"]["video"], {"type": "noul", "noul": 0.5})
        judge = e4.with_unclear(stub(lambda q: choice({"yes": 0.6, "no": 0.2, "unclear": 0.2})))
        self.assertAlmostEqual(judge({"state": {}, "questions": VIDEO_Q})["answers"]["video"]["noul"], 0.75)

    def test_a_question_that_has_unclear_is_passed_through(self):
        answer = choice({"yes": 0.1, "no": 0.1, "unclear": 0.8})
        out = e4.with_unclear(stub(lambda q: answer))({"state": {}, "questions": CHURN_Q})
        self.assertEqual(out["answers"]["churn"], answer)


class ScoreTest(unittest.TestCase):
    def test_mcnemar_and_wilson(self):
        self.assertEqual(score.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(score.mcnemar_exact(10, 2), 0.0386, places=4)
        lo, hi = score.wilson(40, 66)
        self.assertAlmostEqual(lo, 0.4855, places=3)
        self.assertAlmostEqual(hi, 0.7150, places=3)

    def test_an_invalid_answer_is_never_flagged_or_right(self):
        bad = {"status": "invalid", "truth": "unclear"}
        self.assertFalse(score.flagged(bad))
        self.assertFalse(score.right(bad))

    def test_bar_read_reports_a_straddle(self):
        self.assertEqual(score.bar_read(40, 66, 40, True), "PASS (interval straddles the bar)")
        self.assertEqual(score.bar_read(60, 66, 40, True), "PASS")
        self.assertEqual(score.bar_read(20, 66, 40, True), "FAIL")


if __name__ == "__main__":
    unittest.main()
