"""The free-text judge's parser (frozen for experiments/e4 before any model output) and its adapter against a fake
chat server. Replies here are written by hand to pin each rule; none is a model output."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agentrun_bridge.freetext import FREETEXT_SYSTEM, InvalidAnswer, openai_run_judge_freetext, parse_answer

EXPENSE = ["travel", "meals", "software", "office", "other", "unclear"]
YNU = ["yes", "no", "unclear"]


class ParseTest(unittest.TestCase):
    def check(self, reply, options, expected, rule):
        self.assertEqual(parse_answer(reply, options), (expected, rule), reply)

    def test_rule_a_the_whole_reply_is_an_option(self):
        self.check("meals", EXPENSE, "meals", "a")
        self.check("  **Unclear.**\n", EXPENSE, "unclear", "a")
        self.check("`office`", EXPENSE, "office", "a")
        self.check("No!", YNU, "no", "a")

    def test_rule_b_the_first_answer_line(self):
        self.check("The text mentions dinner and a taxi.\nAnswer: unclear", EXPENSE, "unclear", "b")
        self.check("Both fit.\n**Final answer:** travel, since the taxi dominates", EXPENSE, "travel", "b")
        self.check("Reasoning first.\nThe answer is no, they only complain.", YNU, "no", "b")
        self.check("x\nAnswer - yes\nAnswer: no", YNU, "yes", "b")  # only the first answer line counts

    def test_rule_b_falls_through_when_its_line_names_no_option(self):
        self.check("Answer: it depends on the trip.\nmeals is mentioned", EXPENSE, "meals", "d")

    def test_rule_c_the_reply_begins_with_an_option(self):
        self.check("No, the customer only complains about latency.", YNU, "no", "c")
        self.check("Yes - they say they will move to another vendor.", YNU, "yes", "c")
        self.check("Unclear: dinner is meals, the taxi is travel.", EXPENSE, "unclear", "c")
        self.check("Other than that, it is software and office.", EXPENSE, "other", "c")  # frozen as written

    def test_rule_d_exactly_one_option_anywhere(self):
        self.check("This is a subscription, so I would file it as software.", EXPENSE, "software", "d")
        self.check("It reads like the customer may leave; I'd say unclear overall.", YNU, "unclear", "d")

    def test_invalid_replies(self):
        for reply in ("", "   ", "It could be meals or travel.", "Ambiguous.", "I cannot tell from the record.",
                      "<think>meals</think>", "It is neither yes nor no."):
            self.assertEqual(parse_answer(reply, EXPENSE if "meals" in reply or "Ambig" in reply else YNU), (None, "invalid"), reply)

    def test_words_inside_other_words_do_not_count(self):
        self.check("Officer's lunch, so meals.", EXPENSE, "meals", "d")
        self.assertEqual(parse_answer("Nothing else known; nobody said.", YNU), (None, "invalid"))

    def test_thinking_is_removed_before_parsing(self):
        self.check("<think>maybe travel</think>\nmeals", EXPENSE, "meals", "a")

    def test_option_names_with_underscores_match_their_spaced_form(self):
        self.check("Needs review.", ["approve", "needs_review"], "needs_review", "a")


class FakeChat(BaseHTTPRequestHandler):
    replies: list[str] = []
    bodies: list[dict] = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeChat.bodies.append(body)
        reply = FakeChat.replies.pop(0)
        out = json.dumps({"choices": [{"message": {"content": reply}}], "usage": {"prompt_tokens": 10, "completion_tokens": 3}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


class AdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeChat)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        FakeChat.bodies.clear()

    def test_a_choice_is_one_hot_uncalibrated_with_the_reply_kept(self):
        FakeChat.replies = ["No, they only complain about the outage."]
        judge = openai_run_judge_freetext(self.url, "Qwen/Qwen3.8-27B")
        out = judge({"state": {"ticket_body": "The outage again."}, "questions": {"churn": {
            "type": "choice", "instructions": "Will they leave?", "criteria": {"yes": "They say so.", "no": "They do not.", "unclear": "Hints only."}}}})
        self.assertEqual(out["answers"]["churn"], {"type": "choice", "choice": "no", "probabilities": {"yes": 0.0, "no": 1.0, "unclear": 0.0}, "confidence": 1.0})
        self.assertFalse(out["calibrated"])
        self.assertEqual(out["freetext"]["churn"], {"reply": "No, they only complain about the outage.", "rule": "c"})
        body = FakeChat.bodies[0]
        self.assertEqual((body["temperature"], body["max_tokens"]), (0.0, 512))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("logprobs", body)
        self.assertEqual(body["messages"][0], {"role": "system", "content": FREETEXT_SYSTEM})
        user = body["messages"][1]["content"]
        self.assertIn("Question: Will they leave?\nOptions:\n- yes: They say so.\n- no: They do not.\n- unclear: Hints only.\n\nAnswer the question.", user)
        self.assertNotIn("A.", user)

    def test_an_invalid_reply_raises_once_without_a_retry(self):
        FakeChat.replies = ["Could be meals or travel."]
        judge = openai_run_judge_freetext(self.url, "Qwen/Qwen3.8-27B")
        with self.assertRaises(InvalidAnswer) as caught:
            judge({"state": {}, "questions": {"c": {"type": "choice", "instructions": "?", "criteria": {"meals": "", "travel": ""}}}})
        self.assertEqual(caught.exception.reply, "Could be meals or travel.")
        self.assertEqual(len(FakeChat.bodies), 1)

    def test_a_yes_no_question_is_asked_with_its_meanings(self):
        FakeChat.replies = ["yes"]
        judge = openai_run_judge_freetext(self.url, "Qwen/Qwen3.8-27B")
        out = judge({"state": {}, "questions": {"video": {"type": "noul", "instructions": "Video?", "criteria": {"true": "Remote people.", "false": "All in person."}}}})
        self.assertEqual(out["answers"]["video"], {"type": "noul", "noul": 1.0})
        self.assertIn("- yes: Remote people.\n- no: All in person.", FakeChat.bodies[0]["messages"][1]["content"])


if __name__ == "__main__":
    unittest.main()
