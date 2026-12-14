"""openai_run_node and openai_run_judge against a fake OpenAI-compatible server on localhost (no network)."""

import json
import math
import unittest

from agentrun_bridge import Runner, openai_run_judge, openai_run_node
from agentrun_bridge.openai import _label_distribution
from agentrun_bridge.testing import HARMONY_FINAL, HARMONY_FINAL_IDS, FakeOpenAI, FakeRefusal

from workflows import INPUT, REFUND, ToyOrders


def judge_server(body):
    """Answers by what the prompt asks: yes/no 0.8/0.2, choices A 0.7 / B 0.3, levels 0:0.1 1:0.2 2:0.7."""
    prompt = body["messages"][-1]["content"]
    if "yes, no" in prompt:
        return {"content": "yes", "logprobs": {"yes": 0.6, " Yes": 0.2, "no": 0.15, "No": 0.05}}
    if "A, B" in prompt:
        return {"content": "A", "logprobs": {"A": 0.7, "B": 0.3}}
    if "0, 1, 2" in prompt:
        return {"content": "2", "logprobs": {"2": 0.7, "1": 0.2, "0": 0.1}}
    return json.dumps({"note": "We are sorry the mug broke."})


QUESTIONS = {
    "damaged": {"type": "noul", "instructions": "Did it arrive damaged?", "criteria": {"true": "broken on arrival"}},
    "channel": {"type": "choice", "instructions": "Where to route it?", "criteria": {"refunds": "money back", "support": None}},
    "severity": {"type": "score", "instructions": "How bad?", "criteria": ["minor", "moderate", "severe"]},
}


class JudgeTest(unittest.TestCase):
    def test_probabilities_come_from_logprobs(self):
        with FakeOpenAI(judge_server) as server:
            judge = openai_run_judge(server.base_url, "m")
            result = judge({"questions": QUESTIONS, "state": {"complaint": "in pieces"}})
            for body in server.requests:
                self.assertTrue(body["logprobs"])
                self.assertEqual(body["max_tokens"], 1)
        answers = result["answers"]
        self.assertAlmostEqual(answers["damaged"]["noul"], 0.8)
        self.assertEqual(answers["channel"]["choice"], "refunds")
        self.assertAlmostEqual(answers["channel"]["probabilities"]["refunds"], 0.7)
        self.assertAlmostEqual(answers["channel"]["confidence"], 0.4)
        self.assertAlmostEqual(answers["severity"]["score"], 1.6)
        self.assertEqual(answers["severity"]["legend"], {"0": "minor", "1": "moderate", "2": "severe"})
        self.assertEqual(result["confidence_source"], {"channel": "derived", "severity": "derived"})
        self.assertGreater(result["usage"]["input_tokens"], 0)

    def test_without_logprobs_the_answer_is_parsed_and_marked_uncalibrated(self):
        with FakeOpenAI(judge_server, logprobs=False) as server:
            result = openai_run_judge(server.base_url, "m")({"questions": QUESTIONS, "state": {}})
            self.assertEqual(len(server.requests), 3)  # each one-token reply was a label: no second ask
        self.assertEqual(result["answers"]["damaged"]["noul"], 1.0)
        self.assertEqual(result["confidence_source"], {"damaged": "uncalibrated", "channel": "uncalibrated", "severity": "uncalibrated"})
        self.assertFalse(result["calibrated"])
        self.assertEqual(result["answers"]["channel"]["probabilities"], {"refunds": 1.0, "support": 0.0})
        self.assertEqual(result["answers"]["severity"]["score"], 2)

    def test_an_unparseable_answer_fails_the_question(self):
        with FakeOpenAI(lambda body: "perhaps", logprobs=False) as server:
            with self.assertRaises(ValueError):
                openai_run_judge(server.base_url, "m")({"questions": {"damaged": QUESTIONS["damaged"]}, "state": {}})


YES_NO = {"damaged": QUESTIONS["damaged"]}


class TokenIdServerTest(unittest.TestCase):
    """A vLLM server started with --return-tokens-as-token-ids (GRPO's rollout server) names logprob tokens
    "token_id:N" unless a request says otherwise."""

    def test_the_judge_asks_for_token_strings_and_gets_real_probabilities(self):
        with FakeOpenAI(judge_server, token_ids=True) as server:
            result = openai_run_judge(server.base_url, "m")({"questions": QUESTIONS, "state": {}})
            self.assertTrue(all(body["return_tokens_as_token_ids"] is False for body in server.requests))
        self.assertAlmostEqual(result["answers"]["damaged"]["noul"], 0.8)
        self.assertAlmostEqual(result["answers"]["channel"]["probabilities"]["refunds"], 0.7)
        self.assertTrue(result["calibrated"])

    def test_a_server_that_rejects_the_key_is_asked_without_it_from_then_on(self):
        def strict(body):
            if "return_tokens_as_token_ids" in body:
                raise FakeRefusal("Unrecognized request argument supplied: return_tokens_as_token_ids", 400)
            return judge_server(body)
        with FakeOpenAI(strict) as server:
            judge = openai_run_judge(server.base_url, "m", workers=1)
            first = judge({"questions": YES_NO, "state": {}})
            judge({"questions": YES_NO, "state": {}})
            self.assertEqual(["return_tokens_as_token_ids" in body for body in server.requests], [True, False, False])
        self.assertAlmostEqual(first["answers"]["damaged"]["noul"], 0.8)

    def test_token_ids_with_no_label_text_fall_back_to_an_uncalibrated_answer(self):
        def ignores_override(body):
            body.pop("return_tokens_as_token_ids", None)  # a server that ignores the per-request override
            return judge_server(body)
        with FakeOpenAI(ignores_override, token_ids=True) as server:
            result = openai_run_judge(server.base_url, "m")({"questions": YES_NO, "state": {}})
        self.assertEqual(result["answers"]["damaged"]["noul"], 1.0)
        self.assertEqual(result["confidence_source"], {"damaged": "uncalibrated"})
        self.assertFalse(result["calibrated"])


class LabelMassTest(unittest.TestCase):
    def test_case_spacing_and_a_long_labels_first_piece_count_toward_it(self):
        # gpt-oss-20b's first-token distribution for a yes/no/unclear question, as vLLM returned it (a recorded capture).
        top = {"unc": -0.653, "no": -0.903, "un": -2.653, "yes": -5.903, "clear": -7.278, " unclear": -8.528, "unknown": -8.903, "No": -9.403}
        p = _label_distribution(list(top.items()), ["yes", "no", "unclear"])
        unclear = math.exp(-0.653) + math.exp(-2.653) + math.exp(-8.528)  # "unc", "un", " unclear"; never "clear" or "unknown"
        no = math.exp(-0.903) + math.exp(-9.403)
        yes = math.exp(-5.903)
        total = unclear + no + yes
        self.assertAlmostEqual(p["unclear"], unclear / total)
        self.assertAlmostEqual(p["no"], no / total)
        self.assertAlmostEqual(p["yes"], yes / total)

    def test_a_one_character_piece_or_an_ambiguous_prefix_counts_for_nothing(self):
        self.assertIsNone(_label_distribution([("n", -0.1), ("token_id:9454", -0.2)], ["yes", "no"]))
        self.assertIsNone(_label_distribution([("re", -0.1)], ["refund", "reship"]))
        self.assertEqual(_label_distribution([("re", -0.1), ("refund", -1.0)], ["refund", "reship"]), {"refund": 1.0, "reship": 0.0})


def harmony_top(body):
    return {"content": "yes", "logprobs": {"yes": 0.6, " Yes": 0.1, "no": 0.2, "NO": 0.1}}


class HarmonyTest(unittest.TestCase):
    """gpt-oss answers in harmony: at max_tokens 1 its first token is the channel header. The judge prefills the final
    channel through vLLM's /tokenize and /v1/completions, so the next token is the answer."""

    def test_the_final_channel_is_prefilled_and_the_answer_read_from_its_first_token(self):
        with FakeOpenAI(lambda body: "<|channel|>", complete=harmony_top, token_ids=True) as server:
            result = openai_run_judge(server.base_url, "unsloth/gpt-oss-20b-BF16")({"questions": {"a": QUESTIONS["damaged"], "b": QUESTIONS["damaged"]}, "state": {"x": 1}})
            calls = server.calls
        self.assertAlmostEqual(result["answers"]["a"]["noul"], 0.7)
        self.assertTrue(result["calibrated"])
        self.assertNotIn("/v1/chat/completions", [path for path, _ in calls])
        prefills = [body for path, body in calls if path == "/tokenize" and "prompt" in body]
        self.assertEqual(prefills, [{"model": "unsloth/gpt-oss-20b-BF16", "prompt": HARMONY_FINAL, "add_special_tokens": False}])  # fetched once
        rendered = [body for path, body in calls if path == "/tokenize" and "messages" in body]
        completions = [body for path, body in calls if path == "/v1/completions"]
        self.assertEqual(len(rendered), 2)
        self.assertEqual(len(completions), 2)
        for render in rendered:
            self.assertTrue(render["add_generation_prompt"])
            self.assertEqual(render["chat_template_kwargs"], {"reasoning_effort": "low"})
        words = sum(len(m["content"].split()) for m in rendered[0]["messages"])
        expected_prompt = [1000 + i for i in range(words)] + [200006, 173781] + HARMONY_FINAL_IDS
        for body in completions:
            self.assertEqual(body["prompt"], expected_prompt)
            self.assertEqual((body["max_tokens"], body["logprobs"], body["temperature"], body["return_tokens_as_token_ids"]), (1, 20, 0.0, False))

    def test_harmony_is_chosen_by_the_model_name_unless_told(self):
        with FakeOpenAI(judge_server, complete=harmony_top) as server:
            openai_run_judge(server.base_url, "m", harmony=True)({"questions": YES_NO, "state": {}})
            openai_run_judge(server.base_url, "openai/gpt-oss-120b", harmony=False)({"questions": YES_NO, "state": {}})
            paths = [path for path, _ in server.calls]
        self.assertEqual(paths, ["/tokenize", "/tokenize", "/v1/completions", "/v1/chat/completions"])

    def test_no_label_in_the_final_channel_falls_back_to_a_short_reply_marked_uncalibrated(self):
        replies = []

        def chat(body):
            replies.append(body)
            return "no"
        with FakeOpenAI(chat, complete=lambda body: {"content": "The", "logprobs": {"The": 0.9, "I": 0.1}}) as server:
            result = openai_run_judge(server.base_url, "gpt-oss-20b")({"questions": YES_NO, "state": {}})
        self.assertEqual(result["answers"]["damaged"]["noul"], 0.0)
        self.assertEqual(result["confidence_source"], {"damaged": "uncalibrated"})
        self.assertFalse(result["calibrated"])
        self.assertEqual(len(replies), 1)
        self.assertEqual((replies[0]["reasoning_effort"], replies[0]["max_tokens"]), ("low", 1024))
        self.assertNotIn("logprobs", replies[0])
        self.assertIn("Allowed answers: yes | no", replies[0]["messages"][-1]["content"])

    def test_fallback_error_refuses_an_uncalibrated_answer(self):
        with FakeOpenAI(lambda body: "no", complete=lambda body: {"content": "The", "logprobs": {"The": 1.0}}) as server:
            with self.assertRaisesRegex(ValueError, "no probability for any of"):
                openai_run_judge(server.base_url, "gpt-oss-20b", fallback="error")({"questions": YES_NO, "state": {}})
            self.assertNotIn("/v1/chat/completions", [path for path, _ in server.calls])


class ThinkingTest(unittest.TestCase):
    def test_a_qwen3_judge_has_thinking_off_unless_the_caller_says(self):
        with FakeOpenAI(judge_server) as server:
            openai_run_judge(server.base_url, "Qwen/Qwen3-8B")({"questions": YES_NO, "state": {}})
            openai_run_judge(server.base_url, "Qwen/Qwen3-8B", extra_body={"chat_template_kwargs": {"enable_thinking": True}})({"questions": YES_NO, "state": {}})
            openai_run_judge(server.base_url, "m")({"questions": YES_NO, "state": {}})
            kwargs = [body.get("chat_template_kwargs") for body in server.requests]
        self.assertEqual(kwargs, [{"enable_thinking": False}, {"enable_thinking": True}, None])


class NodeTest(unittest.TestCase):
    def test_structured_output_then_fallback_to_text(self):
        schema = {"type": "object", "required": ["note"], "properties": {"note": {"type": "string"}}}
        with FakeOpenAI(lambda body: '{"note": "ok"}') as server:
            reply = openai_run_node(server.base_url, "m")({"system": ["Be brief."], "user": "{}", "schema": schema})
            self.assertEqual(server.requests[0]["response_format"]["json_schema"]["schema"], schema)
        self.assertEqual(reply.value, {"note": "ok"})
        self.assertGreater(reply.usage["prompt_tokens"], 0)

        def no_schemas(body):
            if "response_format" in body:
                raise FakeRefusal("response_format unsupported", 400)
            return 'Sure:\n```json\n{"note": "fenced"}\n```'
        with FakeOpenAI(no_schemas) as server:
            node = openai_run_node(server.base_url, "m")
            self.assertEqual(node({"system": [], "user": "{}", "schema": schema}).value, {"note": "fenced"})
            self.assertEqual(node({"system": [], "user": "{}", "schema": schema}).value, {"note": "fenced"})
            self.assertEqual(len(server.requests), 3)  # the refusal is remembered


class EndToEndTest(unittest.TestCase):
    def test_a_workflow_runs_on_a_local_model_and_a_python_tool(self):
        orders = ToyOrders()
        with FakeOpenAI(judge_server) as server, Runner(timeout=30) as runner:
            result = runner.run(REFUND, INPUT, run_node=openai_run_node(server.base_url, "m"),
                                run_judge=openai_run_judge(server.base_url, "m"), run_effect=orders.run_effect)
        self.assertTrue(result["ok"], result["error"])
        self.assertEqual(result["output"], {"amount": 12.5, "note": "We are sorry the mug broke."})
        self.assertAlmostEqual(result["state"]["damage$answers"]["answers"]["damaged"]["noul"], 0.8)
        self.assertEqual(orders.calls, [("orders.get", {"id": "o-7"}), ("orders.refund", {"id": "o-7", "damaged": True})])
        counters = result["counters"]
        self.assertEqual((counters["model_calls"], counters["judge_calls"], counters["effects"]), (1, 1, 2))
        self.assertGreater(counters["prompt_tokens"], 0)

    def test_a_harmony_judge_and_an_uncalibrated_one_both_run_a_workflow(self):
        for complete, noul in ((harmony_top, 0.7), (lambda body: {"content": "The", "logprobs": {"The": 1.0}}, 1.0)):
            orders = ToyOrders()
            with FakeOpenAI(lambda body: "yes" if "Allowed answers" in body["messages"][-1]["content"] else judge_server(body), complete=complete) as server, Runner(timeout=30) as runner:
                result = runner.run(REFUND, INPUT, run_node=openai_run_node(server.base_url, "gpt-oss-20b"),
                                    run_judge=openai_run_judge(server.base_url, "gpt-oss-20b"), run_effect=orders.run_effect)
            self.assertTrue(result["ok"], result["error"])
            self.assertAlmostEqual(result["state"]["damage$answers"]["answers"]["damaged"]["noul"], noul)


if __name__ == "__main__":
    unittest.main()
