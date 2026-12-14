"""A timed-out run or check says why, as data: `timeout_cause` "adapter_wait" when the host answered the cancel (the run
was waiting on a Python callable), "script" when it did not (the workflow's own code was spinning) and for any check
that timed out (validate and dryRun call no adapter). Real host, fake adapters; no network, no model."""

import copy
import threading
import time
import unittest

from agentrun_bridge import Reply, Runner

from workflows import INPUT, REFUND, ToyOrders


def note(request):
    return Reply({"note": "Sorry about that."}, {"prompt_tokens": 50, "completion_tokens": 7})


def judge_yes(request):
    return {"answers": {qid: {"type": "noul", "noul": 0.9} for qid in request["questions"]},
            "usage": {"input_tokens": 10, "output_tokens": 1}}


def spinning():
    runaway = copy.deepcopy(REFUND)
    runaway["root"]["steps"][4]["code"] = "s => { while (true) {} }"
    return runaway


class TimeoutCauseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = Runner(timeout=30)

    @classmethod
    def tearDownClass(cls):
        cls.runner.close()

    def run_slow_judge(self, judge):
        restarts = self.runner.restarts
        started = time.perf_counter()
        result = self.runner.run(REFUND, INPUT, run_node=note, run_judge=judge, run_effect=ToyOrders().run_effect,
                                 limits={"timeout_s": 1.5})
        return result, time.perf_counter() - started, self.runner.restarts - restarts

    def test_a_judge_that_answers_the_cancel_is_an_adapter_wait(self):
        def slow_judge(request):
            request["cancelled"].wait(20)
            raise TimeoutError("cancelled while waiting on the model")
        result, seconds, restarts = self.run_slow_judge(slow_judge)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["name"], "TimeoutError")
        self.assertEqual(result["error"]["timeout_cause"], "adapter_wait")
        self.assertEqual(restarts, 0)
        self.assertLess(seconds, 15)

    def test_a_judge_that_ignores_the_cancel_is_still_an_adapter_wait(self):
        release = threading.Event()

        def deaf_judge(request):
            release.wait(20)
            return judge_yes(request)
        try:
            result, seconds, restarts = self.run_slow_judge(deaf_judge)
        finally:
            release.set()
        self.assertEqual(result["error"]["name"], "TimeoutError")
        self.assertEqual(result["error"]["timeout_cause"], "adapter_wait")
        self.assertEqual(restarts, 1)  # the run never ended, so the process is replaced, as for a spinning script
        again = self.runner.run(REFUND, INPUT, run_node=note, run_judge=judge_yes, run_effect=ToyOrders().run_effect)
        self.assertTrue(again["ok"], again["error"])

    def test_a_spinning_code_node_is_the_script(self):
        restarts = self.runner.restarts
        result = self.runner.run(spinning(), INPUT, run_node=note, run_judge=judge_yes, run_effect=ToyOrders().run_effect,
                                 limits={"timeout_s": 1.5})
        self.assertEqual(result["error"]["name"], "TimeoutError")
        self.assertEqual(result["error"]["timeout_cause"], "script")
        self.assertEqual(self.runner.restarts, restarts + 1)
        again = self.runner.run(REFUND, INPUT, run_node=note, run_judge=judge_yes, run_effect=ToyOrders().run_effect)
        self.assertTrue(again["ok"], again["error"])
        self.assertNotIn("timeout_cause", again["error"] or {})

    def test_a_check_that_never_returns_is_the_script(self):
        probed = self.runner.validate(spinning(), INPUT, timeout=1.5)  # with inputs, validate probes code nodes
        dry = self.runner.dry_run(spinning(), timeout=1.5)
        self.assertEqual([(e["code"], e.get("timeout_cause")) for e in probed["errors"]], [("TIMEOUT", "script")])
        self.assertEqual([(e["code"], e.get("timeout_cause")) for e in dry["errors"]], [("TIMEOUT", "script")])
        self.assertTrue(self.runner.validate(REFUND)["ok"])

    def test_other_failures_name_no_cause(self):
        broken = copy.deepcopy(REFUND)
        broken["root"]["steps"][1]["out"] = "Missing"
        self.assertTrue(all("timeout_cause" not in e for e in self.runner.validate(broken)["errors"]))

        def failing_judge(request):
            raise ValueError("no answer")
        result = self.runner.run(REFUND, INPUT, run_node=note, run_judge=failing_judge, run_effect=ToyOrders().run_effect)
        self.assertFalse(result["ok"])
        self.assertNotIn("timeout_cause", result["error"])


if __name__ == "__main__":
    unittest.main()
