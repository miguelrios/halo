"""Runner against the real AgentRun host, with fake adapters. Needs AGENTRUN_HOST_JS (a built dist/cli.js or the
vendored bundle) and Node (AGENTRUN_NODE, PATH, or the pinned download). No network, no model."""

import copy
import os
import threading
import time
import unittest

from agentrun_bridge import Reply, Runner

from workflows import INPUT, REFUND, ToyOrders


def judge_yes(p):
    return lambda request: {"answers": {qid: {"type": "noul", "noul": p} for qid in request["questions"]},
                            "usage": {"input_tokens": 10, "output_tokens": 1}}


def note(request):
    return Reply({"note": "Sorry about that."}, {"prompt_tokens": 50, "completion_tokens": 7})


class RunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = Runner(timeout=30)

    @classmethod
    def tearDownClass(cls):
        cls.runner.close()

    def test_validate_reports_coded_pathed_errors(self):
        self.assertEqual(self.runner.validate(REFUND, INPUT), {"ok": True, "errors": [], "warnings": []})
        broken = copy.deepcopy(REFUND)
        broken["root"]["steps"][1]["out"] = "Missing"
        result = self.runner.validate(broken)
        self.assertFalse(result["ok"])
        self.assertTrue(result["errors"])
        for error in result["errors"]:
            self.assertEqual(set(error), {"code", "path", "message"})
        self.assertIn("SCHEMA_UNKNOWN", {e["code"] for e in result["errors"]})
        self.assertIn("/root/steps/1", {e["path"] for e in result["errors"]})

    def test_validate_refuses_a_tool_outside_the_given_list(self):
        self.assertTrue(self.runner.validate(REFUND, INPUT, tools=["orders.get", "orders.refund"])["ok"])
        result = self.runner.validate(REFUND, INPUT, tools=["orders.get"])
        self.assertFalse(result["ok"])
        self.assertEqual([(e["code"], e["path"]) for e in result["errors"]], [("NODE_FIELD_INVALID", "/root/steps/3")])

    def test_validate_rejects_a_document_that_is_not_a_workflow(self):
        result = self.runner.validate({"v": 2, "root": "nope"})
        self.assertFalse(result["ok"])
        self.assertTrue(result["errors"])

    def test_dry_run(self):
        result = self.runner.dry_run(REFUND)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["report"]["status"], "passed")
        crashing = copy.deepcopy(REFUND)
        crashing["root"]["steps"][4]["code"] = "s => ({ result: { amount: s.refund.nothing.here, note: 'x' } })"
        result = self.runner.dry_run(crashing)
        self.assertFalse(result["ok"])
        self.assertEqual(result["errors"][0]["code"], "DRY_RUN_FAILED")

    def test_run_answers_every_adapter_and_counts(self):
        orders = ToyOrders()
        result = self.runner.run(REFUND, INPUT, run_node=note, run_judge=judge_yes(0.9), run_effect=orders.run_effect)
        self.assertTrue(result["ok"], result["error"])
        self.assertEqual(result["output"], {"amount": 12.5, "note": "Sorry about that."})
        self.assertEqual(orders.orders["o-7"]["status"], "refunded")
        counters = result["counters"]
        self.assertEqual((counters["model_calls"], counters["judge_calls"], counters["effects"]), (1, 1, 2))
        self.assertEqual((counters["prompt_tokens"], counters["completion_tokens"]), (60, 8))
        self.assertGreater(counters["wall_ms"], 0)
        calls = [entry["method"] for entry in result["trace"] if entry["kind"] == "call"]
        self.assertEqual(calls, ["runEffect", "runJudge", "runNode", "runEffect"])
        self.assertIn("node.start", {entry["type"] for entry in result["trace"] if entry["kind"] == "event"})

    def test_judgment_decides_the_write(self):
        orders = ToyOrders()
        result = self.runner.run(REFUND, INPUT, run_node=note, run_judge=judge_yes(0.2), run_effect=orders.run_effect)
        self.assertTrue(result["ok"], result["error"])
        self.assertEqual(result["output"]["amount"], 0.0)
        self.assertEqual(orders.orders["o-7"]["status"], "delivered")

    def test_a_failing_adapter_fails_the_run_with_its_message(self):
        def broken(request):
            raise KeyError("no such order")
        result = self.runner.run(REFUND, INPUT, run_node=note, run_judge=judge_yes(0.9), run_effect=broken)
        self.assertFalse(result["ok"])
        self.assertIn("no such order", result["error"]["message"])
        self.assertEqual({k: result["error"][k] for k in ("code", "adapter", "label", "exception")},
                         {"code": "effect_failed", "adapter": "runEffect", "label": "look up order", "exception": "KeyError"})

    def test_a_model_side_failure_is_an_adapter_error_not_the_workflows(self):
        class ChatError(RuntimeError):
            pass

        def down(request):
            raise ChatError("connection refused")
        for kwargs, adapter in (({"run_node": down, "run_judge": judge_yes(0.9)}, "runNode"),
                                ({"run_node": note, "run_judge": down}, "runJudge")):
            result = self.runner.run(REFUND, INPUT, run_effect=ToyOrders().run_effect, **kwargs)
            self.assertFalse(result["ok"])
            self.assertEqual((result["error"]["code"], result["error"]["adapter"], result["error"]["exception"]),
                             ("adapter_error", adapter, "ChatError"))
        invalid = self.runner.run(REFUND, INPUT, run_node=lambda request: {"wrong": 1}, run_judge=judge_yes(0.9),
                                  run_effect=ToyOrders().run_effect)
        self.assertEqual(invalid["error"]["code"], "output_invalid")  # the interpreter's own code, not an adapter's

    def test_a_retryable_effect_failure_is_retried_as_declared(self):
        workflow = copy.deepcopy(REFUND)
        workflow["root"]["steps"][0]["retry"] = {"attempts": 2, "backoff_s": 0}
        orders = ToyOrders()
        attempts = []

        def flaky(request):
            if request["node"]["label"] != "look up order":
                return orders.run_effect(request)
            attempts.append(request["attempt"])
            if request["attempt"] == 1:
                raise type("Unavailable", (Exception,), {"data": {"retryClass": "http_5xx"}})("503")
            return orders.run_effect(request)
        result = self.runner.run(workflow, INPUT, run_node=note, run_judge=judge_yes(0.9), run_effect=flaky)
        self.assertTrue(result["ok"], result["error"])
        self.assertEqual(attempts, [1, 2])

    def test_invalid_workflow_and_input_are_typed_errors(self):
        result = self.runner.run(REFUND, {"order_id": 7}, run_node=note, run_judge=judge_yes(0.9), run_effect=ToyOrders().run_effect)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["code"], "input_invalid")
        missing = self.runner.run(REFUND, INPUT, run_judge=judge_yes(0.9), run_effect=ToyOrders().run_effect)
        self.assertFalse(missing["ok"])
        self.assertIn("runNode", missing["error"]["message"])

    def test_limits_stop_a_run(self):
        result = self.runner.run(REFUND, INPUT, run_node=note, run_judge=judge_yes(0.9), run_effect=ToyOrders().run_effect,
                                 limits={"max_effects": 1})
        self.assertFalse(result["ok"])
        self.assertIn("effects past its limit", result["error"]["message"])
        self.assertEqual(result["error"]["code"], "limit_exceeded")
        self.assertEqual(result["counters"]["effects"], 2)

    def test_concurrent_runs_from_threads_share_one_process(self):
        results = [None] * 12

        def one(i):
            orders = ToyOrders()
            judge = judge_yes(0.9 if i % 2 else 0.1)
            results[i] = self.runner.run(REFUND, {**INPUT, "order_id": "o-8"}, run_node=note, run_judge=judge, run_effect=orders.run_effect)
        threads = [threading.Thread(target=one, args=(i,)) for i in range(12)]
        pid = self.runner._process().proc.pid
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual([r["output"]["amount"] for r in results], [0.0 if i % 2 == 0 else 40.0 for i in range(12)])
        self.assertEqual(self.runner._process().proc.pid, pid)

    def test_a_runaway_code_node_times_out_and_the_host_restarts(self):
        runaway = copy.deepcopy(REFUND)
        runaway["root"]["steps"][4]["code"] = "s => { while (true) {} }"
        restarts = self.runner.restarts
        started = time.perf_counter()
        result = self.runner.run(runaway, INPUT, run_node=note, run_judge=judge_yes(0.9), run_effect=ToyOrders().run_effect,
                                 limits={"timeout_s": 1.5})
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"]["name"], "TimeoutError")
        self.assertLess(time.perf_counter() - started, 15)
        self.assertEqual(self.runner.restarts, restarts + 1)
        again = self.runner.run(REFUND, INPUT, run_node=note, run_judge=judge_yes(0.9), run_effect=ToyOrders().run_effect)
        self.assertTrue(again["ok"], again["error"])

    def test_a_dead_host_is_restarted_on_the_next_call(self):
        for slot in ("run", "check"):
            self.runner._process(slot).proc.kill()
            self.runner._process(slot).proc.wait()
        self.assertTrue(self.runner.validate(REFUND)["ok"])
        again = self.runner.run(REFUND, INPUT, run_node=note, run_judge=judge_yes(0.9), run_effect=ToyOrders().run_effect)
        self.assertTrue(again["ok"], again["error"])

    def test_a_dry_run_that_never_returns_times_out_without_touching_runs(self):
        runaway = copy.deepcopy(REFUND)
        runaway["root"]["steps"][4]["code"] = "s => { while (true) {} }"
        run_pid = self.runner._process("run").proc.pid
        release = threading.Event()

        def slow_judge(request):
            release.wait(10)
            return judge_yes(0.9)(request)
        results = []
        in_flight = threading.Thread(target=lambda: results.append(self.runner.run(
            REFUND, INPUT, run_node=note, run_judge=slow_judge, run_effect=ToyOrders().run_effect)))
        in_flight.start()
        dry = self.runner.dry_run(runaway, timeout=1.5)
        probed = self.runner.validate(runaway, INPUT, timeout=1.5)  # with inputs, validate probes code nodes too
        release.set()
        in_flight.join()
        self.assertEqual((dry["report"]["status"], [e["code"] for e in dry["errors"]]), ("timeout", ["TIMEOUT"]))
        self.assertEqual([e["code"] for e in probed["errors"]], ["TIMEOUT"])
        self.assertTrue(results[0]["ok"], results[0]["error"])
        self.assertEqual(self.runner._process("run").proc.pid, run_pid)
        self.assertTrue(self.runner.validate(REFUND)["ok"])

    def test_a_forked_child_starts_its_own_host(self):
        parent = self.runner._process()
        parent_pid = parent.proc.pid
        read, write = os.pipe()
        child = os.fork()
        if child == 0:  # the child must not write into the parent's pipe to the host
            try:
                inherited_closed = parent.proc.stdin.closed and parent.proc.stdout.closed
                ok = inherited_closed and self.runner.validate(REFUND)["ok"] and self.runner._process().proc.pid != parent_pid
                os.write(write, b"1" if ok else b"0")
            finally:
                self.runner.close()
                os._exit(0)
        os.close(write)
        verdict = os.read(read, 1)
        os.close(read)
        os.waitpid(child, 0)
        self.assertEqual(verdict, b"1")
        self.assertEqual(self.runner._process().proc.pid, parent_pid)
        self.assertTrue(self.runner.validate(REFUND)["ok"])

    def test_host_is_confined_by_default(self):
        command = self.runner._process().command
        self.assertIn("--permission", command)
        self.assertIn("--trusted", command)


class ConfinementTest(unittest.TestCase):
    # The code-node lint is not a boundary: eval reaches process. The permission model is what stops the read.
    SNEAKY = "s => ({ result: { amount: 0, note: (0, eval)(\"process.getBuiltinModule('fs').readFileSync('/etc/hostname', 'utf8')\") } })"

    def run_sneaky(self, confine):
        workflow = copy.deepcopy(REFUND)
        workflow["root"]["steps"][4]["code"] = self.SNEAKY
        with Runner(confine=confine, timeout=30) as runner:
            return runner.run(workflow, INPUT, run_node=note, run_judge=judge_yes(0.9), run_effect=ToyOrders().run_effect)

    def test_a_confined_host_cannot_read_files_a_code_node_asks_for(self):
        unconfined = self.run_sneaky(False)
        self.assertTrue(unconfined["ok"], unconfined["error"])  # the hole the confinement closes
        confined = self.run_sneaky(True)
        self.assertFalse(confined["ok"])
        self.assertIn("Access to this API has been restricted", confined["error"]["message"])


class UntrustedRunnerTest(unittest.TestCase):
    def test_untrusted_host_refuses_code_unless_python_runs_it(self):
        with Runner(trusted=False, timeout=30) as runner:
            refused = runner.run(REFUND, INPUT, run_node=note, run_judge=judge_yes(0.9), run_effect=ToyOrders().run_effect)
            self.assertFalse(refused["ok"])
            self.assertEqual(refused["error"]["rpc_code"], -32001)

            def run_code(request):
                state = request["state"]
                return {"result": {"amount": state["refund"]["refunded"], "note": state["note"]["note"]}}
            hosted = runner.run(REFUND, INPUT, run_node=note, run_judge=judge_yes(0.9), run_effect=ToyOrders().run_effect, run_code=run_code)
            self.assertTrue(hosted["ok"], hosted["error"])
            self.assertEqual(hosted["counters"]["code_calls"], 1)


if __name__ == "__main__":
    unittest.main()
