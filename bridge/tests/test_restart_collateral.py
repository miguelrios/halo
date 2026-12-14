"""A run that does not end on its cancel gets the host restarted, and every other run in flight on that host dies with
it. Those runs are the host's loss, never the workflow's: they end as HostCrashed with `timeout_cause` "host_restart"
and `restarted_by`, the run id of the run whose timeout restarted the host. Real host, fake adapters."""

import threading
import unittest

from agentrun_bridge import Reply, Runner

from workflows import INPUT, REFUND, ToyOrders


def note(request):
    return Reply({"note": "Sorry about that."}, {"prompt_tokens": 50, "completion_tokens": 7})


def judge_yes(request):
    return {"answers": {qid: {"type": "noul", "noul": 0.9} for qid in request["questions"]},
            "usage": {"input_tokens": 10, "output_tokens": 1}}


class RestartCollateralTest(unittest.TestCase):
    def setUp(self):
        self.runner = Runner(timeout=60)

    def tearDown(self):
        self.runner.close()

    def test_a_run_in_flight_when_another_run_restarts_the_host_is_the_hosts_loss(self):
        in_judge, release = threading.Event(), threading.Event()

        def waiting_judge(request):  # the bystander: slow, but it would answer
            in_judge.set()
            release.wait(30)
            return judge_yes(request)

        def deaf_judge(request):  # the trigger: never answers within its run's deadline and ignores the cancel
            release.wait(30)
            return judge_yes(request)

        bystander = {}
        thread = threading.Thread(target=lambda: bystander.update(self.runner.run(
            REFUND, INPUT, run_node=note, run_judge=waiting_judge, run_effect=ToyOrders().run_effect)))
        thread.start()
        try:
            self.assertTrue(in_judge.wait(20))
            trigger = self.runner.run(REFUND, INPUT, run_node=note, run_judge=deaf_judge, run_effect=ToyOrders().run_effect,
                                      limits={"timeout_s": 1.5})
        finally:
            release.set()
            thread.join(60)
        self.assertEqual((trigger["error"]["name"], trigger["error"]["timeout_cause"]), ("TimeoutError", "adapter_wait"))
        self.assertTrue(trigger["run_id"])
        self.assertEqual(trigger["error"]["run_id"], trigger["run_id"])
        self.assertFalse(bystander["ok"])
        self.assertEqual(bystander["error"]["name"], "HostCrashed")
        self.assertEqual(bystander["error"]["timeout_cause"], "host_restart")
        self.assertEqual(bystander["error"]["restarted_by"], trigger["run_id"])
        self.assertNotEqual(bystander["run_id"], trigger["run_id"])
        again = self.runner.run(REFUND, INPUT, run_node=note, run_judge=judge_yes, run_effect=ToyOrders().run_effect)
        self.assertTrue(again["ok"], again["error"])

    def test_a_host_that_dies_on_its_own_names_no_restart(self):
        host = self.runner._process()

        def killing_judge(request):
            host.proc.kill()
            host.proc.wait()
            return judge_yes(request)

        result = self.runner.run(REFUND, INPUT, run_node=note, run_judge=killing_judge, run_effect=ToyOrders().run_effect)
        self.assertEqual(result["error"]["name"], "HostCrashed")
        self.assertNotIn("timeout_cause", result["error"])
        self.assertNotIn("restarted_by", result["error"])


if __name__ == "__main__":
    unittest.main()
