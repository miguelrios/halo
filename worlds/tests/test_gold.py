"""Every train and dev family has a gold AgentRun workflow that passes `check` on fresh seeds.

Runs the real interpreter through the bridge with a perfect judge (answers from the item's labels) and
`World.call` as the effect adapter. No network, no model. Skipped when the bridge cannot start a host.
GOLD_SEEDS overrides the seed range (default 100 seeds per family, none of them used while authoring).
"""

import copy
import json
import os
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "gold")]

import halo_worlds  # noqa: E402
from halo_worlds.__main__ import parse_seeds  # noqa: E402

try:
    import harness  # noqa: E402
    from agentrun_bridge import Runner  # noqa: E402
    RUNNER = Runner()
    RUNNER.validate({"v": 2})
except Exception as error:  # no bridge or no Node: nothing here can run
    RUNNER, WHY = None, f"bridge unavailable: {type(error).__name__}"

SEEDS = parse_seeds(os.environ.get("GOLD_SEEDS", "1000000-1000099"))
GOLD = ROOT / "gold"


def tearDownModule():
    if RUNNER is not None:
        RUNNER.close()


class GoldFiles(unittest.TestCase):
    def test_one_workflow_per_train_and_dev_family_and_none_for_heldout(self):
        want = {f.id for f in halo_worlds.families() if f.split in ("train", "dev")}
        self.assertEqual({p.stem for p in GOLD.glob("*.json")}, want)
        self.assertEqual(len(want), 24)

    def test_files_match_the_authoring_source(self):
        import author
        for family_id, workflow in author.WORKFLOWS.items():
            self.assertEqual(json.loads((GOLD / f"{family_id}.json").read_text(encoding="utf-8")), workflow, family_id)

    def test_workflows_call_only_tools_the_family_offers(self):
        import author
        for path in GOLD.glob("*.json"):
            offered = {t.name for t in halo_worlds.get(path.stem).tools}
            self.assertLessEqual(author._tools_in(json.loads(path.read_text(encoding="utf-8"))), offered, path.stem)


@unittest.skipIf(RUNNER is None, "bridge unavailable")
class GoldRuns(unittest.TestCase):
    def test_each_validates_and_dry_runs(self):
        for path in sorted(GOLD.glob("*.json")):
            family = halo_worlds.get(path.stem)
            workflow = harness.load(path.stem)
            with self.subTest(path.stem):
                checked = RUNNER.validate(workflow, family.sample(SEEDS[0]).inputs, tools=[t.name for t in family.tools])
                self.assertTrue(checked["ok"], checked["errors"])
                dry = RUNNER.dry_run(workflow, family.sample(SEEDS[0]).inputs)
                self.assertTrue(dry["ok"], dry["errors"])

    def test_each_passes_check_on_fresh_seeds(self):
        for path in sorted(GOLD.glob("*.json")):
            family = halo_worlds.get(path.stem)
            workflow = harness.load(path.stem)
            failed = []
            for seed in SEEDS:
                item = family.sample(seed)
                _, result, check = harness.run_item(RUNNER, workflow, item)
                if not (result["ok"] and check.passed):
                    failed.append((seed, item.case, result.get("error"), check.failures()[:1]))
            with self.subTest(path.stem):
                self.assertEqual(failed[:3], [], f"{len(failed)} of {len(SEEDS)} seeds failed")

    def test_no_model_calls_outside_the_judgment_families(self):
        for path in sorted(GOLD.glob("*.json")):
            family = halo_worlds.get(path.stem)
            _, result, _ = harness.run_item(RUNNER, harness.load(path.stem), family.sample(SEEDS[0]))
            asked = result["counters"]["model_calls"] + result["counters"]["judge_calls"]
            with self.subTest(path.stem):
                # one typed question at most; the email family also needs one extract for its three numbers
                self.assertEqual(asked, 0 if not family.questions else 2 if path.stem == "bookings.request_from_email" else 1)

    def test_borderline_items_are_covered_and_a_judge_that_never_doubts_fails_them(self):
        def sure(adapters):  # the same judge, with its doubt removed: it commits to its first choice
            inner = adapters["run_judge"]

            def run_judge(request):
                reply = inner(request)
                for answer in reply["answers"].values():
                    if answer["type"] == "noul":
                        answer["noul"] = 0.97 if answer["noul"] >= 0.5 else 0.03
                    else:
                        answer["confidence"] = 0.96
                        answer["probabilities"] = {o: 0.96 if o == answer["choice"] else 0.0 for o in answer["probabilities"]}
                return reply
            return {**adapters, "run_judge": run_judge}

        for path in sorted(GOLD.glob("*.json")):
            family = halo_worlds.get(path.stem)
            if not family.questions:
                continue
            workflow = harness.load(path.stem)
            unclear = [item for item in map(family.sample, SEEDS) if any(r["answer"] == halo_worlds.UNSURE for r in item.labels)]
            with self.subTest(path.stem):
                self.assertGreaterEqual(len(unclear), 2)
                for item in unclear:
                    self.assertTrue(harness.run_item(RUNNER, workflow, item)[2].passed, item.seed)
                    world = item.fresh_world()
                    result = RUNNER.run(workflow, item.inputs, limits={"timeout_s": 30, "events": False}, **sure(harness.adapters(item, world)))
                    self.assertFalse(item.check(world, result.get("output")).passed, item.seed)

    def test_a_wrong_workflow_fails_check(self):
        # same workflow, one wrong constant: the refund reason. The run completes and check must reject it.
        workflow = copy.deepcopy(harness.load("orders.return_refund"))
        text = json.dumps(workflow)
        self.assertIn('"reason": "return"', text)
        wrong = json.loads(text.replace('"reason": "return"', '"reason": "damaged"'))
        family = halo_worlds.get("orders.return_refund")
        outcomes = []
        for seed in SEEDS[:40]:
            item = family.sample(seed)
            _, result, check = harness.run_item(RUNNER, wrong, item)
            if item.case == "refunded" or (result.get("output") or {}).get("decision") == "refunded":
                outcomes.append(check.passed)
        self.assertTrue(outcomes)
        self.assertFalse(any(outcomes))


if __name__ == "__main__":
    unittest.main()
