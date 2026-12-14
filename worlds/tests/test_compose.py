"""Composed train families: generated from declared apps, kept apart from the hand-written set, and checked three ways.

The reference solver, the expected writes and the emitted workflow of a composed family all come from one plan,
so two tests here do not: `Independent` recomputes two procedures by hand from the world snapshot, and `Workflows`
runs the emitted JavaScript workflow in the real interpreter. COMPOSE_SEEDS overrides the workflow seeds;
COMPOSE_ALL=1 runs the slow tests on every family instead of every third.
"""

import datetime
import os
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "gold")]

import halo_worlds  # noqa: E402
from halo_worlds import UNSURE, compose  # noqa: E402
from halo_worlds.__main__ import parse_seeds  # noqa: E402
from halo_worlds.compose import audit, paraphrase  # noqa: E402

try:
    import harness  # noqa: E402
    from agentrun_bridge import Runner  # noqa: E402
    RUNNER = Runner()
    RUNNER.validate({"v": 2})
except Exception:  # no bridge or no Node: the workflow tests cannot run
    RUNNER = None

ALL = compose.composed(vetted=False)
SOME = ALL if os.environ.get("COMPOSE_ALL") else ALL[::3]  # tools/vet_composed.py is the full gate; this keeps the suite short
SEEDS = parse_seeds(os.environ.get("COMPOSE_SEEDS", "4000000-4000002"))


def tearDownModule():
    if RUNNER is not None:
        RUNNER.close()


def day(text: str) -> datetime.date:
    return datetime.date.fromisoformat(text)


class Registry(unittest.TestCase):
    def test_composed_families_are_marked_and_kept_out_of_the_curated_set(self):
        self.assertGreaterEqual(len(ALL), 280)
        self.assertGreaterEqual(len({f.app for f in ALL}), 6)
        procedures = {(f.app, f.name.split("__")[0]): bool(f.questions) for f in ALL}  # variants of one procedure share a shape
        self.assertGreaterEqual(len(procedures), 90)
        self.assertGreaterEqual(sum(procedures.values()) * 3, len(procedures))  # at least a third are judged
        self.assertLessEqual(max(sum(1 for f in ALL if (f.app, f.name.split("__")[0]) == key) for key in procedures), 3)
        curated_tools = {t for a in halo_worlds.APPS for t in a.tools}
        names = [t for s in compose.SPECS for t in s.app.tools]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names) & curated_tools, set())
        curated = {f.id for f in halo_worlds.families()}
        self.assertEqual(len(curated), 39)
        for f in ALL:
            self.assertTrue(f.id.startswith(f"gen.{f.app}."), f.id)
            self.assertEqual(f.split, "train")
            self.assertNotIn(f.id, curated)
            self.assertIs(halo_worlds.get(f.id), f)
        self.assertEqual({a.name for a in halo_worlds.APPS} & {s.name for s in compose.SPECS}, set())

    def test_the_catalog_lists_only_families_that_exist_and_composed_serves_exactly_those(self):
        self.assertLessEqual(compose.VETTED, {f.id for f in ALL})
        self.assertEqual({f.id for f in compose.composed()}, compose.VETTED)
        self.assertGreaterEqual(len(compose.VETTED), 280)

    def test_every_needed_tool_is_named_in_the_task_or_reads_the_start_record(self):
        for f in ALL:
            writes = [n for n in f.needs if f.app_ref.tools[n].effect == "write"]
            for name in writes:
                self.assertIn(name, f.task, f.id)
            self.assertEqual(len(set(f.needs) & set(f.distractors)), 0, f.id)


class Items(unittest.TestCase):
    def test_reference_solver_passes_and_items_are_deterministic(self):
        for f in ALL:
            for seed in range(8):
                item = f.sample(seed)
                self.assertEqual(item.fingerprint, f.sample(seed).fingerprint, f.id)
                world = item.fresh_world()
                result = item.check(world, f.solve(world, item.inputs, item.oracle_judge))
                self.assertTrue(result.passed, (f.id, seed, result.failures()[:1]))

    def test_every_family_has_three_cases_and_a_constant_answer_fails_one_of_them(self):
        for f in SOME:
            cases = f.cases(probe=120)
            self.assertGreaterEqual(len(cases), 3, f.id)
            items = [f.sample_case(case, 1) for case in cases]
            constant = items[0].expected()["output"]
            self.assertFalse(all(i.check(i.fresh_world(), constant).passed for i in items), f.id)

    def test_an_ambiguous_text_means_one_needs_review_hand_over_and_nothing_else(self):
        judged = [f for f in ALL if f.questions]
        self.assertGreaterEqual(len(judged), 100)
        for f in judged[::5]:
            item = f.sample_case("unclear", 0)
            self.assertEqual([row["answer"] for row in item.labels], [UNSURE])
            writes = item.expected()["writes"]
            self.assertEqual(len(writes), 1, f.id)
            self.assertEqual((writes[0]["op"], writes[0]["match"]["reason"]), ("insert", "needs_review"))
            self.assertEqual(item.expected()["output"]["decision"], "needs_review")
            self.assertIn("genuinely ambiguous", f.task)


class Independent(unittest.TestCase):
    """Expected results recomputed by hand from the snapshot, without the composer's expression code."""

    def test_storage_fee(self):
        f = compose.get("gen.repairs.storage_fee__not_ready-abandoned-fee_due-days_ready")
        seen = set()
        for seed in range(300):
            item = f.sample(seed)
            tables = item.initial_snapshot()["tables"]
            job = next(j for j in tables["jobs"] if j["id"] == item.inputs["job_id"])
            policy = tables["repairs_rules"][0]
            waited = (day(item.inputs["today"]) - day(job["ready_on"])).days
            if job["status"] != "ready":
                want, writes = {"decision": "not_ready", "fee_cents": 0}, []
            elif waited > policy["abandon_days"]:
                want, writes = {"decision": "abandoned", "fee_cents": 0}, [("reviews", {"job_id": job["id"], "reason": "abandoned"})]
            elif waited > policy["free_storage_days"]:
                fee = (waited - policy["free_storage_days"]) * policy["daily_storage_cents"]
                want, writes = {"decision": "fee_due", "fee_cents": fee}, [("charges", {"job_id": job["id"], "kind": "storage", "amount_cents": fee})]
            else:
                want, writes = {"decision": "within_free_period", "fee_cents": 0}, []
            expected = item.expected()
            self.assertEqual(expected["output"], {**want, "days_ready": waited}, seed)
            self.assertEqual([(w["table"], w["match"]) for w in expected["writes"]], writes, seed)
            seen.add(want["decision"])
        self.assertEqual(seen, {"not_ready", "abandoned", "fee_due", "within_free_period"})

    def test_parts_chase_filter_sum_and_tie_break(self):
        f = compose.get("gen.repairs.parts_chase__ordered-late-unchased-cost_cents-first_due")
        ties = 0
        for seed in range(300):
            item = f.sample(seed)
            tables = item.initial_snapshot()["tables"]
            mine = [p for p in tables["parts"] if p["job_id"] == item.inputs["job_id"] and p["status"] == "ordered"
                    and p["eta"] < item.inputs["today"] and not p["chased"]]
            expected = item.expected()
            first = min(mine, key=lambda p: (p["eta"], p["id"]))["name"] if mine else "none"
            self.assertEqual(expected["output"], {"cost_cents": sum(p["cost_cents"] for p in mine), "first_due": first}, seed)
            self.assertEqual(sorted(w["id"] for w in expected["writes"]), sorted(p["id"] for p in mine), seed)
            ties += len(mine) > 1 and sorted(p["eta"] for p in mine)[0] == sorted(p["eta"] for p in mine)[1]
        self.assertGreater(ties, 5)  # the tie-break is exercised, not only stated


class Audit(unittest.TestCase):
    def test_composed_families_stay_clear_of_dev_and_heldout_families(self):
        report = audit.audit(seeds=range(15))
        self.assertEqual(audit.problems(report), [])
        self.assertEqual(report["compared_with"], 19)

    def test_a_held_out_procedure_under_new_nouns_is_caught_by_its_shape(self):
        # leave.cancel_request rebuilt in the repairs app: state check, date check, then an update and a credit to the parent
        from halo_worlds.compose import engine
        from halo_worlds.compose.apps import repairs
        from halo_worlds.compose.apps._dsl import DECISION, TODAY, C, T
        spec = engine.Spec({**repairs.DECL, "name": "repairs_probe"})
        clone = {"name": "clone", "title": "Cancel a job", "intro": "Cancel a job.", "target": "job", "pick": (2, 2), "out": [DECISION],
                 "checks": [("not_active", ("in_", T("status"), ["cancelled", "collected"]), []), ("too_late", ("onbefore", T("received"), TODAY), [])],
                 "default": ("cancelled", [("cancel_job", {"reason": C("declined")}), ("add_store_credit", {"amount_cents": T("deposit_cents")})])}
        mine = audit.shape(engine.family(engine.variants(spec, clone)[0]))
        theirs = frozenset(audit.CURATED_SHAPES["leave.cancel_request"].split())
        self.assertGreater(len(mine & theirs) / len(mine | theirs), audit.MAX_SHAPE_SIMILARITY)
        self.assertEqual(set(audit.CURATED_SHAPES), {f.id for f in halo_worlds.families() if f.split in ("dev", "heldout_family")})

    def test_the_similarity_measure_sees_a_copied_task(self):
        heldout = halo_worlds.families("heldout_family")[0]
        self.assertGreater(audit.similarity(heldout.task, heldout.task + " Report the total."), 0.8)
        self.assertLess(audit.similarity(heldout.task, ALL[0].task), audit.MAX_TASK_SIMILARITY)


@unittest.skipIf(RUNNER is None, "bridge unavailable")
class Paraphrases(unittest.TestCase):
    TEMPLATE = ("Read grace_days with shop_terms.\n1. If the order's days_open is greater than 14: cancel the order (cancel_order); decision 'expired'.\n"
                "2. If the buyer's flags include 'vip': change nothing; decision 'kept'.\n3. Otherwise: remind the buyer (send_reminder); decision 'reminded'.")
    GOOD = ("Get grace_days through shop_terms first. An order whose days_open has passed 14 gets cancelled via cancel_order, and the outcome is decision 'expired'. "
            "Failing that, a buyer flagged 'vip' is left alone, decision 'kept'. Everyone else receives a nudge through send_reminder, decision 'reminded'.")

    def test_a_rewording_that_keeps_every_name_and_the_rule_order_is_accepted(self):
        self.assertEqual(paraphrase.problems(self.TEMPLATE, self.GOOD), [])

    def test_a_rewording_that_changes_what_the_task_depends_on_is_rejected(self):
        bad = {
            "missing 14": self.GOOD.replace("passed 14", "passed two weeks"),
            "missing send_reminder": self.GOOD.replace("send_reminder", "the reminder tool"),
            "missing 'vip'": self.GOOD.replace("'vip'", "as a VIP"),
            "decisions out of order": ("Get grace_days through shop_terms first. A buyer flagged 'vip' is left alone, decision 'kept'. Failing that, an order whose "
                                       "days_open has passed 14 gets cancelled via cancel_order, decision 'expired'. Everyone else gets send_reminder, decision 'reminded'."),
            "new quoted value 'gold'": self.GOOD.replace("flagged 'vip'", "flagged 'vip' or 'gold'"),
            "too close to the template": self.TEMPLATE.replace("Read", "Fetch"),
        }
        for reason, text in bad.items():
            self.assertIn(reason, paraphrase.problems(self.TEMPLATE, text), reason)

    def test_a_possessive_is_not_read_as_a_quoted_value(self):
        self.assertEqual(paraphrase.anchors("If the order's state is 'open' and the buyer's tier is 'plus': x."), ["'open'", "'plus'"])

    def test_stored_paraphrases_belong_to_a_family_pass_the_checks_and_come_from_one_named_model(self):
        rows, by_id = paraphrase.load(), {f.id: f for f in ALL}
        for fid, row in rows.items():
            self.assertIn(fid, by_id)
            self.assertEqual(row["template"], paraphrase.digest(by_id[fid].task), f"{fid}: the template changed; rerun tools/paraphrase_composed.py")
            self.assertEqual(paraphrase.problems(by_id[fid].task, row["text"]), [], fid)
            self.assertTrue(row["model"])
            self.assertEqual(by_id[fid].task_paraphrase, row["text"])
            self.assertEqual(by_id[fid].text_template, by_id[fid].task)

    def test_a_paraphrase_written_for_an_older_template_is_not_served(self):
        f = ALL[0]
        saved = paraphrase._CACHE
        try:
            paraphrase._CACHE = {f.id: {"text": "old wording", "model": "m", "template": "0" * 16}}
            self.assertIsNone(f.task_paraphrase)
            paraphrase._CACHE = {f.id: {"text": "new wording", "model": "m", "template": paraphrase.digest(f.task)}}
            self.assertEqual(f.task_paraphrase, "new wording")
            self.assertEqual(f.task, f.text_template)
        finally:
            paraphrase._CACHE = saved


class Workflows(unittest.TestCase):
    def test_emitted_workflows_validate_and_pass_on_fresh_seeds(self):
        for f in SOME:
            workflow = f.workflow()
            item = f.sample(SEEDS[0])
            self.assertTrue(RUNNER.validate(workflow, item.inputs, tools=[t.name for t in f.tools]).get("ok"), f.id)
            for seed in SEEDS:
                item = f.sample(seed)
                _, result, check = harness.run_item(RUNNER, workflow, item)
                self.assertTrue(check.passed, (f.id, seed, result.get("error") or check.failures()[:1]))

    def test_a_workflow_calls_only_the_tools_its_family_needs(self):
        import author
        for f in ALL:
            self.assertLessEqual(author._tools_in(f.workflow()), set(f.needs), f.id)


if __name__ == "__main__":
    unittest.main()
