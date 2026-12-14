"""python3.12 -m unittest discover -s tests   (from the worlds/ directory)"""

from __future__ import annotations

import collections
import copy
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import halo_worlds  # noqa: E402
from halo_worlds import ToolError, Unordered  # noqa: E402
from halo_worlds.core import check_run, output_equal  # noqa: E402

SEEDS = range(200)


class CallOnly:
    """What a solver is allowed to see of a world: `call`, nothing else."""

    def __init__(self, world):
        self.call = world.call


def solve(item, judge=None):
    world = item.fresh_world()
    output = item.family.solve(CallOnly(world), item.inputs, judge or item.oracle_judge)
    return world, output


class Registry(unittest.TestCase):
    def test_shape_of_the_suite(self):
        fams = halo_worlds.families()
        apps = collections.Counter(f.app for f in fams)
        self.assertGreaterEqual(len(apps), 4)
        self.assertTrue(24 <= len(fams) <= 40, len(fams))
        self.assertEqual(len({f.id for f in fams}), len(fams))
        splits = collections.Counter(f.split for f in fams)
        self.assertGreater(splits["train"], len(fams) / 2)
        self.assertGreaterEqual(splits["dev"], 3)
        self.assertEqual(sum(splits.values()), len(fams))

    def test_one_whole_app_and_more_families_are_held_out(self):
        by_app = collections.defaultdict(set)
        for f in halo_worlds.families():
            by_app[f.app].add(f.split)
        whole = [a for a, s in by_app.items() if s == {"heldout_family"}]
        self.assertEqual(whole, ["inventory", "leave"])
        extra = [f for f in halo_worlds.families("heldout_family") if f.app not in whole]
        self.assertGreaterEqual(len(extra), 3)
        train_tools = {t.name for f in halo_worlds.families("train") for t in f.tools}
        heldout_app_tools = {t.name for f in halo_worlds.families() if f.app in whole for t in f.tools}
        self.assertFalse(train_tools & heldout_app_tools, "held-out app shares tool names with training apps")

    def test_split_filter_and_get(self):
        for split in ("train", "dev", "heldout_family"):
            self.assertTrue(all(f.split == split for f in halo_worlds.families(split)))
        self.assertIs(halo_worlds.get("orders.return_refund"), halo_worlds.get("orders.return_refund"))
        with self.assertRaises(KeyError):
            halo_worlds.get("orders.nope")

    def test_tools_are_openai_shaped_and_include_distractors(self):
        for f in halo_worlds.families():
            names = [t.name for t in f.tools]
            self.assertEqual(len(names), len(set(names)), f.id)
            self.assertGreaterEqual(len(f.distractors), 3, f.id)
            self.assertFalse(set(f.needs) & set(f.distractors), f.id)
            for t in f.tools:
                self.assertIn(t.effect, ("read", "write"))
                schema = t.schema()
                self.assertEqual(schema["type"], "function")
                params = schema["function"]["parameters"]
                self.assertEqual(params["type"], "object")
                self.assertTrue(set(params["required"]) <= set(params["properties"]), t.name)
                self.assertTrue(t.description.strip())
                json.dumps(schema)

    def test_request_is_self_contained(self):
        for f in halo_worlds.families():
            item = f.sample(3)
            self.assertIn(item.ask, item.request)
            self.assertIn(f.task.strip(), item.request)
            for key in f.output_schema["properties"]:
                self.assertIn(key, item.request)
            self.assertEqual(set(item.inputs), set(f.input_schema["properties"]))
            json.dumps(item.to_json(with_expected=True))


class ReferenceSolvers(unittest.TestCase):
    def test_every_family_is_solved_on_200_seeds_with_a_perfect_judge(self):
        for f in halo_worlds.families():
            with self.subTest(family=f.id):
                for seed in SEEDS:
                    item = f.sample(seed)
                    world, output = solve(item)
                    result = item.check(world, output)
                    self.assertTrue(result.passed, (f.id, seed, result.failures()))
                    self.assertTrue(all(c["ok"] for c in world.calls), (f.id, seed, "reference solver made a failing call"))

    def test_reference_solver_only_calls_listed_tools(self):
        for f in halo_worlds.families():
            used = set()
            for seed in range(60):
                world, _ = solve(f.sample(seed))
                used |= {c["tool"] for c in world.calls}
            self.assertTrue(used <= set(f.needs), (f.id, used - set(f.needs)))
            self.assertEqual(used, set(f.needs), (f.id, "declared but never used", set(f.needs) - used))

    def test_every_family_exercises_several_cases(self):
        for f in halo_worlds.families():
            cases = {f.sample(seed).case for seed in SEEDS}
            self.assertGreaterEqual(len(cases), 2, f.id)


class Determinism(unittest.TestCase):
    def test_same_seed_same_item_and_different_seeds_differ(self):
        for f in halo_worlds.families():
            rows = [f.sample(seed).to_json(with_expected=True) for seed in range(60)]
            again = [f.sample(seed).to_json(with_expected=True) for seed in range(60)]
            self.assertEqual(rows, again, f.id)
            self.assertGreaterEqual(len({r["fingerprint"] for r in rows}), 59, f.id)

    def test_items_do_not_depend_on_the_process_hash_seed(self):
        code = (
            "import halo_worlds, hashlib, json;"
            "print(hashlib.sha256(json.dumps([f.sample(s).to_json(True) for f in halo_worlds.families() for s in (0, 1, 2, 77)],"
            " sort_keys=True).encode()).hexdigest())"
        )
        digests = set()
        for hash_seed in ("0", "1", "4242"):
            env = {**os.environ, "PYTHONHASHSEED": hash_seed}
            digests.add(subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout.strip())
        self.assertEqual(len(digests), 1)

    def test_sampling_order_does_not_matter(self):
        f, g = halo_worlds.get("orders.return_refund"), halo_worlds.get("billing.late_fees")
        first = f.sample(5).fingerprint
        g.sample(9), f.sample(6)
        self.assertEqual(f.sample(5).fingerprint, first)

    def test_bad_seeds_are_rejected(self):
        f = halo_worlds.get("orders.cancel_unshipped")
        for bad in (-1, 1.5, "3", True, None):
            with self.assertRaises(ValueError):
                f.sample(bad)


class Isolation(unittest.TestCase):
    def test_runs_on_copies_do_not_touch_the_instance_or_each_other(self):
        for f in halo_worlds.families():
            item = next(i for i in map(f.sample, range(50)) if i.expected()["writes"] or f.id.endswith(("lookup", "statement")))
            before = copy.deepcopy(item.world.snapshot())
            a, b = item.fresh_world(), copy.deepcopy(item.world)
            f.solve(a, item.inputs, item.oracle_judge)
            self.assertEqual(item.world.snapshot(), before, f.id)
            self.assertEqual(b.snapshot(), before, f.id)
            self.assertEqual(item.fresh_world().snapshot(), before, f.id)
            self.assertEqual(b.calls, [])

    def test_check_is_relative_to_the_initial_state_even_if_the_instance_world_is_used(self):
        item = next(i for i in map(halo_worlds.get("orders.cancel_unshipped").sample, range(50)) if i.case == "paid")
        output = item.family.solve(item.world, item.inputs, item.oracle_judge)  # ran on the instance's own world
        self.assertTrue(item.check(item.world, output).passed)
        self.assertFalse(item.check(item.fresh_world(), output).passed)

    def test_snapshots_and_tool_results_are_copies(self):
        item = halo_worlds.get("orders.order_status_lookup").sample(1)
        world = item.fresh_world()
        snap = world.snapshot()
        snap["tables"]["orders"][0]["status"] = "tampered"
        order_id = world.snapshot()["tables"]["orders"][0]["id"]
        got = world.call("get_order", {"order_id": order_id})
        got["order"]["status"] = "tampered"
        got["order"]["items"].clear()
        self.assertEqual(world.snapshot(), item.initial_snapshot())
        json.dumps(world.snapshot())

    def test_failed_calls_raise_log_and_leave_state_alone(self):
        item = next(i for i in map(halo_worlds.get("orders.cancel_unshipped").sample, range(50)) if i.case == "shipped")
        world = item.fresh_world()
        bad_calls = [
            ("no_such_tool", {}), ("cancel_order", {}), ("cancel_order", {"order_id": 7}), ("cancel_order", {"order_id": "ORD-0"}),
            ("cancel_order", {"order_id": item.inputs["order_id"]}),  # shipped: refused
            ("cancel_order", {"order_id": item.inputs["order_id"], "force": True}),
            ("issue_refund", {"order_id": item.inputs["order_id"], "amount_cents": 0, "reason": "cancellation"}),
            ("issue_refund", {"order_id": item.inputs["order_id"], "amount_cents": 100, "reason": "because"}),
            ("issue_refund", {"order_id": item.inputs["order_id"], "amount_cents": True, "reason": "cancellation"}),
            ("get_order", "ORD-1"),
        ]
        for tool, args in bad_calls:
            with self.assertRaises(ToolError, msg=(tool, args)):
                world.call(tool, args)
        self.assertEqual(world.snapshot(), item.initial_snapshot())
        self.assertEqual(len(world.calls), len(bad_calls))
        self.assertTrue(all(not c["ok"] and c["error"] for c in world.calls))


def first(family_id: str, case: str):
    f = halo_worlds.get(family_id)
    return next(i for i in map(f.sample, range(300)) if i.case == case)


def failed(result) -> set[str]:
    return {t["name"].split("[")[0].rsplit(".", 1)[0] if t["name"].startswith("state.update") else t["name"].split("[")[0] for t in result.failures()}


class CheckCatchesWrongRuns(unittest.TestCase):
    def test_wrong_refund_amount_fails(self):
        item = first("orders.return_refund", "ok_opened")
        right = item.expected()["output"]["amount_cents"]
        for wrong in (right + 1, right - 1, right * 2):
            world = item.fresh_world()
            world.call("issue_refund", {**item.inputs, "amount_cents": wrong, "reason": "return"})
            result = item.check(world, {"decision": "refunded", "amount_cents": right})
            self.assertFalse(result.passed)
            self.assertEqual(failed(result), {"state.insert.refunds", "state.no_unexpected_writes"})
        world = item.fresh_world()
        world.call("issue_refund", {**item.inputs, "amount_cents": right, "reason": "return"})
        self.assertTrue(item.check(world, {"decision": "refunded", "amount_cents": right}).passed)

    def test_forgetting_the_restocking_fee_fails(self):
        f = halo_worlds.get("orders.return_refund")
        for item in (i for i in map(f.sample, range(300)) if i.case == "ok_opened"):
            policy = item.world.call("get_policy", {})["policy"]
            if policy["restocking_fee_pct"]:
                break
        world = item.fresh_world()
        gross = item.expected()["output"]["amount_cents"] * 100 // (100 - policy["restocking_fee_pct"]) + 1
        world.call("issue_refund", {**item.inputs, "amount_cents": gross, "reason": "return"})
        self.assertFalse(item.check(world, {"decision": "refunded", "amount_cents": gross}).passed)

    def test_extra_writes_fail(self):
        item = first("orders.return_refund", "ok_unopened")
        world, output = solve(item)
        customer = world.snapshot()["tables"]["customers"][0]["id"]
        world.call("send_message", {"customer_id": customer, "subject": "FYI", "body": "Refund sent."})
        result = item.check(world, output)
        self.assertEqual(failed(result), {"state.no_unexpected_writes"})

        world, output = solve(item)
        world.call("issue_refund", {**item.inputs, "amount_cents": output["amount_cents"], "reason": "return"})  # paid twice
        self.assertEqual(failed(item.check(world, output)), {"state.no_unexpected_writes"})

        world, output = solve(item)
        world.call("set_customer_tier", {"customer_id": customer, "tier": "gold" if world.call("get_customer", {"customer_id": customer})["customer"]["tier"] != "gold" else "silver"})
        self.assertEqual(failed(item.check(world, output)), {"state.no_unexpected_writes"})

        world, output = solve(item)
        world.call("delete_customer", {"customer_id": customer})
        self.assertEqual(failed(item.check(world, output)), {"state.no_unexpected_writes"})

    def test_missing_escalation_fails(self):
        item = first("orders.return_refund", "over_limit")
        self.assertEqual(failed(item.check(item.fresh_world(), {"decision": "escalated", "amount_cents": 0})), {"state.insert.escalations"})
        world = item.fresh_world()  # refunding anyway instead of escalating
        world.call("issue_refund", {**item.inputs, "amount_cents": 99999, "reason": "return"})
        result = item.check(world, {"decision": "refunded", "amount_cents": 99999})
        self.assertEqual(failed(result), {"state.insert.escalations", "state.no_unexpected_writes", "output.decision", "output.amount_cents"})
        world = item.fresh_world()  # escalating with the wrong reason
        world.call("escalate", {"order_id": item.inputs["order_id"], "reason": "needs_review", "note": "x"})
        self.assertFalse(item.check(world, {"decision": "escalated", "amount_cents": 0}).passed)

    def test_writing_when_policy_says_deny_fails(self):
        for case in ("outside_window", "final_sale", "already_refunded", "no_approved_return"):
            item = first("orders.return_refund", case)
            self.assertTrue(item.check(item.fresh_world(), {"decision": "denied", "amount_cents": 0}).passed)
            world = item.fresh_world()
            world.call("issue_refund", {**item.inputs, "amount_cents": 1500, "reason": "return"})
            self.assertFalse(item.check(world, {"decision": "denied", "amount_cents": 0}).passed, case)

    def test_right_state_with_wrong_or_missing_output_fails(self):
        item = first("orders.return_refund", "ok_unopened")
        world, output = solve(item)
        self.assertTrue(item.check(world, output).passed)
        self.assertTrue(item.check(world, json.dumps(output)).passed, "a JSON string output is accepted")
        self.assertTrue(item.check(world, {**output, "note": "extra keys are ignored"}).passed)
        for bad in (None, "", "refunded", [], {}, {"decision": "refunded"}, {**output, "amount_cents": str(output["amount_cents"])},
                    {**output, "decision": "denied"}, {**output, "amount_cents": output["amount_cents"] + 0.5}):
            self.assertFalse(item.check(world, bad).passed, bad)

    def test_updates_must_hit_the_right_row_with_the_right_value(self):
        item = first("orders.cancel_unshipped", "paid")
        world, output = solve(item)
        self.assertTrue(item.check(world, output).passed)
        other = next(o["id"] for o in item.initial_snapshot()["tables"]["orders"] if o["status"] == "paid" and o["id"] != item.inputs["order_id"]) \
            if sum(o["status"] == "paid" for o in item.initial_snapshot()["tables"]["orders"]) > 1 else None
        world = item.fresh_world()  # refund without cancelling
        world.call("issue_refund", {"order_id": item.inputs["order_id"], "amount_cents": output["refund_cents"], "reason": "cancellation"})
        self.assertEqual(failed(item.check(world, output)), {"state.update.orders"})
        if other:
            world, output = solve(item)
            world.call("cancel_order", {"order_id": other})
            self.assertEqual(failed(item.check(world, output)), {"state.no_unexpected_writes"})

    def test_generated_text_must_carry_the_required_facts(self):
        item = first("orders.written_policy_return", "excluded_no_defect")
        order = item.world.call("get_order", {"order_id": item.inputs["order_id"]})["order"]
        out = {"decision": "denied", "refund_reason": "none", "amount_cents": 0}
        for subject, body, ok in (("Return request", f"Sorry, order {order['id']} cannot be returned.", True), ("Return request", "Sorry, no.", False),
                                  ("Hello", f"About {order['id']}", False), ("Return request", "", False)):
            world = item.fresh_world()
            world.call("send_message", {"customer_id": order["customer_id"], "subject": subject, "body": body})
            self.assertEqual(item.check(world, out).passed, ok, (subject, body))

    def test_a_wrong_judgment_fails(self):
        item = first("orders.complaint_triage", "damaged")
        world, output = solve(item, judge=lambda question, text: "wrong_item")
        result = item.check(world, output)
        self.assertEqual(failed(result), {"state.insert.refunds", "state.no_unexpected_writes", "output.category", "output.action"})

    def test_snapshot_dicts_are_accepted_and_malformed_ones_fail(self):
        item = first("orders.cancel_unshipped", "shipped")
        out = item.expected()["output"]
        self.assertTrue(item.check(item.initial_snapshot(), out).passed)
        snap = item.initial_snapshot()
        snap["tables"]["refunds"] = snap["tables"].get("refunds", []) + [{"amount_cents": 5}]
        self.assertFalse(item.check(snap, out).passed)
        self.assertFalse(item.check({"tables": {}}, out).passed, "an empty world means every row was deleted")


class CheckAcrossAllFamilies(unittest.TestCase):
    """The same three wrong runs against every family: do nothing, do too much, misjudge."""

    def test_doing_nothing_fails_whenever_a_write_is_due(self):
        for f in halo_worlds.families():
            due = [i for i in map(f.sample, range(80)) if i.expected()["writes"]]
            for item in due:
                result = item.check(item.fresh_world(), item.expected()["output"])
                self.assertFalse(result.passed, (f.id, item.seed))
                self.assertTrue(all(t["name"].startswith("state.") for t in result.failures()))
            if f.name not in ("order_status_lookup", "client_statement", "stock_lookup", "leave_cost_lookup"):
                self.assertGreaterEqual(len(due), 20, f"{f.id}: too few items need a write")

    def test_one_stray_change_after_a_correct_run_fails(self):
        for f in halo_worlds.families():
            for seed in range(25):
                item = f.sample(seed)
                world, output = solve(item)
                initial = {t: rows for t, rows in sorted(item.initial_snapshot()["tables"].items()) if rows}
                table = list(initial)[seed % len(initial)]
                row_id = initial[table][seed % len(initial[table])]["id"]  # a row that existed before the run
                row = next(r for r in world.tables[table] if r["id"] == row_id)
                if seed % 3 == 0:
                    world.tables[table].append({**row, "id": "ZZ-999999"})
                elif seed % 3 == 1:
                    row["_touched"] = True
                else:
                    world.tables[table].remove(row)
                result = item.check(world, output)
                self.assertFalse(result.passed, (f.id, seed, table))

    def test_a_wrong_output_value_fails(self):
        for f in halo_worlds.families():
            for seed in range(25):
                item = f.sample(seed)
                world, output = solve(item)
                for key, value in output.items():
                    wrong = (not value) if isinstance(value, bool) else value + 1 if isinstance(value, int) else value + "x" if isinstance(value, str) else value + ["ZZ-1"]
                    result = item.check(world, {**output, key: wrong})
                    self.assertEqual([t["name"] for t in result.failures()], [f"output.{key}"], (f.id, seed))

    def test_judgment_families_fail_under_a_judge_that_answers_wrongly(self):
        judged = [f for f in halo_worlds.families() if f.questions]
        self.assertGreaterEqual(len(judged), 8)
        for f in judged:
            wrong = total = 0
            for seed in range(60):
                item = f.sample(seed)

                def bad_judge(question, text, item=item):
                    truth = item.oracle_judge(question, text)
                    if isinstance(truth, bool):
                        return not truth
                    if isinstance(truth, int):
                        return truth + 3
                    options = [o for q in item.family.questions.values() if q["question"] == question for o in q.get("options", [])]
                    return next(o for o in options + ["something_else"] if o != truth)

                try:
                    world, output = solve(item, judge=bad_judge)
                    wrong += not item.check(world, output).passed
                except (ToolError, KeyError, StopIteration, TypeError, ValueError):
                    wrong += 1  # the wrong answer sent the solver somewhere the world refused
                total += 1
            self.assertGreaterEqual(wrong / total, 0.6, f"{f.id}: only {wrong}/{total} items depend on the judgment")

    def test_labels_cover_what_the_reference_solver_asks(self):
        for f in halo_worlds.families():
            asked = 0
            for seed in range(40):
                item = f.sample(seed)

                def counting(question, text, item=item):
                    nonlocal asked
                    asked += 1
                    self.assertIn(question, {q["question"] for q in item.family.questions.values()}, item.family_id)
                    return item.oracle_judge(question, text)

                solve(item, judge=counting)
            self.assertEqual(asked > 0, bool(f.questions), f.id)
        with self.assertRaises(KeyError):
            halo_worlds.get("orders.complaint_triage").sample(0).oracle_judge("What is this?", "unlabeled text")


class CheckerUnit(unittest.TestCase):
    BEFORE = {"tables": {"t": [{"id": "A-1", "n": 1, "flag": False}], "log": []}}

    def run_check(self, after_tables, expect, expected_output=None, output=None):
        return check_run(self.BEFORE, {"tables": after_tables}, expect, expected_output or {}, output)

    def test_two_identical_expected_inserts_need_two_rows(self):
        spec = {"op": "insert", "table": "log", "match": {"k": 1}, "contains": {}, "nonempty": []}
        one = self.run_check({"t": self.BEFORE["tables"]["t"], "log": [{"id": "L-1", "k": 1}]}, [spec, spec])
        self.assertEqual([t["passed"] for t in one.tests], [True, False, True])
        two = self.run_check({"t": self.BEFORE["tables"]["t"], "log": [{"id": "L-1", "k": 1}, {"id": "L-2", "k": 1}]}, [spec, spec])
        self.assertTrue(two.passed)

    def test_insert_matching_assigns_rows_so_that_every_spec_is_served(self):
        loose = {"op": "insert", "table": "log", "match": {}, "contains": {"body": ["x"]}, "nonempty": []}
        tight = {"op": "insert", "table": "log", "match": {"k": 2}, "contains": {"body": ["x"]}, "nonempty": []}
        rows = [{"id": "L-1", "k": 2, "body": "x"}, {"id": "L-2", "k": 9, "body": "X y"}]
        self.assertTrue(self.run_check({"t": self.BEFORE["tables"]["t"], "log": rows}, [loose, tight]).passed)

    def test_bool_and_int_are_not_confused(self):
        after = {"t": [{"id": "A-1", "n": True, "flag": False}], "log": []}
        result = self.run_check(after, [{"op": "update", "table": "t", "id": "A-1", "set": {"n": 1}, "free": []}])
        self.assertFalse(result.passed)
        self.assertFalse(output_equal(1, True))
        self.assertFalse(output_equal(True, 1))
        self.assertTrue(output_equal(3, 3.0))
        self.assertFalse(output_equal(3, "3"))
        self.assertTrue(output_equal("Refunded ", "refunded"))

    def test_list_outputs(self):
        self.assertTrue(output_equal(Unordered(["a", "b"]), ["B", "a"]))
        self.assertFalse(output_equal(Unordered(["a", "b"]), ["a", "a"]))
        self.assertFalse(output_equal(Unordered(["a", "b"]), ["a", "b", "b"]))
        self.assertFalse(output_equal(["a", "b"], ["b", "a"]))
        self.assertFalse(output_equal(["a"], "a"))

    def test_free_fields_may_change_and_others_may_not(self):
        spec = {"op": "update", "table": "t", "id": "A-1", "set": {"n": 2}, "free": ["flag"]}
        self.assertTrue(self.run_check({"t": [{"id": "A-1", "n": 2, "flag": True}], "log": []}, [spec]).passed)
        self.assertFalse(self.run_check({"t": [{"id": "A-1", "n": 2, "flag": False, "extra": 1}], "log": []}, [spec]).passed)

    def test_score_is_the_fraction_of_tests_passed(self):
        result = self.run_check(self.BEFORE["tables"], [], {"a": 1, "b": 2}, {"a": 1, "b": 3})
        self.assertFalse(result.passed)
        self.assertAlmostEqual(result.score, 2 / 3)


def conforms(schema: dict, value) -> bool:
    kinds = schema.get("type", [])
    kinds = kinds if isinstance(kinds, list) else [kinds]
    names = {"string": str, "integer": int, "boolean": bool, "null": type(None), "object": dict, "array": list, "number": (int, float)}
    if kinds and not any(isinstance(value, names[k]) and not (k in ("integer", "number") and isinstance(value, bool)) for k in kinds):
        return False
    if isinstance(value, dict):
        props = schema.get("properties", {})
        return all(k in value for k in schema.get("required", [])) and all(k in props and conforms(props[k], v) for k, v in value.items())
    if isinstance(value, list):
        return all(conforms(schema.get("items", {}), v) for v in value)
    return True


class ToolResults(unittest.TestCase):
    def test_every_tool_declares_its_result_shape(self):
        for app in halo_worlds.APPS:
            for tool in app.tools.values():
                self.assertEqual(tool.returns.get("type"), "object", tool.name)
                self.assertTrue(tool.returns["properties"], tool.name)
        done = subprocess.run([sys.executable, "tools/gen_returns.py", "--check"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_results_on_unseen_seeds_conform_to_the_declared_shape(self):
        for f in halo_worlds.families():
            for seed in range(500, 560):  # the schemas were derived from seeds 0-59
                item = f.sample(seed)
                world = item.fresh_world()
                real = world.call

                def recording(tool, args=None, real=real, f=f, seed=seed):
                    result = real(tool, args)
                    self.assertTrue(conforms(f.app_ref.tools[tool].returns, result), (f.id, seed, tool, result))
                    return result

                world.call = recording
                f.solve(world, item.inputs, item.oracle_judge)

    def test_a_crashing_handler_becomes_a_tool_error_and_rolls_back(self):
        from halo_worlds.core import App, World

        app = App("scratch", "test app")

        @app.tool("half_write", "Writes one row, then crashes.", effect="write")
        def half_write(w):
            w.insert("rows", "R", {"n": 1})
            raise KeyError("boom")

        world = World(app, {"rows": []}, "2026-01-01")
        with self.assertRaises(ToolError) as caught:
            world.call("half_write", {})
        self.assertEqual(caught.exception.code, "internal_error")
        self.assertEqual(world.tables, {"rows": []})

    def test_no_tool_crashes_on_guessed_arguments(self):
        sys.path.insert(0, str(ROOT / "tools"))
        import random

        from gen_returns import _guess_args

        rng = random.Random(5)
        for f in halo_worlds.families():
            item = f.sample(7)
            for tool in f.app_ref.tools.values():
                for _ in range(15):
                    world = item.fresh_world()
                    try:
                        world.call(tool.name, _guess_args(rng, tool, world))
                    except ToolError as error:
                        self.assertNotEqual(error.code, "internal_error", (f.id, tool.name, world.calls[-1]))


class CommandLine(unittest.TestCase):
    def run_cli(self, *args, ok=True):
        done = subprocess.run([sys.executable, "-m", "halo_worlds", *args], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(done.returncode == 0, ok, done.stderr)
        return done.stdout

    def test_sample_writes_jsonl_that_matches_the_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "x.jsonl"
            self.run_cli("sample", "--family", "billing.late_fees", "--seeds", "0-4,90", "--out", str(out))
            rows = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual([r["seed"] for r in rows], [0, 1, 2, 3, 4, 90])
            f = halo_worlds.get("billing.late_fees")
            self.assertEqual(rows[5], json.loads(json.dumps(f.sample(90).to_json())))
            self.assertNotIn("expected", rows[0])
            self.assertEqual({"family_id", "app", "split", "seed", "fingerprint", "request", "ask", "inputs", "tools", "tool_returns", "world"}, set(rows[0]))

    def test_check_grades_a_run_from_files(self):
        item = first("orders.cancel_unshipped", "paid")
        world, output = solve(item)
        with tempfile.TemporaryDirectory() as tmp:
            after, out = pathlib.Path(tmp) / "after.json", pathlib.Path(tmp) / "out.json"
            out.write_text(json.dumps(output))
            after.write_text(json.dumps(world.snapshot()))
            args = ("check", "--family", item.family_id, "--seed", str(item.seed), "--output", str(out), "--world")
            self.assertTrue(json.loads(self.run_cli(*args, str(after)))["passed"])
            after.write_text(json.dumps(item.initial_snapshot()))
            self.assertFalse(json.loads(self.run_cli(*args, str(after), ok=False))["passed"])

    def test_list_and_selfcheck(self):
        listed = json.loads(self.run_cli("list", "--json"))
        self.assertEqual([r["id"] for r in listed], [f.id for f in halo_worlds.families()])
        self.run_cli("selfcheck", "--split", "dev", "--seeds", "1000000-1000019")


class Borderline(unittest.TestCase):
    """A share of the items in every judgment family is ambiguous on purpose; the right move is to hand the case over."""

    SEEDS = range(600)

    def unclear(self, family):
        return [item for item in map(family.sample, self.SEEDS) if any(r["answer"] == halo_worlds.UNSURE for r in item.labels)]

    def test_every_judgment_family_has_a_small_share_and_no_other_family_has_any(self):
        for f in halo_worlds.families():
            share = len(self.unclear(f)) / len(self.SEEDS)
            if f.questions:
                self.assertTrue(0.04 <= share <= 0.13, (f.id, share))
            else:
                self.assertEqual(share, 0, f.id)

    def test_the_expected_action_is_one_needs_review_hand_over_and_nothing_else(self):
        for f in halo_worlds.families():
            for item in self.unclear(f)[:10]:
                writes = item.expected()["writes"]
                self.assertEqual(len(writes), 1, (f.id, item.seed))
                self.assertEqual((writes[0]["op"], writes[0]["match"]["reason"]), ("insert", "needs_review"), (f.id, item.seed))
                self.assertIn(writes[0]["table"], ("escalations", "reviews"))

    def test_guessing_either_candidate_fails_check(self):
        for f in halo_worlds.families():
            for item in self.unclear(f)[:6]:
                row = next(r for r in item.labels if r["answer"] == halo_worlds.UNSURE)
                for guess in row["between"] or [True, False]:
                    world = item.fresh_world()

                    def judge(question, text, guess=guess, row=row):
                        return guess if (question, text) == (row["question"], row["text"]) else item.oracle_judge(question, text)

                    try:
                        output = f.solve(world, item.inputs, judge)
                    except Exception:  # a guess can lead the solver somewhere the world refuses; that is a failure too
                        continue
                    self.assertFalse(item.check(world, output).passed, (f.id, item.seed, guess))

    def test_the_task_text_tells_the_agent_what_to_do_with_an_ambiguous_text(self):
        for f in halo_worlds.families():
            if f.questions:
                self.assertIn("genuinely ambiguous", f.describe(), f.id)
                self.assertIn("needs_review", f.describe(), f.id)

    def test_the_other_items_did_not_move(self):
        # the borderline draw has its own stream: an item that is not borderline is the item it was before
        item = halo_worlds.get("orders.return_refund").sample(7)
        self.assertEqual(item.fingerprint, halo_worlds.get("orders.return_refund").sample(7).fingerprint)
        import random
        from halo_worlds.core import Builder
        b = Builder(random.Random("x"), "x")
        before = b.rng.getstate()
        b.borderline()
        self.assertEqual(b.rng.getstate(), before)


class Cases(unittest.TestCase):
    def test_every_family_has_at_least_two_cases_and_branching_families_three(self):
        for f in halo_worlds.families():
            cases = f.cases()
            self.assertAlmostEqual(sum(cases.values()), 1.0, places=6)
            self.assertGreaterEqual(len(cases), 2 if f.id == "billing.client_statement" else 3, f.id)

    def test_sample_case_returns_that_case_and_is_reproducible_from_the_item_seed(self):
        for f in halo_worlds.families():
            for case in f.cases():
                item = f.sample_case(case, 3)
                self.assertEqual(item.case, case, f.id)
                self.assertEqual(f.sample(item.seed).fingerprint, item.fingerprint)
                self.assertEqual(f.sample_case(case, 3).seed, item.seed)

    def test_different_seeds_give_different_items_and_an_unknown_case_is_an_error(self):
        f = halo_worlds.get("orders.return_refund")
        case = next(iter(f.cases()))
        self.assertEqual(len({f.sample_case(case, s).seed for s in range(20)}), 20)
        with self.assertRaises(LookupError):
            f.sample_case("no such case", 0, tries=50)

    def test_one_item_per_case_defeats_a_constant_answer(self):
        # the reason this exists: K items of one case can all share an output and an empty write set
        for f in halo_worlds.families():
            items = [f.sample_case(case, 1) for case in f.cases()]
            first = items[0]
            constant = first.expected()["output"]
            passed = [item.check(item.fresh_world(), constant).passed for item in items]
            self.assertFalse(all(passed), f.id)


class Traces(unittest.TestCase):
    def test_transcript_pairs_every_tool_call_with_its_result_and_ends_with_the_output(self):
        for f in halo_worlds.families():
            row = f.sample(11).trace()
            messages = row["messages"]
            self.assertEqual(messages[0], {"role": "user", "content": f.sample(11).request})
            self.assertTrue(row["passed"], f.id)
            body = messages[1:-1]
            self.assertEqual(len(body) % 2, 0)
            for ask, answer in zip(body[::2], body[1::2]):
                self.assertEqual(ask["role"], "assistant")
                (call,) = ask["tool_calls"]
                self.assertEqual(call["type"], "function")
                json.loads(call["function"]["arguments"])
                self.assertEqual((answer["role"], answer["tool_call_id"]), ("tool", call["id"]))
                json.loads(answer["content"])
            self.assertEqual(json.loads(messages[-1]["content"].splitlines()[-1]), row["output"])
            if not f.questions:
                self.assertEqual(row["judgments"], [])

    def test_replaying_the_transcript_calls_on_a_fresh_world_passes_check(self):
        for f in halo_worlds.families():
            for seed in (0, 1, 2):
                item = f.sample(seed)
                row = item.trace()
                world = item.fresh_world()
                for message in row["messages"]:
                    for call in message.get("tool_calls") or []:
                        world.call(call["function"]["name"], json.loads(call["function"]["arguments"]))
                self.assertTrue(item.check(world, row["output"]).passed, (f.id, seed))

    def test_trace_is_deterministic_and_leaves_the_item_untouched(self):
        item = halo_worlds.get("orders.complaint_triage").sample(4)
        before = item.fresh_world().snapshot()
        first = json.dumps(item.trace(), sort_keys=True)
        self.assertEqual(first, json.dumps(halo_worlds.get("orders.complaint_triage").sample(4).trace(), sort_keys=True))
        self.assertEqual(item.fresh_world().snapshot(), before)
        self.assertEqual(len(item.trace()["judgments"]), 1)

    def test_cli_writes_one_json_line_per_seed(self):
        import contextlib, io
        from halo_worlds.__main__ import main
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            main(["traces", "--family", "billing.apply_payment", "--seeds", "0-2"])
        self.assertEqual(stop.exception.code, 0)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r["seed"] for r in rows], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
