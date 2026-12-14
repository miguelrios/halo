"""Rung-3 judge rows: the choice subset as committed, and the yes / no / unclear specs. No model and no network: the
only endpoint is the bridge's fake server on localhost, and the embedding check is not run here."""

import collections
import hashlib
import json
import pathlib
import re
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = ROOT.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(WORK / "halo_env"), str(WORK / "bridge")]

import halo_worlds  # noqa: E402
from halo_worlds import bank, compose  # noqa: E402,F401
import j3_rows  # noqa: E402

try:
    import judge_rows  # noqa: E402
    from agentrun_bridge.testing import FakeOpenAI  # noqa: E402,F401

    BRIDGE = True
except ImportError:
    BRIDGE = False

OUT = WORK / "results" / "j3rows"
OFF_TOPIC = re.compile(r"cancel|leav|switch|withdraw|vendor|subscri|defect|damag|broken|refund|return(?!ed via)|video|attend|outage|unusable", re.I)


def provenance(row: dict) -> dict:
    return json.loads(row["provenance"])


@unittest.skipUnless((OUT / "choice-rows.jsonl").exists(), "the committed rows are not beside this package")
class ChoiceRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = (OUT / "choice-rows.jsonl").read_text()
        cls.rows = [json.loads(line) for line in cls.text.splitlines()]
        cls.manifest = json.loads((OUT / "choice-manifest.json").read_text())

    def test_the_file_is_the_one_the_manifest_names(self):
        self.assertEqual(hashlib.sha256(self.text.encode()).hexdigest(), self.manifest["sha256"])
        self.assertEqual(len(self.rows), 1000)
        self.assertEqual(self.manifest["worlds_fingerprint"], j3_rows.matcher.worlds_fingerprint())

    def test_every_row_is_a_line_of_the_source_file_and_none_is_a_teacher_script_row(self):
        source = set((WORK / j3_rows.SOURCE).read_text().splitlines())
        self.assertTrue(set(self.text.splitlines()) <= source)
        self.assertEqual({provenance(row)["script_source"] for row in self.rows}, {"composed"})
        self.assertFalse({row["family_id"] for row in self.rows} & {"support.route_ticket", "orders.complaint_triage"})
        for row in self.rows:
            self.assertEqual(halo_worlds.get(row["family_id"]).split, "train")

    def test_the_quotas_hold(self):
        for name, unclear in (("unclear", True), ("clear", False)):
            part = [provenance(row) for row in self.rows if provenance(row)["unclear"] == unclear]
            self.assertEqual(len(part), j3_rows.CHOICE_QUOTAS[name]["rows"])
            position = collections.Counter("ABCD"[p["options"].index("unclear")] for p in part)
            self.assertEqual(dict(position), j3_rows.CHOICE_QUOTAS[name]["position"])
            per_question = collections.Counter(p["bank"][0]["question"] for p in part)
            self.assertEqual(len(per_question), 35)
            self.assertLessEqual(max(per_question.values()) - min(per_question.values()), 1)

    def test_an_unclear_row_answers_the_letter_of_the_unclear_option(self):
        for row in self.rows:
            p = provenance(row)
            self.assertEqual(p["options"]["ABCD".index(row["messages"][-1]["content"])], p["option"])


class Pick(unittest.TestCase):
    def test_positions_come_out_exact_and_questions_even(self):
        rows = [{"id": f"r{i}", "_question": f"q{i % 5}", "_option": "x", "_position": (i // 5 + i % 3) % 4} for i in range(200)]
        quota = {"rows": 102, "position": {"A": 26, "B": 25, "C": 26, "D": 25}}
        picked = j3_rows.pick_class(rows, quota, "t")
        self.assertEqual(dict(sorted(collections.Counter("ABCD"[r["_position"]] for r in picked).items())), quota["position"])
        per_question = collections.Counter(r["_question"] for r in picked)
        self.assertLessEqual(max(per_question.values()) - min(per_question.values()), 1)
        self.assertEqual([r["id"] for r in picked], [r["id"] for r in j3_rows.pick_class(rows, quota, "t")])

    def test_a_quota_the_rows_cannot_fill_stops_the_build(self):
        rows = [{"id": f"r{i}", "_question": "q", "_option": "x", "_position": 0} for i in range(8)]
        with self.assertRaises(SystemExit):
            j3_rows.pick_class(rows, {"rows": 8, "position": {"A": 2, "B": 2, "C": 2, "D": 2}}, "t")
        with self.assertRaises(SystemExit):
            j3_rows.pick_class(rows, {"rows": 9, "position": {"A": 9, "B": 0, "C": 0, "D": 0}}, "t")


class YesNoSpecs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = j3_rows.load_spec()
        cls.plan = j3_rows.slots(cls.spec)

    def test_900_slots_300_per_class_and_the_letter_says_nothing(self):
        self.assertEqual(len(self.plan), 900)
        self.assertEqual(len({slot["id"] for slot in self.plan}), 900)
        self.assertEqual(collections.Counter(slot["truth"] for slot in self.plan), {"yes": 300, "no": 300, "unclear": 300})
        self.assertEqual(collections.Counter("ABC"[slot["order"].index("unclear")] for slot in self.plan), {"A": 300, "B": 300, "C": 300})
        for truth in ("yes", "no", "unclear"):
            letters = collections.Counter(slot["letter"] for slot in self.plan if slot["truth"] == truth)
            self.assertEqual(letters, {"A": 100, "B": 100, "C": 100})
        per_cell = collections.Counter((slot["question"], slot["truth"], tuple(slot["order"]), slot["form"]) for slot in self.plan)
        self.assertEqual(set(per_cell.values()), {1})  # each order once with meanings and once bare

    def test_the_questions_are_on_the_six_composed_apps_and_are_nobody_elses(self):
        asked = {spec["question"] for family in halo_worlds.families() for spec in family.questions.values()}
        asked |= {q for spec in bank.SPECS.values() for q in (spec["question"], *spec.get("also", {}))}
        norm = j3_rows.matcher._norm
        for question in self.spec["questions"]:
            self.assertIn(question["app"], j3_rows.APPS)
            self.assertNotIn(norm(question["question"]), {norm(q) for q in asked})
            self.assertIsNone(OFF_TOPIC.search(question["question"]), question["question"])
        self.assertEqual(collections.Counter(q["app"] for q in self.spec["questions"] if q["split"] == "train"), {"fleet": 5, "claims": 4, "grants": 4, "library": 4, "rentals": 4, "repairs": 4})

    def test_the_top_up_round_only_adds_jobs_after_the_first_round_for_the_kinds_its_plan_names(self):
        first = j3_rows.writer_prompts(self.spec)
        both = j3_rows.writer_prompts(self.spec, top_up=True)
        self.assertEqual(both[: len(first)], first)  # first-round jobs unchanged and first, so their texts are admitted first
        extra = both[len(first) :]
        if not j3_rows.TOPUP.exists():
            return self.assertEqual(extra, [])
        plan = json.loads(j3_rows.TOPUP.read_text())
        self.assertEqual(self.spec["top_up"]["rounds"], 1)
        self.assertFalse({p["id"] for p in extra} & {p["id"] for p in first})
        self.assertEqual(len({p["id"] for p in extra}), len(extra))
        self.assertFalse({p["user"] for p in extra} & {p["user"] for p in first})  # new briefs, never a first-round job again
        asked = collections.Counter()
        for prompt in extra:
            self.assertEqual((prompt["truth"], prompt["system"]), (j3_rows.UNCLEAR, self.spec["system"]))
            asked[prompt["question"], prompt["kind"]] += prompt["texts"]
        by_id = {q["id"]: q for q in self.spec["questions"]}
        want = {}
        for cell in plan["cells"]:
            count = self.spec["classes"][j3_rows.UNCLEAR]["kinds"][cell["kind"]][0]
            self.assertLess(cell["admitted_before"], count)  # a kind that had its count gets no more drafts
            self.assertEqual(cell["drafts"], count * self.spec["top_up"]["drafts_per_row"][by_id[cell["question"]]["split"]])
            want[cell["question"], cell["kind"]] = cell["drafts"]
        self.assertEqual(dict(asked), want)

    def test_a_top_up_job_is_a_first_round_job_of_its_question_and_kind_with_other_briefs(self):
        def strip(prompt):
            return re.sub(r"^\d+\. .*\n", "", prompt["user"], flags=re.M)

        first = j3_rows.writer_prompts(self.spec)
        extra = j3_rows.writer_prompts(self.spec, top_up=True)[len(first) :]
        template = {}
        for prompt in first:
            if prompt["truth"] == j3_rows.UNCLEAR and prompt["texts"] == self.spec["texts_per_job"]:
                template.setdefault((prompt["question"], prompt["kind"]), strip(prompt))
        pools = [set(self.spec[name]) for name in ("lengths", "voices", "details")]
        for prompt in extra:
            self.assertEqual(prompt["texts"], self.spec["texts_per_job"])
            self.assertEqual(strip(prompt), template[prompt["question"], prompt["kind"]], prompt["id"])
            for brief in re.findall(r"^\d+\. (.*)$", prompt["user"], re.M):
                parts = brief.split("; ")
                self.assertTrue(len(parts) == 3 and all(part in pool for part, pool in zip(parts, pools)), brief)

    def test_the_writing_jobs_are_fixed_filled_in_and_cover_every_kind(self):
        prompts = j3_rows.writer_prompts(self.spec)
        self.assertEqual(prompts, j3_rows.writer_prompts(self.spec))
        asked = collections.Counter()
        for prompt in prompts:
            self.assertNotIn("{", prompt["user"])
            self.assertLessEqual(prompt["texts"], self.spec["texts_per_job"])
            self.assertEqual(len(re.findall(r"^\d+\. ", prompt["user"], re.M)), prompt["texts"])
            asked[prompt["question"], prompt["truth"], prompt["kind"]] += prompt["texts"]
        self.assertEqual(len(asked), 30 * 9)
        by_id = {q["id"]: q for q in self.spec["questions"]}
        for (question, truth, kind), n in asked.items():
            per = self.spec["write_per_row_probe" if by_id[question]["split"] == "probe" else "write_per_row"][truth]
            self.assertEqual(n, self.spec["classes"][truth]["kinds"][kind][0] * per)
        self.assertEqual((self.spec["write_per_row"]["unclear"], self.spec["write_per_row_probe"]["unclear"]), (8, 16))

    def test_a_short_cell_keeps_six_or_none_and_its_letters_stay_even(self):
        full = {(q["id"], truth, kind): count for q in self.spec["questions"] if q["split"] == "train" for truth, cls in self.spec["classes"].items() for kind, (count, _) in cls["kinds"].items()}
        self.assertEqual(j3_rows.slots(self.spec, full), self.plan)
        first, second = self.spec["questions"][0]["id"], self.spec["questions"][1]["id"]
        short = {**full, (first, "unclear", "indirect"): 1, (first, "unclear", "put_off"): 0, (second, "unclear", "indirect"): 0, (second, "unclear", "put_off"): 0,
                 (second, "unclear", "two_readings"): 2, (first, "yes", "stated"): 99}  # fmt: skip
        plan = j3_rows.slots(self.spec, short)
        cell = [slot for slot in plan if slot["question"] == first and slot["truth"] == "unclear"]
        self.assertEqual(len(cell), 6)  # 3 + 1 + 0 + 3 = 7 texts: six kept
        self.assertEqual(collections.Counter(slot["kind"] for slot in cell), {"two_readings": 3, "indirect": 1, "two_signals": 2})
        self.assertEqual(collections.Counter(slot["letter"] for slot in cell), {"A": 2, "B": 2, "C": 2})
        self.assertEqual(collections.Counter(slot["form"] for slot in cell), {"meanings": 3, "bare": 3})
        self.assertEqual(len({tuple(slot["order"]) for slot in cell}), 6)
        self.assertFalse([slot for slot in plan if slot["question"] == second and slot["truth"] == "unclear"])  # 5 texts: none
        self.assertEqual(len([slot for slot in plan if slot["question"] == first and slot["truth"] == "yes"]), 12)  # extra texts are not used
        self.assertEqual(len(plan), 900 - 6 - 12)

    def test_a_text_that_never_raises_the_matter_is_a_no_under_both_option_forms(self):
        probe = j3_rows.probe_slots(self.spec)
        by_id = {q["id"]: q for q in self.spec["questions"]}
        for question in self.spec["questions"]:
            cell = [slot for slot in (*self.plan, *probe) if slot["question"] == question["id"] and slot["kind"] == "not_raised"]
            self.assertEqual({slot["truth"] for slot in cell}, {"no"})
            self.assertEqual({slot["form"] for slot in cell}, {"meanings", "bare"})
            for slot in cell:
                _, _, asked = j3_rows.request_of(self.spec, by_id[slot["question"]], slot, "x")
                self.assertEqual(list(asked["criteria"])["ABC".index(slot["letter"])], "no")
                self.assertEqual(asked["criteria"]["unclear"], self.spec["unclear_meaning"])  # the unclear option reads the same in both forms
                self.assertEqual(asked["criteria"]["no"].endswith("or the matter does not come up at all."), slot["form"] == "meanings")

    def test_the_probe_is_on_its_own_questions_and_holds_60_open_and_60_clear(self):
        probe = j3_rows.probe_slots(self.spec)
        self.assertFalse({slot["question"] for slot in probe} & {slot["question"] for slot in self.plan})
        self.assertEqual({q["id"] for q in self.spec["questions"] if q["split"] == "probe"}, {slot["question"] for slot in probe})
        self.assertEqual(len(self.spec["questions"]) - 25, 5)
        kinds = collections.Counter((slot["truth"], slot["kind"]) for slot in probe)
        self.assertEqual({k: n for k, n in kinds.items() if k[0] == "unclear"}, {("unclear", k): 15 for k in ("two_readings", "indirect", "put_off", "two_signals")})
        self.assertEqual(sum(n for k, n in kinds.items() if k[0] == "yes"), 30)
        self.assertEqual({k[1]: n for k, n in kinds.items() if k[0] == "no"}, {"opposite_stated": 10, "opposite_in_passing": 10, "not_raised": 10})
        for truth, each in (("yes", 10), ("no", 10), ("unclear", 20)):
            self.assertEqual(collections.Counter(slot["letter"] for slot in probe if slot["truth"] == truth), {"A": each, "B": each, "C": each})
        row = j3_rows.probe_row(self.spec, next(q for q in self.spec["questions"] if q["id"] == probe[0]["question"]), probe[0], "A text.")
        self.assertEqual(set(row), {"id", "app", "question", "class", "truth", "kind", "request"})
        (asked,) = row["request"]["questions"].values()
        self.assertEqual((set(asked["criteria"]), asked["type"], row["class"]), ({"yes", "no", "unclear"}, "choice", "open"))
        short = {(q["id"], truth, kind): 99 for q in self.spec["questions"] for truth, cls in self.spec["classes"].items() for kind in cls["kinds"]}
        short[probe[0]["question"], "no", "not_raised"] = 1
        self.assertEqual(len(j3_rows.probe_slots(self.spec, short)), 120 - 6)

    @unittest.skipUnless(BRIDGE, "the bridge is not beside this package")
    def test_a_slot_renders_as_a_three_option_choice_and_reads_back(self):
        capture = judge_rows.Capture()
        try:
            by_id = {q["id"]: q for q in self.spec["questions"]}
            for slot in self.plan[:36]:
                body = j3_rows.render_yesno(capture, self.spec, by_id[slot["question"]], slot, "Some text.")
                user = body["messages"][1]["content"]
                listed = re.findall(r"^([A-C])\. (yes|no|unclear)", user, re.M)
                self.assertEqual([option for _, option in listed], slot["order"])
                self.assertIn("Answer with exactly one of: A, B, C.", user)
                self.assertIn('"Some text."', user)
                self.assertEqual("A. yes\n" in user or "B. yes\n" in user or "C. yes\n" in user, slot["form"] == "bare")
        finally:
            capture.close()

    @unittest.skipUnless((OUT / "yesno-dryrun.json").exists(), "the committed dry run is not beside this package")
    def test_the_committed_dry_run_is_of_these_specs_and_wrote_nothing(self):
        dry = json.loads((OUT / "yesno-dryrun.json").read_text())
        self.assertEqual(dry["specs"]["sha256"], hashlib.sha256(j3_rows.SPECS.read_bytes()).hexdigest())
        self.assertEqual((dry["model_calls"], dry["writing_jobs"]["calls_made"]), (0, 0))
        self.assertTrue(dry["lexical"]["ok"])


class Reworded(unittest.TestCase):
    def test_the_word_map_changes_whole_words_and_keeps_the_first_letters_case(self):
        text, changed = j3_rows.reworded("We're sure. Please tell us about our plan; I don't need ours.")
        self.assertEqual(text, "We are sure. Kindly tell us regarding my team's plan; I do not require ours.")
        self.assertEqual(changed, 6)


if __name__ == "__main__":
    unittest.main()
