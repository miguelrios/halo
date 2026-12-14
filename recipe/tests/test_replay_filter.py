"""The clean DOSE3 replay filter: the read-through's 22 ids and every abstention row with a tool call are gone. Nothing else
changes: the kept rows are the source's other rows, byte for byte and in order."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "recipe"))

import replay_filter as rf  # noqa: E402

REPLAY = ROOT / "recipe/qwen3.8-27b/data/replay-280.messages.jsonl"
FILTERED = ROOT / "recipe/qwen3.8-27b/data/replay-filtered.messages.jsonl"
RECORD = ROOT / "recipe/qwen3.8-27b/data/replay-filtered.json"


class ReplayFilter(unittest.TestCase):
    def setUp(self):
        self.lines = [x for x in REPLAY.read_bytes().splitlines(keepends=True) if x.strip()]
        self.rows = [json.loads(x) for x in self.lines]

    def test_review_ids_and_abstention_tool_calls_are_dropped(self):
        kept, dropped = rf.filter_lines(self.lines)
        kept_ids = {json.loads(x)["id"] for x in kept}
        abst = {r["id"] for r in self.rows if r["id"].split("/")[1:3] == ["tool_use", "abstention"]
                and any(m.get("role") == "assistant" and m.get("tool_calls") for m in r["messages"])}
        self.assertEqual(len(rf.REVIEW_IDS), 22)
        self.assertFalse(set(rf.REVIEW_IDS) & kept_ids)
        self.assertFalse(abst & kept_ids)
        self.assertIn("replay320/tool_use/abstention/030", dropped)
        self.assertIn("replay320/instruction_following/018", dropped)

    def test_nothing_else_is_touched(self):
        kept, dropped = rf.filter_lines(self.lines)
        expect = [x for x in self.lines if json.loads(x)["id"] not in dropped]
        self.assertEqual(kept, expect)
        self.assertEqual(len(kept) + len(dropped), len(self.lines))
        # an abstention row with no tool call stays
        quiet = [r["id"] for r in self.rows if r["id"].split("/")[1:3] == ["tool_use", "abstention"]
                 and not any(m.get("role") == "assistant" and m.get("tool_calls") for m in r["messages"])
                 and r["id"] not in rf.REVIEW_IDS]
        self.assertTrue(quiet)
        self.assertTrue(set(quiet) <= {json.loads(x)["id"] for x in kept})

    def test_committed_output_matches_the_filter(self):
        kept, dropped = rf.filter_lines(self.lines, rf.load_v2_ids())
        self.assertEqual(FILTERED.read_bytes(), b"".join(kept))
        rec = json.loads(RECORD.read_text())
        self.assertEqual(sorted(rec["dropped"]), sorted(dropped))


if __name__ == "__main__":
    unittest.main()


class ReplayFilterV2(unittest.TestCase):
    """v2 (part-B amendment 5): the ids in replay-flags-v2.json are dropped on top of v1's; nothing else changes."""

    def test_v2_ids_are_dropped_and_nothing_else(self):
        lines = [x for x in REPLAY.read_bytes().splitlines(keepends=True) if x.strip()]
        v2 = rf.load_v2_ids(ROOT / "recipe/qwen3.8-27b/data/replay-flags-v2.json")
        kept, dropped = rf.filter_lines(lines, v2)
        kept_ids = {json.loads(x)["id"] for x in kept}
        self.assertFalse(set(v2) & kept_ids)
        self.assertFalse(set(rf.REVIEW_IDS) & kept_ids)
        for i in v2:
            self.assertIn("review_flag_v2", dropped[i])
        expect = [x for x in lines if json.loads(x)["id"] not in dropped]
        self.assertEqual(kept, expect)

    def test_an_unknown_v2_id_is_refused(self):
        ids = {json.loads(x)["id"] for x in REPLAY.read_bytes().splitlines() if x.strip()}
        with self.assertRaises(SystemExit):
            rf.check_v2_ids(["replay320/knowledge/999999"], ids)
