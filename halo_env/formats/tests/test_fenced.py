"""formats.fenced: decode/encode, round trip over the gold workflows, error messages. No network, no bridge."""

import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]

from formats import fenced  # noqa: E402

GOLD = ROOT.parent / "worlds" / "gold"

DOC = {
    "v": 2,
    "name": "t",
    "schemas": {"Input": {"type": "object"}, "Output": {"type": "object"}},
    "input": {"schemaId": "Input"},
    "output": {"schemaId": "Output", "path": "out"},
    "root": {
        "node": "chain",
        "steps": [
            {"node": "call", "label": "get", "via": "tool", "tool": "get_order", "args": {"order_id": "{order_id}"}, "as": "order"},
            {"node": "code", "label": "plan", "as": "plan"},
            {
                "node": "route",
                "label": "act",
                "valuePath": "plan.decision",
                "as": "acted",
                "branches": {
                    "refund": {"body": {"node": "code", "label": "note", "as": "out"}},
                    "none": {"body": {"node": "code", "label": "noop", "code": "(s) => ({})"}},
                },
            },
        ],
    },
}

REPLY = """```json
%s
```
```js
// @plan
(s) => {
  const msg = "it's \\"late\\"";   // quotes and a backslash: \\d+
  return { decision: s.order.late ? "refund" : "none", msg };
}
```

```javascript
// @note
(s) => ({ text: `order ${s.order.id}` })
```
""" % json.dumps(DOC, indent=1)


class DecodeTest(unittest.TestCase):
    def test_bodies_become_code_strings_verbatim(self):
        wf = fenced.decode(REPLY)
        steps = wf["root"]["steps"]
        self.assertEqual(
            steps[1]["code"],
            '(s) => {\n  const msg = "it\'s \\"late\\"";   // quotes and a backslash: \\d+\n'
            '  return { decision: s.order.late ? "refund" : "none", msg };\n}',
        )
        self.assertEqual(steps[2]["branches"]["refund"]["body"]["code"], "(s) => ({ text: `order ${s.order.id}` })")

    def test_inline_code_is_left_alone(self):
        wf = fenced.decode(REPLY)
        self.assertEqual(wf["root"]["steps"][2]["branches"]["none"]["body"]["code"], "(s) => ({})")

    def test_everything_else_is_the_json_block(self):
        wf = fenced.decode(REPLY)
        for node in fenced.iter_nodes(wf["root"]):
            if node["node"] == "code":
                del node["code"]
        expected = json.loads(json.dumps(DOC))
        del expected["root"]["steps"][2]["branches"]["none"]["body"]["code"]
        self.assertEqual(wf, expected)

    def test_named_reference_shares_one_block(self):
        doc = json.loads(json.dumps(DOC))
        doc["root"]["steps"][1]["code"] = "@shared"
        doc["root"]["steps"][2]["branches"]["refund"]["body"]["code"] = "@shared"
        wf = fenced.decode("```json\n%s\n```\n```js\n// @shared\n(s) => ({})\n```" % json.dumps(doc))
        self.assertEqual(wf["root"]["steps"][1]["code"], "(s) => ({})")
        self.assertEqual(wf["root"]["steps"][2]["branches"]["refund"]["body"]["code"], "(s) => ({})")

    def test_info_string_names_a_block(self):
        doc = json.loads(json.dumps(DOC))
        del doc["root"]["steps"][2]
        wf = fenced.decode("```json\n%s\n```\n```js plan\n(s) => ({})\n```" % json.dumps(doc))
        self.assertEqual(wf["root"]["steps"][1]["code"], "(s) => ({})")

    def test_leading_think_block_is_dropped(self):
        self.assertEqual(fenced.decode("<think>\nplan\n</think>\n" + REPLY), fenced.decode(REPLY))


class DecodeErrorTest(unittest.TestCase):
    def check(self, reply, fragment):
        with self.assertRaises(fenced.FormatError) as caught:
            fenced.decode(reply)
        self.assertIn(fragment, str(caught.exception))

    def test_missing_block_names_the_label(self):
        self.check(REPLY.replace("// @note", "// @other"), "code node 'note' has no js block")

    def test_unused_block(self):
        self.check(REPLY + "```js\n// @extra\n(s) => ({})\n```\n", "@extra match no code node label")

    def test_duplicate_block(self):
        self.check(REPLY + "```js\n// @plan\n(s) => ({})\n```\n", "two js blocks are named @plan")

    def test_prose_outside_blocks(self):
        self.check("Here is the workflow:\n" + REPLY, "text outside a fenced block at line 1")

    def test_unclosed_block(self):
        self.check(REPLY.rstrip()[:-3], "not closed")

    def test_bad_json(self):
        self.check("```json\n{\"v\": 2,\n```", "the json block is not valid JSON")

    def test_no_json_block(self):
        self.check("```js\n// @a\n(s) => ({})\n```", "exactly one json block")

    def test_unnamed_js_block(self):
        self.check("```json\n%s\n```\n```js\n(s) => ({})\n```" % json.dumps(DOC), "does not say which code node")

    def test_plain_json_reply_is_refused(self):
        self.check(json.dumps(DOC), "text outside a fenced block")


class EncodeTest(unittest.TestCase):
    def test_round_trip_of_the_gold_workflows(self):
        files = sorted(GOLD.glob("*.json"))
        self.assertGreaterEqual(len(files), 24)
        moved = 0
        for path in files:
            workflow = json.loads(path.read_text(encoding="utf-8"))
            text = fenced.encode(workflow)
            self.assertEqual(fenced.decode(text), workflow, path.name)
            moved += text.count("\n// @")
            head = text.split("\n```\n", 1)[0]
            self.assertNotIn('"code":"(', head, path.name)  # no code body is left inside the JSON block
        self.assertGreater(moved, 24)

    def test_code_that_cannot_move_stays_inline(self):
        doc = json.loads(json.dumps(DOC))
        doc["root"]["steps"][1]["code"] = "  (s) => ({})  "  # surrounding whitespace would not survive a block
        doc["root"]["steps"][2]["branches"]["refund"]["body"]["code"] = "(s) => ({ t: '\n```' })"
        self.assertEqual(fenced.decode(fenced.encode(doc)), doc)

    def test_duplicate_labels_stay_inline(self):
        doc = json.loads(json.dumps(DOC))
        doc["root"]["steps"][1]["code"] = "(s) => ({ a: 1 })"
        doc["root"]["steps"][2]["branches"]["refund"]["body"].update(label="plan", code="(s) => ({ a: 2 })")
        self.assertEqual(fenced.decode(fenced.encode(doc)), doc)

    def test_indent(self):
        doc = json.loads(json.dumps(DOC))
        doc["root"]["steps"][1]["code"] = "(s) => ({})"
        doc["root"]["steps"][2]["branches"]["refund"]["body"]["code"] = "(s) => ({})"
        self.assertEqual(fenced.decode(fenced.encode(doc, indent=1)), doc)


class PromptTest(unittest.TestCase):
    def test_rewrites_the_current_compile_prompt(self):
        from halo_env.prompt import COMPILE_SYSTEM_PROMPT

        text = fenced.system_prompt(COMPILE_SYSTEM_PROMPT)
        self.assertNotIn("no code fences", text)
        self.assertNotIn('code {"code"', text)
        self.assertIn("// @<label>", text)
        example = text.split("Example of the shape:\n", 1)[1]
        steps = fenced.decode(example)["root"]["steps"]
        self.assertEqual(steps[-1]["code"].splitlines()[0], "(s) => {")
        # the first version showed a label only on the code node and teachers dropped it from every other node
        self.assertTrue(all(step.get("label") for step in steps))
        self.assertEqual(steps[0]["via"], "tool")

    def test_refuses_an_unknown_base_prompt(self):
        with self.assertRaises(ValueError):
            fenced.system_prompt("You compile workflows.")


if __name__ == "__main__":
    unittest.main()
