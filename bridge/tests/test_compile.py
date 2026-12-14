"""Runner.check / Runner.compile: a workflow-mode script checked and compiled over the stdio host (checkScript,
compileScript), then the compiled workflow run with fake adapters. Needs a host that serves those methods: a built
dist/cli.js from halo/integration or later (AGENTRUN_HOST_JS), or a bundle vendored from one."""

import unittest
from pathlib import Path

from agentrun_bridge import CompilerUnavailable, RpcError, Runner


def obj(props):
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


S, N = {"type": "string"}, {"type": "number"}
TOOLS = [
    {"name": "get_order", "effect": "read", "parameters": obj({"order_id": S}), "returns": obj({"order": obj({"id": S, "price": N})})},
    {"name": "refund", "effect": "write", "parameters": obj({"order_id": S, "amount": N}), "returns": obj({"refund": obj({"id": S})})},
]
SCRIPT = ("const price = await tools.get_order({ order_id: input.order_id }).then((r) => r.order.price);\n"
          "const half = price / 2;\n"
          "await tools.refund({ order_id: input.order_id, amount: half });\n"
          "return { refunded: half };")
OUTPUT = obj({"refunded": N})


class CompileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = Runner(timeout=30)
        methods = cls.runner._call("initialize", {}, None)["methods"]
        if "compileScript" not in methods:
            cls.runner.close()
            raise unittest.SkipTest("this host predates checkScript / compileScript: re-vendor from halo/integration")

    @classmethod
    def tearDownClass(cls):
        cls.runner.close()

    def test_compile_then_run(self):
        result = self.runner.compile(SCRIPT, TOOLS, output_schema=OUTPUT, input_schema=obj({"order_id": S}), name="half-refund")
        self.assertTrue(result["ok"], result.get("diagnostics"))
        self.assertEqual(result["diagnostics"], [])
        self.assertEqual(result["workflow"]["name"], "half-refund")
        self.assertEqual([t["name"] for t in result["facts"]["tools"]], ["get_order", "refund"])
        self.assertTrue(self.runner.validate(result["workflow"], {"order_id": "o-7"})["ok"])
        calls = []

        def effect(request):
            calls.append((request["node"]["tool"], request["input"]))
            return {"order": {"id": "o-7", "price": 30}} if request["node"]["tool"] == "get_order" else {"refund": {"id": "r-1"}}

        run = self.runner.run(result["workflow"], {"order_id": "o-7"}, run_effect=effect)
        self.assertTrue(run["ok"], run["error"])
        self.assertEqual(run["output"], {"refunded": 15})
        self.assertEqual(calls, [("get_order", {"order_id": "o-7"}), ("refund", {"order_id": "o-7", "amount": 15})])

    def test_a_refused_script_is_a_result_with_its_line_and_rewrite(self):
        wrong = SCRIPT.replace("r.order.price", "r.order.prise")
        for result in (self.runner.compile(wrong, TOOLS), self.runner.check(wrong, TOOLS)):
            self.assertFalse(result["ok"])
            self.assertNotIn("workflow", result)
            [d] = result["diagnostics"]
            self.assertEqual((d["line"], d["column"], d["code"]), (1, 87, "unknown-field"))
            self.assertIn("price", d["rewrite"])

    def test_check_matches_compile_without_a_workflow(self):
        checked = self.runner.check(SCRIPT, TOOLS, output_schema=OUTPUT)
        compiled = self.runner.compile(SCRIPT, TOOLS, output_schema=OUTPUT)
        self.assertTrue(checked["ok"])
        self.assertNotIn("workflow", checked)
        self.assertEqual(checked["facts"], compiled["facts"])

    def test_malformed_params_raise(self):
        with self.assertRaises(RpcError) as caught:
            self.runner.compile(SCRIPT, [{"effect": "read"}])
        self.assertEqual(caught.exception.code, -32602)

    def test_compiler_meta_names_the_bundle(self):
        meta = self.runner.compiler_meta()
        self.assertEqual(meta["via"], "stdio")
        self.assertRegex(meta["sha256"], r"^[0-9a-f]{64}$")


OLD_HOST = Path(__file__).parent / "old_host" / "bin" / "agentrun-host.mjs"


class OldHostTest(unittest.TestCase):
    """A host without workflow mode (a bundle vendored before it, stood in for by tests/old_host) fails compile and
    check at once, by name. The stand-in keeps this running whatever host is vendored."""

    def test_a_host_without_compile_script_raises_compiler_unavailable(self):
        with Runner(host_js=str(OLD_HOST), timeout=30) as runner:
            self.assertNotIn("compileScript", runner._call("initialize", {}, None)["methods"])
            for call in (runner.compile, runner.check):
                with self.assertRaisesRegex(CompilerUnavailable, "re-vendor"):
                    call(SCRIPT, TOOLS)


if __name__ == "__main__":
    unittest.main()
