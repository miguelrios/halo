"""A refused tool call inside a compiled try/catch takes the catch arm, as the same script does in Pi codemode.

Workflow mode lowers `try { await tools.read(...) } catch { ... }` to a one-item map with onItemFailure "collect". The
interpreter collects only an EffectFailure, so the bridge answers a refused call (an exception with string `code` and
`message`, halo_worlds.ToolError) with the effect failure code `effect_exit` and the tool's code and message in
`detail`. These tests compile the script with compileScript and run the workflow on the same stdio host, the build
production runs (the vendored bundle, by the sha256 its SOURCE.json records), and compare with the codemode run of the same script on the same stub world.

Needs:
- the vendored bundle (a vendored file that differs from its SOURCE.json record fails), or AGENTRUN_HOST_JS at a
  byte-identical copy of it; only an AGENTRUN_HOST_JS at another build skips these two tests;
- halo_env and halo_worlds importable, Node 22.19+ and halo_env/codemode_host/node_modules, for the codemode run.

Run from bridge/: PYTHONPATH=.:../worlds:../halo_env python -m unittest tests.test_caught_effect
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from agentrun_bridge import Runner
from agentrun_bridge.runner import REFUSAL_CODE, tool_refusal

VENDOR = Path(__file__).resolve().parents[1] / "agentrun_bridge" / "vendor"


def pinned_host(vendor: Path = VENDOR, explicit: str | None = None) -> str:
    """The host these tests run on: the production build, i.e. the vendored bundle, copied byte for byte from a
    halo/integration pin (scripts/vendor_host.sh --prebuilt) and named by its SOURCE.json, so a re-vendor moves the pin
    with it. A vendored file that does not match its SOURCE.json record fails (AssertionError): the default run must
    never skip silently. Only a deliberate override (``explicit``, from AGENTRUN_HOST_JS) at another build skips."""
    pin = json.loads((vendor / "SOURCE.json").read_text(encoding="utf-8"))["files"]["bin/agentrun-host.mjs"]
    vendored = vendor / "bin" / "agentrun-host.mjs"
    digest = hashlib.sha256(vendored.read_bytes()).hexdigest()
    if digest != pin:
        raise AssertionError(f"vendored host is {digest[:12]} but SOURCE.json records {pin[:12]}: re-run scripts/vendor_host.sh")
    if explicit:
        other = hashlib.sha256(Path(explicit).read_bytes()).hexdigest()
        if other != pin:
            raise unittest.SkipTest(f"AGENTRUN_HOST_JS is {other[:12]}, not the vendored {pin[:12]}: unset it to run these tests")
        return explicit
    return str(vendored)

try:
    from halo_worlds.core import ToolError
except ImportError:  # the unit tests below still run
    class ToolError(Exception):  # type: ignore[no-redef]
        def __init__(self, code: str, message: str):
            super().__init__(f"{code}: {message}")
            self.code = code
            self.message = message


def obj(props: dict) -> dict:
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


S, B = {"type": "string"}, {"type": "boolean"}
TOOLS = [
    {"name": "find_account", "effect": "read", "parameters": obj({"email": S}), "returns": obj({"account": obj({"id": S, "tier": S})})},
    {"name": "add_note", "effect": "write", "parameters": obj({"email": S, "note": S}), "returns": obj({"ok": B})},
]
CAUGHT = """let tier = "unknown";
try {
  const r = await tools.find_account({ email: input.email });
  tier = r.account.tier;
} catch {
  tier = "none";
}
await tools.add_note({ email: input.email, note: "tier " + tier });
return { tier };"""
UNCAUGHT = """const r = await tools.find_account({ email: input.email });
await tools.add_note({ email: input.email, note: "tier " + r.account.tier });
return { tier: r.account.tier };"""
INPUT = {"email": "ana@example.com"}


class StubWorld:
    """find_account knows nobody (not_found); add_note appends to `notes`."""

    def __init__(self) -> None:
        self.notes: list[dict] = []
        self.calls: list[str] = []

    def call(self, tool: str, args: dict):
        self.calls.append(tool)
        if tool == "find_account":
            raise ToolError("not_found", f"no account for {args.get('email')}")
        if tool == "add_note":
            self.notes.append(dict(args))
            return {"ok": True}
        raise ToolError("unknown_tool", tool)


class RefusalTest(unittest.TestCase):
    """Which exceptions from run_effect count as a refusal."""

    def test_a_tool_error_is_a_refusal(self):
        self.assertEqual(tool_refusal(ToolError("not_found", "no account")), {"code": "not_found", "message": "no account"})

    def test_an_unknown_outcome_is_never_a_refusal(self):
        late = TimeoutError("read timed out")
        late.code, late.message = "timeout", "read timed out"  # attributes alone do not make a timeout a refusal
        self.assertIsNone(tool_refusal(late))
        self.assertIsNone(tool_refusal(ConnectionResetError("lost")))
        self.assertIsNone(tool_refusal(RuntimeError("boom")))

    def test_an_exception_with_its_own_data_keeps_it(self):
        error = ToolError("busy", "try later")
        error.data = {"retryClass": "http_429"}
        self.assertIsNone(tool_refusal(error))


class PinnedHostTest(unittest.TestCase):
    """Which host the end-to-end tests run on, and when they may skip (never on the default run)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.vendor = self.tmp / "vendor"
        (self.vendor / "bin").mkdir(parents=True)
        (self.vendor / "bin" / "agentrun-host.mjs").write_text("// host\n")
        self.digest = hashlib.sha256(b"// host\n").hexdigest()

    def source(self, sha: str) -> None:
        (self.vendor / "SOURCE.json").write_text(json.dumps({"files": {"bin/agentrun-host.mjs": sha}}))

    def test_a_vendored_host_that_drifted_from_its_source_record_fails_instead_of_skipping(self):
        self.source("0" * 64)
        with self.assertRaisesRegex(AssertionError, "SOURCE.json records 000000000000"):
            pinned_host(self.vendor)
        with self.assertRaises(AssertionError):  # an override does not hide the drift either
            pinned_host(self.vendor, explicit=str(self.vendor / "bin" / "agentrun-host.mjs"))

    def test_the_default_is_the_vendored_host_and_only_an_override_at_another_build_skips(self):
        self.source(self.digest)
        self.assertEqual(pinned_host(self.vendor), str(self.vendor / "bin" / "agentrun-host.mjs"))
        same = self.tmp / "copy.mjs"
        same.write_text("// host\n")
        self.assertEqual(pinned_host(self.vendor, explicit=str(same)), str(same))
        other = self.tmp / "other.mjs"
        other.write_text("// another build\n")
        with self.assertRaises(unittest.SkipTest):
            pinned_host(self.vendor, explicit=str(other))

    def test_the_vendored_host_matches_its_source_record(self):
        pinned_host()


class CaughtEffectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        host = pinned_host(explicit=os.environ.get("AGENTRUN_HOST_JS"))
        try:
            from halo_env import codemode_mode
            codemode_mode.resolve_node()
        except Exception as exc:  # noqa: BLE001 - ImportError or CodemodeUnavailable
            raise unittest.SkipTest(f"codemode is not runnable here: {exc}")
        cls.codemode = codemode_mode
        cls.runner = Runner(host_js=host, timeout=30)

    @classmethod
    def tearDownClass(cls):
        cls.runner.close()

    def compile(self, script: str) -> dict:
        result = self.runner.compile(script, TOOLS)  # compileScript over the same stdio host that runs the workflow
        self.assertTrue(result["ok"], result.get("diagnostics"))
        return result["workflow"]

    def run_compiled(self, script: str) -> tuple[dict, StubWorld]:
        workflow = self.compile(script)
        self.assertTrue(self.runner.validate(workflow, INPUT)["ok"])
        world = StubWorld()
        result = self.runner.run(workflow, INPUT, run_effect=lambda request: world.call(request["node"]["tool"], request["input"]))
        return result, world

    def run_codemode(self, script: str) -> tuple[dict, StubWorld]:
        world = StubWorld()
        result = self.codemode.run_script(script, INPUT, world, [t["name"] for t in TOOLS], lambda request: self.fail("no judge"))
        return result, world

    def test_a_refused_read_in_try_takes_the_catch_arm_as_codemode_does(self):
        code, code_world = self.run_codemode(CAUGHT)
        self.assertEqual(code["status"], "complete", code["error"])
        compiled, world = self.run_compiled(CAUGHT)
        self.assertTrue(compiled["ok"], compiled["error"])
        self.assertEqual(compiled["output"], {"tier": "none"})
        self.assertEqual(compiled["output"], code["output"])
        self.assertEqual(world.notes, [{"email": "ana@example.com", "note": "tier none"}])
        self.assertEqual(world.notes, code_world.notes)  # the same state diff
        self.assertEqual(world.calls, ["find_account", "add_note"])  # the refused read ran once: no retry
        self.assertEqual(world.calls, code_world.calls)
        refused = next(e for e in compiled["trace"] if e.get("kind") == "call" and not e["ok"])
        self.assertEqual(refused["tool_error"], {"code": "not_found", "message": "no account for ana@example.com"})
        failed = [e for e in compiled["trace"] if e.get("kind") == "event" and e.get("type") == "effect.failed"]
        self.assertEqual([(e["detail"]["code"], e["detail"]["retrying"]) for e in failed], [(REFUSAL_CODE, False)])
        self.assertEqual(failed[0]["detail"]["tool_error"], refused["tool_error"])

    def test_a_refused_read_outside_try_still_fails_the_run(self):
        code, code_world = self.run_codemode(UNCAUGHT)
        self.assertEqual(code["status"], "failed")
        compiled, world = self.run_compiled(UNCAUGHT)
        self.assertFalse(compiled["ok"])
        self.assertEqual(compiled["status"], "error")
        error = compiled["error"]
        self.assertEqual(error["name"], "EffectFailure")
        self.assertEqual(error["code"], "effect_failed")
        self.assertEqual(error["effect_code"], REFUSAL_CODE)
        self.assertEqual(error["exception"], "ToolError")
        self.assertEqual(error["adapter"], "runEffect")
        self.assertEqual(error["tool_error"], {"code": "not_found", "message": "no account for ana@example.com"})
        self.assertEqual(world.notes, [])
        self.assertEqual(world.notes, code_world.notes)
        self.assertEqual(world.calls, ["find_account"])
        self.assertEqual(world.calls, code_world.calls)


if __name__ == "__main__":
    unittest.main()
