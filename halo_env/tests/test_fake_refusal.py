"""C-FAKES: the fake runner answers a refused tool call the way the bridge does since 027c2f0. A refusal (an exception
with string ``code`` and ``message``, no ``data``, not an OSError, as halo_worlds.ToolError) is an EffectFailure with
code ``effect_exit``: a compiled try/catch takes the catch arm, and uncaught, the run error is ``name: EffectFailure``
with ``code: effect_failed`` and ``effect_code``, ``tool_error`` and ``detail``. Paired with the real bridge on one
caught and one uncaught script."""

from __future__ import annotations

import pytest

from conftest import has_module
from halo_env import backends, fakes


def obj(props: dict) -> dict:
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


S, B = {"type": "string"}, {"type": "boolean"}
TOOLS = [
    {"name": "find_account", "effect": "read", "parameters": obj({"email": S}), "returns": obj({"account": obj({"id": S, "tier": S})})},
    {"name": "add_note", "effect": "write", "parameters": obj({"email": S, "note": S}), "returns": obj({"ok": B})},
]
SCRIPTS = {
    "caught": """let tier = "unknown";
try {
  const r = await tools.find_account({ email: input.email });
  tier = r.account.tier;
} catch {
  tier = "none";
}
await tools.add_note({ email: input.email, note: "tier " + tier });
return { tier };""",
    "uncaught": """const r = await tools.find_account({ email: input.email });
await tools.add_note({ email: input.email, note: "tier " + r.account.tier });
return { tier: r.account.tier };""",
}
INPUT = {"email": "ana@example.com"}


def _caught(inputs, ctx):
    tier = "unknown"
    try:
        tier = ctx.effect("find_account", {"email": inputs["email"]})["account"]["tier"]
    except fakes.EffectRefused:
        tier = "none"
    ctx.effect("add_note", {"email": inputs["email"], "note": "tier " + tier})
    return {"tier": tier}


def _uncaught(inputs, ctx):
    tier = ctx.effect("find_account", {"email": inputs["email"]})["account"]["tier"]
    ctx.effect("add_note", {"email": inputs["email"], "note": "tier " + tier})
    return {"tier": tier}


PROGRAMS = {"caught": _caught, "uncaught": _uncaught}


class StubWorld:
    """find_account refuses (not_found); add_note records the note."""

    def __init__(self, tool_error):
        self.tool_error, self.calls, self.notes = tool_error, [], []

    def effect(self, request):
        tool, args = request["node"]["tool"], request["input"]
        self.calls.append(tool)
        if tool == "find_account":
            raise self.tool_error("not_found", f"no account for {args['email']}")
        self.notes.append(dict(args))
        return {"ok": True}


def _worlds_tool_error():
    from halo_worlds.core import ToolError

    return ToolError


def _fake_tool_error(code, message):
    return fakes.ToolError(message, code=code)


def run_fake(name, tool_error):
    world = StubWorld(tool_error)
    result = fakes.FakeRunner(programs=PROGRAMS).run({"name": name}, INPUT, run_node=None, run_judge=None, run_effect=world.effect)
    return result, world


ERROR_KEYS = ("name", "code", "effect_code", "adapter", "exception", "tool_error", "detail", "retryClass", "message")


@pytest.mark.parametrize("tool_error", [_fake_tool_error, pytest.param("worlds", marks=pytest.mark.skipif(
    not has_module("halo_worlds"), reason="halo_worlds not importable"))])  # fmt: skip
def test_fake_refusal_is_caught_by_a_try_and_fails_the_run_uncaught(tool_error):
    tool_error = _worlds_tool_error() if tool_error == "worlds" else tool_error
    caught, world = run_fake("caught", tool_error)
    assert caught["ok"] and caught["status"] == "complete" and caught["output"] == {"tier": "none"}
    assert world.calls == ["find_account", "add_note"] and world.notes == [{"email": INPUT["email"], "note": "tier none"}]
    refused = [e for e in caught["trace"] if e.get("tool_error")]
    assert [e["tool_error"] for e in refused] == [{"code": "not_found", "message": f"no account for {INPUT['email']}"}]

    uncaught, world = run_fake("uncaught", tool_error)
    error = uncaught["error"]
    assert not uncaught["ok"] and uncaught["status"] == "error" and world.calls == ["find_account"]
    assert error["name"] == "EffectFailure" and error["code"] == "effect_failed" and error["effect_code"] == "effect_exit"
    assert error["adapter"] == "runEffect" and error["label"] == "find_account"
    assert error["detail"] == {"tool": "find_account", "tool_error": error["tool_error"]}
    assert backends._infra_failure(uncaught) is None  # the workflow's failure, graded as before


def test_an_unknown_outcome_is_still_a_host_adapter_error():
    """A timeout or lost connection is never a refusal, whatever attributes it carries: the run fails as before."""

    def late(request):
        error = TimeoutError("read timed out")
        error.code, error.message = "timeout", "read timed out"
        raise error

    result = fakes.FakeRunner(programs=PROGRAMS).run({"name": "caught"}, INPUT, run_node=None, run_judge=None, run_effect=late)
    assert not result["ok"] and result["error"]["name"] == "HostAdapterError" and result["error"]["code"] == "effect_failed"
    assert "tool_error" not in result["error"]


def _node():
    if not (has_module("agentrun_bridge") and has_module("halo_worlds")):
        return None
    from agentrun_bridge import NodeNotFound, find_node

    try:
        return find_node(download=False)
    except NodeNotFound:
        return None


NODE = _node()


@pytest.mark.skipif(NODE is None, reason="needs agentrun_bridge, halo_worlds and a local Node")
def test_fake_and_real_bridge_agree_on_a_caught_and_an_uncaught_refusal():
    from agentrun_bridge import Runner
    from agentrun_bridge.runner import tool_refusal

    tool_error = _worlds_tool_error()
    assert fakes.tool_refusal(tool_error("not_found", "x")) == tool_refusal(tool_error("not_found", "x"))
    runner = Runner(node=NODE)
    try:
        for name, script in SCRIPTS.items():
            compiled = runner.compile(script, TOOLS)
            assert compiled["ok"], compiled.get("diagnostics")
            real_world = StubWorld(tool_error)
            real = runner.run(compiled["workflow"], INPUT, run_effect=real_world.effect)
            fake, fake_world = run_fake(name, tool_error)
            assert (fake["ok"], fake["status"], fake["output"]) == (real["ok"], real["status"], real["output"]), name
            assert (fake_world.calls, fake_world.notes) == (real_world.calls, real_world.notes), name
            assert [e.get("tool_error") for e in fake["trace"] if not e.get("ok", True)] == \
                [e.get("tool_error") for e in real["trace"] if e.get("kind") == "call" and not e.get("ok")], name
            if real["error"] is None:
                assert fake["error"] is None, name
                continue
            assert {k: fake["error"].get(k) for k in ERROR_KEYS} == {k: real["error"].get(k) for k in ERROR_KEYS}, name
            assert fake["error"]["label"] and real["error"]["label"]  # the tool name in the fake, the node's in the real
            assert backends._infra_failure(fake) == backends._infra_failure(real) is None
    finally:
        runner.close()
