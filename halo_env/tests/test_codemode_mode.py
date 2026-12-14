"""codemode mode: the JS surface, the classify host, the runner protocol (against a fake runner), and real runs in Pi's
QuickJS sandbox when Node 22.19+ and codemode_host/node_modules are present (HALO_NODE or node on PATH)."""

from __future__ import annotations

import dataclasses

import json
import sys
from pathlib import Path

import pytest

from halo_env import codemode_declarations as cd
from halo_env import codemode_mode as cm
from halo_env import js_surface
from halo_env.prompt import TaskSpec, ToolSpec

HERE = Path(__file__).resolve().parent
PAIRS = HERE.parents[1] / "compiler" / "pairs"
FAKE = [sys.executable, str(HERE / "fake_codemode_runner.py")]

try:
    cm.resolve_node()
    HAS_NODE = True
except cm.CodemodeUnavailable:
    HAS_NODE = False
needs_node = pytest.mark.skipif(not HAS_NODE, reason="Node 22.19+ (HALO_NODE) and codemode_host/node_modules are needed")

try:
    import halo_worlds  # noqa: F401

    HAS_WORLDS = True
except ImportError:
    HAS_WORLDS = False
needs_worlds = pytest.mark.skipif(not HAS_WORLDS, reason="halo_worlds is not importable")


# --- the surface -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "script"),
    [
        ("return 1;", "return 1;\n"),
        ("<think>let me see</think>\nreturn 1;", "return 1;\n"),
        ("Here:\n```js\nconst a = 1;\nreturn a;\n```\nDone.", "const a = 1;\nreturn a;\n"),
        ("```javascript\nreturn 2;\n```", "return 2;\n"),
        ("```\nreturn 3;\n```", "return 3;\n"),
    ],
)
def test_extract_script(reply, script):
    assert js_surface.extract_script(reply) == (script, None)


def test_extract_script_empty():
    assert js_surface.extract_script("<think>x</think>  ") == (None, "empty reply: no script")


def _task() -> TaskSpec:
    tools = (
        ToolSpec(name="get_order", description="Get one order.",
                 parameters={"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
                 returns={"type": "object", "properties": {"order": {"type": "object", "properties": {"id": {"type": "string"}}}}}),
        ToolSpec(name="my-tool", description="Odd name.", parameters={"type": "object", "properties": {}},
                 returns={"type": "object", "properties": {}}),
    )  # fmt: skip
    return TaskSpec(family_id="x.y", request="Do the thing. ", inputs={"order_id": "o1"}, input_schema={"type": "object"},
                    output_schema={"type": "object"}, tools=tools)  # fmt: skip


def test_user_prompt_has_pi_tool_sections():
    task = _task()
    text = js_surface.render_js_user_prompt(task)
    assert text.startswith("Task: Do the thing.\n\nThis run's input (each run gets its own input as `input`): {\"order_id\":\"o1\"}")
    nested = text.split("\n\nNested tools:\n\n", 1)[1]
    first = f"### `get_order`\n{cd.render_tool_sample(cd.codemode_tool(task.tools[0])).strip()}"
    second = f"### `my_tool` (`my-tool`)\n{cd.render_tool_sample(cd.codemode_tool(task.tools[1])).strip()}"
    assert nested == f"{first}\n\n{second}"  # no extraction question, no host tool
    extracting = dataclasses.replace(task, host_tools=(js_surface.EXTRACT_FIELDS,))
    nested = js_surface.render_js_user_prompt(extracting).split("\n\nNested tools:\n\n", 1)[1]
    assert nested == f"{first}\n\n{second}\n\n{js_surface.tool_section(js_surface.EXTRACT_FIELDS)}"
    assert "get_order(args: { order_id: string; }): Promise<{ order?: { id?: string; }; }>;" in first


def test_system_prompt_is_static_and_names_the_globals():
    text = js_surface.JS_SYSTEM_PROMPT
    for needle in ("raw JavaScript (not JSON, no code fence)", "`input`", "`dates`", "`Date` is not available",
                   f"models.classify({js_surface.CLASSIFY_MODEL}, {{ state, questions }})", '{ type: "bool", probability }'):  # fmt: skip
        assert needle in text
    assert "Nested tools" not in text and "{{" not in text


def test_prelude_declares_input_and_dates():
    prelude = js_surface.prelude({"a": "é"})
    assert prelude.startswith('const input = {"a": "é"};\nconst JUDGE = ')
    assert "const dates = " in prelude and prelude.endswith("\n")
    assert js_surface.prelude_lines({"a": 1}) == prelude.count("\n")


def test_prelude_declares_the_judge_constant():
    assert js_surface.CLASSIFY_MODEL == "JUDGE"
    assert js_surface.prelude({}).startswith('const input = {};\nconst JUDGE = { provider: "typesafe", id: "jev-latest" };\n')


def test_no_vendor_id_reaches_the_prompt():
    """The contract's reason for JUDGE: the judge's provider and id stay in the prelude, never in a prompt or a row."""
    for text in (js_surface.JS_SYSTEM_PROMPT, js_surface.render_js_user_prompt(_task())):
        assert "typesafe" not in text and "jev" not in text and "JUDGE" in js_surface.JS_SYSTEM_PROMPT


# --- classify ----------------------------------------------------------------------------------------------------------

GOOD = {"state": {"t": "x"}, "questions": {
    "b": {"type": "bool", "instructions": "?", "criteria": {"true": "y", "false": "n"}},
    "c": {"type": "choice", "instructions": "?", "criteria": {"yes": "y", "no": "n", "unclear": "u"}},
    "s": {"type": "score", "instructions": "?", "criteria": ["low", "mid", "high"]},
}}  # fmt: skip


@pytest.mark.parametrize(
    ("context", "problem"),
    [
        (GOOD, None),
        (None, "expects a context object as its second argument, got undefined"),
        ({"state": [], "questions": {}}, "context.state must be an object, got an empty array"),
        ({"state": {}, "questions": {}}, "context.questions must map question IDs to questions, got {}"),
        ({"state": {}, "images": [{"type": "x"}], "questions": {"q": {}}}, "context.images[0] must be an image block, got { type }"),
        ({"state": {}, "questions": {"q": {"type": "bool"}}}, "context.questions.q.instructions must be a string"),
        ({"state": {}, "questions": {"q": {"type": "bool", "instructions": "", "criteria": {"yes": "a", "no": "b"}}}},
         'context.questions.q is a "bool" question, so criteria must be { true: string, false: string }'),
        ({"state": {}, "questions": {"q": {"type": "choice", "instructions": "", "criteria": ["a"]}}},
         'context.questions.q is a "choice" question, so criteria must map each label to its meaning'),
        ({"state": {}, "questions": {"q": {"type": "score", "instructions": "", "criteria": []}}},
         'context.questions.q is a "score" question, so criteria must list the levels as strings, lowest first'),
        ({"state": {}, "questions": {"q": {"type": "yesno", "instructions": ""}}}, 'context.questions.q.type must be "choice", "score", or "bool", got "yesno"'),
    ],
)  # fmt: skip
def test_classifier_context_problem_matches_pi(context, problem):
    got = cm.classifier_context_problem(context)
    if problem is None:
        assert got is None
    else:
        assert got == f"models.classify() {problem}. Expected context: {cm.CLASSIFIER_CONTEXT_SHAPE}."


def _counters():
    return {"judge_calls": 0, "judge_ms": 0.0, "prompt_tokens": 0, "completion_tokens": 0}


def test_classify_maps_questions_and_answers_both_ways():
    seen = {}

    def run_judge(request):
        seen.update(request)
        return {"answers": {"b": {"type": "noul", "noul": 0.8},
                            "c": {"type": "choice", "choice": "no", "probabilities": {"yes": 0.1, "no": 0.7, "unclear": 0.2}, "confidence": 0.7},
                            "s": {"type": "score", "score": 1.4, "legend": {}, "probabilities": {}, "confidence": 0.5}},
                "usage": {"input_tokens": 30, "output_tokens": 3}}  # fmt: skip

    counters = _counters()
    ok, result = cm.classify(run_judge, [{"provider": "typesafe", "id": "jev-latest"}, GOOD], counters)
    assert ok
    assert seen["questions"]["b"] == {"type": "noul", "instructions": "?", "criteria": {"true": "y", "false": "n"}}
    assert seen["questions"]["s"]["criteria"] == ["low", "mid", "high"] and seen["state"] == {"t": "x"}
    assert result["answers"] == {
        "b": {"type": "bool", "probability": 0.8},
        "c": {"type": "choice", "choice": "no", "probabilities": {"yes": 0.1, "no": 0.7, "unclear": 0.2}, "confidence": 0.7},
        "s": {"type": "score", "score": 1.4, "confidence": 0.5},
    }
    assert result["stopReason"] == "stop" and (result["provider"], result["model"]) == ("typesafe", "jev-latest")
    assert counters["judge_calls"] == 1 and (counters["prompt_tokens"], counters["completion_tokens"]) == (30, 3)


def test_classify_malformed_context_rejects_without_a_judge_call():
    counters = _counters()
    ok, message = cm.classify(lambda r: pytest.fail("no judge call"), [{}], counters)
    assert not ok and "expects a context object" in message and counters["judge_calls"] == 0


def test_a_judge_that_cannot_answer_is_a_stop_reason_and_an_endpoint_outage_is_infra():
    def unmappable(request):
        raise ValueError("the judge chose 'maybe'")

    ok, result = cm.classify(unmappable, [{}, GOOD], _counters())
    assert ok and result["stopReason"] == "error" and "maybe" in result["errorMessage"] and result["answers"] == {}

    class ChatError(RuntimeError):
        pass

    def down(request):
        raise ChatError("connection refused")

    with pytest.raises(cm._Infra):
        cm.classify(down, [{}, GOOD], _counters())


def test_script_positions():
    assert cm.script_positions("at <anonymous> (codemode.js:60:3) and codemode.js:5", 57) == "at <anonymous> (script:3:3) and prelude:5"


# --- the runner protocol, against the fake runner ----------------------------------------------------------------------


class ToolError(Exception):
    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


class World:
    def __init__(self):
        self.calls = []

    def call(self, name, args):
        self.calls.append((name, args))
        if name == "refund":
            raise ToolError("not_allowed", "already refunded")
        if name == "broken":
            raise KeyError("oops")
        return {"ok": name, "args": args}


def _run(plan, judge=None, **kw):
    script = json.dumps(plan) + "\n"
    kw.setdefault("host_tools", ["extract_fields"])
    return cm.run_script(script, {"a": 1}, World(), ["get", "refund", "broken"], judge or (lambda r: pytest.fail("no judge")),
                         command=FAKE, **kw)  # fmt: skip


FIELDS = {"attendees": "integer", "room": "string"}


def test_extract_fields_goes_to_run_node_as_an_extract_request():
    requests = []

    def run_node(request):
        requests.append(request)
        return type("Reply", (), {"value": {"attendees": 4, "room": "B"}, "usage": {"input_tokens": 20, "output_tokens": 6}})()

    res = _run({"calls": [["tool", "extract_fields", {"text": "four of us in B", "fields": FIELDS}]]}, run_node=run_node)
    assert res["status"] == "complete" and res["output"] == [{"ok": True, "value": {"attendees": 4, "room": "B"}}]
    assert requests == [{"user": "four of us in B", "schema": {"type": "object", "additionalProperties": False, "required": ["attendees", "room"],
                                                                 "properties": {"attendees": {"type": "integer"}, "room": {"type": "string"}}}}]  # fmt: skip
    c = res["counters"]
    assert (c["effects"], c["model_calls"], c["judge_calls"], c["prompt_tokens"], c["completion_tokens"]) == (0, 1, 0, 20, 6)


@pytest.mark.parametrize(
    ("args", "answer", "message"),
    [
        ({"text": "x", "fields": {"n": "date"}}, None, "extract_fields: fields n need a type among string, integer, number, boolean"),
        ({"text": 3, "fields": FIELDS}, None, "extract_fields: text must be a string"),
        ({"text": "x", "fields": {}}, None, "extract_fields: fields must be a non-empty object of field name to type"),
        ({"text": "x", "fields": FIELDS, "why": 1}, None, "extract_fields takes { text, fields }"),
        ({"text": "x", "fields": FIELDS}, {"attendees": "4", "room": "B"}, 'extract_fields: attendees should be integer, the model answered "4"'),
        ({"text": "x", "fields": FIELDS}, {"attendees": True, "room": "B"}, "extract_fields: attendees should be integer, the model answered true"),
        ({"text": "x", "fields": FIELDS}, {"attendees": 4, "room": "B", "x": 1}, "extract_fields: unexpected fields x"),
        ({"text": "x", "fields": FIELDS}, ["no"], "extract_fields: the model answered list, not an object"),
    ],
)  # fmt: skip
def test_extract_fields_rejects_what_does_not_fit(args, answer, message):
    res = _run({"calls": [["tool", "extract_fields", args]]}, run_node=lambda r: answer)
    assert res["output"] == [{"ok": False, "message": message}]


def test_extract_fields_without_a_reachable_model_is_a_host_failure():
    def down(request):
        raise TimeoutError("read timed out")

    args = {"text": "x", "fields": FIELDS}
    assert _run({"calls": [["tool", "extract_fields", args]]}, run_node=down)["status"] == "infra_error"
    assert _run({"calls": [["tool", "extract_fields", args]]})["status"] == "infra_error"  # no run_node at all
    failed = _run({"calls": [["tool", "extract_fields", args]]}, run_node=lambda r: (_ for _ in ()).throw(ValueError("bad json")))
    assert failed["output"] == [{"ok": False, "message": "extract_fields: ValueError: bad json"}]


def test_a_family_with_the_host_tool_lists_it_last():
    text = js_surface.render_js_user_prompt(dataclasses.replace(_task(), host_tools=(js_surface.EXTRACT_FIELDS,)))
    assert text.endswith(js_surface.tool_section(js_surface.EXTRACT_FIELDS))
    assert 'fields: { [key: string]: "string" | "integer" | "number" | "boolean"; };' in text


def test_tool_calls_answers_and_refusals():
    res = _run({"calls": [["tool", "get", {"x": 1}], ["tool", "refund", {}], ["tool", "broken", {}], ["tool", "nope", {}]]})
    assert res["status"] == "complete" and res["counters"]["effects"] == 4
    assert res["output"] == [
        {"ok": True, "value": {"ok": "get", "args": {"x": 1}}},
        {"ok": False, "message": "not_allowed: already refunded"},
        {"ok": False, "message": "KeyError: 'oops'"},
        {"ok": False, "message": "UnknownTool: no tool named 'nope' for this task"},
    ]


def test_classify_through_the_runner():
    def judge(request):
        return {"answers": {"b": {"type": "noul", "noul": 0.1}, "c": {"type": "choice", "choice": "yes", "probabilities": {"yes": 1.0}, "confidence": 1.0},
                            "s": {"type": "score", "score": 2, "confidence": 1.0}}}  # fmt: skip

    res = _run({"calls": [["classify", "models.classify", [{"provider": "typesafe", "id": "jev-latest"}, GOOD]]]}, judge)
    assert res["output"][0]["value"]["answers"]["b"] == {"type": "bool", "probability": 0.1}
    assert res["counters"]["judge_calls"] == 1


def test_script_error_is_a_failed_run_with_script_lines():
    offset = js_surface.prelude_lines({"a": 1})
    done = {"ok": False, "error": {"kind": "script", "name": "TypeError", "message": "x is undefined",
                                   "stack": f"TypeError: x\n    at <anonymous> (codemode.js:{offset + 2}:1)"}}  # fmt: skip
    res = _run({"done": done})
    assert res["status"] == "failed" and res["error"]["stack"].endswith("(script:2:1)")


def test_sandbox_deadline_is_a_timeout():
    res = _run({"done": {"ok": False, "error": {"kind": "timeout", "message": "Execution timed out after 1000 ms"}}})
    assert res["status"] == "failed" and res["error"]["name"] == "Timeout"


def test_a_hung_runner_is_killed_as_a_timeout(monkeypatch):
    monkeypatch.setattr(cm, "KILL_GRACE_S", 0.5)
    res = _run({"hang": True}, timeout_s=0.5)
    assert res["status"] == "failed" and res["error"]["name"] == "Timeout"


def test_host_failures_are_infra():
    assert _run({"exit": True})["status"] == "infra_error"
    assert _run({"done": {"ok": False, "error": {"kind": "sandbox", "message": "wasm trap"}}})["status"] == "infra_error"

    class ChatError(RuntimeError):
        pass

    def down(request):
        raise ChatError("503")

    res = _run({"calls": [["classify", "models.classify", [{}, GOOD]]]}, down)
    assert res["status"] == "infra_error" and "ChatError" in res["error"]["message"]


def test_check_script_reports_the_line():
    plan = {"check": {"ok": False, "error": {"name": "SyntaxError", "message": "Unexpected token '}'", "line": 2}}}
    assert cm.check_script(json.dumps(plan) + "\n", {}, command=FAKE) == ["SyntaxError at line 2: Unexpected token '}'"]
    assert cm.check_script(json.dumps({}) + "\n", {}, command=FAKE) == []


# --- real runs in Pi's QuickJS sandbox ---------------------------------------------------------------------------------


@needs_node
def test_real_check_and_error_lines():
    inputs = {"order_id": "o1"}
    assert cm.check_script("const x = 1;\nreturn {x: x +};\n", inputs) == ["SyntaxError at line 2: Unexpected token '}'"]
    assert cm.check_script("const { order } = await tools.get_order({ order_id: input.order_id });\nreturn order;\n", inputs) == []
    assert cm.check_script("const input = 2;\nreturn input;\n", inputs)[0].startswith("SyntaxError at line 1:")
    res = cm.run_script("const a = 1;\nconst b = null;\nreturn b.x;\n", inputs, World(), [], lambda r: None)
    assert res["status"] == "failed" and res["error"]["kind"] == "script" and "(script:3:" in res["error"]["stack"]


@needs_node
def test_real_run_with_prelude_tools_and_classify():
    def judge(request):
        assert request["questions"]["q"]["type"] == "noul"
        return {"answers": {"q": {"type": "noul", "noul": 0.9}}}

    script = (
        "const r = await tools.get({ id: input.a });\n"
        "let refused = null;\n"
        "try { await tools.refund({}); } catch (e) { refused = e.message; }\n"
        'const c = await models.classify({ provider: "typesafe", id: "jev-latest" }, { state: { t: "x" },\n'
        '  questions: { q: { type: "bool", instructions: "?", criteria: { true: "y", false: "n" } } } });\n'
        'return { got: r.args.id, refused, p: c.answers.q.probability, days: dates.daysBetween("2026-02-27", "2026-03-01") };\n'
    )
    world = World()
    res = cm.run_script(script, {"a": 7}, world, ["get", "refund"], judge)
    assert res["status"] == "complete", res
    assert res["output"] == {"got": 7, "refused": "not_allowed: already refunded", "p": 0.9, "days": 2}
    assert res["counters"]["effects"] == 2 and res["counters"]["judge_calls"] == 1 and world.calls[0] == ("get", {"id": 7})


@needs_node
def test_real_timeout():
    res = cm.run_script("while (true) {}\n", {}, World(), [], lambda r: None, timeout_s=1.0)
    assert res["status"] == "failed" and res["error"]["name"] == "Timeout"


TRIPWIRE = ("orders.late_delivery_credit", "orders.refund_all_returns", "support.churn_risk")


@needs_node
@needs_worlds
@pytest.mark.parametrize("family_id", [*TRIPWIRE, "support.route_ticket", "bookings.request_from_email"])
def test_the_tripwire_pair_scripts_pass_on_real_worlds(family_id):
    """Hand-written scripts for the three tripwire families (and support.route_ticket, which passes the JUDGE
    prelude constant, and bookings.request_from_email, which calls tools.extract_fields) pass their instances' checks
    when run here, with classify and extract_fields answered by the pairs' oracle adapters (compiler/pairs/check.py,
    worlds/gold)."""
    from halo_env import backends

    script_path = PAIRS / family_id / "script.js"
    if not script_path.exists():
        pytest.skip(f"no pair script for {family_id}")
    oracle = None
    if "models.classify" in script_path.read_text() or "tools.extract_fields" in script_path.read_text():
        for path in (PAIRS, PAIRS.parents[1] / "worlds" / "gold"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        oracle = pytest.importorskip("check")
    family = backends.load_worlds("halo_worlds").get(family_id)
    script = script_path.read_text()
    for seed in range(4):
        instance = family.sample(seed)
        world = backends.world_of(instance)
        adapters = oracle.adapters(instance, world) if oracle else {"run_judge": lambda r: pytest.fail("no judge"), "run_node": None}
        res = cm.run_script(script, instance.inputs, world, [t.name for t in family.tools], adapters["run_judge"], run_node=adapters["run_node"],
                            host_tools=[t.name for t in js_surface.host_tools_for(family)])
        assert res["status"] == "complete", (seed, res["error"])
        assert instance.check(world, res["output"]).passed, (seed, res["output"])


class _Client:
    def __init__(self, reply):
        self.reply, self.requests = reply, []

    def create(self, **body):
        self.requests.append(body)
        return {"choices": [{"message": {"content": self.reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}  # fmt: skip


@needs_node
@needs_worlds
def test_a_codemode_episode_end_to_end():
    from halo_env import lite

    family_id = "orders.late_delivery_credit"
    script_path = PAIRS / family_id / "script.js"
    if not script_path.exists():
        pytest.skip("no pair script")
    core = cm.CodemodeCore("halo_worlds", run_judge=lambda r: pytest.fail("no judge"), k_unseen=2)
    client = _Client(f"```js\n{script_path.read_text()}```")
    samp = lite.Sampling(model="m", temperature=0.0, top_p=1.0, max_tokens=100, extra_body={})
    rec, traj = cm.codemode_episode(core, client, samp, {"id": "r0", "family_id": family_id, "split": "train", "prompt_seed": 3})
    assert rec["solved"] and rec["reward"] > 0.9, rec
    assert traj["record"]["script"] == script_path.read_text().strip("\n") + "\n"
    messages = client.requests[0]["messages"]
    assert messages[0]["content"] == js_surface.JS_SYSTEM_PROMPT and "Nested tools:" in messages[1]["content"]
    assert [r["role"] for r in traj["record"]["runs"]] == ["unseen", "unseen", "target"]


@needs_node
@needs_worlds
def test_the_eval_command_runs_codemode_on_lite():
    from halo_env import eval as halo_eval
    from halo_env import lite_eval

    family_id = "orders.refund_all_returns"
    script_path = PAIRS / family_id / "script.js"
    if not script_path.exists():
        pytest.skip("no pair script")
    args = halo_eval.parse_args(["--base_url", "http://fake.invalid/v1", "--model", "m", "--mode", "codemode", "--families", family_id,
                                 "--n", "1", "--splits", "train", "--node_adapters", "halo_env.fakes:scripted_adapters"])  # fmt: skip
    assert halo_eval.resolve_engine(args) == "lite"
    report = lite_eval.run(args, client=_Client(script_path.read_text()))
    assert report["meta"]["codemode"]["pi_codemode"] == "1.7.0" and report["meta"]["mode"] == "codemode"
    assert report["meta"]["prompt_version"] == js_surface.JS_SURFACE_VERSION
    assert [e["solved"] for e in report["episodes"]] == [True]


def test_extract_fields_only_for_families_that_need_extraction():
    """Lead answer 3 (12-01): extract_fields is listed for families with extract nodes. In the worlds that is the
    families with a question that reads a value out of a text (integer, number or string), not a judgment over options."""
    import halo_worlds

    from halo_env import backends, js_format, js_lint

    email = halo_worlds.get("bookings.request_from_email")
    plain = halo_worlds.get("orders.late_delivery_credit")
    assert js_surface.host_tools_for(email) == (js_surface.EXTRACT_FIELDS,)
    assert js_surface.host_tools_for(plain) == ()
    for family, listed in ((email, True), (plain, False)):
        task = backends.task_spec(family, family.sample(0))
        assert ("### `extract_fields`" in js_surface.render_js_user_prompt(task)) is listed
        assert ("extract_fields" in js_lint.tool_schemas(family)) is listed
        assert "extract_fields" not in [t["name"] for t in js_format.compile_tools(family)]  # the compiler's built-in


@needs_node
def test_extract_fields_refused_for_a_family_without_it():
    """A script that calls extract_fields in a family that does not list it gets the unknown-tool error, and no model
    call is made."""
    calls = []
    script = 'const r = await tools.extract_fields({ text: "x", fields: { n: "integer" } }); return r;'
    res = cm.run_script(script, {}, None, [], lambda q: {}, run_node=lambda req: calls.append(req) or {"n": 1})
    assert res["status"] == "failed" and not calls and res["counters"]["model_calls"] == 0
