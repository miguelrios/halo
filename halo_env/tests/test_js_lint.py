"""The workflow-mode subset check: each refusal fires on a minimal script and stays quiet on the allowed variant.
Needs Node 22.19+ and codemode_host/node_modules (acorn); skipped otherwise."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from halo_env import codemode_mode as cm
from halo_env import js_lint

try:
    cm.resolve_node()
    HAS_NODE = (cm.HOST_DIR / "node_modules" / "acorn").is_dir()
except cm.CodemodeUnavailable:
    HAS_NODE = False
pytestmark = pytest.mark.skipif(not HAS_NODE, reason="Node 22.19+ (HALO_NODE) and codemode_host/node_modules are needed")

OBJ = {"type": "object"}
TOOLS = {
    "get_order": {"input": {**OBJ, "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
                  "output": {**OBJ, "properties": {"order": {**OBJ, "properties": {"id": {"type": "string"}, "total_cents": {"type": "integer"},
                             "lines": {"type": "array", "items": {**OBJ, "properties": {"sku": {"type": "string"}}}}}}}}},
    "list_orders": {"input": {**OBJ, "properties": {}},
                    "output": {**OBJ, "properties": {"orders": {"type": "array", "items": {**OBJ, "properties": {"id": {"type": "string"}}}}}}},
    "refund": {"input": {**OBJ, "properties": {"order_id": {"type": "string"}, "cents": {"type": "integer"}}, "required": ["order_id"]},
               "output": {**OBJ, "properties": {"refund": OBJ}}},
}  # fmt: skip


def rules(source: str) -> list[str]:
    [result] = js_lint.lint([{"id": "s", "source": source, "tools": TOOLS}])
    assert result["parsed"], result
    return sorted({f["rule"] for f in result["findings"] if f["kind"] != "note"})


CLEAN = """
const { orders } = await tools.list_orders({});
let total = 0;
const refunded = [];
const totals = {};
for (const o of orders) {
  const { order } = await tools.get_order({ order_id: o.id });
  if (order.total_cents < 100) continue;
  await tools.refund({ order_id: order.id, cents: order.total_cents });
  total += order.total_cents;
  refunded.push(order.id);
  totals[order.id] = order.lines.length;
}
const [a, b] = await Promise.all([tools.get_order({ order_id: "1" }), tools.get_order({ order_id: "2" })]);
const more = await Promise.all(orders.map(async (o) => (await tools.get_order({ order_id: o.id })).order.id));
const read = await models.classify({ provider: "typesafe", id: "jev-latest" }, { state: { t: a.order.id },
  questions: { q: { type: "bool", instructions: "?", criteria: { true: "y", false: "n" } } } });
async function credit(id) { return await tools.refund({ order_id: id }); }
if (read.answers.q.probability > 0.5) await credit(b.order.id);
console.log(dates.addDays("2026-01-01", 1));
return { total, refunded, more, n: Object.keys(totals).length };
"""


def test_a_script_in_the_dialect_is_accepted():
    assert rules(CLEAN) == []


@pytest.mark.parametrize(
    ("source", "rule"),
    [
        ("let n = 0; while (n < 3) { await tools.list_orders({}); n++; }", "effect-in-while"),
        ("do { await tools.list_orders({}); } while (false);", "effect-in-while"),
        ("for (let i = 0; i < 2; i++) { await tools.list_orders({}); }", "effect-in-for"),
        ("try { await tools.list_orders({}); } catch (e) {}", "try-around-effect"),
        ("const x = input.a ? await tools.list_orders({}) : null;", "effect-in-conditional-expression"),
        ("input.a && await tools.list_orders({});", "effect-in-conditional-expression"),
        ("const { orders } = await tools.list_orders({});\nfor (const o of orders) { if (o.id) break; await tools.refund({ order_id: o.id }); }", "break-in-effect-loop"),
        ("const { orders } = await tools.list_orders({});\nfor (const o of orders) { await tools.refund({ order_id: o.id }); return 1; }", "return-in-effect-loop"),
        ("const { orders } = await tools.list_orders({});\nlet left = 3;\nfor (const o of orders) { if (left > 0) await tools.refund({ order_id: o.id }); left -= 1; }", "loop-carried-state"),
        ("const { orders } = await tools.list_orders({});\nconst seen = {};\nfor (const o of orders) { if (seen[o.id]) continue; seen[o.id] = 1; await tools.refund({ order_id: o.id }); }", "loop-carried-state"),
        ("async function f(n) { await tools.list_orders({}); if (n) await f(n - 1); }\nawait f(2);", "recursion"),
        ("let k = 0;\nawait tools.list_orders({});\nk = 2;\nconst g = () => k + 1;\nreturn g();", "closure-captures-mutated"),
        ("return Date.now();", "banned-global"),
        ("return eval('1');", "banned-global"),
        ("await tools.nope({});", "unknown-tool"),
        ("await tools.refund({ order: 'x' });", "tool-args"),
        ("const r = await tools.get_order({ order_id: 'x' });\nreturn r.order.price;", "unknown-result-property"),
        ("const { orders, total } = await tools.list_orders({});", "unknown-result-property"),
        ("const { orders } = await tools.list_orders({});\nfor (const o of orders) { o.name; }", "unknown-result-property"),
        ("switch (input.a) { case 1: await tools.list_orders({}); }", "switch-with-effect"),
        ("const { orders } = await tools.list_orders({});\norders.forEach(async (o) => { await tools.refund({ order_id: o.id }); });", "effect-in-callback"),
        ("await Promise.allSettled([tools.list_orders({})]);", "promise-combinator"),
        ("tools.list_orders({});", "effect-not-awaited"),
        ("text('hi');", "pi-only-global"),
        ("await models.getModelOfType('classifier', 'typesafe', 'jev-latest');", "pi-only-global"),
    ],
)  # fmt: skip
def test_each_refusal(source, rule):
    assert rule in rules(source)


@pytest.mark.parametrize(
    "source",
    [
        "const text = 'x'; return text.length;",  # a variable named like a Pi global
        "const { orders } = await tools.list_orders({});\nlet n = 0;\nfor (const o of orders) { n++; }\nreturn n;",  # pure loop
        "const { orders } = await tools.list_orders({});\nlet sum = 0;\nfor (const o of orders) { await tools.refund({ order_id: o.id }); sum = sum + 1; }",
        "const { orders } = await tools.list_orders({});\nfor (const o of orders) { for (const x of [1]) { if (x) break; } await tools.refund({ order_id: o.id }); }",
        "const r = await tools.get_order({ order_id: 'x' });\nreturn r.order.lines.map((l) => l.sku).length;",
        "function pure(n) { return n < 1 ? 0 : pure(n - 1); }\nreturn pure(3);",  # recursion with no effect
    ],
)  # fmt: skip
def test_allowed_variants(source):
    assert rules(source) == []


def test_the_request_from_email_pair_script_lints_clean_with_the_host_tools():
    from halo_env import backends

    script = Path(__file__).resolve().parents[2] / "compiler" / "pairs" / "bookings.request_from_email" / "script.js"
    if not script.exists():
        pytest.skip("no pair script")
    try:
        family = backends.load_worlds("halo_worlds").get("bookings.request_from_email")
    except Exception:  # noqa: BLE001 - worlds not importable here
        pytest.skip("halo_worlds is not importable")
    [result] = js_lint.lint([{"id": "s", "source": script.read_text(), "tools": js_lint.tool_schemas(family)}])
    assert result["parsed"] and [f for f in result["findings"] if f["kind"] != "note"] == []


def test_a_parse_error_is_not_accepted():
    [result] = js_lint.lint([{"id": "s", "source": "return {", "tools": {}}])
    assert not result["parsed"] and result["error"].startswith("SyntaxError")


def test_the_report_over_trajectories(tmp_path: Path):
    meta = {"meta": {"mode": "codemode", "model": "m"}}
    episodes = [
        {"id": "a", "family_id": "f", "split": "dev", "record": {"script": CLEAN, "final_stage": "ran",
                                                                  "runs": [{"role": "target", "passed": True}, {"role": "unseen", "passed": True}]}},
        {"id": "b", "family_id": "f", "split": "dev", "record": {"script": "return Date.now();", "final_stage": "ran",
                                                                  "runs": [{"role": "target", "passed": True}]}},
        {"id": "c", "family_id": "f", "split": "dev", "record": {"script": "return {", "final_stage": "invalid", "runs": []}},
    ]  # fmt: skip
    path = tmp_path / "codemode__m__seed0.trajectories.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in [meta, *episodes]) + "\n")
    scripts = js_lint.load_scripts([tmp_path])
    items = [{"id": s.id, "source": s.script, "tools": TOOLS} for s in scripts]  # no world: this test's tools
    for s, r in zip(scripts, js_lint.lint(items), strict=True):
        s.parsed, s.findings = r["parsed"], r["findings"]
    summary = js_lint.summarize(scripts)["m"]
    assert (summary["scripts"], summary["passing"], summary["passing_accepted"], summary["accepted"]) == (3, 2, 1, 1)
    assert summary["rules_passing"] == {"banned-global": 1}
    assert "| m | 3 | 1/3 (33%) | 2 | 1/2 (50%) | 1/1 (100%) |" in js_lint.render(scripts)
