"""WRAPRATE: the wrap classes of workflow-mode scripts, from an acorn parse with the bridge compiler's options.

Needs Node 22.19+ (HALO_NODE) and codemode_host/node_modules (acorn); skipped otherwise."""

from __future__ import annotations

import json

import pytest

from halo_env import codemode_mode as cm
from halo_env import wraprate as wr

try:
    cm.resolve_node()
    HAS_NODE = (cm.HOST_DIR / "node_modules" / "acorn").is_dir()
except cm.CodemodeUnavailable:
    HAS_NODE = False

pytestmark = pytest.mark.skipif(not HAS_NODE, reason="Node 22.19+ (HALO_NODE) and codemode_host/node_modules are needed")

EFFECT = "const r = await tools.lookup({ id: input.id });\nreturn { decision: r.ok ? \"approve\" : \"needs_review\" };"

CASES = [
    # none: the work at the top level, or in a named function that is called
    ("none", "plain top level", EFFECT),
    ("none", "a named function that is called", f"async function run() {{\n{EFFECT}\n}}\nreturn await run();"),
    ("none", "called, result kept", f"async function main(input) {{\n{EFFECT}\n}}\nconst out = await main(input);\nreturn out;"),
    ("none", "a bare reference is a call", "async function one(x) { return await tools.lookup({ id: x }); }\nreturn await Promise.all(input.ids.map(one));"),
    ("none", "called from a callback arrow", "async function one(x) { return await tools.lookup({ id: x }); }\n"
                                             "return await Promise.all(input.ids.map(async (x) => one(x)));"),
    ("none", "called through another called function", "async function a() { return await b(); }\nasync function b() { return await tools.lookup({}); }\nreturn await a();"),
    ("none", "an unused helper with no effect", f"function cents(x) {{ return Math.round(x * 100); }}\n{EFFECT}"),
    ("none", "an async callback of Promise.all", "return await Promise.all(input.ids.map(async (id) => tools.lookup({ id })));"),
    ("none", "an anonymous function expression parses", f"const f = function () {{ return 1; }};\n{EFFECT}"),
    ("none", "a model call", "const a = await models.classify(JUDGE, { state: {}, questions: {} });\nreturn a;"),
    # named_uncalled
    ("named_uncalled", "async function body(), never called", f"async function body() {{\n{EFFECT}\n}}"),
    ("named_uncalled", "named, a parameter, never called", f"async function run(input) {{\n{EFFECT}\n}}\n"),
    ("named_uncalled", "called only from an uncalled function", "async function a() { return await b(); }\nasync function b() { return await tools.lookup({}); }\nreturn 1;"),
    ("named_uncalled", "a model call in it", "async function main() { return await models.classify(JUDGE, { state: {}, questions: {} }); }"),
    # anonymous_unparsable
    ("anonymous_unparsable", "async function() {", f"async function() {{\n{EFFECT}\n}}"),
    ("anonymous_unparsable", "async function () {", f"async function () {{\n{EFFECT}\n}}"),
    ("anonymous_unparsable", "function () { after other code", f"const x = 1;\nfunction () {{\n{EFFECT}\n}}"),
    # async_closure_rejected
    ("async_closure_rejected", "an async IIFE", f"(async () => {{\n{EFFECT}\n}})();"),
    ("async_closure_rejected", "a bare async arrow", f"async () => {{\n{EFFECT}\n}}"),
    ("async_closure_rejected", "an awaited, returned async IIFE", f"return await (async () => {{\n{EFFECT}\n}})();"),
    ("async_closure_rejected", "an async function expression IIFE", f"(async function () {{\n{EFFECT}\n}})();"),
    ("async_closure_rejected", "doubly parenthesized", f"((async () => {{\n{EFFECT}\n}})());"),
    # other
    ("other", "a parse error elsewhere", "const x = ;"),
    ("other", "TypeScript", "const x: number = 1;\nreturn x;"),
    ("other", "a sync IIFE", "(() => { return 1; })();"),
    ("other", "an uncalled const-bound function with an effect", f"const run = async () => {{\n{EFFECT}\n}};"),
]  # fmt: skip


def test_every_class_has_positive_and_negative_cases():
    assert {c for c, _, _ in CASES} == set(wr.CLASSES)
    got = wr.classify([s for _, _, s in CASES])
    wrong = [(name, want, g) for (want, name, _), g in zip(CASES, got) if g["class"] != want]
    assert not wrong, wrong


def test_details_name_the_function_the_position_and_unused_helpers():
    got = wr.classify([f"async function body() {{\n{EFFECT}\n}}\nfunction fmt(x) {{ return x; }}", "async function() {\n}", "(() => 1)();"])
    assert got[0] == {"class": "named_uncalled", "detail": "body; uncalled_without_effect: fmt"}
    assert got[1]["detail"].startswith("parse stops at 1:15")  # the column the bridge reports for this script
    assert got[2]["detail"] == "sync_closure at line 1"


def trajectory(i, family, replies, attempts):
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    for reply in replies:
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": "repair"}]
    return {"id": f"{family}/{i}", "family_id": family, "split": "train", "messages": messages,
            "record": {"attempts": [{"stage": "ran", "script": s} for s in attempts]}}  # fmt: skip


def write(tmp_path, rows, fmt="js"):
    path = tmp_path / "t.trajectories.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in [{"meta": {"format": fmt, "model": "m"}}, *rows]))
    return path


def test_first_and_final_scripts_per_episode_counted_per_family(tmp_path, capsys):
    named = f"async function body() {{\n{EFFECT}\n}}"
    anon = f"async function() {{\n{EFFECT}\n}}"
    rows = [
        # first reply fenced, with a <think> block: decoded as the js format decodes it; repaired to plain code
        trajectory(0, "a.one", [f"<think>hm</think>\n```js\n{anon}\n```", EFFECT], [anon + "\n", EFFECT + "\n"]),
        trajectory(1, "a.one", [named], [named + "\n"]),
        trajectory(2, "b.two", ["", EFFECT], [EFFECT + "\n"]),  # an empty first reply: no first script
        {"id": "b.two/3", "family_id": "b.two"},  # a crashed episode: no messages, no record
    ]
    path = write(tmp_path, rows)
    assert wr.main([str(path), "--json", str(tmp_path / "w.json")]) == 0
    out = json.loads((tmp_path / "w.json").read_text())
    assert out["episodes"] == 4
    assert out["totals"]["first"] == {"none": 0, "named_uncalled": 1, "anonymous_unparsable": 1, "async_closure_rejected": 0, "other": 2}
    assert out["totals"]["final"] == {"none": 2, "named_uncalled": 1, "anonymous_unparsable": 0, "async_closure_rejected": 0, "other": 1}
    assert out["other_detail"] == {"first": {"no_script": 2}, "final": {"no_script": 1}}
    assert out["families"]["a.one"]["first"]["anonymous_unparsable"] == 1 and out["families"]["b.two"]["final"]["none"] == 1
    text = capsys.readouterr().out
    assert "wrap (first reply): named_uncalled 1/4 (25.0%), anonymous_unparsable 1/4 (25.0%)" in text and "(report only)" in text


def test_a_non_js_eval_is_refused(tmp_path, capsys):
    path = write(tmp_path, [trajectory(0, "a", ["{}"], ["{}"])], fmt="json")
    assert wr.main([str(path)]) == 2
    assert "REFUSED" in capsys.readouterr().out


def test_a_reply_holding_a_unicode_line_separator_loads_as_one_trajectory(tmp_path):
    """lite writes trajectories raw (ensure_ascii=False): U+2028, U+2029 and U+0085 are line ends to str.splitlines
    and not to JSONL, so a reply holding one must not split its line."""
    reply = "const note = 'a b c\u0085d';\n" + EFFECT
    rows = [trajectory(0, "a.one", [reply], [reply + "\n"]), trajectory(1, "a.one", [EFFECT], [EFFECT + "\n"])]
    path = tmp_path / "raw.trajectories.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in [{"meta": {"format": "js"}}, *rows]) + "\n", encoding="utf-8")
    assert all(c in path.read_text(encoding="utf-8") for c in "  \u0085")
    meta, loaded = wr.load(path)
    assert meta == {"format": "js"} and loaded == rows  # two trajectories, the reply whole, no empty trailing row
