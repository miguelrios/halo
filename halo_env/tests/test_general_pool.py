"""General-pool converters, the gpt-oss re-answer and the overlap checks, on fixture rows (no network)."""

from __future__ import annotations

import json

from halo_env import general_pool as gp
from halo_env.decontam import NgramIndex, shingle_jaccard


def _nemotron(messages, **kw):
    return {"license": "CC BY 4.0", "generator": "DeepSeek-R1-0528", "messages": messages, "metadata": "{}", **kw}


def test_split_think():
    assert gp.split_think("<think>\nstep 1\n</think>\n\nThe answer is 4.") == ("step 1", "The answer is 4.")
    assert gp.split_think("plain") == ("", "plain")


def test_nemotron_row_keeps_the_answer_without_reasoning():
    row = _nemotron([{"role": "user", "content": "What is 2 + 2?"},
                     {"role": "assistant", "content": "<think>add</think>The sum is 4, since two and two make four."}])  # fmt: skip
    out = gp.convert_nemotron(row)
    assert out["messages"][-1] == {"role": "assistant", "content": "The sum is 4, since two and two make four."}
    assert out["license"] == "CC-BY-4.0" and out["generator"] == "DeepSeek-R1-0528"


def test_rows_without_a_prompt_or_a_permitted_license_or_over_budget_are_refused():
    empty = _nemotron([{"role": "user", "content": ""}, {"role": "assistant", "content": "an answer long enough"}])
    assert gp.convert_nemotron(empty) is None
    other = _nemotron([{"role": "user", "content": "q?"}, {"role": "assistant", "content": "an answer long enough"}], license="cc-by-nc-4.0")
    assert gp.convert_nemotron(other) is None
    long = _nemotron([{"role": "user", "content": "q?"}, {"role": "assistant", "content": "x" * (gp.MAX_ANSWER_CHARS + 1)}])
    assert gp.convert_nemotron(long) is None


def test_tool_row_runs_to_the_first_answer_after_a_tool_result():
    call = {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"q": "x"}'}}
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    row = _nemotron([
        {"role": "user", "content": "Look up x for me."},
        {"role": "assistant", "content": "<think>call it</think>", "tool_calls": [call]},
        {"role": "tool", "content": '{"x": 1}'},
        {"role": "assistant", "content": "<think>done</think>x is 1 according to the lookup."},
        {"role": "user", "content": "And y?"},
        {"role": "assistant", "content": "later turn"},
    ], metadata=json.dumps({"tools": tools}))  # fmt: skip
    out = gp.convert_nemotron_tools(row)
    roles = [m["role"] for m in out["messages"]]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert out["messages"][2]["tool_call_id"] == "c1"
    assert out["messages"][1]["content"] == "" and out["messages"][1]["tool_calls"][0]["function"]["name"] == "lookup"
    assert out["tools"] == tools


def test_tool_row_answering_before_any_tool_result_is_refused():
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    row = _nemotron([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello there, how can I help"}],
                    metadata=json.dumps({"tools": tools}))  # fmt: skip
    assert gp.convert_nemotron_tools(row) is None


def test_tool_row_answering_directly_is_kept_only_behind_the_flag():
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    answer = "I can only look up the weather; I can't book a flight for you."
    row = _nemotron([{"role": "user", "content": "Book me a flight to Lima."}, {"role": "assistant", "content": f"<think>no tool fits</think>{answer}"},
                     {"role": "user", "content": "ok"}], metadata=json.dumps({"tools": tools}))  # fmt: skip
    assert gp.convert_nemotron_tools(row) is None
    out = gp.convert_nemotron_tools(row, keep_direct_answers=True)
    assert out["messages"] == [{"role": "user", "content": "Book me a flight to Lima."}, {"role": "assistant", "content": answer}]
    assert out["tools"] == tools
    # A call whose result never came is not a direct answer: still refused.
    call = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
    unanswered = _nemotron([{"role": "user", "content": "Weather in Lima?"}, {"role": "assistant", "content": "", "tool_calls": [call]},
                            {"role": "assistant", "content": "It is probably sunny in Lima today."}], metadata=json.dumps({"tools": tools}))  # fmt: skip
    assert gp.convert_nemotron_tools(unanswered, keep_direct_answers=True) is None

    def fetch(dataset, config, split, offset):
        return [dict(row, _row_idx=offset)]

    assert gp.build_pool(1, categories=["tool_use"], fetch=fetch, max_pages=2, log=lambda s: None) == []
    kept = gp.build_pool(1, categories=["tool_use"], fetch=fetch, max_pages=2, log=lambda s: None, keep_direct_answers=True)
    assert [r["messages"][-1]["content"] for r in kept] == [answer]


def test_build_pool_caps_rows_per_page_and_drops_repeated_prompts():
    pages = []

    def fetch(dataset, config, split, offset):
        pages.append(offset)
        return [{"_row_idx": offset + i, "messages": [{"role": "user", "content": f"Rule {i % 3}: write a haiku about rain."},
                                                       {"role": "assistant", "content": "Soft rain on the roof, a haiku."}]}
                for i in range(20)]  # fmt: skip

    pool = gp.build_pool(5, categories=["instruction_following"], fetch=fetch, per_page=2, log=lambda s: None)
    assert len(pool) == 3  # three distinct prompts exist
    assert pool[0]["source"]["license"] == "Apache-2.0"
    assert len(pages) > 1  # two rows per page, so it kept paging for more


class _Client:
    def __init__(self, message):
        self.message, self.bodies = message, []

    def create(self, **body):
        self.bodies.append(body)
        return {"choices": [{"message": self.message}]}


def test_reanswer_takes_reasoning_and_answer_and_refuses_a_tool_call():
    row = {"id": "math/x/1", "messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}],
           "tools": None, "source": {"dataset": "d"}}  # fmt: skip
    client = _Client({"content": "4", "reasoning_content": "two plus two"})
    out = gp.reanswer(row, client, model="gpt-oss-120b")
    assert out["messages"][-1] == {"role": "assistant", "content": "4", "thinking": "two plus two"}
    assert client.bodies[0]["reasoning_effort"] == "low" and client.bodies[0]["messages"] == row["messages"][:1]
    assert out["source"]["answer_generator"] == "gpt-oss-120b"
    assert gp.reanswer(row, _Client({"content": "", "tool_calls": [{"id": "c"}]}), model="m") is None
    assert gp.reanswer(row, _Client({"content": "4"}), model="m") is None  # no reasoning: harmony would not train it


def test_ngram_index_finds_long_and_short_overlaps():
    index = NgramIndex(13).add_all([
        ("long", "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins."),
        ("short", "Which planet is known as the red planet in our solar system"),
        ("tiny", "What is 2 + 2"),
    ])  # fmt: skip
    assert index.hits("Q: janet s ducks lay 16 eggs per day she eats three for breakfast every morning and more") == ["long"]
    assert index.hits("Quiz. Which planet is known as the red planet in our solar system? Mars.") == ["short"]
    assert index.hits("what is 2 + 2 and why") == []  # under min_short words: too generic to call contamination
    assert index.hits("an unrelated sentence about refunds and orders") == []


def test_shingle_jaccard():
    a = "Refund the full order total if the order was delivered within the last 30 days"
    assert shingle_jaccard(a, a) == 1.0
    assert shingle_jaccard(a, "Tag the support ticket damage if the customer reports goods damaged") == 0.0


def test_jsonl_round_trips_unicode_line_separators(tmp_path):
    rows = [{"id": "a", "text": "line\u2028separator and \u0085 next line and \x1c"}, {"id": "b", "text": "plain"}]
    gp.write_jsonl(rows, tmp_path / "rows.jsonl")
    assert gp.read_jsonl(tmp_path / "rows.jsonl") == rows
