"""Prompt rendering, few-shot library and the token budget."""

from __future__ import annotations

import json

import pytest

from conftest import has_module
from halo_env import backends, fakes
from halo_env.prompt import (
    COMPILE_SYSTEM_PROMPT,
    REPAIR_FOOTER,
    build_compile_system_prompt,
    estimate_tokens,
    load_fewshot,
    render_compile_user_prompt,
    render_repair_feedback,
    select_fewshot,
)

# The compile task with its system prompt must fit 6-8k tokens; the zero-shot prompt is held to 6k, few-shot to 8k.
ZERO_SHOT_BUDGET = 6000
FEW_SHOT_BUDGET = 8000


def compile_prompt(family, seed: int = 0) -> str:
    return render_compile_user_prompt(backends.task_spec(family, family.sample(seed)))


def test_user_prompt_carries_task_input_schemas_and_tools():
    family = fakes.get("shop.refund_if_eligible")
    text = compile_prompt(family)
    instance = family.sample(0)
    assert family.task in text
    assert json.dumps(instance.inputs, separators=(",", ":")) in text
    for tool in family.tools:
        assert f"- {tool.name} [{tool.effect}]" in text
    assert '"refunded"' in text  # output schema


def test_gate_names_the_exposed_nodes_only():
    exposed = ["chain", "call", "code", "judge", "route", "map", "extract", "decide"]
    for kind in exposed:
        assert f"- {kind} {{" in COMPILE_SYSTEM_PROMPT
    for kind in ["agent", "report", "artifact", "parallel", "loop", "workflow", "pick", "sift", "escalate"]:
        assert f"- {kind} {{" not in COMPILE_SYSTEM_PROMPT


def test_fake_prompts_fit_the_budget():
    for family in fakes.families():
        total = estimate_tokens(COMPILE_SYSTEM_PROMPT) + estimate_tokens(compile_prompt(family))
        assert total <= ZERO_SHOT_BUDGET


@pytest.mark.skipif(not has_module("halo_worlds"), reason="halo_worlds not importable")
def test_every_real_family_fits_the_budget_with_and_without_examples():
    import halo_worlds

    library = load_fewshot()
    worst = (0, None)
    for family in halo_worlds.families():
        user = estimate_tokens(compile_prompt(family))
        zero = estimate_tokens(COMPILE_SYSTEM_PROMPT) + user
        shots = select_fewshot(library, 2, family_id=family.id, app=family.app)
        few = estimate_tokens(build_compile_system_prompt(shots)) + user
        worst = max(worst, (few, family.id))
        assert zero <= ZERO_SHOT_BUDGET, (family.id, zero)
        assert few <= FEW_SHOT_BUDGET, (family.id, few)


def test_estimate_overcounts_json_heavy_text():
    """Three characters per token: real BPE vocabularies average more on this text, so the budget check holds."""
    text = compile_prompt(fakes.get("shop.refund_if_eligible"))
    assert estimate_tokens(text) >= len(text) / 3


# --- few-shot ----------------------------------------------------------------------------------------------------


def test_fewshot_library_is_well_formed():
    library = load_fewshot()
    assert len(library) >= 2
    for ex in library:
        wf = ex.workflow
        assert wf["v"] == 2 and "Input" in wf["schemas"] and "Output" in wf["schemas"]
        # Written as the model writes it: call nodes without out; the host attaches the result schemas.
        returns = {t.name: t.returns for t in ex.task.tools}
        assert fakes.structural_errors(wf) != [] or not any(t.returns for t in ex.task.tools)
        assert fakes.structural_errors(backends.attach_result_schemas(wf, returns)) == []
        assert not any(sid.startswith(backends.RESULT_SCHEMA_PREFIX) for sid in wf["schemas"])
        tools = {t.name for t in ex.task.tools}
        calls = {n.get("tool") for n in fakes._walk(wf["root"]) if n.get("node") == "call"}
        assert calls <= tools
        # A worked example follows the rule it teaches: no value from its own example input inside the nodes.
        for value in ex.task.inputs.values():
            assert str(value) not in json.dumps(wf["root"]), (ex.task.family_id, value)


def test_select_fewshot_never_shows_the_same_family_or_app():
    library = load_fewshot()
    target = library[0].task
    picked = select_fewshot(library, 5, family_id=target.family_id, app=target.app)
    assert all(ex.task.family_id != target.family_id and ex.task.app != target.app for ex in picked)


def test_fewshot_system_prompt_appends_examples_after_the_gate():
    library = load_fewshot()
    text = build_compile_system_prompt(library[:2])
    assert text.startswith(COMPILE_SYSTEM_PROMPT)
    assert text.count("### Example") == 2 and text.count("Reply:") == 2


# --- repair feedback ---------------------------------------------------------------------------------------------


def test_repair_feedback_lists_errors_and_truncates():
    errors = [{"code": "SCHEMA_UNKNOWN", "path": f"/root/steps/{i}", "message": f"m{i}"} for i in range(12)]
    text = render_repair_feedback(errors, max_errors=8)
    assert "SCHEMA_UNKNOWN at /root/steps/0: m0" in text
    assert "m8" not in text and "and 4 more" in text
    assert text.endswith(REPAIR_FOOTER)
    assert "- not json" in render_repair_feedback(["not json"])


def test_measured_token_counts_if_a_tokenizer_is_cached():
    """Real counts when a tokenizer is available offline (HF cache); skipped otherwise."""
    import os

    name = os.environ.get("HALO_ENV_TOKENIZER")
    if not name or not has_module("transformers"):
        pytest.skip("set HALO_ENV_TOKENIZER to a cached tokenizer name to measure")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    family = fakes.get("shop.refund_if_eligible")
    n = len(tok.encode(COMPILE_SYSTEM_PROMPT + compile_prompt(family)))
    assert n <= estimate_tokens(COMPILE_SYSTEM_PROMPT) + estimate_tokens(compile_prompt(family))


def test_composed_few_shot_examples_span_apps_and_carry_no_result_schemas():
    from halo_env.fewshot_gold import load_library

    examples = load_library("halo_env.fakes", source="composed")
    assert [ex.task.family_id for ex in examples] == ["gen.depot.refund_if_eligible__basic", "gen.helpdesk.tag_damage__basic"]
    assert all(not any(k.startswith("R_") for k in ex.workflow.get("schemas", {})) for ex in examples)
    with pytest.raises(ValueError, match="gold, library or composed"):
        load_library("halo_env.fakes", source="claude")
