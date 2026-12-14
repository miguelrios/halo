"""The Python port of Pi codemode's declaration renderer against Pi's own output on every world tool and on
edge-case schemas (tests/fixtures/codemode_declarations.json, made by scripts/codemode_goldens.py under Node)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from halo_env import codemode_declarations as cd

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "codemode_declarations.json").read_text())
CASES, EXPECTED = FIXTURE["cases"], FIXTURE["expected"]
SMALL = CASES["small_max_chars"]


def _tool(d: dict) -> cd.CodemodeTool:
    return cd.CodemodeTool(name=d["name"], description=d.get("description"), input_schema=d.get("inputSchema"),
                           output_schema=d.get("outputSchema"), signature=d.get("signature"))  # fmt: skip


def test_the_fixture_is_from_the_pinned_pi_commit_and_covers_the_worlds():
    assert FIXTURE["pi_commit"] == cd.PI_CODEMODE_COMMIT
    assert len(CASES["tools"]) > 250 and all("outputSchema" in t for t in CASES["tools"][:-5])  # every world tool returns


@pytest.mark.parametrize("i", range(len(CASES["identifiers"])))
def test_identifiers(i):
    assert cd.to_codemode_identifier(CASES["identifiers"][i]) == EXPECTED["identifiers"][i]


@pytest.mark.parametrize("i", range(len(CASES["schemas"])))
def test_schema_to_type(i):
    schema, want = CASES["schemas"][i], EXPECTED["schemas"][i]
    assert cd.schema_to_type(schema) == want["type"]
    assert cd.schema_to_type(schema, max_chars=SMALL) == want["small"]


def test_every_tool_signature_and_sample():
    mismatches = []
    for d, want in zip(CASES["tools"], EXPECTED["tools"], strict=True):
        tool = _tool(d)
        got = {"signature": cd.render_tool_signature(tool), "signature_small": cd.render_tool_signature(tool, input_max_chars=SMALL),
               "sample": cd.render_tool_sample(tool)}  # fmt: skip
        mismatches += [(d["name"], key) for key in want if got[key] != want[key]]
    assert not mismatches, mismatches[:10]


@pytest.mark.parametrize("i", range(len(CASES["declarations"])))
def test_render_declarations(i):
    block = CASES["declarations"][i]
    got = cd.render_declarations([_tool(t) for t in block["tools"]], [_tool(g) for g in block["globals"]])
    assert got == EXPECTED["declarations"][i]


def test_a_world_tool_maps_parameters_and_returns():
    class Tool:
        name, description = "get_order", "Get one order."
        parameters = {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}
        returns = {"type": "object", "properties": {"order": {"type": "object", "properties": {"id": {"type": "string"}}}}}

    assert cd.render_tool_signature(cd.codemode_tool(Tool)) == (
        "get_order(args: { order_id: string; }): Promise<{ order?: { id?: string; }; }>;"
    )


@pytest.mark.parametrize(("value", "text"), [(1, "1"), (1.0, "1"), (-0.0, "0"), (1.5, "1.5"), (1e21, "1e+21"),
                                             (1e-7, "1e-7"), (0.000001, "0.000001"), (123456789012345680000.0, "123456789012345680000"),
                                             (2**60, "1152921504606847000"), (2**53 + 2, "9007199254740994"), (0.1 + 0.2, "0.30000000000000004")])  # fmt: skip
def test_js_number(value, text):
    assert cd.js_number(value) == text
