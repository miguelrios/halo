"""Regenerate tests/fixtures/codemode_declarations.json: every world tool and a set of edge-case schemas, rendered by
Pi codemode's own functions under Node, as the golden output for halo_env.codemode_declarations.

    PI_CODEMODE_SRC=<pi checkout at 8dfd53c835>/packages/codemode/src \\
    PYTHONPATH=.:../worlds python scripts/codemode_goldens.py [--worlds halo_worlds halo_worlds.compose]

Needs Node 22.18 or later on PATH (or NODE=<path to node>). The tests read the fixture only: no Node, no network.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent / "tests" / "fixtures" / "codemode_declarations.json"
SMALL_MAX_CHARS = 120

# Hand-written schemas for the branches world tools never reach: references, unions, tags, tuples, odd keys.
EDGE_SCHEMAS: list = [
    True,
    False,
    "not a schema",
    {},
    {"type": "string"},
    {"type": ["integer", "null"], "minimum": 0},
    {"type": "number", "minimum": 1.5, "maximum": 1e21, "multipleOf": 0.25},
    {"const": "fixed"},
    {"const": {"b": 1, "a": [1, 2.5, None, True]}},
    {"enum": ["a", "b", 3, None, 1.0, {"k": "v"}]},
    {"enum": []},
    {"anyOf": [{"type": "string"}, {"type": "null"}]},
    {"oneOf": [{"type": "integer"}, {"type": "string"}, {"type": "integer"}]},
    {"anyOf": [{"type": "string"}, {}]},
    {"allOf": [{"type": "object", "properties": {"a": {"type": "string"}}}, {"anyOf": [{"type": "string"}, {"type": "number"}]}]},
    {"allOf": [{}, True]},
    {"type": "array"},
    {"type": "array", "items": {"type": "string"}},
    {"type": "array", "items": None},
    {"type": "array", "prefixItems": [{"type": "string"}, {"type": "number"}]},
    {"type": "array", "items": [{"type": "boolean"}, {"type": "null"}]},
    {"items": {"type": "integer"}},
    {"properties": {"x": {"type": "string"}}},
    {"required": ["x"]},
    {"type": "object"},
    {"type": "object", "additionalProperties": False},
    {"type": "object", "additionalProperties": True, "properties": {"a": {"type": "string"}}},
    {"type": "object", "additionalProperties": {"type": "integer"}},
    {"type": "object", "additionalProperties": None},
    {"type": "mystery"},
    {"type": None},
    {
        "type": "object",
        "required": ["id", "a-b", "$ok", 7],
        "properties": {
            "id": {"type": "string", "description": "  The id.\r\nSecond line third  "},
            "a-b": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
            "$ok": {"type": "boolean", "deprecated": True},
            "1x": {"type": "string", "pattern": "^a\nb$", "format": "date", "minLength": 1, "maxLength": 9},
            "ünï": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3, "uniqueItems": True},
            "B": {"type": "number", "minimum": 0, "exclusiveMinimum": True, "maximum": 10, "exclusiveMaximum": True},
            "a": {"anyOf": [{"type": "integer", "minimum": 5}, {"type": "null"}], "minimum": 2, "default": None},
            "long": {"type": "string", "default": "x" * 90},
            "obj": {"type": "object", "default": {"z": 1, "a": 2},
                    "properties": {"inner": {"type": "string", "description": "Inner\nlines"}}},
            "n": {"type": "number", "exclusiveMinimum": 0.000001, "exclusiveMaximum": 1e-7},
            "f": {"type": "string", "format": "email", "enum": ["a@b.c"]},
        },
    },
    {
        "$defs": {"Item": {"type": "object", "properties": {"name": {"type": "string"}, "next": {"$ref": "#/$defs/Item"}}}},
        "type": "object",
        "properties": {"item": {"$ref": "#/$defs/Item"}, "items": {"type": "array", "items": {"$ref": "#/$defs/Item"}}},
    },
    {"definitions": {"a/b": {"type": "string"}, "c~d": {"type": "number"}, "e f": {"type": "boolean"}},
     "properties": {"x": {"$ref": "#/definitions/a~1b"}, "y": {"$ref": "#/definitions/c~0d"},
                    "z": {"$ref": "#/definitions/e%20f"}, "w": {"$ref": "#/definitions/%zz"},
                    "v": {"$ref": "https://example.com/s.json"}, "u": {"$ref": "#/nothing"}, "t": {"$ref": "#"}}},
    {"type": "object", "properties": {f"p{i:03d}": {"type": "string", "description": f"Field {i}", "maxLength": 10 + i}
                                      for i in range(40)}},
]  # fmt: skip

EDGE_IDENTIFIERS = ["get_order", "my-tool", "9lives", "", "mcp__docs__search", "ünï", "a.b", "$x", "tool name", "😀x"]

EDGE_TOOLS: list[dict] = [
    {"name": "no_schemas"},
    {"name": "my-tool", "description": "  Trims *this*.  ", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "closes", "description": "Says */ inside.\n\nSecond paragraph.\n  indented",
     "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
     "outputSchema": {"type": "array", "items": {"type": "string"}}},
    {"name": "blank", "description": "   ", "inputSchema": True, "outputSchema": False},
    {"name": "big", "description": "Large input.", "inputSchema": EDGE_SCHEMAS[-1]},
]  # fmt: skip

EDGE_GLOBALS: list[dict] = [
    {"name": "classify_once", "description": "A plain global.", "inputSchema": {"type": "object", "properties": {"x": {"type": "string"}}}},
    {"name": "models.classify", "description": "Classify with a decision model.",
     "signature": "(model: string, context: { state: unknown; questions: Record<string, unknown> }): Promise<Record<string, unknown>>"},
    {"name": "models.list", "description": "List models.\nTwo lines."},
    {"name": "dates.addDays"},
]  # fmt: skip


def world_tools(specs: list[str]) -> tuple[list[dict], list[list[str]]]:
    """Every distinct world tool (by content) as a codemode tool dict, and each family's tool names."""
    sys.path.insert(0, str(HERE.parent))
    from halo_env import backends

    tools: dict[str, dict] = {}
    families = []
    for spec in specs:
        worlds = backends.load_worlds(spec)
        for family in worlds.families():
            names = []
            for t in family.tools:
                d = {"name": t.name, "description": getattr(t, "description", None), "inputSchema": getattr(t, "parameters", None),
                     "outputSchema": getattr(t, "returns", None)}  # fmt: skip
                d = {k: v for k, v in d.items() if v is not None}
                key = json.dumps(d, sort_keys=True)
                tools.setdefault(key, d)
                names.append(key)
            families.append(names)
    keys = sorted(tools)
    index = {k: i for i, k in enumerate(keys)}
    return [tools[k] for k in keys], [[index[k] for k in names] for names in families]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--worlds", nargs="+", default=["halo_worlds", "halo_worlds.compose"])
    ap.add_argument("--families", type=int, default=12, help="families whose whole tool set is rendered as one block")
    args = ap.parse_args()
    if not os.environ.get("PI_CODEMODE_SRC"):
        raise SystemExit("set PI_CODEMODE_SRC to pi's packages/codemode/src at the pinned commit")
    tools, families = world_tools(args.worlds)
    step = max(1, len(families) // args.families)
    blocks = [{"tools": [tools[i] for i in fam], "globals": []} for fam in families[::step][: args.families]]
    blocks += [{"tools": EDGE_TOOLS, "globals": EDGE_GLOBALS}, {"tools": [], "globals": EDGE_GLOBALS}]
    cases = {"small_max_chars": SMALL_MAX_CHARS, "identifiers": EDGE_IDENTIFIERS, "schemas": EDGE_SCHEMAS,
             "tools": tools + EDGE_TOOLS, "declarations": blocks}  # fmt: skip
    node = os.environ.get("NODE", "node")
    done = subprocess.run([node, str(HERE / "codemode_goldens.mjs")], input=json.dumps(cases), capture_output=True,
                          text=True, check=False)  # fmt: skip
    if done.returncode:
        raise SystemExit(done.stderr)
    expected = json.loads(done.stdout)
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps({"pi_commit": "8dfd53c835", "worlds": args.worlds, "cases": cases, "expected": expected},
                                  ensure_ascii=False, indent=None, separators=(",", ":")) + "\n")  # fmt: skip
    print(f"{len(cases['tools'])} tools, {len(EDGE_SCHEMAS)} schemas, {len(blocks)} blocks -> {FIXTURE}")


if __name__ == "__main__":
    main()
