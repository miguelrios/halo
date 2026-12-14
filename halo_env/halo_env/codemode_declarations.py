"""TypeScript declarations for tools, rendered exactly as Pi codemode renders them.

A Python port of ``renderDeclarations``, ``renderToolSignature``, ``renderToolSample``, ``schemaToType`` and
``toCodemodeIdentifier`` from ``@earendil-works/pi-codemode`` (packages/codemode/src/declarations.ts and
identifier.ts at earendil-works/pi 8dfd53c835), so a model trained on our prompts sees the same tool surface Pi
shows it. ``tests/test_codemode_declarations.py`` checks the port against Pi's own output
(``scripts/codemode_goldens.py`` regenerates the fixture by running Pi's functions under Node).

Original work: Copyright (c) 2026 Earendil Inc., MIT License (see THIRD_PARTY_NOTICES.md). Port changes: Python;
JSON values follow JavaScript's ``JSON.stringify`` and number formatting so the text is identical.

A world tool maps to a codemode tool as ``name``, ``description``, ``inputSchema = Tool.parameters`` and
``outputSchema = Tool.returns`` (:func:`codemode_tool`).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote

PI_CODEMODE_COMMIT = "8dfd53c835"

_IDENTIFIER = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_JS_SPACE = "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
INDENT = "  "
DEFAULT_INPUT_SCHEMA_MAX_CHARS = 16_000
MAX_REF_EXPANSIONS = 32
TAG_KEYWORDS = ("minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum", "multipleOf", "minLength", "maxLength",
                "pattern", "format", "minItems", "maxItems")  # fmt: skip
LOWER_BOUNDS = {"minimum", "exclusiveMinimum", "minLength", "minItems"}
UPPER_BOUNDS = {"maximum", "exclusiveMaximum", "maxLength", "maxItems"}
MAX_TAG_CHARS = 80
_LINE_TERMINATORS = re.compile("[\r\n  ]")
_MISSING = object()


@dataclass
class CodemodeTool:
    """Pi's ``CodemodeTool``, the fields declarations use. ``None`` stands for an omitted field."""

    name: str
    description: str | None = None
    input_schema: Any = None
    output_schema: Any = None
    signature: str | None = None  # globals only: replaces the rendering from the schemas
    extra: dict = field(default_factory=dict)


def codemode_tool(tool: Any) -> CodemodeTool:
    """A world ``Tool`` (``name``, ``description``, ``parameters``, ``returns``) as a codemode tool."""
    return CodemodeTool(
        name=tool.name,
        description=getattr(tool, "description", None),
        input_schema=getattr(tool, "parameters", None),
        output_schema=getattr(tool, "returns", None),
    )


# --- JavaScript value formatting -----------------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    """``typeof value === "number"`` (a Python bool is not one)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def js_number(value: int | float) -> str:
    """``String(value)`` for a JavaScript number."""
    if isinstance(value, int):
        value = float(value) if abs(value) >= 2**53 else value
        if isinstance(value, int):
            return str(value) if abs(value) < 10**21 else _js_exponent(float(value))
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    if value == 0:
        return "0"
    if value.is_integer() and abs(value) < 2**53:
        return str(int(value))
    if 1e-6 <= abs(value) < 1e21:  # the shortest round-trip digits, written out without an exponent
        text = repr(value)
        if "e" in text:  # repr uses exponents from 1e16; JavaScript writes digits until 1e21
            mantissa, exp = text.split("e")
            digits = mantissa.replace("-", "").replace(".", "")
            point = len(mantissa.replace("-", "").split(".")[0]) + int(exp)
            sign = "-" if value < 0 else ""
            if point >= len(digits):
                return sign + digits + "0" * (point - len(digits))
            if point <= 0:
                return sign + "0." + "0" * (-point) + digits
            return sign + digits[:point] + "." + digits[point:]
        return text[:-2] if text.endswith(".0") else text
    return _js_exponent(value)


def _js_exponent(value: float) -> str:
    mantissa, exp = repr(value).split("e") if "e" in repr(value) else (f"{value:e}".split("e"))
    if "." in mantissa:
        mantissa = mantissa.rstrip("0").rstrip(".")
    exp_i = int(exp)
    return f"{mantissa}e{'+' if exp_i >= 0 else '-'}{abs(exp_i)}"


_JSON_ESCAPES = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _js_string(text: str) -> str:
    out = ['"']
    for char in text:
        code = ord(char)
        if char in _JSON_ESCAPES:
            out.append(_JSON_ESCAPES[char])
        elif code < 0x20 or 0xD800 <= code <= 0xDFFF:  # control characters and lone surrogates
            out.append(f"\\u{code:04x}")
        else:
            out.append(char)
    out.append('"')
    return "".join(out)


def js_stringify(value: Any) -> str | None:
    """``JSON.stringify(value)`` with no indentation; ``None`` where JavaScript returns ``undefined``."""
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if _is_number(value):
        return js_number(value) if math.isfinite(value) else "null"
    if isinstance(value, str):
        return _js_string(value)
    if isinstance(value, Mapping):
        parts = []
        for key in _js_key_order(value):
            text = js_stringify(value[key])
            if text is not None:
                parts.append(f"{_js_string(str(key))}:{text}")
        return "{" + ",".join(parts) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(js_stringify(v) or "null" for v in value) + "]"
    return None


def js_trim(text: str) -> str:
    """``String.prototype.trim``: JavaScript's white space and line terminators, which differ from ``str.strip``."""
    return text.strip(_JS_SPACE)


def _js_key_order(obj: Mapping) -> list:
    """JavaScript's own-key order: array-index keys ascending, then the others in insertion order."""
    keys = list(obj)
    index = [k for k in keys if isinstance(k, str) and k.isdigit() and (k == "0" or not k.startswith("0")) and int(k) < 2**32 - 1]
    return sorted(index, key=int) + [k for k in keys if k not in set(index)]


def _js_sorted(names: Iterable[str]) -> list[str]:
    """``Array.prototype.sort()`` on strings: by UTF-16 code units."""
    return sorted(names, key=lambda s: s.encode("utf-16-be"))


def _template(value: Any) -> str:
    """``${value}`` for a number or a string."""
    return js_number(value) if _is_number(value) else str(value)


# --- identifier.ts -------------------------------------------------------------------------------------------------


def to_codemode_identifier(name: str) -> str:
    """The identifier a script uses for a tool: characters not valid in a JavaScript identifier become ``_``."""
    out = ""
    for char in name:  # for..of walks code points
        valid = re.fullmatch(r"[A-Za-z_$]", char) if out == "" else re.fullmatch(r"[A-Za-z0-9_$]", char)
        out += char if valid else "_"
    return out or "_"


# --- declarations.ts -----------------------------------------------------------------------------------------------


def render_declarations(tools: Sequence[CodemodeTool] = (), globals_: Sequence[CodemodeTool] = ()) -> str:
    """Tools as members of ``declare const tools``, globals as ``declare function`` statements, ``ns.member``
    globals as members of ``declare const ns``."""
    sections = []
    if tools:
        members = [f"{_doc_comment(t.description, INDENT)}{INDENT}{render_tool_signature(t)}" for t in tools]
        sections.append("declare const tools: {\n" + "\n".join(members) + "\n};")
    namespaces: dict[str, list[str]] = {}
    for g in globals_:
        dot = g.name.find(".")
        if dot == -1:
            sections.append(_render_global(f"declare function {g.name}", g, ""))
            continue
        namespaces.setdefault(g.name[:dot], []).append(_render_global(g.name[dot + 1 :], g, INDENT))
    for namespace, members in namespaces.items():
        sections.append(f"declare const {namespace}: {{\n" + "\n".join(members) + "\n};")
    return "\n\n".join(sections)


def render_tool_signature(tool: CodemodeTool, *, input_max_chars: int | None = None) -> str:
    """``name(args: T): Promise<R>;``; an input type longer than ``input_max_chars`` renders as ``unknown``."""
    max_chars = DEFAULT_INPUT_SCHEMA_MAX_CHARS if input_max_chars is None else input_max_chars
    input_type = "unknown" if tool.input_schema is None else schema_to_type(tool.input_schema, max_chars=max_chars)
    return f"{to_codemode_identifier(tool.name)}(args: {input_type}): Promise<{render_tool_output_type(tool.output_schema)}>;"


def render_tool_sample(tool: CodemodeTool, *, input_max_chars: int | None = None) -> str:
    """The description, then the tool's declaration in a ``ts`` fence (tool listings, ``ALL_TOOLS`` entries)."""
    declaration = f"declare const tools: {{ {render_tool_signature(tool, input_max_chars=input_max_chars)} }};"
    description = js_trim(tool.description or "")
    return f"{description}\n\ncodemode tool declaration:\n```ts\n{declaration}\n```"


def render_tool_output_type(schema: Any) -> str:
    return "unknown" if schema is None else schema_to_type(schema)


def _render_global(head: str, g: CodemodeTool, indent: str) -> str:
    if g.signature is not None:
        return f"{_doc_comment(g.description, indent)}{indent}{head}{g.signature};"
    input_type = "unknown" if g.input_schema is None else schema_to_type(g.input_schema)
    output_type = "unknown" if g.output_schema is None else schema_to_type(g.output_schema)
    return f"{_doc_comment(g.description, indent)}{indent}{head}(args: {input_type}): Promise<{output_type}>;"


def _doc_comment(description: str | None, indent: str) -> str:
    text = js_trim(description or "")
    if not text:
        return ""
    lines = re.split(r"\r?\n", text.replace("*/", "*\\/"))
    if len(lines) == 1:
        return f"{indent}/** {lines[0]} */\n"
    body = "\n".join(f"{indent} *{' ' + line if line else ''}" for line in lines)
    return f"{indent}/**\n{body}\n{indent} */\n"


def _property_key(name: str) -> str:
    return name if _IDENTIFIER.fullmatch(name) else _js_string(name)


def _union(types: list[str]) -> str:
    unique = list(dict.fromkeys(types))
    if "unknown" in unique:
        return "unknown"
    return "never" if not unique else " | ".join(unique)


def schema_to_type(schema: Any, *, max_chars: int | None = None) -> str:
    """A JSON Schema as a TypeScript type expression (see Pi's ``schemaToType``)."""

    def render(tags: bool) -> str:
        return _to_type(schema, _Context(root=schema, tags=tags))

    rendered = render(True)
    if max_chars is None or len(rendered) <= max_chars:
        return rendered
    untagged = render(False)
    return untagged if len(untagged) <= max_chars else "unknown"


@dataclass
class _Context:
    root: Any
    tags: bool
    resolving: set = field(default_factory=set)
    expansions: int = 0


def resolve_schema_ref(ref: str, root: Any) -> Any:
    """The subschema a local ``$ref`` names in ``root``, or ``_MISSING``."""
    if ref != "#" and not ref.startswith("#/"):
        return _MISSING
    current = root
    for segment in [s for s in ref[2:].split("/") if s]:
        try:
            decoded = unquote(segment, errors="strict")
        except UnicodeDecodeError:
            return _MISSING
        if re.search(r"%(?![0-9A-Fa-f]{2})", segment):  # decodeURIComponent throws on a malformed escape
            return _MISSING
        key = decoded.replace("~1", "/").replace("~0", "~")
        if not isinstance(current, Mapping) or key not in current:
            return _MISSING
        current = current[key]
    if isinstance(current, bool):
        return current
    return current if isinstance(current, Mapping) else _MISSING


def _to_type(schema: Any, ctx: _Context) -> str:
    if schema is True:
        return "unknown"
    if schema is False:
        return "never"
    if not isinstance(schema, Mapping):
        return "unknown"
    ref = schema.get("$ref")
    if isinstance(ref, str):
        if ref in ctx.resolving or ctx.expansions >= MAX_REF_EXPANSIONS:
            return "unknown"
        target = resolve_schema_ref(ref, ctx.root)
        if target is _MISSING:
            return "unknown"
        ctx.expansions += 1
        ctx.resolving.add(ref)
        try:
            return _to_type(target, ctx)
        finally:
            ctx.resolving.discard(ref)

    if "const" in schema:
        return js_stringify(schema["const"]) or "unknown"
    if isinstance(schema.get("enum"), list):
        return _union([js_stringify(v) or "unknown" for v in schema["enum"]])

    variants = schema.get("anyOf") if isinstance(schema.get("anyOf"), list) else (
        schema.get("oneOf") if isinstance(schema.get("oneOf"), list) else None)  # fmt: skip
    if variants is not None:
        return _union([_to_type(v, ctx) for v in variants])
    if isinstance(schema.get("allOf"), list):
        parts = [p for p in (_to_type(part, ctx) for part in schema["allOf"]) if p != "unknown"]
        return "unknown" if not parts else " & ".join(f"({p})" if " | " in p else p for p in parts)

    kind = schema.get("type", _MISSING)
    if isinstance(kind, list):
        return _union([_to_type({**schema, "type": entry}, ctx) for entry in kind])
    if kind == "string":
        return "string"
    if kind in ("number", "integer"):
        return "number"
    if kind == "boolean":
        return "boolean"
    if kind == "null":
        return "null"
    if kind == "array":
        return _array_type(schema, ctx)
    if kind == "object":
        return _object_type(schema, ctx)
    if kind is _MISSING:
        if "properties" in schema or "additionalProperties" in schema or "required" in schema:
            return _object_type(schema, ctx)
        if "items" in schema or "prefixItems" in schema:
            return _array_type(schema, ctx)
    return "unknown"


def _array_type(schema: Mapping, ctx: _Context) -> str:
    items = schema.get("items", _MISSING)
    if items is not _MISSING and not isinstance(items, list):
        return f"Array<{_to_type(items, ctx)}>"
    if isinstance(schema.get("prefixItems"), list):
        tuple_ = schema["prefixItems"]
    elif isinstance(items, list):
        tuple_ = items
    else:
        tuple_ = []
    if tuple_:
        return "[" + ", ".join(_to_type(item, ctx) for item in tuple_) + "]"
    return "unknown[]"


def _description_of(prop: Any) -> str:
    description = prop.get("description") if isinstance(prop, Mapping) else None
    return js_trim(description) if isinstance(description, str) else ""


def _constraint_tags(schema: Any) -> str:
    if not isinstance(schema, Mapping):
        return ""
    variants = schema.get("anyOf") if isinstance(schema.get("anyOf"), list) else schema.get("oneOf")
    non_null = [v for v in variants if not (isinstance(v, Mapping) and v.get("type") == "null")] if isinstance(variants, list) else []
    branch = non_null[0] if len(non_null) == 1 else None
    branches = [schema, branch] if isinstance(branch, Mapping) else [schema]

    def normalize(s: Mapping) -> dict:
        out = dict(s)
        if s.get("exclusiveMinimum") is True:
            out["minimum"], out["exclusiveMinimum"] = None, s.get("minimum")
        if s.get("exclusiveMaximum") is True:
            out["maximum"], out["exclusiveMaximum"] = None, s.get("maximum")
        return out

    schemas = [normalize(s) for s in branches]
    tags: list[str] = []

    def is_integer(kind: Any) -> bool:
        return kind == "integer" or (isinstance(kind, list) and "integer" in kind)

    if any(is_integer(s.get("type")) for s in schemas):
        tags.append("@integer")
    for keyword in TAG_KEYWORDS:
        values = [s.get(keyword) for s in schemas]
        if keyword in LOWER_BOUNDS or keyword in UPPER_BOUNDS:
            numbers = [v for v in values if _is_number(v)]
            if not numbers:
                continue
            bound = max(numbers) if keyword in LOWER_BOUNDS else min(numbers)
            tags.append(f"@{keyword} {js_number(bound)}")
            continue
        seen: list = []
        for value in values:  # new Set(values): SameValueZero, first-seen order
            if any(_same_value_zero(value, s) for s in seen):
                continue
            seen.append(value)
            if _is_number(value) or isinstance(value, str):
                tags.append(f"@{keyword} {_template(value)}")
    if any(s.get("uniqueItems") is True for s in schemas):
        tags.append("@uniqueItems")
    if schema.get("default") is not None:
        text = js_stringify(schema["default"])
        tags.append(f"@default {text if text is not None else 'undefined'}")
    if schema.get("deprecated") is True:
        tags.append("@deprecated")
    return " ".join(
        _LINE_TERMINATORS.sub(lambda m: f"\\u{ord(m.group(0)):04x}", tag) for tag in tags if _utf16_len(tag) <= MAX_TAG_CHARS
    )


def _same_value_zero(a: Any, b: Any) -> bool:
    if _is_number(a) and _is_number(b):
        return a == b or (a != a and b != b)
    if type(a) is not type(b) and not (_is_number(a) and _is_number(b)):
        return False
    return a is b if isinstance(a, (Mapping, list)) else a == b


def _utf16_len(text: str) -> int:
    """``string.length``: UTF-16 code units."""
    return len(text.encode("utf-16-le")) // 2


def _object_type(schema: Mapping, ctx: _Context) -> str:
    props = schema.get("properties")
    properties = props if isinstance(props, Mapping) else {}
    required = set(r for r in schema.get("required", []) if isinstance(r, str)) if isinstance(schema.get("required"), list) else set()
    names = _js_sorted(_js_key_order(properties))
    members = [f"{_property_key(n)}{'' if n in required else '?'}: {_to_type(properties[n], ctx)};" for n in names]
    additional = schema.get("additionalProperties", _MISSING)
    if additional is not _MISSING and additional is not False:
        kind = "unknown" if additional is True else _to_type(additional, ctx)
        members.append(f"[key: string]: {kind};")
    elif additional is _MISSING and not names:
        members.append("[key: string]: unknown;")
    if not members:
        return "{}"
    comments = []
    for n in names:
        lines = [js_trim(line) for line in _LINE_TERMINATORS.split(_description_of(properties[n]))]
        lines = [line for line in lines if line]
        tags = _constraint_tags(properties[n]) if ctx.tags else ""
        comments.append([*lines, tags] if tags else lines)
    if not any(comments):
        return "{ " + " ".join(members) + " }"
    out = ["{"]
    for index, comment in enumerate(comments):
        out += [f"{INDENT}// {line}" for line in comment]
        out.append(INDENT + members[index].replace("\n", "\n" + INDENT))
    out += [INDENT + m for m in members[len(names) :]]
    out.append("}")
    return "\n".join(out)
