"""The ``fenced`` emission format: the workflow as JSON, the code node bodies as plain JavaScript blocks.

A workflow's code nodes hold JavaScript inside JSON strings, so every quote, backslash and newline of the code has
to be escaped by the model, on one line. In this format the model writes::

    ```json
    {"v":2,"name":"...","schemas":{...},"input":{...},"output":{...},
     "root":{"node":"chain","steps":[{"node":"code","label":"plan","as":"plan"}, ...]}}
    ```
    ```js
    // @plan
    (s) => {
      const late = s.order.status === "late";
      return { decision: late ? "credit" : "none" };
    }
    ```

A code node carries no ``code`` field (or ``"code": "@<name>"`` to share one block between nodes); the block whose
first line is ``// @<label>`` is its body. :func:`decode` puts each body back as the node's ``code`` string and
returns the ordinary workflow document, so everything downstream (validator, dry run, interpreter) is unchanged.
:func:`encode` is the inverse, for writing training targets: ``decode(encode(w)) == w`` for a workflow whose code
strings carry no surrounding whitespace.

Pure standard library; nothing here imports Halo or the bridge.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from typing import Any

NAME = "fenced"

_THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
_OPEN = re.compile(r"^```[ \t]*([A-Za-z0-9_+-]*)[ \t]*(.*)$")
_REF_LINE = re.compile(r"^\s*//\s*@(\S+)\s*$")
_JS_LANGS = {"js", "javascript", "ts", "typescript", "jsx"}


class FormatError(ValueError):
    """The reply does not follow the format; the message is written for the model's repair turn."""


def iter_nodes(node: Any) -> Iterator[dict]:
    """Every node object under ``node``, depth first, in document order."""
    if isinstance(node, dict):
        if isinstance(node.get("node"), str):
            yield node
        for value in node.values():
            yield from iter_nodes(value)
    elif isinstance(node, list):
        for value in node:
            yield from iter_nodes(value)


def split_blocks(text: str) -> list[tuple[str, str, str]]:
    """``[(language, info, body)]`` for each fenced block. Text outside the blocks is a format error."""
    body = _THINK.sub("", text or "", count=1)
    blocks: list[tuple[str, str, str]] = []
    current: list[str] | None = None
    lang = info = ""
    for number, line in enumerate(body.splitlines(), 1):
        if current is None:
            opened = _OPEN.match(line)
            if opened:
                lang, info, current = opened.group(1).lower(), opened.group(2).strip(), []
            elif line.strip():
                raise FormatError(f"text outside a fenced block at line {number}: {line.strip()[:60]!r}; reply with the blocks only")
        elif line.strip() == "```":
            blocks.append((lang, info, "\n".join(current)))
            current = None
        else:
            current.append(line)
    if current is not None:
        raise FormatError("the last fenced block is not closed (the reply may have been cut off)")
    return blocks


def decode(text: str) -> dict[str, Any]:
    """The workflow document a ``fenced`` reply stands for. Raises :class:`FormatError`."""
    blocks = split_blocks(text)
    documents = [b for b in blocks if b[0] == "json"]
    scripts = [b for b in blocks if b[0] in _JS_LANGS]
    other = [b for b in blocks if b[0] != "json" and b[0] not in _JS_LANGS]
    if other:
        raise FormatError(f"unexpected block language {other[0][0] or '(none)'!r}; use one json block and js blocks")
    if len(documents) != 1:
        raise FormatError(f"expected exactly one json block holding the workflow, found {len(documents)}")
    try:
        workflow = json.loads(documents[0][2])
    except json.JSONDecodeError as e:
        raise FormatError(f"the json block is not valid JSON: {e.msg} at line {e.lineno} column {e.colno}") from None
    if not isinstance(workflow, dict):
        raise FormatError(f"the json block holds a JSON {type(workflow).__name__}, not a workflow object")

    bodies: dict[str, str] = {}
    for _lang, info, body in scripts:
        lines = body.split("\n")
        while lines and not lines[0].strip():
            lines.pop(0)
        ref = _REF_LINE.match(lines[0]) if lines else None
        if ref:
            name, code = ref.group(1), "\n".join(lines[1:])
        elif info:
            name, code = info.lstrip("@"), "\n".join(lines)
        else:
            raise FormatError("a js block does not say which code node it belongs to; start it with a line // @<label>")
        if name in bodies:
            raise FormatError(f"two js blocks are named @{name}")
        if not code.strip():
            raise FormatError(f"the js block @{name} is empty")
        bodies[name] = code.strip()

    used: set[str] = set()
    for node in iter_nodes(workflow.get("root")):
        if node.get("node") != "code":
            continue
        code = node.get("code")
        if isinstance(code, str) and not code.startswith("@"):
            continue  # written inline: a valid workflow already
        name = code[1:] if isinstance(code, str) else node.get("label")
        if not isinstance(name, str) or name not in bodies:
            raise FormatError(f"code node {node.get('label')!r} has no js block; add a block starting with // @{name}")
        node["code"] = bodies[name]
        used.add(name)
    unused = sorted(set(bodies) - used)
    if unused:
        raise FormatError(f"js block(s) {', '.join('@' + n for n in unused)} match no code node label")
    return workflow


def encode(workflow: Mapping[str, Any], *, indent: int | None = None) -> str:
    """A workflow document as a ``fenced`` reply. Code nodes without a usable label keep their code inline."""
    doc = json.loads(json.dumps(workflow))
    labels = [n.get("label") for n in iter_nodes(doc.get("root")) if n.get("node") == "code"]
    scripts: list[tuple[str, str]] = []
    for node in iter_nodes(doc.get("root")):
        label, code = node.get("label"), node.get("code")
        if node.get("node") != "code" or not isinstance(code, str):
            continue
        plain = isinstance(label, str) and re.fullmatch(r"\S+", label) and labels.count(label) == 1
        if not plain or code != code.strip() or code.startswith("@") or "\n```" in code or code.startswith("```") or _REF_LINE.match(code.split("\n")[0]):
            continue  # stays inline; decode leaves an inline code string alone
        del node["code"]
        scripts.append((label, code))
    separators = (",", ":") if indent is None else None
    parts = ["```json\n" + json.dumps(doc, ensure_ascii=False, indent=indent, separators=separators) + "\n```"]
    parts += [f"```js\n// @{label}\n{code}\n```" for label, code in scripts]
    return "\n".join(parts)


# --- prompt ---------------------------------------------------------------------------------------------------------

# Sentences of halo_env.prompt.COMPILE_SYSTEM_PROMPT (compile-v1) this format replaces. system_prompt() refuses a
# base prompt that lacks them, so a prompt change upstream fails here instead of silently teaching two formats.
_REPLACE = (
    (
        "Reply with exactly one AgentRun workflow as a JSON object: no prose, no code fences.",
        "Reply with exactly one AgentRun workflow in the reply format given at the end: no prose.",
    ),
    (
        '- code {"code","as"?}: one JavaScript function expression such as "(s) => ({ total: s.a + s.b })" over the full state;',
        '- code {"as"?}: one JavaScript function expression such as (s) => ({ total: s.a + s.b }) over the full state, '
        "written in its own js block (see the reply format);",
    ),
)

REPLY_FORMAT = """\

Reply format:
- First one ```json block holding the workflow document. In it a code node has no "code" field. Nothing else \
changes: every node keeps its "label", a call keeps "via", and every other field is written as described above.
- Then one ```js block per code node. Its first line is // @<label> with that node's label; the rest is the function \
expression as plain JavaScript, on as many lines as you like. It is not a JSON string: escape nothing.
- Nothing outside the blocks.
Example of the shape:
```json
{"v":2,"name":"example","schemas":{"Input":{"type":"object"},"Output":{"type":"object"}},"input":{"schemaId":"Input"},\
"output":{"schemaId":"Output","path":"result"},"root":{"node":"chain","steps":[{"node":"call","label":"fetch","via":"tool","tool":"get_numbers","args":{"id":"{id}"},"as":"n"},\
{"node":"code","label":"build","as":"result"}]}}
```
```js
// @build
(s) => {
  const total = s.n.a + s.n.b;
  return { total, note: "sum of a and b" };
}
```\
"""

REPAIR_FOOTER = "Reply with the corrected complete workflow in the same reply format (the json block, then every js block)."


def system_prompt(base: str) -> str:
    """``base`` (the compile system prompt, without examples) rewritten for this format."""
    flat = base
    for old, new in _REPLACE:
        if old not in flat:
            raise ValueError(f"the compile system prompt no longer contains {old[:50]!r}; update formats.fenced._REPLACE")
        flat = flat.replace(old, new)
    return flat + "\n" + REPLY_FORMAT
