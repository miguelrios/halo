"""Attribute a compiler-produced validation error without running a second script."""

from __future__ import annotations

import copy
import json
import logging
import subprocess

# The host's own execute_code=False pass below is authoritative for the fixed
# factory wrapper. V8's parser supplies the location missing from that report.
# Parse the original writer body as a whole (including enclosing scopes), and
# each transform as an expression. No code is run, even for a malformed reply.
_LOCATE = r"""
const {Script} = require("node:vm");
const {source, nodes} = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
function rejected(body) {
  const text = '"use strict";\n(' + body + '\n)';
  try {
    new Script(text, {filename: "transform"});
  } catch (e) {
    if (!(e instanceof SyntaxError)) return;
    const [where, line, caret] = e.stack.split("\n");
    const hit = /^transform:(\d+)$/.exec(where);
    if (!hit || !line || !/^\s*\^+$/.test(caret)) return;
    const index = Number(hit[1]) - 2;
    if (index < 1 || body.split("\n")[index] !== line) return;
    const offset = caret.indexOf("^");
    const column = offset - (line.length - line.trimStart().length);
    return {reason: e.message, line: line.trim(), column, offset, index};
  }
}
const src = rejected("async () => {\n" + source + "\n}");
const ok = src && src.line && src.column >= 0 && nodes.every(({code, reason}) => {
  const node = rejected(code);
  return node && node.reason === reason && src.reason === reason &&
    node.line === src.line && node.column === src.column;
});
process.stdout.write(JSON.stringify(ok ? {line: src.index, column: src.offset + 1} : null));
"""


def _transform(workflow, error):
    """Resolve the validator's JSON pointer, never a node inferred from prose."""
    ptr = error["path"]
    if error["code"] != "CODE_INVALID" or not ptr.startswith("/root/"):
        return None
    node = workflow
    for part in ptr.split("/")[1:]:
        node = node[int(part)] if isinstance(node, list) else node[part.replace("~1", "/").replace("~0", "~")]
    if node["node"] != "code" or not node["label"] or not isinstance(node["code"], str):
        return None
    marker = f" ({node['label']}): code transform failed to compile: "
    path, _, reason = error["message"].partition(marker)
    if not path.startswith("root.") or not reason:
        return None
    return node, reason


def writer_location(runner, workflow, inputs, tools, script, checked):
    """Fail closed on host errors, mixed diagnostics, transformed source or ambiguous origin."""
    if checked.get("ok") is not False or not script or not isinstance(checked.get("errors"), list) or not checked["errors"]:
        return None
    try:
        original = copy.deepcopy(workflow)
        nodes = []
        for error in checked["errors"]:
            match = _transform(original, error)
            if match is None:
                return None
            node, reason = match
            nodes.append({"code": node["code"], "reason": reason})
            node["code"] = "async () => {\n" + script + "\n}"
        # Same factory, same workflow pointers. The second pass removes lowering
        # and generated bindings and restores the writer's original async scope.
        for doc in (workflow, original):
            replay = runner.validate(doc, inputs, tools=tools, execute_code=False)
            if replay.get("ok") is not False or replay.get("errors") != checked["errors"]:
                return None
        from agentrun_bridge._node import find_node

        cmd = [runner.node or find_node(download=False), "--permission", "-e", _LOCATE]
        result = subprocess.run(cmd, input=json.dumps({"source": script, "nodes": nodes}),
                                capture_output=True, text=True, timeout=5, check=True)
        return json.loads(result.stdout)
    except Exception as exc:
        logging.getLogger(__name__).warning("No writer attribution (%s)", type(exc).__name__)
        return None
