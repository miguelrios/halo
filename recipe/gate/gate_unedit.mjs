// The GATE un-edit, v2 (BT-GATE; Astra 1105a finding 1, 1220a item 1): the OFF arm of a gate on/off replay.
// Deterministic, AST-based, reads only the script. A candidate site is a parenthesised conditional whose source text
// is, byte for byte, what gate_edit.mjs emits for one read at the registered threshold:
//     (<base>.confidence < <T> ? "unclear" : <read>)
// with <read> the alternate's own text (a member, optional chain included) and <base> the text of that member's
// object, T the registered threshold's text (GATE_T, repr of the float). Each candidate is replaced by <read>, span for
// span, and nothing else changes. This file only proposes the OFF script and the sidecar of its sites (span, sha256 of
// the site's text, read): recipe/gate_edit.py ``unedit`` accepts it only when the pinned editor, run on the OFF script,
// gives the script back byte for byte, so the editor's own receiver analysis decides what a gate site is (a local
// object's comparison, another threshold or a read the editor would not gate leaves the script non-isolable).
// `residual` counts the `.confidence` and `.probabilities` reads left in the OFF script.
//   ACORN_DIR=<node_modules with acorn@8, acorn-walk@8> GATE_T=0.5 node gate_unedit.mjs < scripts.jsonl
// stdin: JSON lines {key, script}; stdout: JSON lines {key, parse, sites, off, residual}
const ACORN = process.env.ACORN_DIR;
if (!ACORN) throw new Error("set ACORN_DIR to a node_modules holding acorn@8 and acorn-walk@8");
const T = process.env.GATE_T;
if (!T) throw new Error("set GATE_T to the registered threshold's text");
const acorn = await import(`${ACORN}/acorn/dist/acorn.mjs`);
const walk = await import(`${ACORN}/acorn-walk/dist/walk.mjs`);
import { createHash } from "node:crypto";
import { createInterface } from "node:readline";
const HEAD = "(async () => {\n";
const TAIL = "\n})";
const parse = (text, parens) => acorn.parse(text, { ecmaVersion: "latest", sourceType: "script", allowAwaitOutsideFunction: true,
                                                   preserveParens: parens });
const sha = (s) => createHash("sha256").update(s, "utf8").digest("hex");

function candidate(n, text) {
  if (n.type !== "ParenthesizedExpression" || n.expression.type !== "ConditionalExpression") return null;
  const alt = n.expression.alternate;
  const member = alt.type === "ChainExpression" ? alt.expression : alt;
  if (member.type !== "MemberExpression") return null;
  const read = text.slice(alt.start, alt.end);
  const base = text.slice(member.object.start, member.object.end);
  const site = text.slice(n.start, n.end);
  if (site !== `(${base}.confidence < ${T} ? "unclear" : ${read})`) return null;
  return { start: n.start, end: n.end, read, sha256: sha(site) };
}

function unedit(src) {
  const wrapped = HEAD + src + TAIL;
  let ast;
  try { ast = parse(wrapped, true); } catch (e) { return { parse: false, error: String(e.message), sites: [], off: null, residual: null }; }
  const found = [];
  walk.full(ast, (n) => { const c = candidate(n, wrapped); if (c) found.push(c); });
  found.sort((a, b) => a.start - b.start);
  for (let i = 1; i < found.length; i++) {
    if (found[i].start < found[i - 1].end) return { parse: true, nested: true, sites: [], off: null, residual: null };
  }
  let out = "", at = 0;
  for (const s of found) { out += wrapped.slice(at, s.start) + s.read; at = s.end; }
  out += wrapped.slice(at);
  const off = out.slice(HEAD.length, out.length - TAIL.length);
  const residual = { confidence: 0, probabilities: 0 };
  walk.full(parse(HEAD + off + TAIL, false), (n) => {
    if (n.type === "MemberExpression") { const nm = n.computed ? (n.property.type === "Literal" ? n.property.value : null) : n.property.name; if (nm in residual) residual[nm]++; }
  });
  const sites = found.map((s) => ({ start: s.start - HEAD.length, end: s.end - HEAD.length, sha256: s.sha256, read: s.read }));
  return { parse: true, sites, off, residual };
}

const rl = createInterface({ input: process.stdin });
for await (const line of rl) { if (!line.trim()) continue; const { key, script } = JSON.parse(line); process.stdout.write(JSON.stringify({ key, ...unedit(script) }) + "\n"); }
