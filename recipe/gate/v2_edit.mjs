// GATE-PAIRS-v2's two AST edits on a support.route_ticket script (recipe/gate_pairs_v2.py). Deterministic, reads only
// the script, on the pinned acorn 8.19.0 / acorn-walk 8.3.5 (recipe/gate/node_modules).
//
// op "label": the topic question is the ONE choice question (in an object literal with `type: "choice"`) whose
// criteria keys are the four teams plus exactly one other key X (the script's own "cannot tell" label). X becomes
// "unclear" so that GATE's pinned editor (gate_edit.mjs, which gates only an "unclear" label) can gate it: the
// criteria key, every string literal whose whole value is X, and every quoted 'X' or \"X\" inside another string
// literal. Nothing else changes. Refused: no or several topic questions, X already "unclear" (answered unchanged with
// renamed false), a literal "unclear" already elsewhere, a template literal holding X.
//
// op "bool": the over-escalating edit for the boolean subset. The bool question B is the ONE question with
// `type: "bool"`; R is the identifier of its read `R.answers.B.probability` (every such read must share one R). The
// edit inserts, before the top-level statement holding the first such read, the statement
//     if (R.answers.B.probability < 0.5) <the unclear branch's block>\n<indent>
// where the unclear branch is the ONE top-level `if` whose test compares to "unclear" (=== / ==) and whose block calls
// tools.escalate_ticket; its block is copied byte for byte. Output: the inserted text and its offset in the script,
// so the caller checks the inverse (removing it gives the input byte for byte).
//   ACORN_DIR=<node_modules> node v2_edit.mjs < jobs.jsonl      jobs {key, op, script}; out {key, ok, refused?, ...}
const ACORN = process.env.ACORN_DIR;
if (!ACORN) throw new Error("set ACORN_DIR");
const acorn = await import(`${ACORN}/acorn/dist/acorn.mjs`);
const walk = await import(`${ACORN}/acorn-walk/dist/walk.mjs`);
import { createInterface } from "node:readline";
const HEAD = "(async () => {\n";
const TAIL = "\n})";
const TEAMS = ["billing", "technical", "account_access", "sales"];
const UNC = "unclear";
const parse = (t) => acorn.parse(HEAD + t + TAIL, { ecmaVersion: "latest", sourceType: "script", allowAwaitOutsideFunction: true });
const off = (n) => n - HEAD.length;
const key = (p) => (p.key.type === "Identifier" && !p.computed ? p.key.name : p.key.type === "Literal" ? String(p.key.value) : null);
const prop = (obj, name) => obj.properties.find((p) => p.type === "Property" && key(p) === name);
const strOf = (n) => (n && n.type === "Literal" && typeof n.value === "string" ? n.value : null);

function questions(ast) {
  // every object literal that looks like a question: {type: "...", criteria: {...}}, with the key it sits under
  const out = [];
  walk.full(ast, (n) => {
    if (n.type !== "ObjectExpression") return;
    for (const p of n.properties) {
      if (p.type !== "Property" || p.value.type !== "ObjectExpression") continue;
      const t = prop(p.value, "type");
      const c = prop(p.value, "criteria");
      if (!t || !strOf(t.value)) continue;
      out.push({ name: key(p), type: strOf(t.value), node: p.value, criteria: c && c.value.type === "ObjectExpression" ? c.value : null });
    }
  });
  return out;
}

function topicOf(qs) {
  const hits = qs.filter((q) => q.type === "choice" && q.criteria).map((q) => {
    const keys = q.criteria.properties.filter((p) => p.type === "Property").map(key);
    const extra = keys.filter((k) => !TEAMS.includes(k));
    return TEAMS.every((t) => keys.includes(t)) && extra.length === 1 ? { ...q, label: extra[0], keyNode: q.criteria.properties.find((p) => key(p) === extra[0]) } : null;
  }).filter(Boolean);
  return hits;
}

function label(script) {
  let ast;
  try { ast = parse(script); } catch (e) { return { ok: false, refused: "parse" }; }
  const hits = topicOf(questions(ast));
  if (hits.length !== 1) return { ok: false, refused: `topic_questions:${hits.length}` };
  const X = hits[0].label;
  if (X === UNC) return { ok: true, renamed: false, script, label: X };
  const edits = []; // [start, end, text] in script offsets
  let bad = null;
  walk.full(ast, (n) => {
    if (n.type === "Literal" && typeof n.value === "string") {
      if (n.value === UNC) bad = "unclear_elsewhere";
      const q = n.raw[0];
      if (n.value === X) edits.push([off(n.start), off(n.end), q + UNC + q]);
      else if (n.raw.includes(`'${X}'`) || n.raw.includes(`\\"${X}\\"`) || n.raw.includes(`"${X}"`)) {
        let raw = n.raw.slice(1, -1).split(`'${X}'`).join(`'${UNC}'`).split(`\\"${X}\\"`).join(`\\"${UNC}\\"`);
        if (q === "'") raw = raw.split(`"${X}"`).join(`"${UNC}"`);
        edits.push([off(n.start), off(n.end), q + raw + q]);
      }
    }
    if (n.type === "TemplateLiteral" && n.quasis.some((x) => x.value.raw.includes(X))) bad = bad || "template_literal";
  });
  if (bad) return { ok: false, refused: bad };
  const k = hits[0].keyNode.key;
  if (k.type === "Identifier") edits.push([off(k.start), off(k.end), UNC]);
  else if (!edits.some((e) => e[0] === off(k.start))) edits.push([off(k.start), off(k.end), k.raw[0] + UNC + k.raw[0]]);
  edits.sort((a, b) => b[0] - a[0]);
  let out = script;
  for (const [s, e, t] of edits) out = out.slice(0, s) + t + out.slice(e);
  try { parse(out); } catch (e) { return { ok: false, refused: "edited_unparsable" }; }
  return { ok: true, renamed: true, script: out, label: X, edits: edits.length };
}

function bool(script) {
  let ast;
  try { ast = parse(script); } catch (e) { return { ok: false, refused: "parse" }; }
  const bq = questions(ast).filter((q) => q.type === "bool");
  if (bq.length !== 1) return { ok: false, refused: `bool_questions:${bq.length}` };
  const B = bq[0].name;
  const body = ast.body[0].expression.body.body; // the async arrow's statements
  const reads = [];
  walk.full(ast, (n) => {
    if (n.type === "MemberExpression" && !n.computed && n.property.name === "probability" && n.object.type === "MemberExpression"
        && !n.object.computed && n.object.property.name === B && n.object.object.type === "MemberExpression"
        && !n.object.object.computed && n.object.object.property.name === "answers" && n.object.object.object.type === "Identifier") {
      reads.push(n);
    }
  });
  if (!reads.length) return { ok: false, refused: "no_probability_read" };
  const R = new Set(reads.map((n) => n.object.object.object.name));
  if (R.size !== 1) return { ok: false, refused: "several_receivers" };
  const first = reads.reduce((a, b) => (a.start < b.start ? a : b));
  const stmt = body.find((s) => s.start <= first.start && first.end <= s.end);
  if (!stmt) return { ok: false, refused: "read_not_in_a_statement" };
  const isUncTest = (t) => t && t.type === "BinaryExpression" && ["===", "=="].includes(t.operator)
    && ((strOf(t.right) === UNC) || (strOf(t.left) === UNC));
  const callsEscalate = (blk) => {
    let yes = false;
    walk.full(blk, (n) => {
      if (n.type === "CallExpression" && n.callee.type === "MemberExpression" && n.callee.object.type === "Identifier"
          && n.callee.object.name === "tools" && !n.callee.computed && n.callee.property.name === "escalate_ticket") yes = true;
    });
    return yes;
  };
  const branches = body.filter((s) => s.type === "IfStatement" && isUncTest(s.test) && s.consequent.type === "BlockStatement" && callsEscalate(s.consequent));
  if (branches.length !== 1) return { ok: false, refused: `unclear_branches:${branches.length}` };
  const src = HEAD + script + TAIL;
  const block = src.slice(branches[0].consequent.start, branches[0].consequent.end);
  const lineStart = src.lastIndexOf("\n", stmt.start - 1) + 1;
  const indent = src.slice(lineStart, stmt.start);
  if (indent.trim() !== "") return { ok: false, refused: "statement_not_at_line_start" };
  const r = [...R][0];
  const inserted = `if (${r}.answers.${B}.probability < 0.5) ${block}\n${indent}`;
  const at = off(stmt.start);
  const out = script.slice(0, at) + inserted + script.slice(at);
  try { parse(out); } catch (e) { return { ok: false, refused: "edited_unparsable" }; }
  return { ok: true, script: out, inserted, at, bool_question: B, receiver: r };
}

const rl = createInterface({ input: process.stdin });
for await (const line of rl) {
  if (!line.trim()) continue;
  const j = JSON.parse(line);
  const res = j.op === "label" ? label(j.script) : j.op === "bool" ? bool(j.script) : { ok: false, refused: `op:${j.op}` };
  process.stdout.write(JSON.stringify({ key: j.key, ...res }) + "\n");
}
