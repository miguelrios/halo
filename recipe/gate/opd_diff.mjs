// STEP-OPD's minimal-diff facts (review 1815a H3): the parent draft and the teacher's edit parsed with acorn, comments
// and formatting gone. Per script:
//   tokens: the pre-order AST as type[:name|value|operator] strings (the semantic nodes the ratio counts);
//   elements: the script flattened into statement-level elements in source order. A compound statement gives a header
//     element ("if", "loop", "try", "switch", "block", "function") and an "end" element around its body; an if's else
//     gives an "else" element. Each element: text (its own normalized tokens; a header holds only its test or head),
//     kind, decision (a statement that calls models.*, reads .answers/.choice/.confidence, or uses a decision name;
//     an if whose test does), in_decision_if (the nearest enclosing if, or the if itself for its markers, is a
//     decision if);
//   tools: the tools.<name> members called; literals: every string and number literal ({t, v, in_models}); names:
//     every identifier and non-computed property name; tables: the
//     normalized text of each object or array literal with >= 3 literal entries, outside a models.* call, that is not
//     itself a call's argument or a return's value (those are outputs and writes).
// Decision names: declared (const/let/var) from an expression that is a models.* call or reads .answers, .choice or
// .confidence, or from another decision name (to a fixed point).
//   ACORN_DIR=<node_modules with acorn@8, acorn-walk@8> node opd_diff.mjs < jobs.jsonl
// stdin: JSON lines {key, script}; stdout: JSON lines {key, parse, error?, tokens, elements, tools, literals, tables, names}
const ACORN = process.env.ACORN_DIR;
if (!ACORN) throw new Error("set ACORN_DIR to a node_modules holding acorn@8 and acorn-walk@8");
const acorn = await import(`${ACORN}/acorn/dist/acorn.mjs`);
const walk = await import(`${ACORN}/acorn-walk/dist/walk.mjs`);
import { createInterface } from "node:readline";
const HEAD = "(async () => {\n";
const TAIL = "\n})";
const DECISION_MEMBERS = new Set(["answers", "choice", "confidence"]);
const parse = (text) => acorn.parse(text, { ecmaVersion: "latest", sourceType: "script", allowAwaitOutsideFunction: true });
const memberName = (m) => (m.computed ? (m.property.type === "Literal" ? String(m.property.value) : null) : m.property.name);

function tokensOf(node) {
  const out = [];
  walk.full(node, (n) => {
    let t = n.type;
    if (n.type === "Identifier") t += ":" + n.name;
    else if (n.type === "Literal") t += ":" + (n.regex ? `/${n.regex.pattern}/${n.regex.flags}` : JSON.stringify(n.value));
    else if (n.operator) t += ":" + n.operator;
    else if (n.type === "TemplateElement") t += ":" + JSON.stringify(n.value.cooked);
    else if (n.type === "VariableDeclaration") t += ":" + n.kind;
    out.push(t);
  });
  return out;
}

function isModelsCall(n) {
  return n.type === "CallExpression" && n.callee.type === "MemberExpression" && n.callee.object.type === "Identifier" && n.callee.object.name === "models";
}

function mentions(node, names) {
  let hit = false;
  walk.full(node, (n) => {
    if (isModelsCall(n)) hit = true;
    else if (n.type === "MemberExpression" && DECISION_MEMBERS.has(memberName(n))) hit = true;
    else if (n.type === "Identifier" && names.has(n.name)) hit = true;
  });
  return hit;
}

function decisionNames(ast) {
  const names = new Set();
  const decls = [];
  walk.full(ast, (n) => { if (n.type === "VariableDeclarator" && n.init) decls.push(n); });
  for (let changed = true; changed;) {
    changed = false;
    for (const d of decls) {
      if (!mentions(d.init, names)) continue;
      walk.full(d.id, (n) => { if (n.type === "Identifier" && !names.has(n.name)) { names.add(n.name); changed = true; } });
    }
  }
  return names;
}

function flatten(body, names, inDecisionIf, out) {
  for (const s of body) element(s, names, inDecisionIf, out);
}

function element(s, names, inIf, out) {
  const push = (kind, node, decision, extra = {}) => out.push({ text: node ? tokensOf(node).join(" ") : kind, kind, decision, in_decision_if: inIf, ...extra });
  const blockBody = (b) => (b.type === "BlockStatement" ? b.body : [b]);
  switch (s.type) {
    case "IfStatement": {
      const dec = mentions(s.test, names);
      out.push({ text: "if " + tokensOf(s.test).join(" "), kind: "if", decision: dec, in_decision_if: dec });
      flatten(blockBody(s.consequent), names, dec, out);
      if (s.alternate) {
        out.push({ text: "else", kind: "else", decision: dec, in_decision_if: dec });
        if (s.alternate.type === "IfStatement") element(s.alternate, names, dec, out);
        else flatten(blockBody(s.alternate), names, dec, out);
      }
      out.push({ text: "end", kind: "end", decision: dec, in_decision_if: dec });
      return;
    }
    case "ForStatement": case "ForOfStatement": case "ForInStatement": case "WhileStatement": case "DoWhileStatement": {
      const head = s.type === "ForStatement" ? [s.init, s.test, s.update].filter(Boolean) : s.type.startsWith("For") ? [s.left, s.right] : [s.test];
      out.push({ text: "loop " + s.type + " " + head.map((h) => tokensOf(h).join(" ")).join(" ; "), kind: "loop", decision: false, in_decision_if: inIf });
      flatten(blockBody(s.body), names, inIf, out);
      out.push({ text: "end", kind: "end", decision: false, in_decision_if: inIf });
      return;
    }
    case "TryStatement": {
      out.push({ text: "try", kind: "try", decision: false, in_decision_if: inIf });
      flatten(s.block.body, names, inIf, out);
      if (s.handler) { out.push({ text: "catch " + (s.handler.param ? tokensOf(s.handler.param).join(" ") : ""), kind: "try", decision: false, in_decision_if: inIf }); flatten(s.handler.body.body, names, inIf, out); }
      if (s.finalizer) { out.push({ text: "finally", kind: "try", decision: false, in_decision_if: inIf }); flatten(s.finalizer.body, names, inIf, out); }
      out.push({ text: "end", kind: "end", decision: false, in_decision_if: inIf });
      return;
    }
    case "BlockStatement":
      out.push({ text: "block", kind: "block", decision: false, in_decision_if: inIf });
      flatten(s.body, names, inIf, out);
      out.push({ text: "end", kind: "end", decision: false, in_decision_if: inIf });
      return;
    default:
      push("stmt", s, mentions(s, names));
  }
}

function facts(src) {
  let ast;
  try { ast = parse(HEAD + src + TAIL); } catch (e) { return { parse: false, error: String(e.message) }; }
  const fn = ast.body[0].expression;
  const body = fn.body.body;
  const names = decisionNames(fn.body);
  const elements = [];
  flatten(body, names, false, elements);
  const tools = new Set(), literals = [], tables = [], idNames = new Set();
  const inModels = new Set();
  walk.full(fn.body, (n) => { if (isModelsCall(n)) walk.full(n, (m) => inModels.add(m)); });
  const direct = new Set();  // a call's argument or a return's value: an output or a write, not a lookup table
  walk.full(fn.body, (n) => {
    if (n.type === "CallExpression") n.arguments.forEach((x) => direct.add(x));
    if (n.type === "ReturnStatement" && n.argument) direct.add(n.argument);
  });
  walk.full(fn.body, (n) => {
    if (n.type === "MemberExpression" && n.object.type === "Identifier" && n.object.name === "tools") tools.add(memberName(n));
    if (n.type === "Literal" && (typeof n.value === "string" || typeof n.value === "number")) literals.push({ t: typeof n.value, v: n.value, in_models: inModels.has(n) });
    if (n.type === "TemplateElement" && n.value.cooked) literals.push({ t: "string", v: n.value.cooked, in_models: inModels.has(n) });
    if (n.type === "Identifier") idNames.add(n.name);
    // acorn-walk skips non-computed keys and member names; they are names of the draft too
    if ((n.type === "Property" || n.type === "PropertyDefinition" || n.type === "MethodDefinition") && !n.computed && n.key) idNames.add(n.key.type === "Identifier" ? n.key.name : String(n.key.value));
    if (n.type === "MemberExpression" && !n.computed) idNames.add(n.property.name);
    if (!inModels.has(n) && !direct.has(n)) {
      const entries = n.type === "ObjectExpression" ? n.properties.map((p) => p.value) : n.type === "ArrayExpression" ? n.elements : null;
      if (entries && entries.filter((e) => e && e.type === "Literal").length >= 3) tables.push(tokensOf(n).join(" "));
    }
  });
  return { parse: true, tokens: tokensOf(fn.body), elements, tools: [...tools].sort(), literals, tables, names: [...idNames].sort() };
}

const rl = createInterface({ input: process.stdin });
for await (const line of rl) { if (!line.trim()) continue; const { key, script } = JSON.parse(line); process.stdout.write(JSON.stringify({ key, ...facts(script) }) + "\n"); }
