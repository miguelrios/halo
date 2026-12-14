// The GATE edit, v2 (BT-GATE, after Astra 1000a hole 3; v1 is lane-pf 83fa00f). Deterministic, AST-based, reads only the
// script. Every read of `<R>.answers.<q>.choice`, where R is bound to ONE `models.classify(...)` call and q is a choice
// question of THAT call whose criteria name "unclear", becomes `(<base>.confidence < __GATE_T__ ? "unclear" : <read>)`,
// base the read's object as the AST spans it (never a regex on the text).
//
// Binding is lexical without a scope analyser: every name that carries a classify result (R), its answers (A) or one
// question (Q) must be declared exactly once in the whole script and never assigned, so each reference resolves to that
// one declaration. Such a name may only be used through a static member path (`R.answers.q.choice`, `A.q.confidence`)
// or to declare another such name; a bare use (passed, returned, spread, stringified) or a computed name escapes the gate
// and refuses the script. Eligibility is bound to use: each gated question needs a read whose value reaches a comparison
// with "unclear" (`=== "unclear"`, `!==`, or a switch with a case "unclear"), directly or through a once-declared,
// never-assigned name it initialises. An "unclear" comparison anywhere else does not count.
//   ACORN_DIR=<node_modules with acorn@8, acorn-walk@8> node gate_edit.mjs < scripts.jsonl
// stdin: JSON lines {key, script}; stdout: JSON lines {key, ...facts, refusals, edited}
const ACORN = process.env.ACORN_DIR;
if (!ACORN) throw new Error("set ACORN_DIR to a node_modules holding acorn@8 and acorn-walk@8");
const acorn = await import(`${ACORN}/acorn/dist/acorn.mjs`);
const walk = await import(`${ACORN}/acorn-walk/dist/walk.mjs`);
import { createInterface } from "node:readline";
const UNC = "unclear";
const HEAD = "(async () => {\n";
const TAIL = "\n})";
const EQ = ["===", "==", "!==", "!="];
// acorn-walk 8 calls back on binding identifiers too, typed "VariablePattern": those are declarations, not uses.
const parse = (text) => acorn.parse(text, { ecmaVersion: "latest", sourceType: "script", allowAwaitOutsideFunction: true });
function propName(p) { if (!p) return null; if (p.type === "Identifier") return p.name; if (p.type === "Literal") return String(p.value); return null; }
// a member's static name, or null for a computed non-literal property
function memberName(m) { return m.computed ? (m.property.type === "Literal" ? String(m.property.value) : null) : m.property.name; }
const isUnc = (x) => !!x && x.type === "Literal" && x.value === UNC;

function analyze(src) {
  const wrapped = HEAD + src + TAIL;
  let ast;
  try { ast = parse(wrapped); } catch (e) { return { parse: false, error: String(e.message), refusals: ["parse"], edited: null }; }
  const parent = new Map();
  walk.fullAncestor(ast, (n, _s, anc) => { if (anc.length > 1) parent.set(n, anc[anc.length - 2]); });
  // the node's parent, looking through `await <n>` and optional chains
  const up = (n) => {
    let p = parent.get(n);
    while (p && (p.type === "ChainExpression" || (p.type === "AwaitExpression" && p.argument === n))) { n = p; p = parent.get(n); }
    return [n, p];
  };
  const refusals = new Set();

  // every binding occurrence of a name, and every assignment to one
  const declared = new Map(); const assigned = new Set();
  const bindPattern = (p) => {
    if (!p) return;
    if (p.type === "Identifier") declared.set(p.name, (declared.get(p.name) || 0) + 1);
    else if (p.type === "ObjectPattern") for (const q of p.properties) bindPattern(q.type === "RestElement" ? q.argument : q.value);
    else if (p.type === "ArrayPattern") for (const q of p.elements) bindPattern(q);
    else if (p.type === "RestElement") bindPattern(p.argument);
    else if (p.type === "AssignmentPattern") bindPattern(p.left);
  };
  const assignTarget = (p) => {
    if (!p) return;
    if (p.type === "Identifier") assigned.add(p.name);
    else if (p.type === "ObjectPattern") for (const q of p.properties) assignTarget(q.type === "RestElement" ? q.argument : q.value);
    else if (p.type === "ArrayPattern") for (const q of p.elements) assignTarget(q);
    else if (p.type === "RestElement") assignTarget(p.argument);
    else if (p.type === "AssignmentPattern") assignTarget(p.left);
  };
  walk.full(ast, (n) => {
    if (n.type === "VariableDeclarator") bindPattern(n.id);
    if (/Function/.test(n.type)) { if (n.id) bindPattern(n.id); for (const p of n.params) bindPattern(p); }
    if (n.type === "ClassDeclaration" && n.id) bindPattern(n.id);
    if (n.type === "CatchClause" && n.param) bindPattern(n.param);
    if (n.type === "AssignmentExpression") assignTarget(n.left);
    if (n.type === "UpdateExpression") assignTarget(n.argument);
    if ((n.type === "ForInStatement" || n.type === "ForOfStatement") && n.left.type !== "VariableDeclaration") assignTarget(n.left);
  });
  const once = (name) => declared.get(name) === 1 && !assigned.has(name);

  // the classify calls and their own questions
  const calls = [];
  walk.full(ast, (n) => {
    if (n.type === "CallExpression" && n.callee.type === "MemberExpression" && memberName(n.callee) === "classify"
        && n.callee.object.type === "Identifier" && n.callee.object.name === "models") {
      const ctx = n.arguments[1];
      const qprop = ctx && ctx.type === "ObjectExpression" ? ctx.properties.find((p) => p.type === "Property" && propName(p.key) === "questions") : null;
      const qs = {}; let opaque = !(qprop && qprop.value.type === "ObjectExpression");
      if (!opaque) for (const q of qprop.value.properties) {
        const id = q.type === "Property" && !q.computed ? propName(q.key) : null;
        if (!id || q.value.type !== "ObjectExpression") { opaque = true; continue; }
        const type = q.value.properties.find((p) => p.type === "Property" && propName(p.key) === "type");
        const crit = q.value.properties.find((p) => p.type === "Property" && propName(p.key) === "criteria");
        const opts = crit && crit.value.type === "ObjectExpression" ? crit.value.properties.map((p) => (p.type === "Property" ? propName(p.key) : null)) : null;
        qs[id] = { type: type && type.value.type === "Literal" ? type.value.value : null, options: opts };
      }
      const unclear = Object.entries(qs).filter(([, q]) => q.type === "choice" && q.options && q.options.includes(UNC)).map(([id]) => id);
      calls.push({ node: n, questions: qs, opaque, unclear: new Set(unclear) });
    }
  });
  const gatedCalls = calls.filter((c) => c.unclear.size);
  if (!gatedCalls.length) refusals.add("no_unclear_question");
  if (calls.some((c) => c.opaque)) refusals.add("opaque_questions");

  // names bound to a call's result (kind "result"), its answers ("answers") or one question ("question", q)
  const alias = new Map();
  const bindName = (id, info) => {
    if (!once(id.name)) refusals.add("ambiguous_binding");
    alias.set(id.name, info);
  };
  // the static path from an expression down to its root (an identifier or a call), or null on a computed name
  const chain = (n) => {
    const path = [];
    for (;;) {
      if (n.type === "ChainExpression") n = n.expression;
      else if (n.type === "AwaitExpression") n = n.argument;
      else if (n.type === "MemberExpression") { const nm = memberName(n); if (nm === null) return null; path.unshift(nm); n = n.object; }
      else return { root: n, path };
    }
  };
  const step = (info, nm) => {
    if (info.kind === "result") return nm === "answers" ? { call: info.call, kind: "answers" } : { ...info, kind: "field", field: nm };
    if (info.kind === "answers") return { call: info.call, kind: "question", q: nm };
    return { ...info, kind: "field", field: nm };
  };
  const denote = (expr) => {
    const c = chain(expr);
    if (!c) return null;
    let info = null;
    if (c.root.type === "CallExpression") { const call = calls.find((x) => x.node === c.root); if (call) info = { call, kind: "result" }; }
    else if (c.root.type === "Identifier" && alias.has(c.root.name)) info = alias.get(c.root.name);
    for (const nm of c.path) if (info) info = step(info, nm);
    return info;
  };
  const destructure = (pattern, info) => {
    if (pattern.type === "Identifier") { bindName(pattern, info); return; }
    if (pattern.type !== "ObjectPattern") { refusals.add("receiver_escapes"); return; }
    for (const p of pattern.properties) {
      if (p.type === "RestElement") { refusals.add("receiver_escapes"); continue; }
      const nm = p.computed ? (p.key.type === "Literal" ? String(p.key.value) : null) : propName(p.key);
      if (nm === null) { refusals.add("dynamic_question"); continue; }
      const val = p.value.type === "AssignmentPattern" ? p.value.left : p.value;
      const next = step(info, nm);
      if (next.kind === "field") {
        if (info.kind === "question" && nm === "choice" && info.call.unclear.has(info.q)) refusals.add("destructured_choice");
        continue;
      }
      destructure(val, next);
    }
  };
  // declarations to a fixpoint (a name can carry a result only once its source does)
  const done = new Set();
  for (let changed = true; changed;) {
    changed = false;
    walk.full(ast, (n) => {
      if (n.type !== "VariableDeclarator" || !n.init || done.has(n)) return;
      const info = denote(n.init);
      if (!info || info.kind === "field") return;
      done.add(n); changed = true;
      destructure(n.id, info);
    });
  }

  // every use of a carrier name, and of a gated call's value
  const sites = []; let confidenceReads = 0;
  const declares = (top) => { const [n, p] = up(top); return !!p && p.type === "VariableDeclarator" && p.init === n && done.has(p); };
  const useOf = (start, info) => {
    let n = start; let cur = info;
    for (;;) {
      const [m, p] = up(n);
      if (!(p && p.type === "MemberExpression" && p.object === m)) { n = m; break; }
      const nm = memberName(p);
      if (nm === null) { if (cur.kind !== "result" || cur.call.unclear.size) refusals.add("dynamic_question"); return; }
      if (cur.kind === "question" && nm === "choice" && cur.call.unclear.has(cur.q)) {
        const [top, tp] = up(p);
        if (tp && ((tp.type === "AssignmentExpression" && tp.left === top) || tp.type === "UpdateExpression"
            || (tp.type === "UnaryExpression" && tp.operator === "delete"))) refusals.add("writes_choice");
        else sites.push({ node: p, call: cur.call, q: cur.q });
        return;
      }
      if (cur.kind === "question" && nm === "confidence") confidenceReads++;
      cur = step(cur, nm);
      if (cur.kind === "field") return;
      n = p;
    }
    if (declares(n)) return;
    if (cur.kind === "question" && !cur.call.unclear.has(cur.q)) return; // a question the gate never touches
    if (!cur.call.unclear.size) return;
    refusals.add("receiver_escapes");
  };
  walk.full(ast, (n, _s, type) => { if (n.type === "Identifier" && type !== "VariablePattern" && alias.has(n.name)) useOf(n, alias.get(n.name)); });
  for (const c of gatedCalls) {
    const [m, p] = up(c.node);
    if (p && p.type === "VariableDeclarator" && p.init === m) continue; // a carrier, or refused above
    if (p && p.type === "MemberExpression" && p.object === m) {
      const before = sites.length;
      useOf(c.node, { call: c, kind: "result" });
      if (sites.length > before) { sites.length = before; refusals.add("inline_classify_read"); }
      continue;
    }
    refusals.add("unbound_classify");
  }
  // any write to a .choice member, carrier or not
  walk.full(ast, (n) => {
    if (n.type === "AssignmentExpression" && n.left.type === "MemberExpression" && memberName(n.left) === "choice") refusals.add("writes_choice");
  });

  // does a read's value reach an "unclear" comparison?
  const routedUse = (expr) => {
    const [m, p] = up(expr);
    if (p && p.type === "BinaryExpression" && EQ.includes(p.operator) && (p.left === m ? isUnc(p.right) : isUnc(p.left))) return true;
    if (p && p.type === "SwitchStatement" && p.discriminant === m && p.cases.some((k) => isUnc(k.test))) return true;
    return false;
  };
  const refsOf = (name) => { const out = []; walk.full(ast, (n, _s, type) => { if (n.type === "Identifier" && type !== "VariablePattern" && n.name === name) out.push(n); }); return out; };
  for (const s of sites) {
    if (routedUse(s.node)) { s.routed = "direct"; continue; }
    const [m, p] = up(s.node);
    if (p && p.type === "VariableDeclarator" && p.init === m && p.id.type === "Identifier" && once(p.id.name)
        && refsOf(p.id.name).some(routedUse)) s.routed = "const";
  }
  const gatedQs = new Map();
  for (const s of sites) {
    const k = `${calls.indexOf(s.call)}#${s.q}`;
    const g = gatedQs.get(k) || { routed: 0, sites: 0 };
    g.sites++; if (s.routed) g.routed++;
    gatedQs.set(k, g);
  }
  if (gatedCalls.length && !sites.length) refusals.add("no_site");
  if ([...gatedQs.values()].some((g) => !g.routed)) refusals.add("no_unclear_comparison");

  let edited = null;
  if (!refusals.size) {
    let out = wrapped;
    for (const s of [...sites].sort((a, b) => b.node.start - a.node.start)) {
      const base = wrapped.slice(s.node.object.start, s.node.object.end);
      const read = wrapped.slice(s.node.start, s.node.end);
      out = out.slice(0, s.node.start) + `(${base}.confidence < __GATE_T__ ? "${UNC}" : ${read})` + out.slice(s.node.end);
    }
    edited = out.slice(HEAD.length, out.length - TAIL.length);
    try { parse(HEAD + edited + TAIL); } catch (e) { edited = null; refusals.add("edited_unparsable"); }
  }
  return { parse: true, classify_calls: calls.length, questions: calls.map((c) => c.questions),
           gated_questions: Object.fromEntries(gatedQs), sites: sites.length,
           routed: { direct: sites.filter((s) => s.routed === "direct").length, const: sites.filter((s) => s.routed === "const").length },
           reads_confidence: confidenceReads, refusals: [...refusals].sort(), edited };
}
const rl = createInterface({ input: process.stdin });
for await (const line of rl) { if (!line.trim()) continue; const { key, script } = JSON.parse(line); process.stdout.write(JSON.stringify({ key, ...analyze(script) }) + "\n"); }
