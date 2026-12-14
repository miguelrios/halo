// WRAPRATE: how a workflow-mode script is wrapped in a function, read from its syntax tree (acorn, with the options
// the bridge's compiler parses with). Report only: it decides nothing about a run.
//
// stdin: JSON lines {id, source}; stdout: one line per input, {id, class, detail}.
//
// class, first match wins:
// - "anonymous_unparsable": the script does not parse, and the parse stops at the "(" right after a `function`
//   keyword: an `async function () { ... }` with no name, which is a syntax error as a statement.
// - "async_closure_rejected": it parses, and a top-level statement (an expression statement, a `return`, or a
//   variable's initial value) is an async function expression or arrow, called or not, awaited or not:
//   `(async () => { ... })()`, `async () => { ... }`. The compiler takes an async function only as the callback of
//   `Promise.all(items.map(...))`, so it rejects these.
// - "named_uncalled": it parses, and a top-level `function` declaration with a name is never called, and its body
//   holds an effect (a `tools.<name>(...)` or `models.<name>(...)` call). "Called" means reached from the top-level
//   code: referenced there (a call, or a bare reference such as `items.map(run)`), including from inside a function
//   expression or arrow written in the top-level code, or from the body of another function that is called. So a
//   function called only from inside an uncalled one is uncalled. The script runs, and the work in the function
//   never happens.
// - "other": a wrapper none of the above names, or no script: detail "unparsable" (a parse error elsewhere),
//   "sync_closure" (a top-level non-async function expression or arrow), "const_function_uncalled" (a function
//   bound with const/let/var, holding an effect, never called).
// - "none": none of these. A named function that is called is "none".
//
// detail on "none" or "named_uncalled" may note "uncalled_without_effect: <names>": named functions never called
// that hold no effect (helpers left unused), which the class does not count.
import { createInterface } from "node:readline";
import * as acorn from "acorn";

// The options of the bridge's compiler (agentrun-host.mjs, the parse in the compiler's scan step).
const OPTIONS = { ecmaVersion: 2022, sourceType: "script", locations: true, allowAwaitOutsideFunction: true, allowReturnOutsideFunction: true };
const FUNCTIONS = new Set(["FunctionDeclaration", "FunctionExpression", "ArrowFunctionExpression"]);
const EFFECT_OBJECTS = new Set(["tools", "models"]);

function children(node) {
	const out = [];
	for (const key of Object.keys(node)) {
		if (key === "type" || key === "loc" || key === "start" || key === "end") continue;
		const value = node[key];
		if (Array.isArray(value)) for (const v of value) { if (v && typeof v.type === "string") out.push([key, v]); }
		else if (value && typeof value.type === "string") out.push([key, value]);
	}
	return out;
}

/** Names referenced in `node`, not descending into function declarations (they are reached only by being called). */
function references(node, out = new Set()) {
	if (node.type === "Identifier") { out.add(node.name); return out; }
	for (const [key, child] of children(node)) {
		if (child.type === "FunctionDeclaration") continue;
		if (key === "property" && node.type === "MemberExpression" && !node.computed) continue;
		if (key === "key" && (node.type === "Property" || node.type === "PropertyDefinition" || node.type === "MethodDefinition") && !node.computed) continue;
		if (key === "label") continue;
		if (key === "id" && (node.type === "VariableDeclarator" || node.type === "FunctionExpression")) continue;
		references(child, out);
	}
	return out;
}

function hasEffect(node) {
	if (node.type === "CallExpression" && node.callee.type === "MemberExpression" && !node.callee.computed
		&& node.callee.object.type === "Identifier" && EFFECT_OBJECTS.has(node.callee.object.name)) return true;
	return children(node).some(([, child]) => hasEffect(child));
}

/** The function a top-level expression amounts to: through `await` and a call, `await (async () => {})()`. */
function closureOf(expr) {
	let e = expr;
	while (e && (e.type === "AwaitExpression" || e.type === "CallExpression" || e.type === "ChainExpression")) {
		e = e.type === "AwaitExpression" ? e.argument : e.type === "ChainExpression" ? e.expression : e.callee;
	}
	return e && (e.type === "FunctionExpression" || e.type === "ArrowFunctionExpression") ? e : null;
}

function unparsable(source, error) {
	const tokens = [];
	try {
		for (const token of acorn.tokenizer(source, OPTIONS)) {
			tokens.push(token);
			if (token.start > error.pos) break;
		}
	} catch { /* a lexer error: the tokens before it are enough */ }
	const at = tokens.findIndex((t) => t.start === error.pos);
	const where = `${error.loc?.line}:${(error.loc?.column ?? 0) + 1}`;
	if (at > 0 && tokens[at].type.label === "(" && tokens[at - 1].type.keyword === "function")
		return { class: "anonymous_unparsable", detail: `parse stops at ${where}, the "(" after \`function\`` };
	return { class: "other", detail: `unparsable at ${where}: ${String(error.message).replace(/ \(\d+:\d+\)$/, "")}` };
}

export function classify(source) {
	let program;
	try {
		program = acorn.parse(source, OPTIONS);
	} catch (error) {
		return unparsable(source, error);
	}
	const declared = new Map(); // name -> FunctionDeclaration at the top level
	const nested = new Map(); // name -> FunctionDeclaration anywhere else (followed when called, never a candidate)
	(function collect(node, depth) {
		for (const [, child] of children(node)) {
			if (child.type === "FunctionDeclaration" && child.id && depth > 0 && !nested.has(child.id.name)) nested.set(child.id.name, child);
			collect(child, depth + 1);
		}
	})(program, 0);
	const bound = new Map(); // name -> function expression bound by a variable
	const closures = [];
	for (const stmt of program.body) {
		if (stmt.type === "FunctionDeclaration" && stmt.id) declared.set(stmt.id.name, stmt);
		const exprs = stmt.type === "ExpressionStatement" ? [stmt.expression] : stmt.type === "ReturnStatement" && stmt.argument ? [stmt.argument]
			: stmt.type === "VariableDeclaration" ? stmt.declarations.map((d) => d.init).filter(Boolean) : [];
		for (const expr of exprs) {
			const fn = closureOf(expr);
			if (!fn) continue;
			const isBinding = stmt.type === "VariableDeclaration" && fn === expr;
			if (isBinding) {
				const d = stmt.declarations.find((x) => x.init === expr);
				if (d.id.type === "Identifier") bound.set(d.id.name, fn);
				continue;
			}
			closures.push({ fn, line: stmt.loc.start.line });
		}
	}
	// Reached from the top-level code: everything except function declarations and functions bound by a variable.
	const top = { type: "Program", body: program.body.map((s) => {
		if (s.type === "FunctionDeclaration") return null;
		if (s.type === "VariableDeclaration") {
			const kept = s.declarations.filter((d) => !(d.id.type === "Identifier" && bound.get(d.id.name) === d.init));
			return kept.length ? { ...s, declarations: kept } : null;
		}
		return s;
	}).filter(Boolean) };
	const called = new Set();
	const queue = [...references(top)];
	while (queue.length) {
		const name = queue.pop();
		if (called.has(name)) continue;
		called.add(name);
		const fn = declared.get(name) ?? bound.get(name) ?? nested.get(name);
		if (fn) queue.push(...references(fn.body));
	}
	const uncalled = [...declared.keys()].filter((n) => !called.has(n));
	const wrappers = uncalled.filter((n) => hasEffect(declared.get(n).body));
	const idle = uncalled.filter((n) => !wrappers.includes(n));
	const note = idle.length ? `; uncalled_without_effect: ${idle.join(", ")}` : "";
	const asyncClosure = closures.find((c) => c.fn.async);
	if (asyncClosure) return { class: "async_closure_rejected", detail: `line ${asyncClosure.line}` };
	if (wrappers.length) return { class: "named_uncalled", detail: `${wrappers.join(", ")}${note}` };
	if (closures.length) return { class: "other", detail: `sync_closure at line ${closures[0].line}` };
	const boundIdle = [...bound.keys()].filter((n) => !called.has(n) && hasEffect(bound.get(n).body));
	if (boundIdle.length) return { class: "other", detail: `const_function_uncalled: ${boundIdle.join(", ")}` };
	return { class: "none", detail: note.slice(2) };
}

if (import.meta.url === `file://${process.argv[1]}`) {
	const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
	for await (const line of rl) {
		if (!line.trim()) continue;
		const { id, source } = JSON.parse(line);
		process.stdout.write(`${JSON.stringify({ id, ...classify(source) })}\n`);
	}
}
