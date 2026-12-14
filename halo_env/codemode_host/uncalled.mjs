// The uncalled-function check (FS-1, lead R16 READ, 12-02): what a workflow-mode script's top-level code does, and
// wraprate.mjs's class, in one answer. halo_env.uncalled decides from it whether a script declares a top-level function,
// never calls it, and does nothing else; the --diag_uncalled compile diagnostic and results/fs1 both read this file.
//
// stdin: JSON lines {id, source}; stdout: one line per input, {id, class, detail, parsed, effects, declared}.
// - class, detail: wraprate.mjs's classify(source), unchanged.
// - effects: what the top-level code (every top-level statement except a named `function` declaration) holds:
//   "await": an `await` anywhere in it; "call:tools.<name>" / "call:models.<name>": a tool or model call anywhere in
//   it (wraprate.mjs's effect objects); "return": a `return <value>` at the top level (not inside a function).
//   Function expressions and arrows written in the top-level code count as part of it (they are callbacks it runs).
// - declared: {name: {line, column}} of each top-level named function declaration (column 1-based).
// The parse is wraprate.mjs's: acorn with the bridge compiler's options, copied here and pinned by a test.
import { createInterface } from "node:readline";
import * as acorn from "acorn";
import { classify } from "./wraprate.mjs";

export const OPTIONS = { ecmaVersion: 2022, sourceType: "script", locations: true, allowAwaitOutsideFunction: true, allowReturnOutsideFunction: true };
const EFFECT_OBJECTS = new Set(["tools", "models"]);
const FUNCTIONS = new Set(["FunctionDeclaration", "FunctionExpression", "ArrowFunctionExpression"]);

function children(node) {
	const out = [];
	for (const value of Object.values(node)) {
		if (Array.isArray(value)) for (const v of value) { if (v && typeof v.type === "string") out.push(v); }
		else if (value && typeof value.type === "string") out.push(value);
	}
	return out;
}

function walk(node, inFunction, found) {
	if (node.type === "AwaitExpression") found.add("await");
	if (node.type === "ReturnStatement" && node.argument && !inFunction) found.add("return");
	if (node.type === "CallExpression" && node.callee.type === "MemberExpression" && !node.callee.computed
		&& node.callee.object.type === "Identifier" && EFFECT_OBJECTS.has(node.callee.object.name))
		found.add(`call:${node.callee.object.name}.${node.callee.property.name}`);
	const nested = inFunction || FUNCTIONS.has(node.type);
	for (const child of children(node)) walk(child, nested, found);
	return found;
}

export function topLevel(source) {
	let program;
	try {
		program = acorn.parse(source, OPTIONS);
	} catch {
		return { parsed: false, effects: [], declared: {} };
	}
	const found = new Set();
	const declared = {};
	for (const stmt of program.body) {
		if (stmt.type === "FunctionDeclaration" && stmt.id) {
			if (!(stmt.id.name in declared)) declared[stmt.id.name] = { line: stmt.loc.start.line, column: stmt.loc.start.column + 1 };
			continue;
		}
		walk(stmt, false, found);
	}
	return { parsed: true, effects: [...found].sort(), declared };
}

export function inspect(source) {
	return { ...classify(source), ...topLevel(source) };
}

if (import.meta.url === `file://${process.argv[1]}`) {
	const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
	for await (const line of rl) {
		if (!line.trim()) continue;
		const { id, source } = JSON.parse(line);
		process.stdout.write(`${JSON.stringify({ id, ...inspect(source) })}\n`);
	}
}
