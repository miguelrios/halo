// The workflow-mode subset check (EXPLORATION.md Q2): an AST pass over a Pi codemode script that reports what
// WORKFLOW-MODE.md's compiler refuses, before any compiler exists. It approximates the contract; the compiler decides.
//
// stdin: JSON lines {id, source, tools: {<name>: {input, output}}}; stdout: one line per input,
// {id, parsed, error?, findings: [{rule, kind, line, col, message}]}.
//
// kind "contract": a compile error the contract lists. kind "unlowered": a construct with no lowering rule in the
// contract, so v0 cannot compile it either. kind "note": allowed, but worth counting. A script is accepted when it
// parses and has no contract or unlowered finding.
import { createInterface } from "node:readline";
import * as acorn from "acorn";

const BANNED = new Set(["Date", "fetch", "require", "eval", "Function", "setTimeout", "setInterval", "setImmediate",
	"clearTimeout", "clearInterval", "clearImmediate", "queueMicrotask", "XMLHttpRequest", "WebSocket", "process", "globalThis"]);
const PI_ONLY = new Set(["text", "image", "store", "load", "exit", "ALL_TOOLS", "searchTools", "describeTool", "describeNamespace"]);
const ARRAY_MEMBERS = new Set(["length", "map", "filter", "find", "findIndex", "findLast", "findLastIndex", "some", "every",
	"reduce", "reduceRight", "forEach", "includes", "indexOf", "lastIndexOf", "slice", "concat", "join", "sort", "toSorted",
	"flat", "flatMap", "at", "keys", "values", "entries", "push", "pop", "shift", "unshift", "splice", "reverse", "fill"]);

const FUNCTION_TYPES = new Set(["FunctionDeclaration", "FunctionExpression", "ArrowFunctionExpression"]);
const LOOP_TYPES = new Set(["ForStatement", "ForInStatement", "ForOfStatement", "WhileStatement", "DoWhileStatement"]);

/** Child nodes of an ESTree node, in source order. */
function children(node) {
	const out = [];
	for (const key of Object.keys(node)) {
		if (key === "type" || key === "loc" || key === "start" || key === "end") continue;
		const value = node[key];
		if (Array.isArray(value)) for (const v of value) { if (v && typeof v.type === "string") out.push(v); }
		else if (value && typeof value.type === "string") out.push(value);
	}
	return out.sort((a, b) => a.start - b.start);
}

function walk(node, visit, parents = []) {
	if (visit(node, parents) === false) return;
	parents.push(node);
	for (const child of children(node)) walk(child, visit, parents);
	parents.pop();
}

function memberName(node) {
	if (node.type !== "MemberExpression") return null;
	if (!node.computed && node.property.type === "Identifier") return node.property.name;
	if (node.computed && node.property.type === "Literal" && typeof node.property.value === "string") return node.property.value;
	return null;
}

/** "tool" for tools.X(...), "classify" for models.classify(...), else null. */
function effectKind(node) {
	if (node.type !== "CallExpression" || node.callee.type !== "MemberExpression") return null;
	const object = node.callee.object;
	if (object.type !== "Identifier") return null;
	if (object.name === "tools" && memberName(node.callee) !== null) return "tool";
	if (object.name === "models" && memberName(node.callee) === "classify") return "classify";
	return null;
}

function isPromiseCall(node, method) {
	return node?.type === "CallExpression" && node.callee.type === "MemberExpression" && node.callee.object.type === "Identifier" &&
		node.callee.object.name === "Promise" && (method === undefined || memberName(node.callee) === method);
}

/** Names a pattern binds. */
function patternNames(pattern, out = []) {
	if (!pattern) return out;
	switch (pattern.type) {
		case "Identifier": out.push(pattern.name); break;
		case "ObjectPattern": for (const p of pattern.properties) patternNames(p.type === "RestElement" ? p.argument : p.value, out); break;
		case "ArrayPattern": for (const e of pattern.elements) patternNames(e, out); break;
		case "RestElement": patternNames(pattern.argument, out); break;
		case "AssignmentPattern": patternNames(pattern.left, out); break;
	}
	return out;
}

// --- schemas -----------------------------------------------------------------------------------------------------

function schemaType(schema) {
	if (!schema || typeof schema !== "object") return null;
	if (typeof schema.type === "string") return schema.type;
	if (Array.isArray(schema.type)) return schema.type.find((t) => t !== "null") ?? null;
	if (schema.properties) return "object";
	if (schema.items) return "array";
	return null;
}

/** The schema of property `name` of `schema`: a schema, "missing" (a closed object without it), or null (unknown). */
function propertySchema(schema, name) {
	const type = schemaType(schema);
	if (type === "array") return ARRAY_MEMBERS.has(name) ? null : /^\d+$/.test(name) ? (schema.items ?? null) : "missing";
	if (type === "string") return null;
	if (type !== "object") return null;
	if (schema.properties && Object.hasOwn(schema.properties, name)) return schema.properties[name];
	if (schema.additionalProperties && typeof schema.additionalProperties === "object") return schema.additionalProperties;
	if (schema.additionalProperties === true || schema.patternProperties || !schema.properties) return null;
	return "missing";
}

// --- the check ---------------------------------------------------------------------------------------------------

function lint(source, tools) {
	const findings = [];
	const seen = new Set();
	const report = (rule, kind, node, message) => {
		const key = `${rule}:${node.start}`;
		if (seen.has(key)) return;
		seen.add(key);
		findings.push({ rule, kind, line: node.loc.start.line, col: node.loc.start.column + 1, message });
	};
	let ast;
	try {
		ast = acorn.parse(source, { ecmaVersion: "latest", sourceType: "script", allowReturnOutsideFunction: true,
			allowAwaitOutsideFunction: true, locations: true });
	} catch (error) {
		return { parsed: false, error: `${error.name}: ${error.message}`, findings };
	}

	// Top-level helpers, which the compiler inlines when they hold effects (non-recursive only).
	const helpers = new Map();
	for (const stmt of ast.body) {
		if (stmt.type === "FunctionDeclaration" && stmt.id) helpers.set(stmt.id.name, stmt);
		if (stmt.type === "VariableDeclaration") {
			for (const d of stmt.declarations) {
				if (d.id.type === "Identifier" && d.init && FUNCTION_TYPES.has(d.init.type)) helpers.set(d.id.name, d.init);
			}
		}
	}
	const calls = new Map();
	const direct = new Set();
	for (const [name, fn] of helpers) {
		const called = new Set();
		walk(fn.body, (n) => {
			if (effectKind(n)) direct.add(name);
			if (n.type === "CallExpression" && n.callee.type === "Identifier" && helpers.has(n.callee.name)) called.add(n.callee.name);
		});
		calls.set(name, called);
	}
	const effectful = new Set(direct);
	for (let changed = true; changed;) {
		changed = false;
		for (const [name, called] of calls) {
			if (!effectful.has(name) && [...called].some((c) => effectful.has(c))) { effectful.add(name); changed = true; }
		}
	}
	for (const name of effectful) {
		const stack = [...calls.get(name)];
		const reached = new Set();
		while (stack.length) {
			const next = stack.pop();
			if (reached.has(next)) continue;
			reached.add(next);
			stack.push(...(calls.get(next) ?? []));
		}
		if (reached.has(name)) report("recursion", "contract", helpers.get(name), `helper ${name} holds effects and calls itself; recursion is refused`);
	}
	const isEffectPoint = (n) => effectKind(n) !== null ||
		(n.type === "CallExpression" && n.callee.type === "Identifier" && effectful.has(n.callee.name));
	const containsEffect = (node) => {
		let found = false;
		walk(node, (n) => { if (found) return false; if (isEffectPoint(n)) { found = true; return false; } });
		return found;
	};

	// Variables assigned after the first effect point, for the closure rule.
	let firstEffect = Infinity;
	walk(ast, (n) => { if (isEffectPoint(n) && n.start < firstEffect) firstEffect = n.start; });
	const mutatedAfterEffect = new Set();
	walk(ast, (n) => {
		if (n.start <= firstEffect) return;
		if (n.type === "AssignmentExpression") patternNames(n.left).forEach((x) => mutatedAfterEffect.add(x));
		if (n.type === "UpdateExpression" && n.argument.type === "Identifier") mutatedAfterEffect.add(n.argument.name);
	});
	const declaredInside = (fn) => {
		const names = new Set(fn.params.flatMap((p) => patternNames(p)));
		walk(fn.body, (n) => {
			if (n.type === "VariableDeclarator") patternNames(n.id).forEach((x) => names.add(x));
			if (FUNCTION_TYPES.has(n.type) && n !== fn) { if (n.id) names.add(n.id.name); n.params.forEach((p) => patternNames(p).forEach((x) => names.add(x))); }
			if (n.type === "CatchClause" && n.param) patternNames(n.param).forEach((x) => names.add(x));
		});
		return names;
	};

	// Bindings of tool results to their result schemas, scoped by function and block.
	const scopes = [new Map()];
	const lookup = (name) => { for (let i = scopes.length - 1; i >= 0; i--) if (scopes[i].has(name)) return scopes[i].get(name); return undefined; };
	const outputOf = (call) => {
		if (call?.type === "AwaitExpression") call = call.argument;
		if (effectKind(call) === "tool") return tools[memberName(call.callee)]?.output ?? null;
		return null;
	};
	const bindPattern = (pattern, schema, node) => {
		if (!pattern) return;
		if (pattern.type === "Identifier") { scopes.at(-1).set(pattern.name, schema ?? null); return; }
		if (pattern.type === "AssignmentPattern") return bindPattern(pattern.left, schema, node);
		if (pattern.type === "ObjectPattern") {
			for (const p of pattern.properties) {
				if (p.type === "RestElement") { bindPattern(p.argument, null, node); continue; }
				const key = !p.computed && p.key.type === "Identifier" ? p.key.name : p.key.type === "Literal" ? String(p.key.value) : null;
				let sub = null;
				if (schema && key !== null) {
					sub = propertySchema(schema, key);
					if (sub === "missing") { report("unknown-result-property", "contract", p, `"${key}" is not in the declared result schema`); sub = null; }
				}
				bindPattern(p.value, sub, node);
			}
			return;
		}
		if (pattern.type === "ArrayPattern") {
			pattern.elements.forEach((e, i) => {
				const sub = Array.isArray(schema) ? schema[i] : schema && schemaType(schema) === "array" ? schema.items : null;
				bindPattern(e, sub ?? null, node);
			});
			return;
		}
		patternNames(pattern).forEach((x) => scopes.at(-1).set(x, null));
	};
	const initSchema = (init) => {
		const direct = outputOf(init);
		if (direct) return direct;
		const call = init?.type === "AwaitExpression" ? init.argument : null;
		if (isPromiseCall(call, "all") && call.arguments[0]?.type === "ArrayExpression") {
			return call.arguments[0].elements.map((e) => outputOf(e));
		}
		return schemaOfExpression(init);
	};
	const schemaOfExpression = (node) => {
		if (!node) return null;
		if (node.type === "Identifier") return lookup(node.name) ?? null;
		if (node.type === "MemberExpression") {
			const base = schemaOfExpression(node.object);
			if (!base || Array.isArray(base)) return null;
			const name = memberName(node);
			if (name === null) return schemaType(base) === "array" ? (base.items ?? null) : null;
			const sub = propertySchema(base, name);
			if (sub === "missing") {
				if (!node.optional) report("unknown-result-property", "contract", node.property, `"${name}" is not in the declared result schema`);
				return null;
			}
			return sub;
		}
		return null;
	};

	const visit = (node, parents) => {
		const parent = parents.at(-1);
		const inFunction = parents.some((p) => FUNCTION_TYPES.has(p.type));

		if (node.type === "ImportExpression") report("banned-global", "contract", node, "import() is refused");
		if (node.type === "Identifier" && parent && !isPropertyKey(node, parent) && !isDeclaration(node, parent)) {
			if (BANNED.has(node.name) && lookup(node.name) === undefined) report("banned-global", "contract", node, `${node.name} is refused`);
			const called = parent.type === "CallExpression" && parent.callee === node;
			if (PI_ONLY.has(node.name) && (called || node.name === "ALL_TOOLS") && lookup(node.name) === undefined && !helpers.has(node.name)) {
				report("pi-only-global", "unlowered", node, `${node.name} is a Pi codemode global with no workflow lowering`);
			}
		}
		if (node.type === "MemberExpression" && node.object.type === "Identifier" && node.object.name === "models" && memberName(node) !== "classify") {
			report("pi-only-global", "unlowered", node, `models.${memberName(node) ?? "[computed]"} has no workflow lowering`);
		}
		if (node.type === "MemberExpression" && node.object.type === "Identifier" && node.object.name === "console") {
			report("console", "note", node, "console output is dropped in workflow mode");
		}

		const kind = effectKind(node);
		if (kind === "tool") {
			const name = memberName(node.callee);
			const tool = tools[name];
			if (!tool) report("unknown-tool", "contract", node.callee, `tools.${name} is not a tool of this task`);
			else checkArgs(node, name, tool.input);
		}
		if (isEffectPoint(node)) {
			checkEffectPosition(node, parents);
			if (kind === "classify") checkClassifyContext(node);
		}

		// Loops.
		if (LOOP_TYPES.has(node.type) && containsEffect(node.type === "ForOfStatement" ? node.body : node)) {
			if (node.type === "WhileStatement" || node.type === "DoWhileStatement") report("effect-in-while", "contract", node, "a while or do loop holds an effect; loop over an array with for...of");
			else if (node.type === "ForOfStatement") checkEffectLoop(node);
			else report("effect-in-for", "unlowered", node, `${node.type === "ForInStatement" ? "for...in" : "a for(;;) loop"} holds an effect; loop over an array with for...of`);
		}
		if (node.type === "TryStatement" && containsEffect(node.block)) report("try-around-effect", "contract", node, "try/catch around an effect is refused; a tool error fails the run");
		if (node.type === "SwitchStatement" && node.cases.some((c) => c.consequent.some(containsEffect))) report("switch-with-effect", "unlowered", node, "a switch whose cases hold effects; use if/else");
		if (isPromiseCall(node) && !["all"].includes(memberName(node.callee)) && containsEffect(node)) report("promise-combinator", "unlowered", node, `Promise.${memberName(node.callee)} over effects; use Promise.all`);

		// Closures that read a variable mutated across an effect point.
		if (FUNCTION_TYPES.has(node.type) && parents.length > 0 && mutatedAfterEffect.size) {
			const own = declaredInside(node);
			walk(node.body, (n, ps) => {
				const p = ps.at(-1) ?? node;
				if (n.type === "Identifier" && mutatedAfterEffect.has(n.name) && !own.has(n.name) && !isPropertyKey(n, p) && !isDeclaration(n, p)) {
					report("closure-captures-mutated", "contract", n, `a function reads ${n.name}, which is reassigned after an effect`);
				}
			});
		}

		// Scopes and bindings.
		if (node.type === "VariableDeclarator") bindPattern(node.id, node.init ? initSchema(node.init) : null, node);
		if (node.type === "MemberExpression" && !(parent?.type === "MemberExpression" && parent.object === node)) schemaOfExpression(node);
		if (FUNCTION_TYPES.has(node.type) || node.type === "BlockStatement" || LOOP_TYPES.has(node.type)) {
			scopes.push(new Map());
			if (FUNCTION_TYPES.has(node.type)) node.params.forEach((p) => bindPattern(p, null, node));
			if (node.type === "ForOfStatement" && node.left.type === "VariableDeclaration") {
				const over = schemaOfExpression(node.right);
				const item = over && !Array.isArray(over) && schemaType(over) === "array" ? over.items : null;
				bindPattern(node.left.declarations[0].id, item ?? null, node);
			}
			parents.push(node);
			for (const child of children(node)) {
				if (node.type === "ForOfStatement" && child === node.left) continue;
				walk(child, visit, parents);
			}
			parents.pop();
			scopes.pop();
			return false;
		}
		if (node.type === "CatchClause" && node.param) {
			scopes.push(new Map());
			bindPattern(node.param, null, node);
			parents.push(node);
			walk(node.body, visit, parents);
			parents.pop();
			scopes.pop();
			return false;
		}
	};

	function checkArgs(call, name, input) {
		if (!input || typeof input !== "object" || !input.properties) return;
		const arg = call.arguments[0];
		const required = Array.isArray(input.required) ? input.required : [];
		if (!arg) {
			if (required.length) report("tool-args", "contract", call, `tools.${name} needs ${required.join(", ")}`);
			return;
		}
		if (arg.type !== "ObjectExpression" || arg.properties.some((p) => p.type === "SpreadElement")) return;
		const keys = arg.properties.map((p) => (!p.computed && p.key.type === "Identifier" ? p.key.name : p.key.type === "Literal" ? String(p.key.value) : null));
		for (const [i, key] of keys.entries()) {
			if (key !== null && !Object.hasOwn(input.properties, key) && input.additionalProperties !== true) {
				report("tool-args", "contract", arg.properties[i], `tools.${name} has no argument "${key}"`);
			}
		}
		if (keys.every((k) => k !== null)) {
			const missing = required.filter((r) => !keys.includes(r));
			if (missing.length) report("tool-args", "contract", arg, `tools.${name} needs ${missing.join(", ")}`);
		}
	}

	function checkClassifyContext(call) {
		const context = call.arguments[1];
		if (context && context.type !== "ObjectExpression") return;
		if (!context) report("classify-shape", "contract", call, "models.classify needs (model, { state, questions })");
	}

	/** Where an effect may stand: awaited, an element of an awaited Promise.all([...]), or returned from the callback of
	 * an awaited Promise.all(arr.map(...)); and never inside a ternary or a && / || / ?? operand. */
	function checkEffectPosition(node, parents) {
		let child = node;
		for (let i = parents.length - 1; i >= 0; i--) {
			const p = parents[i];
			if (p.type === "ConditionalExpression" && child !== p.test) { report("effect-in-conditional-expression", "contract", node, "an effect in a ternary operand; use an if statement"); break; }
			if (p.type === "ConditionalExpression" || (p.type === "LogicalExpression")) {
				if (p.type === "LogicalExpression" && child === p.right) { report("effect-in-conditional-expression", "contract", node, `an effect in a ${p.operator} operand; use an if statement`); break; }
			}
			if (FUNCTION_TYPES.has(p.type)) {
				const helper = [...helpers.values()].includes(p);
				if (!helper && !isPromiseAllMapCallback(p, parents.slice(0, i))) {
					report("effect-in-callback", "unlowered", node, "an effect inside a callback; only Promise.all(arr.map(async (x) => ...)) and top-level helpers are lowered");
				}
				break;
			}
			child = p;
		}
		const parent = parents.at(-1);
		const awaited = parent?.type === "AwaitExpression";
		const inAll = parent?.type === "ArrayExpression" && isPromiseCall(parents.at(-2), "all");
		const returned = (parent?.type === "ArrowFunctionExpression" && parent.body === node) || parent?.type === "ReturnStatement";
		if (!awaited && !inAll && !returned) report("effect-not-awaited", "unlowered", node, "an effect that is not awaited");
	}

	function isPromiseAllMapCallback(fn, parents) {
		const call = parents.at(-1);
		if (call?.type !== "CallExpression" || call.arguments[0] !== fn || memberName(call.callee) !== "map") return false;
		return isPromiseCall(parents.at(-2), "all");
	}

	/** for...of with an effect inside: no break or return out of it, and no reading of state carried between items
	 * (accumulators updated with +=, -=, ++, -- or .push() are fine: they lower to per-item deltas and a fold). */
	function checkEffectLoop(loop) {
		const outer = new Set();
		walk(loop.body, (n, ps) => {
			if (FUNCTION_TYPES.has(n.type) && !isPromiseAllMapCallback(n, ps)) return false;
			if (n.type === "ReturnStatement" && !ps.some((p) => FUNCTION_TYPES.has(p.type))) report("return-in-effect-loop", "contract", n, "return inside a loop that holds an effect; compute the result after the loop");
			if (n.type === "BreakStatement" && !n.label && !ps.some((p) => LOOP_TYPES.has(p.type) || p.type === "SwitchStatement" || FUNCTION_TYPES.has(p.type))) {
				report("break-in-effect-loop", "contract", n, "break inside a loop that holds an effect; filter the list first, then loop");
			}
			if (n.type === "BreakStatement" && n.label) report("break-in-effect-loop", "contract", n, "a labeled break inside a loop that holds an effect");
		});
		// State carried between items: names declared outside the loop that the body writes and also reads.
		const local = new Set(patternNames(loop.left.type === "VariableDeclaration" ? loop.left.declarations[0].id : loop.left));
		walk(loop.body, (n) => {
			if (n.type === "VariableDeclarator") patternNames(n.id).forEach((x) => local.add(x));
			if (FUNCTION_TYPES.has(n.type)) { n.params.forEach((p) => patternNames(p).forEach((x) => local.add(x))); if (n.id) local.add(n.id.name); }
			if (n.type === "CatchClause" && n.param) patternNames(n.param).forEach((x) => local.add(x));
		});
		const written = new Map();
		const accumulatorTargets = new Set();
		walk(loop.body, (n) => {
			if (n.type === "AssignmentExpression") {
				const base = rootName(n.left);
				if (base && !local.has(base)) {
					written.set(base, n);
					if (n.left.type === "Identifier" && (n.operator === "+=" || n.operator === "-=")) accumulatorTargets.add(n.left);
					// x = x + e: the same accumulator written out
					if (n.left.type === "Identifier" && n.operator === "=" && n.right.type === "BinaryExpression" && ["+", "-"].includes(n.right.operator) &&
						n.right.left.type === "Identifier" && n.right.left.name === base) accumulatorTargets.add(n.right.left);
					// obj[k] = v / obj.k = v: a keyed write, merged after the loop
					if (n.left.type === "MemberExpression" && n.operator === "=") accumulatorTargets.add(rootNode(n.left));
				}
			}
			if (n.type === "UpdateExpression") {
				const base = rootName(n.argument);
				if (base && !local.has(base)) { written.set(base, n); if (n.argument.type === "Identifier") accumulatorTargets.add(n.argument); }
			}
			if (n.type === "CallExpression" && n.callee.type === "MemberExpression" && n.callee.object.type === "Identifier" &&
				memberName(n.callee) === "push" && !local.has(n.callee.object.name)) {
				written.set(n.callee.object.name, n);
				accumulatorTargets.add(n.callee.object);
			}
		});
		if (!written.size) return;
		walk(loop.body, (n, ps) => {
			const p = ps.at(-1) ?? loop;
			if (n.type !== "Identifier" || !written.has(n.name) || accumulatorTargets.has(n)) return;
			if (isPropertyKey(n, p) || isDeclaration(n, p)) return;
			if (p.type === "AssignmentExpression" && p.left === n && p.operator === "=") return;
			report("loop-carried-state", "contract", n, `${n.name} is written in this effectful loop and read in it; compute the write list first, then loop`);
		});
	}

	walk(ast, visit);
	findings.sort((a, b) => a.line - b.line || a.col - b.col);
	return { parsed: true, findings };
}

function rootNode(node) {
	while (node && node.type === "MemberExpression") node = node.object;
	return node;
}

function rootName(node) {
	while (node && node.type === "MemberExpression") node = node.object;
	return node?.type === "Identifier" ? node.name : null;
}

function isPropertyKey(node, parent) {
	if (parent.type === "MemberExpression" && parent.property === node && !parent.computed) return true;
	if ((parent.type === "Property" || parent.type === "MethodDefinition" || parent.type === "PropertyDefinition") && parent.key === node && !parent.computed) {
		return !(parent.type === "Property" && parent.shorthand);
	}
	return parent.type === "LabeledStatement" || parent.type === "BreakStatement" || parent.type === "ContinueStatement";
}

function isDeclaration(node, parent) {
	return (parent.type === "VariableDeclarator" && parent.id === node) || (FUNCTION_TYPES.has(parent.type) && (parent.id === node || parent.params.includes(node)));
}

for await (const line of createInterface({ input: process.stdin })) {
	if (!line.trim()) continue;
	const { id, source, tools } = JSON.parse(line);
	let result;
	try {
		result = lint(source, tools ?? {});
	} catch (error) {
		result = { parsed: false, error: `linter: ${error?.stack ?? error}`, findings: [] };
	}
	process.stdout.write(JSON.stringify({ id, ...result }) + "\n");
}
