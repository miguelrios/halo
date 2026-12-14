// One codemode job per process, for halo_env.codemode_mode. stdin/stdout JSON lines.
//
//   {"check": {source, lineOffset}}  -> {"checked": {ok, error?}}   parse only (V8), nothing runs
//   {"run": {source, tools, timeoutMs, memoryLimitBytes}}
//       the script's calls come back as {"call": {seq, kind, name, args}} (kind "tool" or "classify"), answered by
//       {"answer": {seq, ok, value | message}}; the run ends with {"done": {ok, value?, error?, calls, output}}.
//
// The run is Pi codemode's own CodemodeSandbox (@earendil-works/pi-codemode, QuickJS in a worker): tools are
// `tools.<name>`, and `models.classify` is a global answered by the host. The wire protocol follows
// compiler/pairs/codemode_runner.mjs. The process exits after one job.
import { createInterface } from "node:readline";
import vm from "node:vm";

const send = (msg) => process.stdout.write(JSON.stringify(msg) + "\n");
const pending = new Map();
const early = new Map(); // answers that arrived before their call was registered (a scripted driver)
let seq = 0;
const settle = ({ resolve, reject }, answer) => (answer.ok ? resolve(answer.value) : reject(new Error(answer.message)));
const ask = (kind, name, args) =>
	new Promise((resolve, reject) => {
		const n = ++seq;
		send({ call: { seq: n, kind, name, args } });
		if (early.has(n)) {
			settle({ resolve, reject }, early.get(n));
			early.delete(n);
		} else pending.set(n, { resolve, reject });
	});

const OUTPUT_CHARS = 4000;

function outputText(items) {
	const parts = [];
	for (const item of items ?? []) {
		if (item?.type === "text") parts.push(item.console ? `[console] ${item.text}` : String(item.text));
		else if (item?.type === "image") parts.push("[image]");
	}
	const text = parts.join("\n");
	return text.length > OUTPUT_CHARS ? text.slice(0, OUTPUT_CHARS) + "\n[truncated]" : text;
}

function check({ source, lineOffset = 0 }) {
	try {
		new vm.Script(`(async () => {\n${source}\n})`, { filename: "script.js", lineOffset: lineOffset - 1 });
		return { ok: true };
	} catch (error) {
		const where = /^script\.js:(\d+)/.exec(String(error.stack ?? ""));
		return { ok: false, error: { name: error.name, message: error.message, line: where ? Number(where[1]) : null } };
	}
}

async function run({ source, tools, timeoutMs, memoryLimitBytes }) {
	const { CodemodeSandbox } = await import(process.env.PI_CODEMODE ?? "@earendil-works/pi-codemode");
	const sandbox = new CodemodeSandbox({
		timeoutMs,
		...(memoryLimitBytes ? { memoryLimitBytes } : {}),
		tools: tools.map((name) => ({ name, execute: (args) => ask("tool", name, args) })),
		globals: [{ name: "models.classify", spread: true, execute: (args) => ask("classify", "models.classify", args) }],
	});
	try {
		const result = await sandbox.execute(source);
		return {
			ok: result.ok,
			...(result.ok ? { value: result.value === undefined ? null : result.value } : { error: result.error }),
			calls: result.calls.length,
			output: outputText(result.output),
		};
	} finally {
		await sandbox.close();
	}
}

let started = false;
for await (const line of createInterface({ input: process.stdin })) {
	if (!line.trim()) continue;
	const msg = JSON.parse(line);
	if (msg.answer) {
		const p = pending.get(msg.answer.seq);
		pending.delete(msg.answer.seq);
		if (p) settle(p, msg.answer);
		else early.set(msg.answer.seq, msg.answer);
	} else if (msg.check && !started) {
		started = true;
		send({ checked: check(msg.check) });
		process.exit(0);
	} else if (msg.run && !started) {
		started = true;
		run(msg.run).then(
			(done) => {
				send({ done });
				process.exit(0);
			},
			(error) => {
				send({ done: { ok: false, error: { kind: "sandbox", name: error?.name, message: String(error?.message ?? error) }, calls: 0, output: "" } });
				process.exit(0);
			},
		);
	}
}
