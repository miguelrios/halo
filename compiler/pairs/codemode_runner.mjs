// Runs workflow-mode scripts unchanged in Pi's QuickJS codemode (@earendil-works/pi-codemode), for the pair checks.
// stdin/stdout JSON lines. Python sends {"run": {id, source, tools}}; the script's tool and models.classify calls
// come back as {"call": {seq, kind, name, args}} and Python answers {"answer": {seq, ok, value | message}}.
// Each run ends with {"done": {id, ok, value | error, calls}}.
import { createInterface } from "node:readline";

const { CodemodeSandbox } = await import(process.env.PI_CODEMODE ?? "@earendil-works/pi-codemode");
const pending = new Map();
let seq = 0;
const send = (msg) => process.stdout.write(JSON.stringify(msg) + "\n");
const ask = (kind, name, args) =>
  new Promise((resolve, reject) => {
    const n = ++seq;
    pending.set(n, { resolve, reject });
    send({ call: { seq: n, kind, name, args } });
  });

const queue = [];
let busy = false;
async function drain() {
  if (busy) return;
  busy = true;
  while (queue.length) {
    const { id, source, tools } = queue.shift();
    const sandbox = new CodemodeSandbox({
      timeoutMs: 30_000,
      tools: tools.map((name) => ({ name, execute: (args) => ask("tool", name, args) })),
      globals: [{ name: "models.classify", spread: true, execute: (args) => ask("classify", "models.classify", args) }],
    });
    try {
      const result = await sandbox.execute(source);
      send({ done: { id, ok: result.ok, value: result.ok ? result.value : undefined, error: result.ok ? undefined : result.error, calls: result.calls.length } });
    } finally {
      await sandbox.close();
    }
  }
  busy = false;
}

for await (const line of createInterface({ input: process.stdin })) {
  if (!line.trim()) continue;
  const msg = JSON.parse(line);
  if (msg.run) { queue.push(msg.run); void drain(); }
  else if (msg.answer) {
    const p = pending.get(msg.answer.seq);
    pending.delete(msg.answer.seq);
    if (msg.answer.ok) p.resolve(msg.answer.value);
    else p.reject(new Error(msg.answer.message));
  }
}
