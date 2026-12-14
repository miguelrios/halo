// A stand-in for a host bundle vendored before workflow mode: it speaks agentrun-host/1 and offers the methods that
// host had (no checkScript, no compileScript), answering any other method with JSON-RPC -32601 as the real host does.
import { createInterface } from "node:readline";

const METHODS = ["initialize", "validate", "dryRun", "inspect", "run", "cancel", "review"];
const reply = (message) => process.stdout.write(JSON.stringify({ jsonrpc: "2.0", ...message }) + "\n");

for await (const line of createInterface({ input: process.stdin })) {
  const { id, method } = JSON.parse(line);
  if (id === undefined) continue;
  if (method === "initialize") reply({ id, result: { protocol: "agentrun-host/1", methods: METHODS } });
  else reply({ id, error: { code: -32601, message: `Method not found: ${method}` } });
}
