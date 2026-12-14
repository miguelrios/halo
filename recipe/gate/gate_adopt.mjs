// GATE functional adoption, v4 (BT-GATE; Astra 1220a items 2 and 3): does one script, as written, gate? It replaces the
// adoption half of gate_route.mjs v3, whose bytes stay as pinned (the editor's route check and the re-verify input bind
// them); the stub runtime below is v3's, copied, with one addition: each choice answer's `probabilities` is a getter
// that records the question it belongs to whenever it is read. The stub's own recording of a call's arguments or the
// returned value reads it too, but only when an answer object reaches a call or the value, and then that run's trace
// or value moves with the distribution, which the checks below already fail.
//
// The judge's answers have the deployed shape: the bridge's raw answer projected by agentrun-host's own __wm_answers
// (ANSWERS_SOURCE, the vendored text; test: equal). An answer (L, c) is every distribution this file enumerates with L
// the strict argmax and confidence c (the rest spread evenly, and for c < 1 all of it on any one other option). Its
// confidence-1.0 runs (one-hot) are the script's routes. For EACH gated question q (every choice question offering
// unclear) and each definite option L of q: every run below completes (no error, not pending); (L, T - 0.01, D) does
// exactly what ("unclear", 1.0) does and (L, T, D), (L, 0.9, D) what (L, 1.0) does, for every enumerated D; and
//   item 2, per question: for some L of q, (L, 1.0) and ("unclear", 1.0) differ in what the host observes (the
//     returned value or the tools.* calls; models.* calls and errors are not outcomes). A working question never
//     supplies the observable difference for a dead one;
//   item 3, interior posteriors: no run reads a gated question's `probabilities`. A script whose route never reads the
//     posterior depends on (choice, confidence) alone, so the enumerated distributions stand for every
//     bridge-consistent one, interior ones included; a script that reads it is withheld (`probabilities_read:q`), since
//     finitely many samples cannot certify a route over the continuum (Astra's (approve .66, deny .26, unclear .08) at
//     0.49).
// A script that fails any of these earns no adoption credit.
//   GATE_T=0.5 node gate_adopt.mjs < lines {key, script, gated: {q: [options]}}  -> lines {key, adopted, reached, failures}
import vm from "node:vm";
import { createInterface } from "node:readline";
const UNC = "unclear";
const T = Number(process.env.GATE_T ?? "0.5");
const ANSWERS_SOURCE = 'const __wm_answers = (raw) => ({ answers: Object.fromEntries(Object.entries((raw && raw.answers) || {}).map(([id, a]) => [id, a.type === "noul" ? { type: "bool", probability: a.noul } : a.type === "score" ? { type: "score", score: a.score, confidence: a.confidence } : { type: "choice", choice: a.choice, probabilities: a.probabilities, confidence: a.confidence }])), stopReason: "stop" });';
const WATCH_SOURCE = 'const __watch = (r) => { for (const [q, a] of Object.entries(r.answers)) { if (a.type !== "choice") continue; const p = a.probabilities; const b = {}; for (const k of Object.keys(a)) { if (k === "probabilities") Object.defineProperty(b, k, { enumerable: true, get() { __probe.reads.add(q); return p; } }); else b[k] = a[k]; } r.answers[q] = b; } return r; };';

// The bridge's choice confidence of `chosen` under `p` (agentrun_bridge.openai._choice_confidence).
const confidenceOf = (p, chosen) => { const n = Object.keys(p).length; return Math.min(1, Math.max(0, (p[chosen] - 1 / n) / (1 - 1 / n))); };

// Every distribution this check uses for "L at confidence c" over `options`: {key, p}, L the strict argmax.
function dists(options, L, c) {
  const n = options.length;
  const pL = c * (1 - 1 / n) + 1 / n;
  const rest = options.filter((o) => o !== L);
  const out = [{ key: "even", p: Object.fromEntries(options.map((o) => [o, o === L ? pL : (1 - pL) / rest.length])) }];
  if (c < 1 && rest.length > 1) {
    for (const j of rest) if (1 - pL < pL) out.push({ key: `on-${j}`, p: Object.fromEntries(options.map((o) => [o, o === L ? pL : o === j ? 1 - pL : 0])) });
  }
  for (const d of out) if (n > 1 && Math.abs(confidenceOf(d.p, L) - c) > 1e-9) throw new Error(`distribution ${d.key} for ${L}@${c}: confidence ${confidenceOf(d.p, L)}`);
  return out;
}

// The raw answer to one question: `spec` {choice, confidence, p} when this run sets it, else the question's default.
function rawAnswer(qspec, spec) {
  const type = qspec && qspec.type;
  if (type === "bool") return { type: "noul", noul: 0.9 };
  if (type === "score") {
    const levels = Array.isArray(qspec.criteria) ? qspec.criteria.length : 2;
    const probabilities = Object.fromEntries(Array.from({ length: levels }, (_, i) => [String(i), i === 0 ? 1 : 0]));
    return { type: "score", score: 0, confidence: 1, probabilities };
  }
  if (spec) return { type: "choice", choice: spec.choice, probabilities: { ...spec.p }, confidence: spec.confidence };
  const opts = Object.keys((qspec && qspec.criteria) || {});
  if (!opts.length) return { type: "choice", choice: undefined, probabilities: {}, confidence: 0.9 };
  return { type: "choice", choice: opts[0], probabilities: dists(opts, opts[0], 0.9)[0].p, confidence: 0.9 };
}

function run(script, answer, reads) {
  const trace = [];
  const stubs = new WeakSet();
  const any = () => {
    const p = new Proxy(() => {}, {
      get(_t, k) {
        if (k === Symbol.toPrimitive) return (hint) => (hint === "number" ? 0 : "any");
        if (k === Symbol.iterator) return function* () {};
        if (k === Symbol.asyncIterator) return undefined;
        if (k === "then") return undefined;
        if (k === "length") return 0;
        if (k === "toJSON") return () => "<any>";
        return any();
      },
      apply() { return any(); },
      construct() { return any(); },
      has() { return false; },
      ownKeys() { return []; },
    });
    stubs.add(p);
    return p;
  };
  const show = (v, depth = 0) => {
    if (stubs.has(v)) return "<any>";
    if (v === undefined) return "<undefined>";
    if (v === null || typeof v !== "object") return typeof v === "number" && !Number.isFinite(v) ? String(v) : v;
    if (depth > 6) return "<deep>";
    if (Array.isArray(v)) return v.map((x) => show(x, depth + 1));
    return Object.fromEntries(Object.keys(v).sort().map((k) => [k, show(v[k], depth + 1)]));
  };
  let ctx = null;
  const host = (ns) => new Proxy({}, {
    get(_t, name) {
      if (typeof name !== "string") return undefined;
      return (...args) => { // values made in the context's realm: a host-realm Promise would not settle in its queue
        if (ns === "models" && name === "classify") {
          const qs = (args[1] && args[1].questions) || {};
          const raw = {};
          for (const [q, qspec] of Object.entries(qs)) raw[q] = rawAnswer(qspec, answer[q]);
          trace.push({ call: "models.classify", args: show(args) });
          return ctx.__classify(JSON.stringify({ answers: raw }));
        }
        trace.push({ call: `${ns}.${name}`, args: show(args) });
        return ctx.__resolve(any());
      };
    },
  });
  const out = {};
  const probe = { reads };
  ctx = vm.createContext({ __probe: probe, tools: host("tools"), models: host("models"), input: any(), dates: any(), JUDGE: "judge", __out: out },
                         { microtaskMode: "afterEvaluate" });
  vm.runInContext(`${ANSWERS_SOURCE}\n${WATCH_SOURCE}\nglobalThis.__classify = (s) => Promise.resolve(__watch(__wm_answers(JSON.parse(s))));\n`
                  + "globalThis.__resolve = (v) => Promise.resolve(v);", ctx);
  try {
    new vm.Script(`(async () => {\n${script}\n})().then((v) => { __out.value = v; __out.done = true; }, (e) => { __out.error = String(e && e.message || e); __out.done = true; });`)
      .runInContext(ctx, { timeout: 2000 });
  } catch (e) {
    out.error = `runner: ${String(e && e.message || e)}`;
    out.done = true;
  }
  return JSON.stringify({ trace, value: out.done ? show(out.value) : "<pending>", error: out.error ?? null });
}

const at = (q, choice, confidence, p) => ({ [q]: { choice, confidence, p } });
const oneHot = (options, L) => Object.fromEntries(options.map((o) => [o, o === L ? 1 : 0]));
const completes = (r) => r.error === null && r.value !== "<pending>";
// what the host observes of a run: its returned value and its tools.* calls (in order, with their arguments)
const observed = (r) => JSON.stringify({ value: r.value, tools: r.trace.filter((x) => x.call.startsWith("tools.")) });

function adopt({ script, gated }) {
  const failures = [];
  const reads = new Set();
  const unreached = [];
  if (!Object.keys(gated).length) return { adopted: false, reached: false, failures: ["no_unclear_question"] };
  const lo = T - 0.01;
  for (const [q, options] of Object.entries(gated)) {
    let reachedQ = false;
    const unc = run(script, at(q, UNC, 1.0, oneHot(options, UNC)), reads);
    if (!completes(JSON.parse(unc))) failures.push(`control:${q}=${UNC}@1`);
    for (const L of options.filter((o) => o !== UNC)) {
      const def = run(script, at(q, L, 1.0, oneHot(options, L)), reads);
      if (!completes(JSON.parse(def))) failures.push(`control:${q}=${L}@1`);
      for (const [c, want, side] of [[lo, unc, "low"], [T, def, "high"], [0.9, def, "high"]]) {
        for (const d of dists(options, L, c)) {
          const got = run(script, at(q, L, c, d.p), reads);
          if (!completes(JSON.parse(got))) failures.push(`incomplete:${q}=${L}@${c}/${d.key}`);
          else if (got !== want) failures.push(`${side}:${q}=${L}@${c}/${d.key}`);
        }
      }
      if (observed(JSON.parse(def)) !== observed(JSON.parse(unc))) reachedQ = true;
    }
    if (!reachedQ) unreached.push(q);
  }
  for (const q of Object.keys(gated)) if (reads.has(q)) failures.push(`probabilities_read:${q}`);
  for (const q of unreached) failures.push(`unreached:${q}`);
  return { adopted: failures.length === 0, reached: unreached.length === 0, failures };
}

const rl = createInterface({ input: process.stdin });
for await (const line of rl) {
  if (!line.trim()) continue;
  const job = JSON.parse(line);
  process.stdout.write(JSON.stringify({ key: job.key, ...adopt(job) }) + "\n");
}
