// The GATE edit's route check (BT-GATE, after Astra 1000a hole 3; v3 after Astra 1105a findings 2 and 3): runs a script
// and its edit in a stub runtime and compares what they do. Every host call is recorded with its full arguments
// (tools.<name>(args), models.<name>(args), the classify request included) and the return value or the error.
//
// The judge's answers have the deployed shape: the bridge's raw answer ({type: "choice", choice, probabilities,
// confidence}; {type: "noul", noul}; {type: "score", score, confidence, probabilities}), projected for the script by
// agentrun-host's own __wm_answers (ANSWERS_SOURCE below, the vendored text; test: equal), so the script sees
// {answers: {q: {type, choice, probabilities, confidence}}, stopReason: "stop"}. An answer (L, c) to a choice question
// is every bridge-consistent distribution with L its argmax and confidence c that this file enumerates: the rest of
// the mass spread evenly, and (c < 1) all of it on any one other option where L stays the strict argmax. Each check
// below holds for EVERY such distribution. Every value that is not an answer is a stub that absorbs any use.
//
// Editor check (a job with `original` and `edited`). For each gated question q and each definite option L of q:
//   low:   the edit answered (L, T - 0.01, D) does exactly what the original does answered with D but choice "unclear";
//   high:  the edit answered (L, T, D) and (L, 0.9, D) does exactly what the original does answered the same;
//   keep:  the edit answered ("unclear", 0.3, D) does exactly what the original does answered the same;
// and `reached`: for some L the original's (L, 0.9) run differs from its ("unclear", 0.9) run. Other questions answer
// their first option (bool: 0.9 true) at 0.9, rest spread evenly. Each run is a vm context with a 2 s budget.
//   node gate_route.mjs < lines {key, original, edited, gated: {q: [options]}}   -> lines {key, ok, reached, failures}
//
// Adoption (a job with `script` and no `original`; Astra 1000a hole 2, 1030a section 3, 1105a findings 2 and 3): does
// one script, as written, gate? Its confidence-1.0 runs (one-hot) are its routes. For each gated question q and
// definite option L: every run below must complete (no error, not pending), (L, T - 0.01, D) must do exactly what
// ("unclear", 1.0) does, (L, T, D) and (L, 0.9, D) what (L, 1.0) does, for every D; and for some L, (L, 1.0) and
// ("unclear", 1.0) must differ in what the host observes: the returned value or the tools.* calls (models.* calls and
// errors are not outcomes). A script that fails any of these earns no adoption credit.
//   node gate_route.mjs < lines {key, script, gated}   -> lines {key, adopted, reached, failures}
import vm from "node:vm";
import { createInterface } from "node:readline";
const UNC = "unclear";
const T = Number(process.env.GATE_T ?? "0.5");
const ANSWERS_SOURCE = 'const __wm_answers = (raw) => ({ answers: Object.fromEntries(Object.entries((raw && raw.answers) || {}).map(([id, a]) => [id, a.type === "noul" ? { type: "bool", probability: a.noul } : a.type === "score" ? { type: "score", score: a.score, confidence: a.confidence } : { type: "choice", choice: a.choice, probabilities: a.probabilities, confidence: a.confidence }])), stopReason: "stop" });';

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

function run(script, answer) {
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
  ctx = vm.createContext({ tools: host("tools"), models: host("models"), input: any(), dates: any(), JUDGE: "judge", __out: out },
                         { microtaskMode: "afterEvaluate" });
  vm.runInContext(`${ANSWERS_SOURCE}\nglobalThis.__classify = (s) => Promise.resolve(__wm_answers(JSON.parse(s)));\n`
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

function check({ original, edited, gated }) {
  const failures = [];
  let reached = false;
  const lo = T - 0.01;
  for (const [q, options] of Object.entries(gated)) {
    for (const L of options.filter((o) => o !== UNC)) {
      for (const d of dists(options, L, lo)) {
        if (run(edited, at(q, L, lo, d.p)) !== run(original, at(q, UNC, lo, d.p))) failures.push(`low:${q}=${L}@${lo}/${d.key}`);
      }
      for (const c of [T, 0.9]) {
        for (const d of dists(options, L, c)) {
          if (run(edited, at(q, L, c, d.p)) !== run(original, at(q, L, c, d.p))) failures.push(`high:${q}=${L}@${c}/${d.key}`);
        }
      }
      const definite = run(original, at(q, L, 0.9, dists(options, L, 0.9)[0].p));
      if (definite !== run(original, at(q, UNC, 0.9, dists(options, UNC, 0.9)[0].p))) reached = true;
    }
    for (const d of dists(options, UNC, 0.3)) {
      if (run(edited, at(q, UNC, 0.3, d.p)) !== run(original, at(q, UNC, 0.3, d.p))) failures.push(`keep:${q}=unclear@0.3/${d.key}`);
    }
  }
  return { ok: failures.length === 0 && reached, reached, failures };
}

const completes = (r) => r.error === null && r.value !== "<pending>";
// what the host observes of a run: its returned value and its tools.* calls (in order, with their arguments)
const observed = (r) => JSON.stringify({ value: r.value, tools: r.trace.filter((x) => x.call.startsWith("tools.")) });

function adopt({ script, gated }) {
  const failures = [];
  let reached = false;
  if (!Object.keys(gated).length) return { adopted: false, reached, failures: ["no_unclear_question"] };
  const lo = T - 0.01;
  for (const [q, options] of Object.entries(gated)) {
    const unc = run(script, at(q, UNC, 1.0, oneHot(options, UNC)));
    if (!completes(JSON.parse(unc))) failures.push(`control:${q}=${UNC}@1`);
    for (const L of options.filter((o) => o !== UNC)) {
      const def = run(script, at(q, L, 1.0, oneHot(options, L)));
      if (!completes(JSON.parse(def))) failures.push(`control:${q}=${L}@1`);
      for (const [c, want, side] of [[lo, unc, "low"], [T, def, "high"], [0.9, def, "high"]]) {
        for (const d of dists(options, L, c)) {
          const got = run(script, at(q, L, c, d.p));
          if (!completes(JSON.parse(got))) failures.push(`incomplete:${q}=${L}@${c}/${d.key}`);
          else if (got !== want) failures.push(`${side}:${q}=${L}@${c}/${d.key}`);
        }
      }
      if (observed(JSON.parse(def)) !== observed(JSON.parse(unc))) reached = true;
    }
  }
  return { adopted: failures.length === 0 && reached, reached, failures };
}

const rl = createInterface({ input: process.stdin });
for await (const line of rl) {
  if (!line.trim()) continue;
  const job = JSON.parse(line);
  process.stdout.write(JSON.stringify({ key: job.key, ...("original" in job ? check(job) : adopt(job)) }) + "\n");
}
