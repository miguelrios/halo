"""Check script/workflow pairs on halo_worlds items, both ways.

    python3.12 compiler/pairs/check.py [--compiled] [--per-case K] [family_id ...] [seeds, default 0-19]

--compiled checks the compiler's output (compiler/out/<family_id>/workflow[.<v>].json, from compiler/compile.py)
instead of the hand lowering. --per-case K adds K items of every case the family produces (Family.sample_case), so
every `b.case` value is hit at least K times.

For each pair in compiler/pairs/<family_id>/ (script.js + workflow.json, and any variant script.<v>.js + workflow.<v>.json):
- workflow.json: validate, dry run, then run on every seed through the bridge Runner with the gold harness's adapters
  (worlds/gold/harness.py), exactly as gold/try.py checks a gold workflow;
- script.js: run unchanged in Pi's QuickJS codemode (codemode_runner.mjs, @earendil-works/pi-codemode) with the
  prelude `const input = ...;` and `dates`, tools proxied to the same item's world;
- the gold workflow on the same seeds, for effect counts.
A seed agrees when both runs pass, return the same output and leave the same world.

The oracle judge, the same answers on both sides (workflow runJudge and codemode models.classify), following
halo_env's script verifier (equivalence.oracle_adapters, 1d9a126). It reads the options a question offers (its
criteria), not only the family's:
- a bool (or workflow noul) question gets the truth as a probability, 0.5 on an unsure text;
- a choice with yes / no (/ unclear) over a boolean family question gets the truth under those labels: True -> yes,
  False -> no, unsure -> unclear, or an even yes / no split when no "unclear" is offered;
- a choice that offers "unclear" gets "unclear" on an unsure text and the truth's label otherwise;
- any other choice gets the gold harness's answer: the label, or on an unsure text a split between the two labels
  the text is torn between.
That assumes a judge given an "unclear" option takes it on an ambiguous text (Q6 measures this).
"""

from __future__ import annotations

import collections
import json
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE.parent.parent
sys.path[:0] = [str(WORK / "worlds" / "gold"), str(WORK / "worlds"), str(WORK / "bridge")]

import harness  # noqa: E402
import halo_worlds  # noqa: E402
from agentrun_bridge import Runner  # noqa: E402
from halo_worlds import UNSURE, ToolError  # noqa: E402
from halo_worlds.__main__ import parse_seeds  # noqa: E402

LABELS = {True: "yes", False: "no", UNSURE: "unclear"}
DATES = (HERE / "dates.js").read_text(encoding="utf-8")
JUDGE = 'const JUDGE = { provider: "typesafe", id: "jev-latest" };'
EXTRACT_TOOL = "extract_fields"
OUT = HERE.parent / "out"


def _question_key(item, qid: str) -> str:
    known = item.family.questions
    return qid if qid in known else next(iter(known)) if len(known) == 1 else qid


def _labeled_choice(truth, options: list[str]) -> dict:
    """A yes / no (/ unclear) choice over a boolean family question."""
    if truth == UNSURE and "unclear" not in options:
        return {"type": "choice", "choice": "yes", "confidence": 0.5, "probabilities": {o: 0.5 for o in options}}
    choice = LABELS[truth]
    sure = 0.9 if truth == UNSURE else 0.96
    rest = (1 - sure) / max(1, len(options) - 1)
    return {"type": "choice", "choice": choice, "confidence": sure, "probabilities": {o: sure if o == choice else rest for o in options}}


def answer(item, qid: str, question: dict, seen: str) -> dict:
    """The oracle's answer to one question, as sent by a workflow judge node or a script's models.classify."""
    key = _question_key(item, qid)
    row = harness._label(item, key, seen)
    truth = row["answer"]
    kind = question.get("type")
    if kind in ("bool", "noul"):
        p = 0.5 if truth == UNSURE else 0.97 if truth else 0.03
        return {"type": "bool", "probability": p} if kind == "bool" else {"type": "noul", "noul": p}
    if kind != "choice":
        raise ValueError(f"oracle cannot answer {kind} question {qid!r} with criteria {list(question.get('criteria') or [])}")
    family_question = item.family.questions[key]
    options = list(question.get("criteria") or family_question.get("options") or [])
    if family_question.get("type") == "boolean":
        if not ({"yes", "no"} <= set(options) <= set(LABELS.values())):
            raise ValueError(f"oracle cannot map boolean question {qid!r} onto labels {options}; use yes / no (/ unclear)")
        return _labeled_choice(truth, options)
    if "unclear" in options:
        choice, sure = ("unclear", 0.9) if truth == UNSURE else (truth, 0.96)
        rest = (1 - sure) / max(1, len(options) - 1)
        return {"type": "choice", "choice": choice, "confidence": sure, "probabilities": {o: sure if o == choice else rest for o in options}}
    if truth == UNSURE:  # torn between two options: a calibrated judge splits its mass over them
        first, second = row["between"]
        share = {o: 0.47 if o in (first, second) else 0.06 / max(1, len(options) - 2) for o in options}
        return {"type": "choice", "choice": first, "confidence": 0.47, "probabilities": share}
    return {"type": "choice", "choice": truth, "confidence": 0.96,
            "probabilities": {o: 0.96 if o == truth else 0.04 / max(1, len(options) - 1) for o in options}}


def adapters(item, world) -> dict:
    """The gold harness's adapters, with runJudge answered by :func:`answer`."""
    base = harness.adapters(item, world)

    def run_judge(request):
        seen = harness._flat(request.get("state"))
        return {"answers": {qid: answer(item, qid, q, seen) for qid, q in request["questions"].items()}}

    return {**base, "run_judge": run_judge}


def classify(item, context: dict) -> dict:
    """models.classify() answered by the same oracle, in Pi's ClassifierResult shape."""
    seen = harness._flat(context.get("state"))
    answers = {qid: answer(item, qid, q, seen) for qid, q in context["questions"].items()}
    return {"api": "oracle", "provider": "oracle", "model": "oracle", "answers": answers, "stopReason": "stop"}


class Codemode:
    """One node process running scripts in Pi's QuickJS codemode."""

    def __init__(self):
        env = {**os.environ, "NODE_PATH": str(pathlib.Path(os.environ.get("LANEF_QJS", HERE.parents[1] / "halo_env" / "codemode_host")) / "node_modules")}
        entry = pathlib.Path(env["NODE_PATH"]) / "@earendil-works" / "pi-codemode" / "dist" / "index.js"
        env["PI_CODEMODE"] = entry.as_uri()
        self.proc = subprocess.Popen(["node", str(HERE / "codemode_runner.mjs")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, env=env, bufsize=1)
        self.n = 0

    def run(self, script: str, item, world) -> dict:
        self.n += 1
        source = f"const input = {json.dumps(item.inputs)};\n{JUDGE}\n{DATES}\n{script}"
        tools = [t.name for t in item.family.tools] + ([EXTRACT_TOOL] if EXTRACT_TOOL in script else [])
        self.proc.stdin.write(json.dumps({"run": {"id": self.n, "source": source, "tools": tools}}) + "\n")
        self.proc.stdin.flush()
        effects = 0
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("codemode runner exited")
            msg = json.loads(line)
            if "done" in msg:
                return {**msg["done"], "effects": effects}
            call = msg["call"]
            try:
                if call["kind"] == "tool" and call["name"] == EXTRACT_TOOL:  # answered like an extract node
                    seen = harness._flat(call["args"].get("text"))
                    value = {name: harness._truth(item, name, seen) for name in call["args"]["fields"]}
                elif call["kind"] == "tool":
                    effects += 1
                    value = world.call(call["name"], call["args"])
                else:
                    value = classify(item, call["args"][1])
                answer = {"seq": call["seq"], "ok": True, "value": value}
            except ToolError as error:
                answer = {"seq": call["seq"], "ok": False, "message": f"{error.code}: {error.message}"}
            except Exception as error:  # an oracle failure surfaces in the script, like a provider error
                answer = {"seq": call["seq"], "ok": False, "message": f"{type(error).__name__}: {error}"}
            self.proc.stdin.write(json.dumps({"answer": answer}) + "\n")
            self.proc.stdin.flush()

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)


def variants(pair: pathlib.Path) -> list[str]:
    """"" for script.js + workflow.json, then ".<v>" for each script.<v>.js + workflow.<v>.json."""
    return [""] + sorted(p.name[len("script"):-len(".js")] for p in pair.glob("script.*.js"))


def main(argv: list[str]) -> int:
    compiled = "--compiled" in argv
    per_case = int(argv[argv.index("--per-case") + 1]) if "--per-case" in argv else 0
    argv = [a for i, a in enumerate(argv) if not a.startswith("--") and not (i > 0 and argv[i - 1] == "--per-case")]
    fams = [a for a in argv if "." in a] or sorted(p.parent.name for p in HERE.glob("*/script.js" if compiled else "*/workflow.json"))
    seeds = parse_seeds(next((a for a in argv if "." not in a), "0-19"))
    failed = False
    qjs = Codemode()
    with Runner() as runner:
        for fid, variant in [(f, v) for f in fams for v in variants(HERE / f)]:
            pair = HERE / fid
            wf = json.loads(((OUT / fid) if compiled else pair).joinpath(f"workflow{variant}.json").read_text(encoding="utf-8"))
            script = (pair / f"script{variant}.js").read_text(encoding="utf-8")
            name = fid + variant
            gold = harness.load(fid)
            fam = halo_worlds.get(fid)
            v = runner.validate(wf, fam.sample(0).inputs)
            print(f"{name}: validate ok={v['ok']} warnings={len(v.get('warnings') or [])}")
            for issue in (v.get("errors") or []) + (v.get("warnings") or []):
                print("   ", json.dumps(issue)[:400])
            d = runner.dry_run(wf, fam.sample(0).inputs)
            print(f"{name}: dry run ok={d['ok']}" + ("" if d["ok"] else " " + json.dumps(d["errors"])[:600]))
            tally = collections.Counter()
            cases = collections.Counter()
            bad = []
            items = [fam.sample(seed) for seed in seeds] + [fam.sample_case(case, k) for case in fam.cases() for k in range(per_case)]
            for item in items:
                seed = item.seed
                cases[item.case] += 1
                w_world = item.fresh_world()
                w_res = runner.run(wf, item.inputs, limits={"timeout_s": 30, "events": False}, **adapters(item, w_world))
                w_check = item.check(w_world, w_res.get("output"))
                c_world = item.fresh_world()
                c_res = qjs.run(script, item, c_world)
                c_check = item.check(c_world, c_res.get("value") if c_res["ok"] else None)
                g_world = item.fresh_world()
                g_res = runner.run(gold, item.inputs, limits={"timeout_s": 30, "events": False}, **adapters(item, g_world))
                g_check = item.check(g_world, g_res.get("output"))
                agree = w_check.passed and c_check.passed and w_res.get("output") == c_res.get("value") \
                    and w_world.snapshot() == c_world.snapshot()
                tally["workflow"] += w_check.passed
                tally["codemode"] += c_check.passed
                tally["gold"] += g_check.passed
                tally["agree"] += agree
                tally["wf_effects"] += w_res["counters"]["effects"]
                tally["qjs_effects"] += c_res["effects"]
                tally["gold_effects"] += g_res["counters"]["effects"]
                tally["wf_judge"] += w_res["counters"]["judge_calls"]
                if not agree:
                    bad.append({"seed": seed, "case": item.case, "workflow": [w_check.passed, w_res.get("error"), w_res.get("output"), w_check.failures()[:2]],
                                "codemode": [c_check.passed, c_res.get("error"), c_res.get("value"), c_check.failures()[:2]]})
            n = len(items)
            missing = sorted(set(fam.cases()) - set(cases))
            print(f"{name}: seeds {seeds[0]}..{seeds[-1]} + {per_case} per case ({n} items) cases {dict(cases)}" + (f" MISSING CASES {missing}" if missing else ""))
            print(f"   pass: workflow {tally['workflow']}/{n}, codemode(QuickJS) {tally['codemode']}/{n}, gold {tally['gold']}/{n}; "
                  f"both pass with the same output and world: {tally['agree']}/{n}")
            print(f"   effects per run: workflow {tally['wf_effects'] / n:.2f}, codemode {tally['qjs_effects'] / n:.2f}, gold {tally['gold_effects'] / n:.2f}; "
                  f"judge calls per run (workflow) {tally['wf_judge'] / n:.2f}")
            for row in bad[:3]:
                print("   DISAGREE", json.dumps(row, default=str)[:1200])
            failed |= bool(bad)
    qjs.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
