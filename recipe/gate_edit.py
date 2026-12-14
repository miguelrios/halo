"""The GATE edit, from Python: recipe/gate/gate_edit.mjs v2 (BT-GATE, Astra 1000a hole 3; v1 is lane-pf 83fa00f) and its
route check recipe/gate/gate_route.mjs, on the pinned acorn 8.19.0 and acorn-walk 8.3.5 in recipe/gate/node_modules.
Functional adoption (:func:`adopt`) runs recipe/gate/gate_adopt.mjs v4 (Astra 1220a items 2 and 3); gate_route.mjs's
adoption half is superseded and kept only because its bytes are pinned by the re-verify input.

Every read ``<R>.answers.<q>.choice`` of a choice question ``q`` of the ONE classify call R is bound to, whose criteria
name ``"unclear"``, becomes ``(<R>.answers.<q>.confidence < T ? "unclear" : <R>.answers.<q>.choice)``, with T =
:data:`T` written as ``repr(T)`` and the base taken from the AST node. A script is refused, never edited, when any of
:data:`REFUSALS` holds (the mjs header states each binding rule):

- ``parse``: acorn can't parse it;
- ``opaque_questions``: a classify call's questions are not an object literal of object literals (so its questions
  can't be known; reported before ``no_unclear_question``);
- ``no_unclear_question``: no classify call has a choice question offering ``"unclear"``;
- ``ambiguous_binding``: a name carrying a classify result, its answers or a question is declared twice or assigned;
- ``receiver_escapes``: such a name, or a gated call's value, is used other than through a static member path
  (passed, returned, spread, rest-destructured);
- ``dynamic_question``: a computed, non-literal member on the way to a gated question;
- ``unbound_classify``: a gated call's value is neither declared nor read in place;
- ``inline_classify_read``: ``(await models.classify(...)).answers.q.choice`` (duplicating the base would duplicate a
  model call);
- ``destructured_choice``: ``{ choice } = <R>.answers.<q>``;
- ``writes_choice``: an assignment, update or delete on a ``.choice`` member;
- ``no_site``: no read the edit matches;
- ``no_unclear_comparison``: a gated question none of whose reads reaches an ``"unclear"`` comparison (``===``/``!==``
  or a switch case), directly or through a once-declared, never-assigned name; a comparison elsewhere doesn't count;
- ``edited_unparsable``: the edited text does not parse;
- ``route_unverified``: in gate_route.mjs's stub runtime, the edit answered (L, T - 0.01) does not do what the
  original does answered "unclear", or answered (L, T) / (L, 0.9) / ("unclear", 0.3) does not do what the original
  does answered the same, for some definite option L;
- ``route_unreached``: the stub run never tells the unclear route from a definite one, so it verifies nothing.

:func:`gate_reply` edits a first reply: the script ``halo_env.js_surface.extract_script`` reads from it is replaced, at its
one occurrence in the reply, by the edited script, and the extractor must read the edited script back from the result.
The edit reads only the script: no world, label, oracle, bank or record.

    HALO_NODE=<node >= 22.19> python3 recipe/gate_edit.py < scripts.jsonl   (lines {key, script}; prints {key, edited|refused})
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

RECIPE = Path(__file__).resolve().parent
GATE_DIR = RECIPE / "gate"
MJS = GATE_DIR / "gate_edit.mjs"
ROUTE = GATE_DIR / "gate_route.mjs"
UNEDIT = GATE_DIR / "gate_unedit.mjs"
ADOPT = GATE_DIR / "gate_adopt.mjs"
ACORN_DIR = GATE_DIR / "node_modules"
MJS_SHA256 = "abf42b93d7b7108c2d9415f9747c04466dd067181ff1e61b15e84cacbbc2dad4"  # v2; v1 = 83fa00f's 8e0a0c50...
ROUTE_SHA256 = "29d6753d584b881fca0fbab5ba74f0a4cfa579838bd2917cdc4e98e2c359f3ac"  # v3 (Astra 1105a 2, 3); 019441ae... before
UNEDIT_SHA256 = "8699c7c3ee651ff7a2d35c954b1847261789aa89c2780ec8873f5128f3ac9888"  # v2, sidecar-exact (Astra 1220a item 1); 602127dd... v1
ADOPT_SHA256 = "fb9df84576a9dceedf70562b79d9adb1163d85401fe15885e3b0fb196d58d1ed"  # v4 (Astra 1220a 2, 3); v3 was gate_route.mjs
VERSION = 2
PARSER = {"acorn": "8.19.0", "acorn-walk": "8.3.5"}
T = 0.5  # lead ruling 09:47Z (rung-2.md): fixed, fit off-eval in GATE-DESIGN.md section 3
PLACEHOLDER = "__GATE_T__"
UNCLEAR = "unclear"
NODE_MIN = (22, 19)
REFUSALS = ("parse", "opaque_questions", "no_unclear_question", "ambiguous_binding", "receiver_escapes",
            "dynamic_question", "unbound_classify", "inline_classify_read", "destructured_choice", "writes_choice",
            "no_site", "no_unclear_comparison", "edited_unparsable", "route_unverified", "route_unreached")

sys.path.insert(0, str(RECIPE.parent / "halo_env"))
from halo_env import js_surface  # noqa: E402


class GateRefused(ValueError):
    """The script or reply has a shape the edit refuses (``reason`` is one of REFUSALS, or a reply-level reason)."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def node() -> str:
    """HALO_NODE, checked against the vendored package's engines (no silent fallback to whatever node is on PATH)."""
    path = os.environ.get("HALO_NODE")
    if not path:
        raise RuntimeError("set HALO_NODE to a node >= %d.%d (the edit's engines)" % NODE_MIN)
    got = subprocess.run([path, "--version"], capture_output=True, text=True, check=True).stdout.strip().lstrip("v")
    if tuple(int(x) for x in got.split(".")[:2]) < NODE_MIN:
        raise RuntimeError(f"HALO_NODE is node {got}, below {NODE_MIN[0]}.{NODE_MIN[1]}")
    return path


def pins_problems() -> list[str]:
    """The vendored edit and parser are the pinned ones."""
    p = []
    for path, pin in ((MJS, MJS_SHA256), (ROUTE, ROUTE_SHA256), (UNEDIT, UNEDIT_SHA256), (ADOPT, ADOPT_SHA256)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != pin:
            p.append(f"{path.name} is not its pinned blob {pin[:12]}")
    for name, version in PARSER.items():
        pkg = ACORN_DIR / name / "package.json"
        got = json.loads(pkg.read_text()).get("version") if pkg.exists() else None
        if got != version:
            p.append(f"{name} {got} is not {version}")
    return p


def _node_lines(mjs: Path, jobs: list[dict], env: dict | None = None) -> dict[str, dict]:
    """One node process over JSON lines, answered by key; every job must be answered once."""
    bad = pins_problems()
    if bad:
        raise RuntimeError("; ".join(bad))
    stdin = "".join(json.dumps(j) + "\n" for j in jobs)
    proc = subprocess.run([node(), str(mjs)], input=stdin, capture_output=True, text=True,
                          env={**os.environ, "ACORN_DIR": str(ACORN_DIR), **(env or {})}, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{mjs.name} exited {proc.returncode}: {proc.stderr[-500:]}")
    out = {}
    for line in proc.stdout.splitlines():
        r = json.loads(line)
        out[r.pop("key")] = r
    if set(out) != {j["key"] for j in jobs} or len(jobs) != len(out):
        raise RuntimeError(f"{mjs.name} answered {len(out)} of {len(jobs)} jobs")
    return out


def analyze(scripts: dict[str, str]) -> dict[str, dict]:
    """gate_edit.mjs's facts for each script, keyed as given (one node process for all of them)."""
    return _node_lines(MJS, [{"key": k, "script": s} for k, s in scripts.items()])


def gated_options(facts: dict) -> dict[str, list[str]]:
    """{question: its options} for each gated question (the scripts edited here have one classify call per question
    name; a name gated on two calls is refused as route_unverified by :func:`routes`)."""
    out: dict[str, list[str]] = {}
    for qk in facts.get("gated_questions") or {}:
        i, q = qk.split("#", 1)
        out[q] = list(facts["questions"][int(i)][q]["options"])
    return out


def routes(jobs: dict[str, tuple[str, str, dict]], t: float = T) -> dict[str, dict]:
    """gate_route.mjs's verdict for each (original, edited with T written in, gated options)."""
    return _node_lines(ROUTE, [{"key": k, "original": o, "edited": e, "gated": g} for k, (o, e, g) in jobs.items()],
                       env={"GATE_T": repr(float(t))})


def unclear_options(facts: dict) -> dict[str, list[str]]:
    """{question: options} for every choice question offering "unclear" in any classify call of the script (by name)."""
    out: dict[str, list[str]] = {}
    for call in facts.get("questions") or []:
        for q, spec in call.items():
            if spec.get("type") == "choice" and UNCLEAR in (spec.get("options") or []):
                out[q] = list(spec["options"])
    return out


def adopt(scripts: dict[str, str | None], t: float = T) -> dict[str, dict]:
    """Functional adoption (Astra 1000a hole 2) of each script as written: ``{"adopted": bool, "reason": ...}``.
    No script (None: missing or not compiled) earns no credit; otherwise gate_adopt.mjs's check on every unclear choice
    question, with the deployed answer shape (probabilities and confidence, every distribution the stub enumerates):
    (L, T - 0.01) takes the confidence-1.0 unclear route, (L, T) and (L, 0.9) the confidence-1.0 route of L, every run
    completes (no error, not pending) (Astra 1105a findings 2 and 3); for EACH such question the unclear route differs
    from some definite one in its returned value or tools.* calls (Astra 1220a item 2); and no run reads a gated
    question's ``probabilities``, so the enumerated distributions stand for every interior one (item 3: a script that
    reads the posterior is withheld, not certified by samples). reason, first that applies: adopted, no_script, parse,
    no_unclear_question, control_failed (a confidence-1.0 control errored or never finished), run_failed (an
    intervention run errored or never finished), not_gated (a low-confidence answer keeps its definite route),
    high_broken (a confident answer leaves its route), probabilities_read (a run read a gated question's posterior),
    route_unreached (some gated question shows no observable difference between its routes)."""
    out: dict[str, dict] = {k: {"adopted": False, "reason": "no_script"} for k, v in scripts.items() if v is None}
    present = {k: v for k, v in scripts.items() if v is not None}
    facts = analyze(present) if present else {}
    jobs = {}
    for k, f in facts.items():
        if not f.get("parse"):
            out[k] = {"adopted": False, "reason": "parse"}
        elif not unclear_options(f):
            out[k] = {"adopted": False, "reason": "no_unclear_question"}
        else:
            jobs[k] = {"key": k, "script": present[k], "gated": unclear_options(f)}
    got = _node_lines(ADOPT, list(jobs.values()), env={"GATE_T": repr(float(t))}) if jobs else {}
    for k, v in got.items():
        fails = v.get("failures") or []
        has = lambda *pre: any(x.startswith(pre) for x in fails)  # noqa: E731
        reason = ("adopted" if v.get("adopted") and not fails else "control_failed" if has("control:")
                  else "run_failed" if has("incomplete:") else "not_gated" if has("low:") else "high_broken" if has("high:")
                  else "probabilities_read" if has("probabilities_read:") else "route_unreached")
        out[k] = {"adopted": bool(v.get("adopted")), "reason": reason, "failures": fails[:6]}
    return dict(sorted(out.items()))


def unedit(scripts: dict[str, str], t: float = T) -> dict[str, dict]:
    """The OFF arm's script for each script, sidecar-exact (Astra 1105a finding 1, 1220a item 1). gate_unedit.mjs
    proposes the sites: every parenthesised conditional whose text is, byte for byte, what the editor emits for one read
    at the registered threshold, ``(<base>.confidence < T ? "unclear" : <read>)``; the OFF script replaces each by its
    read. The proposal is accepted only when the pinned editor (gate_edit.mjs and :func:`finish`, T written as
    ``repr(T)``), run on the OFF script, gives the script back byte for byte: the editor's own receiver analysis then
    says these are exactly its sites, no more and no fewer. So unedit(edit(s)) == s for every script the editor edits,
    and a local object's comparison, another threshold, an optional chain the editor would emit differently or a read
    the editor would also gate leaves a script non-isolable.

    Per key: ``parse``, ``isolable``, ``why`` (None, or what made it non-isolable), ``sites`` (count), ``sidecar``
    (each site's span in the script, sha256 of its text and its read), ``thresholds``, ``residual`` (the .confidence
    and .probabilities reads the OFF script still makes) and ``off``. A script with no site is its own OFF script. A
    non-isolable or unparsable script is its own OFF script too: its on/off pair ties, so it earns no on/off credit,
    and its ``why`` records the ambiguity."""
    tt = repr(float(t))
    got = _node_lines(UNEDIT, [{"key": k, "script": s} for k, s in scripts.items()], env={"GATE_T": tt}) if scripts else {}
    proposed = {k: v["off"] for k, v in got.items() if v.get("parse") and v.get("sites")}
    facts = analyze(proposed) if proposed else {}
    out = {}
    for k, v in got.items():
        s = scripts[k]
        row = {"parse": bool(v.get("parse")), "isolable": False, "why": None, "sites": 0, "sidecar": [], "thresholds": [],
               "residual": v.get("residual"), "off": s}
        if not v.get("parse"):
            row["why"] = "parse"
        elif v.get("nested"):
            row["why"] = "nested_sites"
        elif not v["sites"]:
            row["isolable"] = True
        else:
            try:
                back = finish(facts[k], t)
            except GateRefused as e:
                back, row["why"] = None, f"editor_refuses_off:{e.reason}"
            if back is not None and back != s:
                row["why"] = "re_edit_differs"
            elif back == s and facts[k]["sites"] == len(v["sites"]):
                row.update(isolable=True, sites=len(v["sites"]), sidecar=v["sites"], thresholds=[float(t)] * len(v["sites"]),
                           off=v["off"])
            elif back == s:
                row["why"] = "site_count"
        if not row["isolable"]:
            row["residual"] = None  # the OFF script is the script itself: nothing was reverted
        out[k] = row
    return dict(sorted(out.items()))


def unedit_problems(originals: dict[str, str], edited: dict[str, str], t: float = T) -> dict[str, str]:
    """{key: why} for each edited script whose sidecar-exact un-edit is not its original byte for byte (empty when
    unedit(edit(s)) == s on all of them)."""
    got = unedit(edited, t)
    out = {}
    for k, e in edited.items():
        g = got[k]
        if not g["isolable"]:
            out[k] = f"non-isolable: {g['why']}"
        elif g["off"] != originals[k]:
            out[k] = "the OFF script is not the original byte for byte"
        elif not g["sites"]:
            out[k] = "no site"
    return out


def refusal(facts: dict) -> str | None:
    """The first of REFUSALS the editor reported, or None when the script is edited."""
    if not facts.get("parse"):
        return "parse"
    found = set(facts.get("refusals") or [])
    unknown = found - set(REFUSALS)
    if unknown:
        raise RuntimeError(f"gate_edit.mjs reported refusals this wrapper doesn't know: {sorted(unknown)}")
    for reason in REFUSALS:
        if reason in found:
            return reason
    if facts.get("edited") is None:
        return "edited_unparsable"
    return None


def route_refusal(verdict: dict) -> str | None:
    if verdict.get("failures"):
        return "route_unverified"
    if not verdict.get("reached"):
        return "route_unreached"
    return None


def finish(facts: dict, t: float = T) -> str:
    """The edited script with T written in, or GateRefused."""
    why = refusal(facts)
    if why:
        raise GateRefused(why)
    if facts["edited"].count(PLACEHOLDER) != facts["sites"]:
        raise GateRefused("edited_unparsable", f"{facts['edited'].count(PLACEHOLDER)} thresholds for {facts['sites']} sites")
    return facts["edited"].replace(PLACEHOLDER, repr(float(t)))


def edit_scripts(scripts: dict[str, str], t: float = T) -> dict[str, str | GateRefused]:
    """Each script's edited text, route-checked, or the GateRefused that stops it."""
    out: dict[str, str | GateRefused] = {}
    facts = analyze(scripts)
    edited: dict[str, str] = {}
    for k, f in facts.items():
        try:
            edited[k] = finish(f, t)
        except GateRefused as e:
            out[k] = e
    verdicts = routes({k: (scripts[k], e, gated_options(facts[k])) for k, e in edited.items()}, t) if edited else {}
    for k, e in edited.items():
        why = route_refusal(verdicts[k])
        out[k] = GateRefused(why, "; ".join(verdicts[k].get("failures") or [])[:300]) if why else e
    return dict(sorted(out.items()))


def edit_script(script: str, t: float = T) -> str:
    got = edit_scripts({"s": script}, t)["s"]
    if isinstance(got, GateRefused):
        raise got
    return got


def script_of(reply: str) -> str:
    script, why = js_surface.extract_script(reply)
    if script is None:
        raise GateRefused("no_script", why or "")
    return script


def splice(reply: str, script: str, edited: str) -> str:
    """``reply`` with its script's one occurrence replaced by ``edited``; the extractor must read ``edited`` back."""
    core, new = script.strip("\n"), edited.strip("\n")
    n = reply.count(core)
    if n != 1:
        raise GateRefused("script_not_once", f"the extracted script occurs {n} times in the reply")
    out = reply.replace(core, new, 1)
    if script_of(out) != new + "\n":
        raise GateRefused("roundtrip", "the extractor does not read the edited script back from the gated reply")
    return out


def gate_replies(replies: dict[str, str], t: float = T) -> dict[str, dict]:
    """For each reply: ``{"reply", "script_sha256_before", "script_sha256_after", "reply_sha256_before",
    "reply_sha256_after", "sites"}`` or ``{"refused": reason}``."""
    scripts, out = {}, {}
    for k, r in replies.items():
        try:
            scripts[k] = script_of(r)
        except GateRefused as e:
            out[k] = {"refused": e.reason}
    facts = analyze(scripts) if scripts else {}
    edits = edit_scripts(scripts, t) if scripts else {}
    for k, s in scripts.items():
        try:
            if isinstance(edits[k], GateRefused):
                raise edits[k]
            edited = edits[k]
            gated = splice(replies[k], s, edited)
        except GateRefused as e:
            out[k] = {"refused": e.reason}
            continue
        out[k] = {"reply": gated, "sites": facts[k]["sites"], "script_sha256_before": sha256(s),
                  "script_sha256_after": sha256(edited), "reply_sha256_before": sha256(replies[k]),
                  "reply_sha256_after": sha256(gated)}
    return dict(sorted(out.items()))


def gate_reply(reply: str, t: float = T) -> dict:
    got = gate_replies({"r": reply}, t)["r"]
    if "refused" in got:
        raise GateRefused(got["refused"])
    return got


def main() -> int:
    rows = [json.loads(line) for line in sys.stdin if line.strip()]
    for k, v in edit_scripts({r["key"]: r["script"] for r in rows}).items():
        print(json.dumps({"key": k, "refused": v.reason} if isinstance(v, GateRefused) else {"key": k, "edited": v}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
