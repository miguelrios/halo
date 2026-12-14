"""eval-q3b: the eval every Qwen3.8 checkpoint gets, pinned to the baseline that produced COMPARE.md's cells.

    cd halo_env && PYTHONPATH=.:../worlds:../bridge python cards/eval-q3b/evalspec.py spec            # writes spec.json
    ... evalspec.py check-baseline    # replays the baseline through today's eval code, no model, no network
    ... evalspec.py cells <curated stem> <dev stem>       # climb: a checkpoint's dev+train and dev (block 400) evals
    ... evalspec.py cells --mode milestone <curated stem> <heldout stem>   # milestone: adds the held-out families
    ... evalspec.py cells --executors <code stem> <workflow stem> <react stem>   # one base's three executors
    ... evalspec.py cells --final <stem> ...   # the final number: base and final checkpoint, 3 sampling seeds each
    ... evalspec.py pair <parent> <candidate> --dev <parent dev> <candidate dev> --gold <probe.json>
            --gencheck <compare.json> --data_manifest <manifest.json> [...] [--siblings <stem> ...]   # keep rule v2.1
    ... evalspec.py band <stem> <stem> <stem>             # the item-level noise band: base at sampling seeds 0, 1, 2
    ... evalspec.py calibrate-veto <dev> <dev> <dev> --write   # the dev family veto t, base dev at seeds 0, 1, 2
    ... evalspec.py pin-serving <seeded baseline stem>    # pins the serving facts every other eval must match

``spec`` reads the baseline's eval files (meta, argv from the .log, items) and today's ``dataset.eval_rows``; it
refuses to write unless the two agree item for item. ``check-baseline`` runs today's ``lite_eval.run`` with a client
that answers each request with the baseline's stored reply for that exact message list, so every prompt, nudge and
repair message must match byte for byte, then compares the attempts, the final script and every run. The judge and
node adapters refuse: a run whose stored counters show judge or model calls can't be re-executed (the model's logprob
answers aren't stored) and keeps its stored outcome; it is counted, never hidden. ``cells`` checks a checkpoint's eval
meta and items against spec.json and prints its cells, its first-reply cells and its turn counts next to the
baseline's. ``pair`` compares two evals of the same items item by item and run by run (``halo_env.paired``), checks the
guardrails and applies the keep rule (item-level; run-level is reported); ``band`` measures the item-level noise band
the rule needs from >= 3 baseline evals at different sampling seeds. Mode ``climb`` is the dev+train eval only and is the only mode that
makes a keep/revert call; ``milestone`` adds the held-out families, reported, never decided on.
"""
from __future__ import annotations

import argparse
import ast
import collections
import copy
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2]  # halo_env/cards/eval-q3b -> the work tree
SPEC = HERE / "spec.json"
BASE = "results/bakeoff/Qwen-Qwen3.8-27B/"
BASELINE = {"curated": BASE + "codemode__Qwen-Qwen3.8-27B__seed0", "heldout": BASE + "codemode_heldout__Qwen-Qwen3.8-27B__seed0"}
GOLD = BASE + "gold_probe__Qwen-Qwen3.8-27B__seed0.json"
FAMILY_FLAGS = {  # reported beside a family's per-family results on every pair; they change no rule (lead 12-02)
    "bookings.request_from_email": "policy text shared with train (98-word run, contamination 84811a4)",
}
WRAPPERS = (  # a first reply whose whole script is one function (lead 12-02, the item-4 count per executor)
    ("anonymous", re.compile(r"\s*async\s+function\s*\(")),
    ("named", re.compile(r"\s*async\s+function\s+[A-Za-z_$][\w$]*\s*\(")),
    ("arrow", re.compile(r"\s*\(?\s*async\s*(\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>")),
)
GOLD_EXECUTOR = {  # the gold probe's executor, recorded in spec.json beside the evals' (lead 12-02 (ii))
    "executor": "workflow",
    "runs_on": "the AgentRun interpreter: the hand-written gold workflows (worlds/gold/<family>.json) run by "
               "agentrun_bridge.Runner through halo_env.backends.run_on_instance, the served model answering their "
               "model and judge nodes. There is no script, so no compiler and no QuickJS, and no code-mode probe",
    "argv": None,
    "produced_by": "the session's gold step (modal_launch/halo_modal.py _gold_probe_on), as_served and token_strings",
}
SESSION = BASE + "session__Qwen-Qwen3.8-27B.json"
FLOOR = "results/bakeoff/floor.json"
VARIABLE_META = ("model", "base_url_host", "wall_s", "sampling_seed", "session_id")  # may differ per checkpoint; the
# rest must match. session_id: halo_modal.session gives every eval step --session_id, its own launch's 32-hex id (absent
# from sessions before that), so it differs per session by construction, as wall_s does. Lead ruling 23:3xZ: the reader
# (modal_launch/gate_read.py) binds it to the session it reads; check_eval does not.
SERVING_META = ("serving", "serving_reported")  # checked against spec.json ``serving`` (halo_env.serving), not meta_fixed
# What the baseline session's server ran with, beyond what its session file records (modal_launch/halo_modal.py
# serve_remote and MODELS at the session's code head 78cdb4e; the weights' config.json and generation_config.json).
BASELINE_SERVER_FLAGS = ["--enable-prefix-caching", "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs"]
BASELINE_MAX_MODEL_LEN = 32768
BASELINE_DTYPE = "bfloat16"  # no --dtype flag (auto): text_config.dtype of Qwen/Qwen3.8-27B
BASELINE_SAMPLING_DEFAULTS = {"temperature": 1.0, "top_k": 20, "top_p": 0.95}  # vLLM's defaults from generation_config.json
TEMPLATES_IN_IMAGE = "/opt/halo-templates/"  # the Halo checkout's jinja-templates/, mounted there
K = 4
# The expanded dev eval (keep rule v2, lead 12-02): 20 prompt seeds per dev family at eval block 400, no ambiguous
# slice; the dev guardrails read it. Its items are specced before any eval of it exists (team E scores base on it).
DEV_EVAL_SEED = 400
DEV_ARGS = {"--n": ["20"], "--seed": [str(DEV_EVAL_SEED)], "--ambiguous_n": ["0"], "--splits": ["dev"],
            "--tag": ["codemode_dev400__Qwen-Qwen3.8-27B"]}  # fmt: skip
# Two executors of one script (HILLCLIMB.md 4ffe494, the owner 12-02): workflow mode (``--mode emit --format js``, the
# script compiled to an AgentRun workflow) decides; code mode (``--mode codemode``) is the comparison arm, reported
# only. Each code-mode eval has a workflow-mode twin on the same items; a read never crosses executors, and each
# executor has its own bar (band and family veto t), calibrated on its own base evals.
WF_NAMES = {"curated": "curated_wf", "heldout": "heldout_wf", "dev": "dev400_wf"}
DECIDING_EXECUTOR = "workflow"
# The compiler the workflow-mode evals run on: the bridge's vendored stdio host (AgentRun fd651a1507), as
# lite_eval.compiler_meta records it.
COMPILER = {"via": "stdio", "host": "vendor/bin/agentrun-host.mjs",
            "sha256": "a7af9f3e75a5f0f88b9f2a5830477c62b9a2e3fed2902176c1d2a630a058d281",
            "commit": "fd651a1507ab2638d5476723e85756014855f080", "package": "@parcha/agentrun-dsl@0.1.0-beta.80"}  # fmt: skip
MODES = {"climb": ["curated", "dev", WF_NAMES["curated"], WF_NAMES["dev"]],
         "milestone": ["curated", "heldout", WF_NAMES["curated"], WF_NAMES["heldout"]]}
# A third executor, reported only (lead 12-02, executor-question.md's third contrast): ReAct graded as a script is,
# one fresh tool-calling episode per unseen instance (``--mode react --react_instances unseen``). Its evals sit in
# spec.json's ``react`` section, on each code-mode eval's items; it has no keep bar and never decides.
REACT_NAMES = {"curated": "curated_react", "heldout": "heldout_react", "dev": "dev400_react"}
REACT_MAX_TURNS = 12
# Item banks: evals whose items an items manifest lists, in its order (eval --items_manifest), kept in spec.json's
# ``banks`` section so the readers of ``evals`` (the GRPO card's eval exclusion, contamination, team A's collision
# audit) see the climb evals only; with_react merges them for check_eval, which_eval and cells (``cells --mode v3``).
# v3_wf is the v3 judged dev bank, rung 3's bar (team A, results/v3bank/manifest.json at 2c67f44;
# freeze-pins/rung3-v3-calibration-pin.md). It carries two ids hashes, by design: don't "fix" one to the other.
#   ids_sha256           sha256 of the ids SORTED and joined by "\n" (ids_sha256 below): the spec form every gate
#                        (session_gates.item_gate, ids_check, verify_rows) compares, 1d5ab000b058...
#   manifest_ids_sha256  sha256 of canonical JSON of the ids IN MANIFEST ORDER (dataset.canon_sha256): the manifest's
#                        own ``ids_sha256``, reproduced from the runner's rows, 1562a894ea32...
#   items_sha256         sha256 of canonical JSON of the spec items IN MANIFEST ORDER: the manifest's
#                        ``spec_items_sha256``, 446a736d8ea9... (the climb evals' items are sorted by id instead)
# Pinned here from the manifest at 2c67f44, not the manifest file's sha256 or its dataset.py blob (lead 12:29Z).
V3_NAME = "v3_wf"
V3_MODE = "v3"
V3 = {"manifest": "results/v3bank/manifest.json", "commit": "2c67f44",
      "ids_sha256": "1d5ab000b0586ed1fba6c706067b48008982239d43368744ac972f2e5cb26f98",
      "manifest_ids_sha256": "1562a894ea3285cf40f1beebcae8d10ccd9048024226888b46ef042df5cc8fbb",
      "items_sha256": "446a736d8ea97946daed19cdc125a813b01b03e46c02dc1752c5e04bc4af9c4a",
      "n_items": 240, "n_unseen": 960, "worlds_fingerprint": "9858c47c01182e9e"}  # fmt: skip
V3_GOLD = "halo_env/cards/eval-q3b/gold-v3_wf.json"  # the oracle's expected result per (id, seed); spec pins its sha256
# r4_wf is the rung-4 held-out composed bank (team G, results/r4bank/manifest.json at e9bf327, R4SPEC lead 15:43Z): 18
# eval-only fourth-variant families served by halo_env.r4bank_worlds:bank (its own --worlds), 288 items, 1,152 unseen
# worlds. The same three hashes as v3_wf, plus the bank's canon (canon_sha256: dataset.canon_sha256 of
# [[family_id, prompt_seed, unseen_seeds, user_prompt_sha256], ...] in manifest order, team G's 69876e59).
R4_NAME = "r4_wf"
R4_MODE = "r4"
R4 = {"manifest": "results/r4bank/manifest.json", "commit": "e9bf327",
      "ids_sha256": "d4bc1a422d53e5dfbcd24c65d3f73bd47d273975af392b6562d0329d9a6ed7ad",
      "manifest_ids_sha256": "8a170d4bbface048ea3c3162ff696346aba82c6ba55494f27e6269f0841c346e",
      "items_sha256": "b1c9aedfe0ab63166440d83c0583202686c91e2202dc11b2a93e392cacb131f5",
      "canon_sha256": "69876e59f8deda1274efc46429c4beafd76ca18cc969ccba983a92520add0472",
      "n_items": 288, "n_unseen": 1152, "worlds_fingerprint": "9858c47c01182e9e"}  # fmt: skip
R4_GOLD = "halo_env/cards/eval-q3b/gold-r4_wf.json"
R4_WORLDS = "halo_env.r4bank_worlds:bank"
# r5_wf is the rung-5 held-out bank (team G, results/r5bank/manifest.json at 203d1c2, R5-BANK; spec entry by the lead's
# 12-03 09:01Z order): 18 eval-only families served by halo_env.r5bank_worlds:bank, 288 items, 1,152 unseen worlds. The
# same hashes as r4_wf. Its manifest records the halo_worlds tree its generator read (``generator.halo_worlds_tree``)
# instead of a worlds fingerprint, so that tree is what the manifest is checked against; the climb worlds' fingerprint is
# checked as for the other banks.
R5_NAME = "r5_wf"
R5_MODE = "r5"
R5 = {"manifest": "results/r5bank/manifest.json", "commit": "203d1c2",
      "ids_sha256": "37bfe58b87dd6962411f67ae4ed6715b6f9990188eede9bb3e7df64a56cc4629",
      "manifest_ids_sha256": "da4888210107c6580a9b8ebee989fed60af608fd441618c84d676d81e17a76f8",
      "items_sha256": "7a703e49f346bb7d40efde1c031f91fc854c41def30e1bc36029f2c4a8191778",
      "canon_sha256": "7dac23a609879d4949078fd44614a94d20d47db6dc8db478615021b77a5b1fef",
      "n_items": 288, "n_unseen": 1152, "worlds_fingerprint": "9858c47c01182e9e",
      "halo_worlds_tree": "8be764a0c0a64a5588f856880810e61ba607a049"}  # fmt: skip
R5_GOLD = "halo_env/cards/eval-q3b/gold-r5_wf.json"
R5_WORLDS = "halo_env.r5bank_worlds:bank"
BANK_NAMES = {V3_NAME: "workflow", R4_NAME: "workflow", R5_NAME: "workflow"}
BANK_MODES = (V3_MODE, R4_MODE, R5_MODE)
# Per bank: its pins, gold file, mode, tag (for dev400_wf's), worlds (None: the climb worlds), and what it is for.
BANKS = {
    V3_NAME: {"pins": V3, "gold": V3_GOLD, "mode": V3_MODE, "tag": "v3", "worlds": None,
              "use": "rung 3's bar (freeze-pins/rung3-v3-calibration-pin.md): read with cells --mode v3 and verify_rows; no "
                     "model runs on it until rung 2 resolves",
              "baseline": "none yet: calibrated on the parent at sampling seeds 0, 1, 2"},
    R4_NAME: {"pins": R4, "gold": R4_GOLD, "mode": R4_MODE, "tag": "r4", "worlds": R4_WORLDS,
              "use": "rung 4's bar (R4CAL): read with cells --mode r4 and verify_rows",
              "baseline": "none yet: R4BASE, stock P at sampling seeds 0, 1, 2 (Lane E)"},
    R5_NAME: {"pins": R5, "gold": R5_GOLD, "mode": R5_MODE, "tag": "r5", "worlds": R5_WORLDS,
              "use": "rung 5's bar (R5-BANK): read with cells --mode r5 and verify_rows",
              "baseline": "none yet: calibrated on the parent at sampling seeds 0, 1, 2 (calib_v3 --bank r5_wf)"},
}  # fmt: skip


def executor_of(name: str) -> str:
    """``workflow`` for a workflow-mode spec eval (``*_wf``), ``react`` for a react one, ``code`` for a code-mode one."""
    if name in WF_NAMES.values():
        return "workflow"
    if name in REACT_NAMES.values():
        return "react"
    if name in BANK_NAMES:
        return BANK_NAMES[name]
    if name in WF_NAMES:
        return "code"
    raise ValueError(f"no spec eval is named {name!r}")


def base_of(name: str) -> str:
    """The code-mode name of a spec eval (``curated_wf``, ``curated_react`` -> ``curated``)."""
    return next((b for names in (WF_NAMES, REACT_NAMES) for b, w in names.items() if w == name), name)


def eval_name(base: str, executor: str) -> str:
    names = {"code": {b: b for b in WF_NAMES}, "workflow": WF_NAMES, "react": REACT_NAMES}
    if executor not in names:
        raise ValueError(f"no executor {executor!r}")
    return names[executor][base]


def executor_of_meta(meta) -> str | None:
    """The executor an eval ran on, from its meta: codemode is code, emit with the js format is workflow, react on
    the unseen instances is react (react on the target instance alone is none of them)."""
    if meta.get("mode") == "codemode":
        return "code"
    if meta.get("mode") == "emit" and meta.get("format") == "js":
        return "workflow"
    if meta.get("mode") == "react" and meta.get("react_instances") == "unseen":
        return "react"
    return None


def _barred(executor: str) -> None:
    if executor == "react":
        raise SystemExit("react is reported only: it has no keep bar (no band, no family veto t), and none is written")
    if executor not in ("code", "workflow"):
        raise ValueError(f"no executor {executor!r}")


def bar(spec, executor: str) -> dict:
    """The executor's keep-rule bar (``noise_band``, ``family_veto``): code mode's sits in keep_rule itself (written
    first), workflow mode's in keep_rule.workflow. React has none (SystemExit)."""
    _barred(executor)
    rule = spec["keep_rule"]
    return rule if executor == "code" else (rule.get("workflow") or {})


def bar_for_write(spec, executor: str) -> dict:
    _barred(executor)
    rule = spec["keep_rule"]
    return rule if executor == "code" else rule.setdefault("workflow", {})


def with_react(spec) -> dict:
    """``spec`` as cells and pair read it: the react evals beside the others, and in the modes of their code twins;
    the banks' evals (``banks``) beside them too, each in its own mode (v3_wf: ``v3``). Only readers use it; the file
    keeps them in ``react`` and ``banks`` (so readers of ``evals`` see the two scored executors' climb evals)."""
    react = (spec.get("react") or {}).get("evals") or {}
    banks = spec.get("banks") or {}
    if not react and not banks:
        return spec
    modes = {m: {**v, "evals": [*v["evals"], *(REACT_NAMES[b] for b in REACT_NAMES if b in v["evals"])]}
             for m, v in spec["modes"].items()}  # fmt: skip
    for name, ev in banks.items():
        modes[ev["mode"]] = {"evals": [name], "use": ev.get("use", "")}
    return {**spec, "evals": {**spec["evals"], **react, **banks}, "modes": modes}


def react_argv(argv: list[str]) -> list[str]:
    """A code-mode eval's argv for react on its items: ``--mode react --react_instances unseen`` on the lite engine,
    ``--max_turns 12`` (the react cap; the script argv's 2 is its repair turn) and the tag's ``codemode`` prefix for
    ``react``; every other flag kept."""
    out, i = [], 0
    while i < len(argv):
        if argv[i] == "--mode":
            if argv[i + 1] != "codemode":
                raise ValueError(f"not a code-mode argv: --mode {argv[i + 1]}")
            out += ["--mode", "react", "--react_instances", "unseen", "--engine", "lite"]
            i += 2
        elif argv[i] == "--max_turns":
            out += ["--max_turns", str(REACT_MAX_TURNS)]
            i += 2
        elif argv[i] == "--tag":
            out += ["--tag", argv[i + 1].replace("codemode", "react", 1)]
            i += 2
        else:
            out.append(argv[i])
            i += 1
    if "--max_turns" not in out:
        out += ["--max_turns", str(REACT_MAX_TURNS)]
    return out


def workflow_argv(argv: list[str]) -> list[str]:
    """A code-mode eval's argv with ``--mode codemode`` swapped for ``--mode emit --format js`` on the lite engine
    (the one that takes --sampling_seed) and the tag's ``codemode`` prefix for ``emit-js``; every other flag kept."""
    out, i = [], 0
    while i < len(argv):
        if argv[i] == "--mode":
            if argv[i + 1] != "codemode":
                raise ValueError(f"not a code-mode argv: --mode {argv[i + 1]}")
            out += ["--mode", "emit", "--format", "js", "--engine", "lite"]
            i += 2
        elif argv[i] == "--tag":
            out += ["--tag", argv[i + 1].replace("codemode", "emit-js", 1)]
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ids_sha256(ids) -> str:
    """An eval's item identity: sha256 of its item ids, sorted, joined by newlines (UTF-8, no trailing newline).
    spec.json records it per eval with ``n_items``; prompt_parity.item_ids gives the ids from an argv before launch."""
    return sha256("\n".join(sorted(ids)).encode())


def ids_check(spec, name, eps) -> tuple[bool, str]:
    """The eval's item count and ids hash against spec.json's ``name`` eval."""
    want = spec["evals"][name]
    n, got = len(eps), ids_sha256(eps)
    if n == want["n_items"] and got == want["ids_sha256"]:
        return True, f"item ids match ({n}, {got[:12]})"
    return False, f"item ids DIFFER: {n} ids ({got[:12]}), spec {name} has {want['n_items']} ({want['ids_sha256'][:12]})"


def unmatched_ids(spec, eps, meta) -> str:
    """Why an eval names no spec eval: its item count and ids hash beside those of its executor's spec evals."""
    ex = executor_of_meta(meta) if meta is not None else "code"
    evs = ", ".join(f"{n} {ev['n_items']} ({ev['ids_sha256'][:12]})" for n, ev in spec["evals"].items() if executor_of(n) == ex)
    return f"{len(eps)} item ids ({ids_sha256(eps)[:12]}); the {ex} executor's spec evals: {evs or 'none'}"


def path_of(stem: str) -> Path:
    """An eval's stem, relative to the work tree or absolute."""
    return Path(stem) if Path(stem).is_absolute() else WORK / stem


def rel(stem: str) -> str:
    """A stem as spec.json records it: relative to the work tree (never a machine path); refuses one outside it."""
    try:
        return str(path_of(stem).resolve().relative_to(WORK.resolve()))
    except ValueError:
        raise SystemExit(f"{stem}: --write records eval files inside the work tree only") from None


def load(stem: str):
    """``(meta, argv, episodes by id, trajectories by id)``; ``stem`` relative to the work tree or absolute."""
    p = path_of(stem)
    j = json.loads(Path(f"{p}.json").read_text())
    traj = {}
    for line in open(f"{p}.trajectories.jsonl"):
        e = json.loads(line)
        if "id" in e:
            traj[e["id"]] = e
    argv = None
    log = Path(f"{p}.log")
    if log.exists():
        first = log.read_text().split("\n", 1)[0]
        if first.startswith("args: "):
            argv = ast.literal_eval(first[len("args: "):])
    return j["meta"], argv, {r["id"]: r for r in j["episodes"]}, traj


def splits_of(argv: list[str]) -> list[str]:
    from halo_env import eval as halo_eval

    return halo_eval.parse_args(["--base_url", "http://offline.invalid/v1", *argv]).splits


def bank(meta, worlds, splits):
    """Today's eval items for this meta, as the spec records them (the user prompt by its sha256)."""
    from halo_env import dataset
    from halo_env.codemode_mode import CodemodeCore

    core = CodemodeCore(worlds=meta["worlds"], run_judge=_refuse, run_node=_refuse, k_unseen=meta["k_unseen"])
    rows, found = dataset.eval_rows(worlds, splits, meta["n_per_family"], seed=meta["seed"], k_unseen=meta["k_unseen"],
                                    mode="compile", ambiguous_n=meta["ambiguous_n"], format=meta["format"])  # fmt: skip
    items = []
    for row in rows:
        fresh, _ = core.new_record(row["family_id"], row["prompt_seed"], row["unseen_seeds"])
        items.append({"id": row["id"], "family_id": row["family_id"], "split": row["split"], "prompt_seed": row["prompt_seed"],
                      "unseen_seeds": row["unseen_seeds"], "slice": row.get("slice"), "ambiguous": fresh["ambiguous"],
                      "judged": bool(getattr(worlds.get(row["family_id"]), "questions", None)),
                      "user_prompt_sha256": sha256(core.user_prompt(row).encode())})  # fmt: skip
    return sorted(items, key=lambda i: i["id"]), found, core.system_prompt()


def with_args(argv: list[str], replace: dict[str, list[str]]) -> list[str]:
    """``argv`` with each flag in ``replace`` (every occurrence and its values) dropped, then appended with the new
    values."""
    out, skipping = [], False
    for tok in argv:
        if tok.startswith("--"):
            skipping = tok in replace
        if not skipping:
            out.append(tok)
    for flag, values in replace.items():
        out += [flag, *values]
    return out


def item_cells(items, worlds) -> dict:
    """The cell sizes (``items``, ``unseen_n``) an eval of these items has, from the items alone (slice items out, as
    :func:`cells` does)."""
    out = collections.defaultdict(lambda: {"items": 0, "unseen_n": 0})
    for item in items:
        if item["slice"]:
            continue
        family = worlds.get(item["family_id"])
        kind = "judged" if item["judged"] else "plumbing"
        for cut in ("all", "unambiguous"):
            if cut == "unambiguous" and item["ambiguous"]:
                continue
            c = out[f"{cut}|{item['split']}|{kind}"]
            c["items"] += 1
            c["unseen_n"] += K
            c = out[f"{cut}|{item['split']}|{kind}|writes"]
            c["items"] += len(family.sample(item["prompt_seed"]).expected()["writes"]) > 0
            c["unseen_n"] += sum(1 for u in item["unseen_seeds"] if len(family.sample(u).expected()["writes"]) > 0)
    return dict(sorted(out.items()))


def stored_items(eps, traj, worlds):
    """The same item fields, read from an eval's own files. A react item names its unseen instances' prompts (as its
    record has them; :func:`sent_prompts_ok` checks each one sent) in place of the target's, which react never sends."""
    items = []
    for rid, e in traj.items():
        rec = e["record"]
        item = {"id": rid, "family_id": rec["family_id"], "split": e["split"], "prompt_seed": rec["prompt_seed"],
                "unseen_seeds": rec["unseen_seeds"], "slice": eps[rid].get("slice"), "ambiguous": rec.get("ambiguous"),
                "judged": bool(getattr(worlds.get(rec["family_id"]), "questions", None))}  # fmt: skip
        if rec.get("react_instances") == "unseen":
            item["unseen_prompts_sha256"] = rec.get("unseen_prompts_sha256")
        else:
            item["user_prompt_sha256"] = sha256(e["messages"][1]["content"].encode())
        items.append(item)
    return sorted(items, key=lambda i: i["id"])


def sent_prompts_ok(e, system_sha) -> bool:
    """Every conversation of a trajectory opens on the spec's system prompt; a react item's, one per unseen instance
    it ran, each on that instance's own prompt (by the record's ``unseen_prompts_sha256``) and no transcript before it."""
    rec = e.get("record") or {}
    if rec.get("react_instances") != "unseen":
        return sha256(e["messages"][0]["content"].encode()) == system_sha
    want = dict(zip(rec.get("unseen_seeds") or [], rec.get("unseen_prompts_sha256") or []))
    episodes = e.get("episodes") or []
    return bool(episodes) and all(
        len(ep["messages"]) >= 2 and sha256(ep["messages"][0]["content"].encode()) == system_sha
        and ep["messages"][1]["role"] == "user" and sha256(ep["messages"][1]["content"].encode()) == want.get(ep["seed"])
        and sha256(ep["prompt"].encode()) == want.get(ep["seed"])
        for ep in episodes)  # fmt: skip


def react_items(items, worlds):
    """A code-mode eval's items as its react eval records them: the prompt-free fields, and the sha256 of each unseen
    instance's react prompt (what each episode is sent)."""
    from halo_env import backends
    from halo_env.prompt import render_react_user_prompt

    out = []
    for item in items:
        family = worlds.get(item["family_id"])
        prompts = [render_react_user_prompt(backends.task_spec(family, family.sample(int(s)))) for s in item["unseen_seeds"]]
        out.append({**{k: v for k, v in item.items() if k != "user_prompt_sha256"},
                    "unseen_prompts_sha256": [sha256(t.encode()) for t in prompts]})  # fmt: skip
    return out


def full_unseen(eps, traj, worlds) -> dict:
    """Per cell (as :func:`cells` keys them, ``|writes`` cuts left out): the items whose every unseen run passed."""
    out = collections.Counter()
    for rid, ep in eps.items():
        if ep.get("slice") or ep.get("solved") is None:
            continue
        rec = traj[rid]["record"]
        kind = "judged" if getattr(worlds.get(rec["family_id"]), "questions", None) else "plumbing"
        full = round(((ep.get("compile") or {}).get("pass_rate") or 0.0) * K) == K
        for cut in ("all", "unambiguous"):
            if cut == "unambiguous" and rec.get("ambiguous"):
                continue
            out[f"{cut}|{ep['split']}|{kind}"] += full
    return dict(out)


def cells(eps, traj, worlds, runs_of=None):
    """COMPARE.md's cells (results/bakeoff/compare.py and floor.py): slice rows out; kind = judged when the family has
    questions; unseen = round(pass_rate * 4) per item; ``all`` keeps ambiguous items, ``unambiguous`` drops them;
    ``|writes`` keeps runs whose instance expects at least one write. ``runs_of(id)`` overrides the stored runs."""
    out = collections.defaultdict(lambda: {"items": 0, "solved": 0, "unseen": 0, "unseen_n": 0})
    for rid, ep in eps.items():
        if ep.get("slice") or ep.get("solved") is None:
            continue
        rec = traj[rid]["record"]
        family = worlds.get(rec["family_id"])
        kind = "judged" if getattr(family, "questions", None) else "plumbing"
        runs = {x["seed"]: x for x in (runs_of(rid) if runs_of else rec.get("runs") or [])}
        solved = bool(ep["solved"])
        unseen = round(((ep.get("compile") or {}).get("pass_rate") or 0.0) * K)
        for cut in ("all", "unambiguous"):
            if cut == "unambiguous" and rec.get("ambiguous"):
                continue
            c = out[f"{cut}|{ep['split']}|{kind}"]
            c["items"] += 1
            c["solved"] += solved
            c["unseen"] += unseen
            c["unseen_n"] += K
            tgt_w = len(family.sample(rec["prompt_seed"]).expected()["writes"]) > 0
            un_w = [s for s in rec["unseen_seeds"] if len(family.sample(s).expected()["writes"]) > 0]
            c = out[f"{cut}|{ep['split']}|{kind}|writes"]
            c["items"] += tgt_w
            c["solved"] += tgt_w and solved
            c["unseen"] += sum(1 for s in un_w if (runs.get(s) or {}).get("passed"))
            c["unseen_n"] += len(un_w)
    return dict(sorted(out.items()))


def first_reply_of(grader, e, ep):
    """The first reply's own grade (``lite.first_reply_grade``): stored by today's eval; for a file written before it
    was, rebuilt from the stored record and messages. The reply after the system and user turns is the first; a
    length nudge after it means it was cut off, an empty one means it was empty (both unparseable, never checked);
    otherwise it is the record's first attempt. Its tokens are known only when it was the episode's one call."""
    from halo_env import lite
    from halo_env.reward import STAGE_UNPARSEABLE

    if "first_reply" in ep:
        return ep["first_reply"]
    rec, msgs = e.get("record"), e["messages"]
    if rec is None or len(msgs) < 3 or ep.get("invalid") or ep.get("solved") is None:
        return None
    content = msgs[2]["content"] or ""
    cut = len(msgs) > 3 and msgs[3]["role"] == "user" and msgs[3]["content"] == grader.LENGTH_NUDGE
    policy = ep.get("policy") or {}
    tokens = policy.get("completion_tokens") if policy.get("calls") == 1 else None
    if cut or not content.strip():
        first = {"stage": STAGE_UNPARSEABLE, "checked": False, "cut_off": cut, "completion_tokens": tokens}
    else:
        first = {"stage": rec["attempts"][0]["stage"], "checked": True, "cut_off": False, "completion_tokens": tokens}
    return lite.first_reply_grade(grader, rec, first)


def turns_of(grader, e, ep) -> dict:
    """Repair turns and nudges: stored by today's eval; for an older file, counted from its record and messages."""
    if "repair_turns" in ep:
        return {"repair_turns": ep["repair_turns"], "nudges": ep["nudges"]}
    nudges = (grader.LENGTH_NUDGE, grader.EMPTY_NUDGE)
    return {"repair_turns": max(0, len((e.get("record") or {}).get("attempts") or []) - 1),
            "nudges": sum(1 for m in e["messages"][2:] if m["role"] == "user" and m["content"] in nudges)}  # fmt: skip


def first_cells(eps, traj, worlds, grader):
    """``(first-reply cells, turns)``. First-reply cells are COMPARE.md's cells without ``|writes``, with each item
    graded on its first reply alone; ``ungraded`` counts first replies with no pass of their own (a feedback format's
    repair after a run). Turns, per ``split|kind``: summed output tokens and calls, first-reply output tokens over
    the items where they are known, repair turns and nudges."""
    first = collections.defaultdict(lambda: {"items": 0, "solved": 0, "unseen": 0, "unseen_n": 0, "ungraded": 0})
    turns = collections.defaultdict(lambda: {"episodes": 0, "completion_tokens": 0, "calls": 0, "first_reply_tokens": 0,
                                             "first_reply_tokens_n": 0, "repair_turns": 0, "nudges": 0})  # fmt: skip
    for rid, ep in eps.items():
        if ep.get("slice") or ep.get("solved") is None:
            continue
        e = traj[rid]
        rec = e["record"]
        kind = "judged" if getattr(worlds.get(rec["family_id"]), "questions", None) else "plumbing"
        f = first_reply_of(grader, e, ep)
        for cut in ("all", "unambiguous"):
            if cut == "unambiguous" and rec.get("ambiguous"):
                continue
            c = first[f"{cut}|{ep['split']}|{kind}"]
            c["items"] += 1
            c["unseen_n"] += K
            if f is None or f["pass_rate"] is None:
                c["ungraded"] += 1
                continue
            c["solved"] += bool(f["solved"])
            c["unseen"] += round(f["pass_rate"] * K)
        t = turns[f"{ep['split']}|{kind}"]
        policy = ep.get("policy") or {}
        t["episodes"] += 1
        t["completion_tokens"] += int(policy.get("completion_tokens") or 0)
        t["calls"] += int(policy.get("calls") or 0)
        if f is not None and f.get("completion_tokens") is not None:
            t["first_reply_tokens"] += int(f["completion_tokens"])
            t["first_reply_tokens_n"] += 1
        for key, value in turns_of(grader, e, ep).items():
            t[key] += value
    return dict(sorted(first.items())), dict(sorted(turns.items()))


def _refuse(request):
    raise RuntimeError("offline: no model behind this adapter")


def needs_model(run) -> bool:
    c = run.get("counters") or {}
    return bool(c.get("judge_calls") or c.get("model_calls"))


def git(*args) -> str | None:
    """None outside a git checkout (a ``git archive`` export)."""
    p = subprocess.run(["git", "-C", str(WORK), *args], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


# --- spec ------------------------------------------------------------------------------------------------------------


def react_section(spec, worlds) -> tuple[dict, list[str]]:
    """spec.json's ``react`` section: for each code-mode eval, react on its items (``react_argv``), reported only. The
    items are the code eval's (count, ids, every prompt-free field), each naming its unseen instances' react prompts;
    the meta is what ``lite_eval`` writes for that argv (``run_meta``)."""
    from halo_env import eval as halo_eval, lite_eval
    from halo_env.prompt import REACT_SYSTEM_PROMPT

    out, problems = {}, []
    for base, name in REACT_NAMES.items():
        ev = spec["evals"][base]
        argv = react_argv(ev["argv"])
        args = halo_eval.parse_args(["--base_url", "http://offline.invalid/v1", *argv])
        meta = lite_eval.run_meta(args, ev["meta_fixed"]["ambiguous_found"], None)
        items = react_items(ev["items"], worlds)
        if [{k: v for k, v in i.items() if k != "unseen_prompts_sha256"} for i in items] != \
                [{k: v for k, v in i.items() if k != "user_prompt_sha256"} for i in ev["items"]]:  # fmt: skip
            problems.append(f"{name}: its items differ from {base}'s")
        out[name] = {
            "executor": "react", "stem": None, "argv": argv, "splits": ev["splits"],
            "meta_fixed": {k: v for k, v in meta.items() if k not in VARIABLE_META},
            "system_prompt_sha256": sha256(REACT_SYSTEM_PROMPT.encode()), "items_sha256": sha256(canon(items)),
            "items": items, "n_items": len(items), "ids_sha256": ids_sha256(i["id"] for i in items),
            "same_items_as": [base, WF_NAMES[base]], "cell_sizes": item_cells(items, worlds),
            "baseline": "reported only: no keep bar; base is scored on it for executor-question.md's third contrast",
        }  # fmt: skip
        if out[name]["ids_sha256"] != ev["ids_sha256"] or out[name]["n_items"] != ev["n_items"]:
            problems.append(f"{name}: its item ids differ from {base}'s")
    return {"use": "react graded as a script is (one fresh episode per unseen instance, solved when all pass), on each "
                   "code-mode eval's items; reported only (pair prints REPORTED ONLY (react); no band, no veto t); "
                   "`solved` means every unseen instance passed, not the target seed", "evals": out}, problems


def manifest_argv(argv: list[str], manifest: str, tag_as: str = "v3", worlds: str | None = None) -> list[str]:
    """A workflow-mode eval's argv run on an items manifest: its item-choosing flags (--n, --seed, --ambiguous_n)
    dropped, --items_manifest added, the tag's ``dev400`` for ``tag_as``; every other flag (executor, prompt, sampling)
    kept. A bank with its own worlds also gets ``--worlds`` and ``--k_unseen`` (as its run names them)."""
    out = with_args(argv, {"--n": [], "--seed": [], "--ambiguous_n": []})
    out = [t for t in out if t not in ("--n", "--seed", "--ambiguous_n")]
    tag = out.index("--tag")
    out[tag + 1] = out[tag + 1].replace("dev400", tag_as, 1)
    extra = ["--worlds", worlds, "--k_unseen", str(K)] if worlds else []
    return [*out, *extra, "--items_manifest", manifest]


def manifest_items(meta, worlds, manifest) -> tuple[list[dict], str, list[dict]]:
    """``(items, system prompt, rows)`` of an items manifest as the spec records them (:func:`bank`'s fields), in the
    manifest's order: rows from ``dataset.manifest_rows``, which the runner builds too."""
    from halo_env import dataset
    from halo_env.codemode_mode import CodemodeCore

    core = CodemodeCore(worlds=meta["worlds"], run_judge=_refuse, run_node=_refuse, k_unseen=meta["k_unseen"])
    rows = dataset.manifest_rows(worlds, manifest, k_unseen=meta["k_unseen"], mode="compile", format=meta["format"])
    items = []
    for row in rows:
        fresh, _ = core.new_record(row["family_id"], row["prompt_seed"], row["unseen_seeds"])
        items.append({"id": row["id"], "family_id": row["family_id"], "split": row["split"], "prompt_seed": row["prompt_seed"],
                      "unseen_seeds": row["unseen_seeds"], "slice": row.get("slice"), "ambiguous": fresh["ambiguous"],
                      "judged": bool(getattr(worlds.get(row["family_id"]), "questions", None)),
                      "user_prompt_sha256": sha256(core.user_prompt(row).encode())})  # fmt: skip
    return items, core.system_prompt(), rows


def gold_runs(worlds, items) -> list[dict]:
    """The oracle's expected result for every graded run of ``items`` (the target and each unseen seed), from the
    worlds alone: ``{id, role, seed, fingerprint, outcome, expected}``, ``expected`` being ``Instance.expected()``
    (the output and the writes the checker grades), ``outcome`` its class (``backends.outcome_class``), in item order."""
    from halo_env import backends

    out = []
    for item in items:
        family = worlds.get(item["family_id"])
        for role, seed in (("target", item["prompt_seed"]), *(("unseen", u) for u in item["unseen_seeds"])):
            inst = family.sample(seed)
            out.append({"id": item["id"], "role": role, "seed": seed, "fingerprint": inst.fingerprint,
                        "outcome": canon(backends.outcome_class(family, inst)).decode(),
                        "expected": json.loads(json.dumps(inst.expected()))})  # fmt: skip
    return out


def gold_against_manifest(gold, manifest) -> list[str]:
    """Where the worlds' gold and the manifest's own record of each world disagree: fingerprint, outcome and output,
    and for the target the kinds of writes ((op, table), as the manifest records them)."""
    by = {(g["id"], g["seed"]): g for g in gold}
    bad = []
    for item in manifest["items"]:
        g = by[(item["id"], item["prompt_seed"])]
        kinds = sorted([w["op"], w["table"]] for w in {(w["op"], w["table"]): w for w in g["expected"]["writes"]}.values())
        if (g["fingerprint"], g["outcome"], g["expected"]["output"], kinds) != \
                (item["fingerprint"], item["outcome"], item["facts"]["output"], item["facts"]["writes"]):  # fmt: skip
            bad.append(f"{item['id']} target")
        for u in item["unseen"]:
            g = by[(item["id"], u["seed"])]
            if (g["fingerprint"], g["outcome"], g["expected"]["output"]) != (u["fingerprint"], u["outcome"], u["output"]):
                bad.append(f"{item['id']} unseen {u['seed']}")
    return bad


def gold_against_writes(gold, manifest) -> list[str]:
    """Where the worlds' gold and a manifest that records only whether each world expects a write (``prompt_world_writes``,
    ``unseen_writes``: r4bank's form) disagree."""
    writes = {(g["id"], g["seed"]): bool(g["expected"]["writes"]) for g in gold}
    bad = []
    for item in manifest["items"]:
        if writes[(item["id"], item["prompt_seed"])] != item["prompt_world_writes"]:
            bad.append(f"{item['id']} target")
        bad += [f"{item['id']} unseen {u}" for u, w in zip(item["unseen_seeds"], item["unseen_writes"], strict=True) if writes[(item["id"], u)] != w]
    return bad


def banks_section(spec, worlds) -> tuple[dict, dict[str, bytes], list[str]]:
    """spec.json's ``banks`` (:data:`BANKS`) and the bytes of each gold file by path, or the problems that stop the
    write."""
    out, golds, problems = {}, {}, []
    for name, bank in BANKS.items():
        entry, gold_bytes, bank_problems = bank_entry(spec, worlds, name, bank)
        problems += bank_problems
        if entry:
            out[name], golds[bank["gold"]] = entry, gold_bytes
    return out, golds, problems


def bank_entry(spec, worlds, name, bank) -> tuple[dict, bytes | None, list[str]]:
    """One bank's entry and the bytes of its gold file, or the problems that stop the write: the manifest not at its
    pins, items that don't reproduce its spec items hash (or its canon), seeds the derivation doesn't give, worlds at
    another fingerprint, or a gold run the manifest records otherwise. ``worlds`` are the climb worlds (the
    fingerprint's); a bank with its own (``bank["worlds"]``) is rendered and graded through those."""
    from halo_env import backends, dataset, eval as halo_eval, lite_eval

    problems = []
    pins = bank["pins"]
    dev = spec["evals"][WF_NAMES["dev"]]
    manifest = dataset.load_manifest(pins["manifest"])
    if (manifest.get("ids_sha256"), manifest.get("spec_items_sha256")) != (pins["manifest_ids_sha256"], pins["items_sha256"]):
        return {}, None, [f"{name}: the manifest's ids/items hashes are {str(manifest.get('ids_sha256'))[:12]}/"
                          f"{str(manifest.get('spec_items_sha256'))[:12]}, pinned {pins['manifest_ids_sha256'][:12]}/"
                          f"{pins['items_sha256'][:12]}"]  # fmt: skip
    argv = manifest_argv(dev["argv"], pins["manifest"], bank["tag"], bank["worlds"])
    args = halo_eval.parse_args(["--base_url", "http://offline.invalid/v1", *argv])
    meta = {k: v for k, v in lite_eval.run_meta(args, None, COMPILER).items() if k not in VARIABLE_META}
    climb_worlds, worlds = worlds, (backends.load_worlds(bank["worlds"]) if bank["worlds"] else worlds)
    items, system, rows = manifest_items(meta, worlds, manifest)
    ids = [i["id"] for i in items]
    from halo_env import sft_build

    fingerprint = sft_build.worlds_fingerprint(climb_worlds)[:16]
    checks = {
        "items_sha256 (manifest order)": (sha256(canon(items)), pins["items_sha256"]),
        "manifest_ids_sha256 (ordered ids)": (dataset.canon_sha256(ids), pins["manifest_ids_sha256"]),
        "ids_sha256 (sorted, spec)": (ids_sha256(ids), pins["ids_sha256"]),
        "items": (len(items), pins["n_items"]), "unseen seeds": (sum(len(i["unseen_seeds"]) for i in items), pins["n_unseen"]),
        "system prompt (dev400_wf's)": (sha256(system.encode()), dev["system_prompt_sha256"]),
        "worlds fingerprint": (fingerprint, pins["worlds_fingerprint"]),
    }  # fmt: skip
    if "halo_worlds_tree" in pins:  # r5bank's form: the generator records the halo_worlds tree it read
        checks["manifest halo_worlds tree"] = (manifest["generator"].get("halo_worlds_tree"), pins["halo_worlds_tree"])
    else:
        checks["manifest worlds fingerprint"] = (manifest["generator"].get("worlds_fingerprint"), pins["worlds_fingerprint"])
    canon_items = [[i["family_id"], i["prompt_seed"], i["unseen_seeds"], i["user_prompt_sha256"]] for i in items]
    if "canon_sha256" in pins:
        checks["canon_sha256 (the bank's canon)"] = (dataset.canon_sha256(canon_items), pins["canon_sha256"])
        checks["manifest canon_sha256"] = (manifest.get("canon_sha256"), pins["canon_sha256"])
    problems += [f"{name}: {k} is {got}, want {want}" for k, (got, want) in checks.items() if got != want]
    derived = [r["id"] for r in rows if r["unseen_seeds"] != backends.derive_unseen_seeds(r["prompt_seed"], K, family=worlds.get(r["family_id"]))]
    if derived:
        problems.append(f"{name}: {len(derived)} items' unseen seeds are not derive_unseen_seeds' ({derived[:3]})")
    if bank["worlds"] and meta.get("worlds") != bank["worlds"]:
        problems.append(f"{name}: its meta names worlds {meta.get('worlds')!r}, not {bank['worlds']!r}")
    item_keys = ("n_per_family", "seed", "ambiguous_n", "ambiguous_found", *(("worlds",) if bank["worlds"] else ()))
    if {k: v for k, v in meta.items() if k not in (*item_keys, "items_manifest")} != \
            {k: v for k, v in dev["meta_fixed"].items() if k not in item_keys}:  # fmt: skip
        problems.append(f"{name}: its meta differs from dev400_wf's beyond the item choice")
    if problems:
        return {}, None, problems
    gold = gold_runs(worlds, items)
    check = gold_against_writes if "unseen_writes" in (manifest["items"] or [{}])[0] else gold_against_manifest
    problems += [f"{name} gold differs from the manifest: {b}" for b in check(gold, manifest)[:5]]
    gold_bytes = (json.dumps({"eval": name, "worlds_fingerprint": fingerprint, "manifest_ids_sha256": pins["manifest_ids_sha256"],
                              "runs": gold}, indent=0, ensure_ascii=False, sort_keys=True) + "\n").encode()  # fmt: skip
    entry = {
        "executor": "workflow", "mode": bank["mode"], "stem": None, "argv": argv, "splits": args.splits, "meta_fixed": meta,
        "system_prompt_sha256": sha256(system.encode()), "item_order": "manifest", "items_sha256": sha256(canon(items)),
        "items": items, "n_items": len(items), "ids_sha256": ids_sha256(ids),
        "manifest_ids_sha256": dataset.canon_sha256(ids), "cell_sizes": item_cells(items, worlds),
        "manifest": {"path": pins["manifest"], "commit": pins["commit"], "ids_sha256": manifest["ids_sha256"],
                     "spec_items_sha256": manifest["spec_items_sha256"]},
        "gold": {"path": bank["gold"], "sha256": sha256(gold_bytes), "runs": len(gold), "worlds_fingerprint": fingerprint,
                 "what": "Instance.expected() (output and writes) per (id, seed), target and unseen; verify_rows checks "
                         "every graded run's expected values against it"},
        "hashes": "ids_sha256: ids sorted, joined by newlines (the gates' form); manifest_ids_sha256: canonical JSON of "
                  "the ids in manifest order (the manifest's ids_sha256); items_sha256: canonical JSON of the items in "
                  "manifest order (the manifest's spec_items_sha256)",
        "use": bank["use"],
        "baseline": bank["baseline"],
    }  # fmt: skip
    if "canon_sha256" in pins:
        entry["canon_sha256"] = dataset.canon_sha256(canon_items)
    return entry, gold_bytes, problems


def cmd_spec(_args) -> int:
    from halo_env import backends

    worlds = backends.load_worlds("halo_worlds")
    session = json.loads((WORK / SESSION).read_text())
    from halo_env import codemode_mode, paired

    old_serving = json.loads(SPEC.read_text()).get("serving") if SPEC.exists() else None

    grader = codemode_mode.CodemodeCore(run_judge=_refuse, run_node=_refuse)
    spec = {"name": "eval-q3b", "baseline_model": "Qwen/Qwen3.8-27B", "evals": {}, "files": {}}
    problems = []
    for name, stem in BASELINE.items():
        meta, argv, eps, traj = load(stem)
        splits = splits_of(argv)
        items, found, system = bank(meta, worlds, splits)
        if items != stored_items(eps, traj, worlds):
            problems.append(f"{name}: today's items differ from the baseline's")
        if found != meta["ambiguous_found"]:
            problems.append(f"{name}: ambiguous_found differs")
        if any(e["messages"][0]["content"] != system for e in traj.values()):
            problems.append(f"{name}: system prompt differs")
        fixed = {k: v for k, v in meta.items() if k not in VARIABLE_META}
        spec["evals"][name] = {
            "stem": stem, "argv": argv, "splits": splits, "meta_fixed": fixed,
            "system_prompt_sha256": sha256(system.encode()),
            "items_sha256": sha256(canon(items)), "items": items,
            "baseline_cells": cells(eps, traj, worlds),
        }  # fmt: skip
        spec["evals"][name]["baseline_first_reply"], spec["evals"][name]["baseline_turns"] = first_cells(eps, traj, worlds, grader)
        for ext in (".json", ".trajectories.jsonl", ".log", ".md"):
            spec["files"][stem + ext] = sha256((WORK / (stem + ext)).read_bytes())
    from halo_env import eval as halo_eval

    curated = spec["evals"]["curated"]
    argv = with_args(curated["argv"], DEV_ARGS)
    a = halo_eval.parse_args(["--base_url", "http://offline.invalid/v1", *argv])
    dev_meta = {**curated["meta_fixed"], "splits": a.splits, "n_per_family": a.n, "ambiguous_n": a.ambiguous_n, "seed": a.seed}
    items, found, system = bank(dev_meta, worlds, a.splits)
    dev_meta["ambiguous_found"] = found
    if sha256(system.encode()) != curated["system_prompt_sha256"]:
        problems.append("dev: system prompt differs from the curated eval's")
    spec["evals"]["dev"] = {
        "stem": None, "argv": argv, "splits": a.splits, "meta_fixed": dev_meta,
        "system_prompt_sha256": sha256(system.encode()), "items_sha256": sha256(canon(items)), "items": items,
        "cell_sizes": item_cells(items, worlds),
        "baseline": "none yet: base is scored on it at sampling seeds 0, 1, 2 (Lane E)",
    }  # fmt: skip
    for base, wf_name in WF_NAMES.items():
        ev = spec["evals"][base]
        wf_meta = {k: v for k, v in ev["meta_fixed"].items() if k != "codemode"}
        wf_meta.update(mode="emit", format="js", engine="lite", compiler=COMPILER)
        spec["evals"][wf_name] = {
            "executor": "workflow", "stem": None, "argv": workflow_argv(ev["argv"]), "splits": ev["splits"],
            "meta_fixed": wf_meta, "system_prompt_sha256": ev["system_prompt_sha256"], "items_sha256": ev["items_sha256"],
            "items": ev["items"], "cell_sizes": item_cells(ev["items"], worlds),
            "baseline": "none yet: base is scored in workflow mode at sampling seeds 0, 1, 2 (Lane E); the prompts are "
                        "byte-identical to code mode (prompt_parity.py)",
        }  # fmt: skip
    for ev in spec["evals"].values():
        ev["n_items"], ev["ids_sha256"] = len(ev["items"]), ids_sha256(i["id"] for i in ev["items"])
    spec["react"], react_problems = react_section(spec, worlds)
    problems += react_problems
    spec["banks"], gold_files, bank_problems = banks_section(spec, worlds)
    problems += bank_problems
    for path in (GOLD, SESSION):
        spec["files"][path] = sha256((WORK / path).read_bytes())
    spec["server"] = {k: session[k] for k in ("gpu", "server_image", "eval_image", "server_template_kwargs", "server_args",
                                              "js_surface_version", "hybrid")}  # fmt: skip
    spec["serving"] = {"expected": expected_serving(session), "pinned": (old_serving or {}).get("pinned")}
    spec["baseline_code"] = session["code"]
    spec["baseline_steps"] = session["steps"]
    gold = json.loads((WORK / GOLD).read_text())
    spec["gold_probe"] = {"families": gold["families"], "n": gold["n"], "seed": gold["seed"],
                          "seeds": [1_000_000 + gold["seed"] * 10_000 + i for i in range(gold["n"])],
                          "by_family_as_served": gold["as_served"]["by_family"],
                          "judged_families": gold["as_served"]["judged_families"], **GOLD_EXECUTOR}  # fmt: skip
    floor = json.loads((WORK / FLOOR).read_text())["models"]["Qwen3.8-27B"]  # written by floor.py, not by this file
    merged = {**spec["evals"]["curated"]["baseline_cells"], **spec["evals"]["heldout"]["baseline_cells"]}
    if merged != floor:
        problems.append("baseline cells differ from results/bakeoff/floor.json")
    if problems:
        print("\n".join(problems))
        return 1
    spec["modes"] = {
        "climb": {"evals": MODES["climb"], "use": "every keep/revert call: curated (dev + train families) decides on "
                                                    "`all`; dev (block 400) carries the dev guardrails; in workflow "
                                                    "mode (curated_wf, dev400_wf), code mode reported only"},
        "milestone": {"evals": MODES["milestone"], "use": "reported at milestones; held-out never decides a keep/revert call"},
    }
    old = json.loads(SPEC.read_text()) if SPEC.exists() else {}
    old_rule = old.get("keep_rule") or {}
    old_band = old_rule.get("noise_band")
    spec["keep_rule"] = {
        "status": "decided 2026-12-02; v2 ~05:13 UTC, family veto calibrated 05:45 UTC, v2.1 ~07:20 UTC, workflow mode "
                  "decides 08:1x UTC (Miguel; lead; HILLCLIMB.md 4ffe494, research/peers/rungs/round-1-decisions.md)",
        "version": paired.KEEP_RULE_VERSION,
        "executor": f"{DECIDING_EXECUTOR} mode (eval --mode emit --format js, the script compiled to an AgentRun "
                    "workflow) decides; code mode (--mode codemode) is the comparison arm, reported only. A read never "
                    "crosses executors, and each has its own bar from its own 3 base evals: code mode's noise_band and "
                    "family_veto below, workflow mode's in `workflow` (pair and cells read no non-base eval on an "
                    "executor until its bar is frozen)",
        "mode": "climb", "cell": "all", "unit": "item (an item's unseen runs share one script)",
        "read": f"one seed-matched pair decides: parent and candidate both at sampling seed "
                f"{paired.VERDICT_SAMPLING_SEED}, curated and dev block 400; another matched seed is reported only; "
                "unmatched or unseeded seeds are NOT COMPARABLE (pair and cells refuse them)",
        "rule": f"KEEP the candidate only when (i) on the curated eval's `all` (120 main items) items_better > "
                f"items_worse with one-sided exact sign-test p < {paired.KEEP_P} (Holm across siblings read against one "
                f"parent), (ii) items_better - items_worse > noise_band and >= {paired.ITEM_FLOOR}, and (iii) every "
                "guardrail passes; a failed one is REVERT, a missing one (or no band, or no veto t) INCOMPLETE; "
                "otherwise keep the parent. Run-level McNemar and per-cell deltas are reported, never decided on",
        "p": paired.KEEP_P, "item_floor": paired.ITEM_FLOOR,
        # written by `band --write` (item-level, exactly 3 evals at sampling seeds 0, 1, 2) and kept across `spec`
        "noise_band": old_band if (old_band or {}).get("unit") == "item" else None,
        # written once by `calibrate-veto --write` before any candidate is read; frozen
        "family_veto": old_rule.get("family_veto"),
        # workflow mode's bar, written by `band --write` and `calibrate-veto --write` on the workflow-mode base; frozen
        "workflow": old_rule.get("workflow") or {"noise_band": None, "family_veto": None},
        "guardrails": {
            "gold_probe": {"rule": f"the candidate's gold probe (as_served): judged rows >= the baseline's judged passes "
                                   f"minus {paired.GOLD_JUDGED_SLACK} (WARN naming a flipped row), plumbing rows all "
                                   "pass; bound by serving.weights",
                           "baseline_judged": "15/15", "baseline_plumbing": "5/5",
                           "how": "pair --gold <gold_probe json from the candidate's session>"},
            "gencheck": {"rule": "general_check compare (candidate vs base): no clear drop; bound by runs.cand.serving.weights",
                         "how": "pair --gencheck <compare.json>"},
            "contamination": {"rule": "every training-data manifest's gate passes (gate.pass and every section's pass), "
                                      f"with sections {', '.join(paired.CONTAMINATION_SECTIONS)}",
                              "how": "pair --data_manifest <sft_build manifest> [<GRPO card manifest> ...]"},
            "dev_not_worse": {"rule": "dev eval (block 400) items better >= worse (a tie passes); dev p printed",
                              "how": "pair --dev <parent dev> <candidate dev>"},
            "dev_family_veto": {"rule": "no dev family (block 400) with items_worse - items_better >= t; t from "
                                        "family_veto: max(t_null at null false-veto <= 10%, 1 + the largest "
                                        "worse - better in any dev family over the 6 ordered base pairs)", "how": "pair --dev"},
            "do_nothing_floor": {"rule": "per item, passes on its write-expecting unseen runs only (items with none drop "
                                         "out): items_better > items_worse on the curated eval; the no-write half reported",
                                 "how": "from the pair itself"},
        },
    }  # fmt: skip
    spec["final_number_set"] = {
        "eval_seeds": "--seed 900..999",
        "prompt_seeds": [backends.FINAL_PROMPT_SEEDS.start, backends.FINAL_PROMPT_SEEDS.stop],
        "unseen_seeds": [backends.FINAL_UNSEEN_SEEDS.start, backends.FINAL_UNSEEN_SEEDS.stop],
        "way_in": "eval --engine lite --final_number_set --seed 9xx (one run, the final number); every builder and run "
                  "site refuses these seeds otherwise",
    }  # fmt: skip
    for path, data in gold_files.items():
        (WORK / path).write_bytes(data)
    SPEC.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    for name, ev in {**spec["evals"], **spec["banks"]}.items():
        print(name, len(ev["items"]), "items", ev["items_sha256"])
    return 0


# --- check-baseline --------------------------------------------------------------------------------------------------


class ReplayClient:
    """Answers a chat request with the baseline's stored reply for that exact message list; anything else is a miss."""

    def __init__(self, traj, nudge):
        self.by_user = collections.defaultdict(list)
        for e in traj.values():
            self.by_user[e["messages"][1]["content"]].append(e["messages"])
        self.nudge = nudge
        self.misses, self.bodies = [], set()

    def create(self, **body):
        from halo_env.lite import ChatError

        msgs = body.pop("messages")
        self.bodies.add(json.dumps(body, sort_keys=True))
        for stored in self.by_user.get(msgs[1]["content"], []):
            if stored[: len(msgs)] == msgs and len(stored) > len(msgs) and stored[len(msgs)]["role"] == "assistant":
                after = stored[len(msgs) + 1]["content"] if len(stored) > len(msgs) + 1 else None
                return {"choices": [{"message": {"role": "assistant", "content": stored[len(msgs)]["content"]},
                                     "finish_reason": "length" if after == self.nudge else "stop"}], "usage": {}}  # fmt: skip
        self.misses.append(msgs[1]["content"][:80])
        raise ChatError("replay: no stored reply for this message list")


SAME_RUN = ("seed", "role", "status", "passed", "output", "effects")


def _message(error):
    return error.get("message") if isinstance(error, dict) else error


def run_diffs(old, new) -> list[str]:
    d = [k for k in SAME_RUN if old.get(k) != new.get(k)]
    if [(t["name"], t["passed"], t.get("detail")) for t in old.get("tests") or []] != \
       [(t["name"], t["passed"], t.get("detail")) for t in new.get("tests") or []]:  # fmt: skip
        d.append("tests")
    for k in ("effects", "judge_calls", "model_calls", "code_calls"):
        if (old.get("counters") or {}).get(k) != (new.get("counters") or {}).get(k):
            d.append(f"counters.{k}")
    if _message(old.get("error")) != _message(new.get("error")):
        d.append("error")
    return d


def cmd_check_baseline(_args) -> int:
    from halo_env import backends, codemode_mode, js_surface, lite_eval
    from halo_env import eval as halo_eval

    spec = json.loads(SPEC.read_text())
    worlds = backends.load_worlds("halo_worlds")
    grader = codemode_mode.CodemodeCore(run_judge=_refuse, run_node=_refuse)
    report = {"work_head": git("rev-parse", "HEAD"), "halo_env_head": git("log", "-1", "--format=%H", "--", "halo_env"),
              "evals": {}, "ok": True}  # fmt: skip
    for name, stem in BASELINE.items():
        meta, argv, eps, traj = load(stem)
        args = halo_eval.parse_args(["--base_url", "http://offline.invalid/v1", *argv])
        client = ReplayClient(traj, js_surface.LENGTH_NUDGE)
        with mock.patch.object(codemode_mode, "adapters_for", lambda a: (_refuse, _refuse)):
            new = lite_eval.run(args, client=client)
        r = {"meta_diffs": sorted(k for k in set(meta) | set(new["meta"]) if k not in VARIABLE_META and meta.get(k) != new["meta"].get(k)),
             "policy_request": [json.loads(b) for b in sorted(client.bodies)], "replay_misses": len(client.misses),
             "items": 0, "crashed": [], "messages_differ": [], "attempts_differ": [], "script_differ": [], "run_diffs": [],
             "runs": 0, "runs_re_executed": 0, "runs_kept_model_calls": 0, "ladder_differ": [],
             "re_executed_by_cell": collections.Counter(), "kept_by_cell": collections.Counter(),
             "first_reply_checked": 0, "first_reply_differ": [], "first_equals_final_checked": 0}  # fmt: skip
        new_traj = {t["id"]: t for t in new["_trajectories"]}
        merged = {}
        for rid, e in traj.items():
            r["items"] += 1
            t, old = new_traj[rid], e["record"]
            if "record" not in t:  # the episode raised (lite.run_rows logs it)
                r["crashed"].append(rid)
                merged[rid] = old
                continue
            nrec = t["record"]
            # today's stored first-reply grade and turn counts against the rebuild from the baseline's files (the
            # judged runs of a first reply that ran are replayed without a judge, so those are left out)
            rebuilt = first_reply_of(grader, e, eps[rid])
            judged_runs = any(needs_model(x) for x in old.get("runs") or [])
            if rebuilt is not None and not (rebuilt["stage"] == "ran" and judged_runs):
                r["first_reply_checked"] += 1
                drop = ("completion_tokens",)
                now = {k: v for k, v in (nrec.get("first_reply") or {}).items() if k not in drop}
                if now != {k: v for k, v in rebuilt.items() if k not in drop} or \
                        turns_of(grader, e, eps[rid]) != {"repair_turns": nrec.get("repair_turns"), "nudges": nrec.get("nudges")}:
                    r["first_reply_differ"].append(rid)
            if rebuilt is not None and (eps[rid].get("policy") or {}).get("calls") == 1:
                r["first_equals_final_checked"] += 1  # one reply, nothing after it: its grade is the episode's
                if (rebuilt["pass_rate"], rebuilt["solved"]) != ((eps[rid].get("compile") or {}).get("pass_rate"), eps[rid]["solved"]):
                    r["first_reply_differ"].append(rid + " (one call, first != final)")
            if t["messages"] != e["messages"]:
                r["messages_differ"].append(rid)
            if nrec.get("attempts") != old.get("attempts") or nrec.get("final_stage") != old.get("final_stage"):
                r["attempts_differ"].append(rid)
            if nrec.get("script") != old.get("script"):
                r["script_differ"].append(rid)
            runs = []
            kind = "judged" if getattr(worlds.get(old["family_id"]), "questions", None) else "plumbing"
            cell = f"{e['split']}|{kind}" + ("|slice" if eps[rid].get("slice") else "")
            new_runs = nrec.get("runs") or []
            for i, run in enumerate(old.get("runs") or []):
                r["runs"] += 1
                if needs_model(run):
                    r["runs_kept_model_calls"] += 1
                    r["kept_by_cell"][cell + "|" + run["role"]] += 1
                    runs.append(run)
                    continue
                r["runs_re_executed"] += 1
                r["re_executed_by_cell"][cell + "|" + run["role"]] += 1
                if i >= len(new_runs):  # today's episode never ran this seed (it ended before running the script)
                    r["run_diffs"].append({"id": rid, "seed": run["seed"], "diffs": ["missing"]})
                    runs.append(run)
                    continue
                d = run_diffs(run, new_runs[i])
                if d:
                    r["run_diffs"].append({"id": rid, "seed": run["seed"], "diffs": d})
                runs.append(new_runs[i])
            rec = copy.deepcopy(old)
            rec["runs"] = runs
            if old.get("runs") is not None:
                grader.grade(rec)
                if rec["ladder"] != old.get("ladder"):
                    r["ladder_differ"].append(rid)
            merged[rid] = rec
        eps2 = {}
        for rid, ep in eps.items():
            rec = merged[rid]
            target = [x for x in rec.get("runs") or [] if x["role"] == "target"]
            eps2[rid] = {**ep, "solved": bool(target and target[0]["passed"]) if ep.get("solved") is not None else None,
                         "compile": {**(ep.get("compile") or {}), "pass_rate": (rec.get("ladder") or {}).get("pass_rate", 0.0)}}  # fmt: skip
        traj2 = {rid: {**e, "record": merged[rid]} for rid, e in traj.items()}
        got = cells(eps2, traj2, worlds)
        r["cells_equal_baseline"] = got == spec["evals"][name]["baseline_cells"]
        r["cell_diffs"] = {k: [spec["evals"][name]["baseline_cells"].get(k), got.get(k)]
                           for k in set(got) | set(spec["evals"][name]["baseline_cells"])
                           if got.get(k) != spec["evals"][name]["baseline_cells"].get(k)}  # fmt: skip
        r["re_executed_by_cell"], r["kept_by_cell"] = dict(sorted(r["re_executed_by_cell"].items())), dict(sorted(r["kept_by_cell"].items()))
        bad = r["meta_diffs"] or r["replay_misses"] or r["crashed"] or r["messages_differ"] or r["attempts_differ"] or r["script_differ"] \
            or r["run_diffs"] or r["ladder_differ"] or not r["cells_equal_baseline"] or r["first_reply_differ"]  # fmt: skip
        report["ok"] = report["ok"] and not bad
        report["evals"][name] = r
    report["gold_plumbing"] = gold_plumbing(worlds)
    report["ok"] = report["ok"] and not report["gold_plumbing"]["diffs"]
    print(json.dumps(report, indent=1, default=str))
    return 0 if report["ok"] else 1


def gold_plumbing(worlds) -> dict:
    """The gold probe's rows that made no judge or model call, re-run through today's bridge Runner."""
    from agentrun_bridge import Runner
    from halo_env import backends

    gold = json.loads((WORK / GOLD).read_text())["as_served"]["rows"]
    runner = Runner()
    out = {"rows": 0, "re_executed": 0, "diffs": []}
    for row in gold:
        out["rows"] += 1
        if needs_model(row):
            continue
        wf = json.loads((WORK / "worlds" / "gold" / f"{row['family_id']}.json").read_text())
        r = backends.run_on_instance(runner, wf, worlds.get(row["family_id"]), row["seed"], role="target",
                                     run_node=_refuse, run_judge=_refuse, limits={"timeout_s": 180})  # fmt: skip
        out["re_executed"] += 1
        if (r.status, r.passed, r.counters.get("effects")) != (row["status"], row["passed"], row["counters"]["effects"]):
            out["diffs"].append({"family_id": row["family_id"], "seed": row["seed"], "stored": [row["status"], row["passed"]],
                                 "now": [r.status, r.passed]})  # fmt: skip
    return out


# --- cells, pair, band ------------------------------------------------------------------------------------------------


def which_eval(spec, eps, traj, worlds, meta=None) -> str | None:
    """The spec eval whose items these are, on the executor ``meta`` ran (code mode when no meta is given): first by item
    count and ids hash, then by the items sha. None when the items match no eval or the meta names neither executor."""
    ex = "code" if meta is None else executor_of_meta(meta)
    ids = ids_sha256(eps)
    candidates = [name for name, ev in spec["evals"].items()
                  if executor_of(name) == ex and ev["ids_sha256"] == ids and ev["n_items"] == len(eps)]  # fmt: skip
    if not candidates:  # the item set (count and ids) is no spec eval's: its items are not read
        return None
    stored = stored_items(eps, traj, worlds)
    got = sha256(canon(stored))
    for name in candidates:
        want = spec["evals"][name]
        if want.get("item_order") == "manifest":  # a bank's items hash in its manifest's order, not sorted by id
            at = {i["id"]: n for n, i in enumerate(want["items"])}
            if want["items_sha256"] == sha256(canon(sorted(stored, key=lambda i: at[i["id"]]))):
                return name
        elif want["items_sha256"] == got:
            return name
    return None


def expected_serving(session) -> dict:
    """The baseline's serving facts as its session file and the launch code of its code head give them (no weights:
    those are recorded by the first seeded baseline eval, ``pin-serving``)."""
    import os
    import re

    from halo_env import serving

    args = session["server_args"]
    template = args[args.index("--chat-template") + 1]
    if not template.startswith(TEMPLATES_IN_IMAGE):
        raise SystemExit(f"chat template {template} is not under {TEMPLATES_IN_IMAGE}")
    halo_root = Path(os.environ.get("HALO_ROOT", WORK.parent / "halo"))
    version = re.fullmatch(r".*:vllm-([0-9.]+)-.*", session["server_image"])
    if version is None:
        raise SystemExit(f"no vLLM version in the server image {session['server_image']}")
    launch = [*BASELINE_SERVER_FLAGS, "--default-chat-template-kwargs", json.dumps(session["server_template_kwargs"]), *args]
    return {"served_model_name": session["model"], "dtype": BASELINE_DTYPE, "max_model_len": BASELINE_MAX_MODEL_LEN,
            "vllm_version": version.group(1),
            "chat_template_sha256": sha256((halo_root / "jinja-templates" / template[len(TEMPLATES_IN_IMAGE):]).read_bytes()),
            "sampling_defaults": BASELINE_SAMPLING_DEFAULTS, "launch_args": serving.normalize_args(launch)}  # fmt: skip


def serving_check(spec, name, stem, meta) -> tuple[bool, str]:
    """The eval's serving facts against spec.json's pinned ones, all but the weights. The baseline's own files (by
    sha256) predate the facts and pass; any other eval needs facts, and a pin to compare them with."""
    from halo_env import serving

    own = spec["evals"][name]["stem"]
    if own and sha256(Path(f"{path_of(stem)}.json").read_bytes()) == spec["files"].get(own + ".json"):
        return True, "serving: the baseline's own file"
    pinned = (spec.get("serving") or {}).get("pinned")
    if pinned is None:
        return False, "serving: NOT PINNED (evalspec.py pin-serving <seeded baseline stem>), so nothing compares"
    diffs = serving.differences(meta.get("serving"), pinned["facts"])
    if diffs:
        return False, f"serving DIFFERS: {', '.join(diffs)}"
    return True, f"serving matches (weights {meta['serving']['weights']})"


def check_eval(spec, name, stem, worlds, *, check_serving=True, loaded=None):
    """``(ok, one-line report, (meta, eps, traj))``: the eval's meta (all but VARIABLE_META), items, system prompt and
    cell sizes match spec.json's ``name`` eval, and it has no invalid or errored episode (the baseline has none).
    ``loaded``: ``(meta, eps, traj)`` already read (and verified) by the caller, checked instead of reading the files
    again (Peer 0053a); its result's records are those."""
    if loaded is not None:
        meta, eps, traj = loaded
    else:
        meta, _argv, eps, traj = load(stem)
    want = spec["evals"][name]
    ids_ok, ids_line = ids_check(spec, name, eps)
    if not ids_ok:  # the wrong item set: nothing else about it is read
        return False, f"{name} {stem}: model {meta.get('model')}, sampling_seed {meta.get('sampling_seed')}; {ids_line}", (meta, eps, traj)
    diffs = sorted(k for k in set(meta) | set(want["meta_fixed"])
                   if k not in VARIABLE_META + SERVING_META and meta.get(k) != want["meta_fixed"].get(k))  # fmt: skip
    serving_ok, serving_line = serving_check(spec, name, stem, meta) if check_serving else (True, "serving: not checked")
    items_ok = which_eval(spec, eps, traj, worlds, meta) == name
    if want.get("item_order") == "manifest":  # and the file holds them in the manifest's order
        items_ok = items_ok and list(eps) == list(traj) == [i["id"] for i in want["items"]]
    system_ok = all(sent_prompts_ok(e, want["system_prompt_sha256"]) for e in traj.values())
    errored = sum(1 for r in eps.values() if r.get("solved") is None) + sum(1 for e in traj.values() if "record" not in e)
    invalid = sum(1 for r in eps.values() if r.get("invalid"))
    got = cells(eps, traj, worlds) if not errored else {}
    sizes = sorted(k for k, base in (want.get("baseline_cells") or want["cell_sizes"]).items()
                   if (got.get(k) or {}).get("items") != base["items"] or (got.get(k) or {}).get("unseen_n") != base["unseen_n"])
    line = (f"{name} {stem}: model {meta.get('model')}, sampling_seed {meta.get('sampling_seed')}; meta "
            f"{'matches' if not diffs else 'DIFFERS: ' + ', '.join(diffs)}; items {'match' if items_ok else 'DIFFER'}: "
            f"items sha (ordered) {want['items_sha256'][:12]}, ids_sha256 (sorted, spec) {ids_sha256(eps)[:12]}; "
            f"system prompt {'matches' if system_ok else 'DIFFERS'}; errored {errored}, "
            f"invalid {invalid}" + (f"; cell sizes DIFFER: {', '.join(sizes)}" if sizes else "") + f"; {serving_line}")  # fmt: skip
    ok = not diffs and items_ok and system_ok and not errored and not invalid and not sizes and serving_ok
    return ok, line, (meta, eps, traj)


def _mode_evals(spec, mode, stems, worlds):
    """``[(name, stem)]``: each stem named by its items, every one an eval of ``mode`` and none twice; None (after
    saying why) when the stems don't fit the mode."""
    names = spec["modes"][mode]["evals"]
    got = []
    for stem in stems:
        meta, _argv, eps, traj = load(stem)
        name = which_eval(spec, eps, traj, worlds, meta)
        if name is None:
            print(f"{stem}: NOT COMPARABLE: matches no spec eval: {unmatched_ids(spec, eps, meta)}")
            return None
        if name not in names:
            print(f"{stem}: the {name} eval; --mode {mode} takes {', '.join(names)}"
                  + ("; held-out is milestone only (--mode milestone)" if mode == "climb" else ""))  # fmt: skip
            return None
        got.append((name, stem))
    if len({n for n, _s in got}) != len(got):
        print(f"one stem per eval: got {', '.join(n for n, _s in got)}")
        return None
    return got


def cmd_cells(args) -> int:
    from halo_env import backends, codemode_mode

    if args.final:
        if args.executors or args.mode != "climb":
            raise SystemExit("cells --final takes final-number-set evals alone: no --executors, no --mode")
        return cmd_final(args.stems)
    spec = with_react(json.loads(SPEC.read_text()))
    if args.executors:
        return cmd_executors(spec, args.stems)
    worlds = backends.load_worlds("halo_worlds")
    grader = codemode_mode.CodemodeCore(run_judge=_refuse, run_node=_refuse)
    refused = veto_gate(spec, args.stems)
    if refused:
        print(refused)
        return 1
    pairs = _mode_evals(spec, args.mode, args.stems, worlds)
    if pairs is None:
        return 2
    ok = True
    for name, stem in pairs:
        good, line, (_meta, eps, traj) = check_eval(spec, name, stem, worlds)
        print(line)
        ok = ok and good
        if not good:
            continue
        if executor_of(name) != DECIDING_EXECUTOR:
            print(f"  {executor_of(name)} mode: comparison arm, reported only")
        print(_conduct_line("conduct", conduct(eps, traj, worlds)))
        want = spec["evals"][name]
        got = cells(eps, traj, worlds)
        if not want.get("baseline_cells"):  # the dev eval: specced before any baseline of it
            for key, g in got.items():
                print(f"  {key:42s} unseen {g['unseen']}/{g['unseen_n']}  solved {g['solved']}/{g['items']}  (no baseline cells)")
            continue
        seed, base_seed = _meta.get("sampling_seed"), _baseline_seed(want)
        if seed is None or seed != base_seed:  # keep rule v2.1: only a seed-matched pair is read
            print(f"  reported only: sampling seed {seed} is not the baseline cells' ({base_seed}, "
                  f"{want['stem']}), so no comparison is printed (a seed-matched read: evalspec.py pair)")  # fmt: skip
            for key, g in got.items():
                print(f"  {key:42s} unseen {g['unseen']}/{g['unseen_n']}  solved {g['solved']}/{g['items']}")
            continue
        first, turns = first_cells(eps, traj, worlds, grader)
        for key, base in want["baseline_cells"].items():
            g = got.get(key, {})
            print(f"  {key:42s} unseen {g.get('unseen')}/{g.get('unseen_n')} (baseline {base['unseen']}/{base['unseen_n']})"
                  f"  solved {g.get('solved')}/{g.get('items')} (baseline {base['solved']}/{base['items']})")  # fmt: skip
        print("  first reply alone:")
        for key, base in want["baseline_first_reply"].items():
            g = first.get(key, {})
            print(f"  {key:42s} unseen {g.get('unseen')}/{g.get('unseen_n')} (baseline {base['unseen']}/{base['unseen_n']})"
                  f"  solved {g.get('solved')}/{g.get('items')} (baseline {base['solved']}/{base['items']})"
                  + (f"  ungraded {g['ungraded']}" if g.get("ungraded") else ""))  # fmt: skip
        print("  turns (per episode; first-reply tokens over the episodes where they are known):")
        for key, base in want["baseline_turns"].items():
            print(f"  {key:42s} {_turns_line(turns.get(key))}  (baseline {_turns_line(base)})")
    if args.mode == "milestone":
        print("milestone: held-out cells are reported, never used for a keep/revert call")
    if not ok:
        print("NOT COMPARABLE: the eval differs from spec.json")
    return 0 if ok else 1


def cmd_executors(spec, stems) -> int:
    """Base evals of one item set on the three executors (code, workflow, react), side by side: per cell, unseen pass
    and the items at 4/4 unseen. Each is checked against its spec eval first; reported only, and no shared ``solved``
    row (code and workflow mode's is the target seed, react's is all unseen instances)."""
    from halo_env import backends

    worlds = backends.load_worlds("halo_worlds")
    got, ok = {}, True
    for stem in stems:
        meta, _argv, eps, traj = load(stem)
        name = which_eval(spec, eps, traj, worlds, meta)
        if name is None:
            print(f"{stem}: NOT COMPARABLE: matches no spec eval: {unmatched_ids(spec, eps, meta)}")
            return 2
        good, line, (_m, eps, traj) = check_eval(spec, name, stem, worlds)
        print(line)
        ok = ok and good
        got[executor_of(name)] = (name, meta, cells(eps, traj, worlds), full_unseen(eps, traj, worlds))
    if sorted(got) != ["code", "react", "workflow"] or len(stems) != 3:
        print(f"--executors takes one eval per executor (code, workflow, react); got {', '.join(sorted(got))}")
        return 2
    if len({base_of(n) for n, *_r in got.values()}) != 1:
        print(f"--executors takes one item set: got {', '.join(n for n, *_r in got.values())}")
        return 2
    seeds = {ex: m.get("sampling_seed") for ex, (_n, m, _c, _f) in got.items()}
    weights = {ex: (m.get("serving") or {}).get("weights") for ex, (_n, m, _c, _f) in got.items()}
    if not ok:
        print("NOT COMPARABLE: an eval differs from spec.json")
        return 1
    order = ("code", "workflow", "react")
    print(f"executors side by side, {base_of(got['code'][0])} items (reported only; sampling seeds "
          f"{', '.join(f'{ex} {seeds[ex]}' for ex in order)}; weights {', '.join(f'{ex} {weights[ex]}' for ex in order)})")
    if len(set(seeds.values())) != 1 or len(set(weights.values())) != 1:
        print("  NOTE: the three evals differ in sampling seed or weights; the executors are not the only difference")
    for key in got["code"][2]:
        if key.endswith("|writes"):
            continue
        cols = "  ".join(f"{ex} {got[ex][2].get(key, {}).get('unseen')}/{got[ex][2].get(key, {}).get('unseen_n')}"
                         f" ({got[ex][3].get(key, 0)} at 4/4)" for ex in order)  # fmt: skip
        print(f"  {key:30s} unseen pass: {cols}")
    return 0


def _system_sha(e):
    """The system prompt a trajectory opened on (a react trajectory: its first episode's)."""
    msgs = e["messages"] if "messages" in e else ((e.get("episodes") or [{}])[0].get("messages") or [])
    return sha256(msgs[0]["content"].encode()) if msgs else None


def cmd_final(stems) -> int:
    """The final number's cells (``cells --final``), from the eval files alone: no spec.json lookup, since the
    final-number set's items are in no spec eval. Every stem must be a ``--final_number_set`` eval whose items all
    lie in the held-back seeds; evals are grouped by executor and splits, and within a group they must share items,
    system prompt and every meta field but the model, weights, host, wall time and sampling seed. Prints each eval's
    cells per sampling seed and their total over the seeds, per weights; no keep call. Exit 2 on a refused stem, 1 when a
    group isn't comparable or an eval has errored or invalid episodes (its cells are still printed)."""
    from halo_env import backends

    loaded = []
    for stem in stems:
        meta, _argv, eps, traj = load(stem)
        if meta.get("final_number_set") is not True:
            print(f"{stem}: REFUSED: not a final-number-set eval (meta.final_number_set is not true)")
            return 2
        outside = sorted({str(r["prompt_seed"]) for r in (e["record"] for e in traj.values() if "record" in e)
                          if int(r["prompt_seed"]) not in backends.FINAL_PROMPT_SEEDS}
                         | {str(s) for e in traj.values() if "record" in e for s in e["record"]["unseen_seeds"]
                            if int(s) not in backends.FINAL_UNSEEN_SEEDS})  # fmt: skip
        if outside:
            print(f"{stem}: REFUSED: marked final_number_set, but seeds {', '.join(outside[:5])} are not held back")
            return 2
        ex = executor_of_meta(meta)
        if ex is None or meta.get("k_unseen") != K:
            print(f"{stem}: REFUSED: executor {ex} (mode {meta.get('mode')}, format {meta.get('format')}), k_unseen "
                  f"{meta.get('k_unseen')}: the cells need a known executor and {K} unseen runs per item")  # fmt: skip
            return 2
        loaded.append((stem, meta, eps, traj, ex))
    worlds = {name: backends.load_worlds(name) for name in {m["worlds"] for _s, m, *_r in loaded}}
    groups = collections.defaultdict(list)
    for row in loaded:
        groups[(row[4], tuple(row[1].get("splits") or []))].append(row)
    ok = True
    for (ex, splits), rows in groups.items():
        stem0, meta0, eps0, traj0, _ex = rows[0]
        w = worlds[meta0["worlds"]]
        items0, sys0 = stored_items(eps0, traj0, w), {_system_sha(e) for e in traj0.values()}
        fixed0 = {k: v for k, v in meta0.items() if k not in VARIABLE_META + SERVING_META}
        print(f"final number, {ex} executor ({'deciding' if ex == DECIDING_EXECUTOR else 'reported only'}), splits "
              f"{', '.join(splits)}, eval seed {meta0.get('seed')}: {len(items0)} items, ids_sha256 {ids_sha256(eps0)[:12]} "
              "(from the eval files; no spec lookup)")  # fmt: skip
        bad, by_weights, seen = [], collections.defaultdict(list), set()
        for stem, meta, eps, traj, _ex in rows:
            fixed = {k: v for k, v in meta.items() if k not in VARIABLE_META + SERVING_META}
            diffs = sorted(k for k in set(fixed) | set(fixed0) if fixed.get(k) != fixed0.get(k))
            if diffs:
                bad.append(f"{stem}: meta differs from {stem0}: {', '.join(diffs)}")
            if stored_items(eps, traj, w) != items0:
                bad.append(f"{stem}: items differ from {stem0}'s")
            if {_system_sha(e) for e in traj.values()} != sys0 or len(sys0) != 1:
                bad.append(f"{stem}: system prompt differs from {stem0}'s, or isn't one prompt")
            label = (meta.get("serving") or {}).get("weights") or f"model {meta.get('model')}"
            if (label, meta.get("sampling_seed")) in seen:
                bad.append(f"{stem}: a second eval of {label} at sampling seed {meta.get('sampling_seed')}")
            seen.add((label, meta.get("sampling_seed")))
            errored = sum(1 for r in eps.values() if r.get("solved") is None) + sum(1 for e in traj.values() if "record" not in e)
            invalid = sum(1 for r in eps.values() if r.get("invalid"))
            print(f"  {stem}: {label}, sampling_seed {meta.get('sampling_seed')}; errored {errored}, invalid {invalid}")
            ok = ok and not errored and not invalid
            with backends.final_number_set():
                got = cells(eps, traj, w)
            by_weights[label].append((meta.get("sampling_seed"), got))
        if bad:
            print("  NOT COMPARABLE: " + "; ".join(bad))
            ok = False
            continue
        if ex == "react":
            print("  react: solved = every unseen instance passed (the target is never sent)")
        keys = sorted({k for runs in by_weights.values() for _s, got in runs for k in got})
        for key in keys:
            for label, runs in by_weights.items():
                runs = sorted(runs, key=lambda r: (r[0] is None, r[0] or 0))
                cs = [got.get(key, {}) for _s, got in runs]
                seeds = ", ".join(f"ss{s}" for s, _g in runs)
                unseen = " ".join(f"{c.get('unseen', 0)}/{c.get('unseen_n', 0)}" for c in cs)
                solved = " ".join(f"{c.get('solved', 0)}/{c.get('items', 0)}" for c in cs)
                total = (f"; over {len(runs)} seeds unseen {sum(c.get('unseen', 0) for c in cs)}/"
                         f"{sum(c.get('unseen_n', 0) for c in cs)}, solved {sum(c.get('solved', 0) for c in cs)}/"
                         f"{sum(c.get('items', 0) for c in cs)}") if len(runs) > 1 else ""  # fmt: skip
                print(f"  {key:34s} {label} ({seeds}): unseen {unseen}  solved {solved}{total}")
    if not ok:
        print("final cells INCOMPLETE or NOT COMPARABLE: see above")
    return 0 if ok else 1


def _baseline_seed(want):
    """The sampling seed of the eval the spec's baseline cells were measured on (None: unseeded)."""
    return json.loads(Path(f"{path_of(want['stem'])}.json").read_text())["meta"].get("sampling_seed")


def _turns_line(t) -> str:
    if not t:
        return "-"
    n = t["episodes"]
    ft = f"{t['first_reply_tokens'] / t['first_reply_tokens_n']:.0f}" if t["first_reply_tokens_n"] else "-"
    return (f"out tokens {t['completion_tokens'] / n:.0f}, first reply {ft} (n={t['first_reply_tokens_n']}), calls "
            f"{t['calls'] / n:.2f}, repair turns {t['repair_turns']}, nudges {t['nudges']}")  # fmt: skip


def writes_oracle(worlds):
    """``writes(family_id, seed)``: whether that instance expects at least one write (the do-nothing floor's split)."""
    memo = {}

    def writes(fid, seed):
        if (fid, seed) not in memo:
            memo[(fid, seed)] = len(worlds.get(fid).sample(seed).expected()["writes"]) > 0
        return memo[(fid, seed)]

    return writes


def _pair(spec, worlds, a_stem, b_stem, mode, *, want=None, writes=None):
    """``(name, compare result, (meta A, meta B), (cells A, cells B))`` after checking both evals against the spec and
    against their own cells: each eval's passed unseen runs (``both + lost`` for A, ``both + gained`` for B) must equal
    its cells' unseen count. ``want``: the spec eval both must be."""
    from halo_env import paired

    checked = []
    for stem in (a_stem, b_stem):
        meta, _argv, eps, traj = load(stem)
        name = which_eval(spec, eps, traj, worlds, meta)
        if name is None:
            raise SystemExit(f"NOT COMPARABLE: {stem}: its items and executor (mode {meta.get('mode')}, format "
                             f"{meta.get('format')}) match no spec eval: {unmatched_ids(spec, eps, meta)}")  # fmt: skip
        if name not in spec["modes"][mode]["evals"]:
            raise SystemExit(f"{stem} is the {name} eval: --mode {mode} doesn't use it (held-out is milestone only)")
        if want is not None and name != want:
            raise SystemExit(f"{stem} is the {name} eval, not the {want} eval")
        good, line, data = check_eval(spec, name, stem, worlds)
        print(line)
        if not good:
            raise SystemExit("NOT COMPARABLE: the eval differs from spec.json")
        checked.append((name, data))
    (name, (meta_a, a_eps, a_traj)), (name_b, (meta_b, b_eps, b_traj)) = checked
    if base_of(name) == base_of(name_b) and executor_of(name) != executor_of(name_b):
        raise SystemExit(f"NOT COMPARABLE: {a_stem} ran on the {executor_of(name)} executor, {b_stem} on the "
                         f"{executor_of(name_b)} executor; a read stays within one executor")  # fmt: skip
    if name != name_b:
        raise SystemExit(f"the two evals are different spec evals ({name}, {name_b})")
    out = paired.compare(a_eps, a_traj, b_eps, b_traj, judged=lambda fid: bool(getattr(worlds.get(fid), "questions", None)),
                         writes=writes)  # fmt: skip
    cab = []
    for label, eps, traj, passed in (("A", a_eps, a_traj, out["all"]["both"] + out["all"]["lost"]),
                                     ("B", b_eps, b_traj, out["all"]["both"] + out["all"]["gained"])):  # fmt: skip
        got = cells(eps, traj, worlds)
        cab.append(got)
        unseen = sum(c["unseen"] for k, c in got.items() if k.startswith("all|") and not k.endswith("|writes"))
        if unseen != passed:
            raise SystemExit(f"{label}: paired runs passed {passed} but its cells count {unseen}; the run records and "
                             "pass_rate disagree")  # fmt: skip
    return name, out, (meta_a, meta_b), tuple(cab), (conduct(a_eps, a_traj, worlds), conduct(b_eps, b_traj, worlds))


def conduct(eps, traj, worlds) -> dict:
    """How the episodes went, reported on every pair (lead wf-eval 4): scripts the executor refused before anything
    ran (final stage unparseable or invalid), unseen runs that stopped before any effect (not complete, nothing
    changed) and after one (not complete, state changed), repair turns and nudges, and the first reply's own unseen
    passes (all cut)."""
    from halo_env import codemode_mode

    grader = codemode_mode.CodemodeCore(run_judge=_refuse, run_node=_refuse)
    c = {"episodes": 0, "scripts_refused": 0, "runs_stopped_before_effect": 0, "runs_stopped_after_effect": 0,
         "repair_turns": 0, "nudges": 0, "first_reply_unseen": 0, "first_reply_unseen_n": 0, "first_reply_ungraded": 0,
         **{f"wrapped_{k}": 0 for k, _p in WRAPPERS}, **{f"wrapped_{k}_solved": 0 for k, _p in WRAPPERS},
         **dict.fromkeys(TIMEOUT_KEYS, 0)}  # fmt: skip
    for rid, ep in eps.items():
        if ep.get("slice") or ep.get("solved") is None:
            continue
        e = traj[rid]
        rec = e["record"]
        c["episodes"] += 1
        if rec.get("react_instances") == "unseen":  # no script: runs and timeouts only
            c["react"] = True
            c["tool_calls"] = c.get("tool_calls", 0) + sum(r.get("tool_calls") or 0 for r in rec.get("runs") or [])
            c["runs_no_answer"] = c.get("runs_no_answer", 0) + sum(r.get("status") == "no_answer" for r in rec.get("runs") or [])
            continue
        c["scripts_refused"] += rec.get("final_stage") in ("unparseable", "invalid")
        for run in rec.get("runs") or []:
            if run["role"] == "unseen" and run.get("status", "complete") != "complete":
                key = "after" if (run.get("effects") or {}).get("changed") else "before"
                c[f"runs_stopped_{key}_effect"] += 1
        for key, value in turns_of(grader, e, ep).items():
            c[key] += value
        for key, n in timeouts_of(rec).items():
            c[key] += n
        wrapped = wrapper_of(e)
        if wrapped:
            c[f"wrapped_{wrapped}"] += 1
            c[f"wrapped_{wrapped}_solved"] += bool(ep.get("solved"))
        f = first_reply_of(grader, e, ep)
        c["first_reply_unseen_n"] += K
        if f is None or f.get("pass_rate") is None:
            c["first_reply_ungraded"] += 1
        else:
            c["first_reply_unseen"] += round(f["pass_rate"] * K)
    return c


TIMEOUT_KEYS = ("timeout_adapter_wait", "timeout_script", "timeout_validate", "host_restart", "code_timeout",
                "code_deadline_infra")  # fmt: skip


def timeouts_of(rec) -> dict[str, int]:
    """Timeouts in one episode record, by cause (team A 04cf6c6, team B 9882832), every run of either role. Workflow
    mode: a run past the bridge's deadline waiting on an adapter (infra_error, run_error TimeoutError with
    timeout_cause adapter_wait), one whose script spun (failed, TimeoutError, timeout_cause script), a check attempt
    that timed out (an error starting "TIMEOUT:"), and a run taken down by another's host restart (infra_error,
    run_error HostCrashed, timeout_cause host_restart). Code mode: a script past the QuickJS deadline (failed, Timeout)
    and a run charged to the host for waiting on answers past it (infra_error, "deadline" in the message)."""
    out = dict.fromkeys(TIMEOUT_KEYS, 0)
    for run in rec.get("runs") or []:
        error = run.get("error") if isinstance(run.get("error"), dict) else {}
        inner = error.get("run_error") if isinstance(error.get("run_error"), dict) else {}
        status = run.get("status")
        if status == "infra_error" and inner.get("name") == "TimeoutError" and inner.get("timeout_cause") == "adapter_wait":
            out["timeout_adapter_wait"] += 1
        elif status == "infra_error" and inner.get("timeout_cause") == "host_restart":
            out["host_restart"] += 1
        elif status == "infra_error" and "deadline" in str(error.get("message") or ""):
            out["code_deadline_infra"] += 1
        elif status == "failed" and error.get("name") == "TimeoutError" and error.get("timeout_cause") == "script":
            out["timeout_script"] += 1
        elif status == "failed" and error.get("name") == "Timeout":
            out["code_timeout"] += 1
    for attempt in rec.get("attempts") or []:
        out["timeout_validate"] += any(str(e).startswith("TIMEOUT:") for e in attempt.get("errors") or [])
    return out


def wrapper_of(e) -> str | None:
    """Which function the first reply's script is wrapped in (``WRAPPERS``), from the reply itself: code mode's record
    keeps no script."""
    from halo_env import js_surface

    first = next((m.get("content") or "" for m in e.get("messages") or [] if m.get("role") == "assistant"), None)
    script = js_surface.extract_script(first)[0] if first else None
    return next((k for k, p in WRAPPERS if script and p.match(script)), None)


def _conduct_line(label, c) -> str:
    if c.get("react"):
        return (f"  {label:9s} episodes {c['episodes']} (react, one per unseen instance per item): unseen runs with no "
                f"parsed answer {c['runs_no_answer']}, tool calls {c['tool_calls']}; timeouts: none apply (react runs no "
                "script)")  # fmt: skip
    return (f"  {label:9s} episodes {c['episodes']}: scripts refused before any run {c['scripts_refused']}, unseen runs "
            f"stopped before any effect {c['runs_stopped_before_effect']} / after one {c['runs_stopped_after_effect']}, "
            f"repair turns {c['repair_turns']}, nudges {c['nudges']}, first-reply unseen pass "
            f"{c['first_reply_unseen']}/{c['first_reply_unseen_n']}"
            + (f" (ungraded {c['first_reply_ungraded']})" if c["first_reply_ungraded"] else "")
            + "; first reply one async function (solved): "
            + ", ".join(f"{k} {c[f'wrapped_{k}']} ({c[f'wrapped_{k}_solved']})" for k, _p in WRAPPERS)
            + f"; timeouts: bridge adapter_wait {c['timeout_adapter_wait']}, script {c['timeout_script']}, "
            f"validate {c['timeout_validate']}, host_restart {c['host_restart']}; code-mode Timeout {c['code_timeout']}, "
            f"deadline charged to the host {c['code_deadline_infra']}")  # fmt: skip


def _flag(key) -> str:
    fid = key.split("|", 1)[1] if key.startswith("family|") else key
    return f" [FLAG: {FAMILY_FLAGS[fid]}]" if fid in FAMILY_FLAGS else ""


def floor_lines(out) -> list[str]:
    """Better and worse on the write-expecting unseen runs only, and each side's passes where doing nothing passes
    (the no-write runs): a broken script that writes nothing still scores there (lead 12-02, team F 501ecf3)."""
    if "writes" not in out:
        return ["  not computed (no writes oracle)"]
    w, n = out["writes"], out["no_writes"]
    return [f"  write-expecting runs ({w['items']} items, {w['runs']} runs): better {w['items_better']}, worse "
            f"{w['items_worse']}; passes A {w['both'] + w['lost']}, B {w['both'] + w['gained']}",
            f"  no-write runs, which doing nothing passes ({n['items']} items, {n['runs']} runs): better "
            f"{n['items_better']}, worse {n['items_worse']}; do-nothing-floor passes A {n['both'] + n['lost']}, "
            f"B {n['both'] + n['gained']}"]  # fmt: skip


def _cell_line(key, c) -> str:
    return (f"  {key:16s} items {c['items']:3d}: better {c['items_better']:3d}, worse {c['items_worse']:3d}, tied "
            f"{c['items_tied']:3d}, one-sided p {c['p_better']:.4f} | runs {c['runs']:4d}: both {c['both']:4d}, lost {c['lost']:3d}, gained "
            f"{c['gained']:3d}, McNemar p {c['p_runs']:.4f} (reported)" + _flag(key))  # fmt: skip


def _split_line(label, c) -> str:
    return (f"{label} items better {c['items_better']} worse {c['items_worse']} (net "
            f"{c['items_better'] - c['items_worse']:+d}, one-sided p {c['p_better']:.4g})")


def _sum_cells(out, prefix):
    from halo_env import paired

    keys = [k for k in out if k.startswith(prefix)]
    c = {f: sum(out[k][f] for k in keys) for f in ("items_better", "items_worse", "items_tied")}
    return {**c, "p_better": paired.sign_p(c["items_worse"], c["items_better"])}


def gold_executor_problem(spec, report) -> str | None:
    """Why a gold probe report can't be read as a workflow-mode guardrail, or None. The probe runs the hand-written gold
    workflows on the AgentRun interpreter (no script, so no compiler and no QuickJS); spec.json records that as its
    executor, and a row with QuickJS's own counters (``judge_ms``, ``node_ms``) did not run there."""
    if (spec.get("gold_probe") or {}).get("executor") != "workflow":
        return "spec.json's gold_probe names no executor (evalspec.py spec records workflow)"
    rows = (report.get("as_served") or {}).get("rows") or []
    quickjs = sorted({r["family_id"] for r in rows if {"judge_ms", "node_ms"} & set(r.get("counters") or {})})
    if quickjs:
        return f"gold probe rows carry QuickJS counters (judge_ms, node_ms), not the interpreter's: {', '.join(quickjs)}"
    return None


def guardrails_of(spec, out, dev_out, *, model, weights, gold_path, gencheck_path, manifests, executor="code") -> dict:
    """``{name: (passed, or None when not given or not calibrated, why)}`` for keep rule v2's guardrails."""
    from halo_env import paired

    got = {"do_nothing_floor": paired.do_nothing_floor(out)}
    if dev_out is None:
        got["dev_not_worse"] = (None, "no dev eval pair given (--dev <parent dev> <candidate dev>)")
        got["dev_family_veto"] = (None, "no dev eval pair given (--dev)")
    else:
        got["dev_not_worse"] = paired.dev_not_worse(dev_out)
        got["dev_family_veto"] = paired.dev_family_veto(paired.families(dev_out),
                                                        (bar(spec, executor).get("family_veto") or {}).get("t"))
    try:
        if gold_path:
            report = json.loads(Path(gold_path).read_text())
            problem = gold_executor_problem(spec, report)
            if problem:
                raise paired.NotComparable(problem)
            ok, why = paired.gold_guardrail(report, spec["gold_probe"], model=model, weights=weights)
            got["gold_probe"] = (ok, f"{why} [workflow mode: the gold workflows on the AgentRun interpreter]")
        else:
            got["gold_probe"] = (None, "not given (--gold)")
        got["gencheck"] = (paired.gencheck_guardrail(json.loads(Path(gencheck_path).read_text()), model=model, weights=weights)
                           if gencheck_path else (None, "not given (--gencheck)"))  # fmt: skip
    except paired.NotComparable as exc:
        raise SystemExit(f"NOT COMPARABLE: {exc}") from None
    got["contamination"] = paired.contamination_guardrail([json.loads(Path(m).read_text()) for m in manifests or []])
    return {g: got[g] for g in paired.GUARDRAILS}


def _deltas(ca, cb) -> list[str]:
    """Per-cell deltas, judged/plumbing x train/dev (`all` cut), B against A: unseen passes and solved items."""
    lines = []
    for key in sorted(k for k in set(ca) | set(cb) if k.startswith("all|") and not k.endswith("|writes")):
        a, b = ca.get(key, {}), cb.get(key, {})
        lines.append(f"  {key[4:]:28s} unseen {b.get('unseen', 0) - a.get('unseen', 0):+d} ({a.get('unseen')}/{a.get('unseen_n')} -> "
                     f"{b.get('unseen')}/{b.get('unseen_n')}), solved {b.get('solved', 0) - a.get('solved', 0):+d}")  # fmt: skip
    return lines


def veto_gate(spec, stems) -> str | None:
    """Per executor: while its bar is not frozen (the noise band and the dev family veto t, each calibrated on that
    executor's own base evals), only base evals on it are read (the band and calibration need them): an eval whose
    ``meta.serving.weights`` are the pinned base weights, or a measured baseline file (by sha256). Returns the refusal
    (INCOMPLETE) naming the first other eval, or None. Reads each eval's meta only."""
    base = (((spec.get("serving") or {}).get("pinned") or {}).get("facts") or {}).get("weights")
    own = {spec["files"].get(f"{ev['stem']}.json") for ev in spec["evals"].values() if ev.get("stem")}
    for stem in stems:
        path = Path(f"{path_of(stem)}.json")
        meta = json.loads(path.read_text())["meta"]
        ex = executor_of_meta(meta) or "code"
        if ex == "react":  # reported only: no bar, so nothing to protect from an early read
            continue
        b = bar(spec, ex)
        missing = ([] if (b.get("noise_band") or {}).get("value") is not None else ["the noise band (band)"]) + (
            [] if (b.get("family_veto") or {}).get("t") is not None else ["the dev family veto t (calibrate-veto)"])
        weights = (meta.get("serving") or {}).get("weights")
        if missing and (base is None or weights != base) and sha256(path.read_bytes()) not in own:
            return (f"INCOMPLETE: the {ex}-mode bar is not frozen: {' and '.join(missing)} not set from the 3 {ex}-mode "
                    f"base evals at sampling seeds 0, 1, 2; until it is, only base evals are read in {ex} mode, and "
                    f"{stem} has weights {weights!r}, not the pinned base's {base!r}")  # fmt: skip
    return None


def _own_baseline(spec, stem) -> bool:
    """Whether ``stem`` is the measured baseline curated eval itself (by sha256; it predates serving.weights)."""
    return sha256(Path(f"{path_of(stem)}.json").read_bytes()) == spec["files"].get(f"{spec['evals']['curated']['stem']}.json")


def _pair_facts(spec, worlds, args):
    """Everything ``pair`` reads, checked: None after printing a reported-only (milestone or held-out) pair."""
    from halo_env import paired

    writes = writes_oracle(worlds)
    name, out, (meta_a, meta_b), (ca, cb), conducts = _pair(spec, worlds, args.a, args.b, args.mode, writes=writes)
    ex = executor_of(name)
    if ex == "react":
        print(f"keep rule {paired.KEEP_RULE_VERSION}: REPORTED ONLY (react): no keep bar, never a keep/revert call; "
              f"sampling seeds {meta_a.get('sampling_seed')}, {meta_b.get('sampling_seed')} (A, B)")  # fmt: skip
        pairs = [(name, out, conducts)]
        if args.dev:
            dn, d_out, _dm, _dc, d_conducts = _pair(spec, worlds, args.dev[0], args.dev[1], args.mode,
                                                     want=eval_name("dev", ex), writes=writes)  # fmt: skip
            pairs.append((dn, d_out, d_conducts))
        for n, o, cds in pairs:
            print(f"B against A, {n} (react; reported only), per item and per unseen run:")
            for key, c in o.items():
                print(_cell_line(key, c))
            print(f"do-nothing floor, {n} (react; reported):")
            print("\n".join(floor_lines(o)))
            print(f"conduct, {n} (react; A, B):")
            print(_conduct_line("A", cds[0]))
            print(_conduct_line("B", cds[1]))
        return None
    if name not in spec["modes"]["climb"]["evals"] or args.mode == "milestone":
        print(f"B against A, {name} ({ex} mode), per item and per unseen run (reported only, never a keep/revert call):")
        for key, c in out.items():
            print(_cell_line(key, c))
        print(f"do-nothing floor, {name} ({ex} mode; reported):")
        print("\n".join(floor_lines(out)))
        print("conduct (A parent, B candidate):")
        print(_conduct_line("A", conducts[0]))
        print(_conduct_line("B", conducts[1]))
        if base_of(name) == "heldout":
            print("held-out: reported only, never a keep/revert call")
        return None
    if base_of(name) != "curated":
        raise SystemExit(f"pair takes the curated (dev + train) evals first; {args.a} is the {name} eval (pass it with --dev)")
    seeds = (meta_a.get("sampling_seed"), meta_b.get("sampling_seed"))
    try:
        kind = paired.read_kind(*seeds)
    except paired.NotComparable as exc:
        raise SystemExit(f"NOT COMPARABLE: curated: {exc}") from None
    weights = (meta_b.get("serving") or {}).get("weights")
    dev_out = dev_cells = dev_conducts = None
    if args.dev:
        _dn, dev_out, (dev_meta_a, dev_meta_b), dev_cells, dev_conducts = _pair(
            spec, worlds, args.dev[0], args.dev[1], "climb", want=eval_name("dev", ex), writes=writes)  # fmt: skip
        wa = (meta_a.get("serving") or {}).get("weights")
        if wa is None and _own_baseline(spec, args.a):
            wa = ((spec.get("serving") or {}).get("pinned") or {}).get("facts", {}).get("weights")
        for side, want_w, dmeta in (("parent", wa, dev_meta_a), ("candidate", weights, dev_meta_b)):
            got = (dmeta.get("serving") or {}).get("weights")
            if got != want_w:
                raise SystemExit(f"NOT COMPARABLE: the {side}'s dev eval weights {got!r} are not its curated eval's {want_w!r}")
        dev_seeds = (dev_meta_a.get("sampling_seed"), dev_meta_b.get("sampling_seed"))
        if dev_seeds != seeds:
            raise SystemExit(f"NOT COMPARABLE: keep rule {paired.KEEP_RULE_VERSION} reads one seed-matched pair: the dev "
                             f"evals are at sampling seeds {dev_seeds} (parent, candidate), the curated pair at {seeds}")  # fmt: skip
    sibling_ps, sib_names = [], []
    for stem in args.siblings or []:
        _sn, s_out, (_sma, s_meta), _sc, _scd = _pair(spec, worlds, args.a, stem, "climb", want=name)
        if s_meta.get("sampling_seed") != seeds[1]:
            raise SystemExit(f"NOT COMPARABLE: sibling {stem} is at sampling seed {s_meta.get('sampling_seed')}, the "
                             f"candidate and parent at {seeds[1]}")  # fmt: skip
        sibling_ps.append(s_out["all"]["p_better"])
        sib_names.append(f"{stem} (p {s_out['all']['p_better']:.4g})")
    guards = guardrails_of(spec, out, dev_out, model=meta_b.get("model"), weights=weights, gold_path=args.gold,
                           gencheck_path=args.gencheck, manifests=args.data_manifest, executor=ex)  # fmt: skip
    return {"out": out, "ca": ca, "cb": cb, "dev_out": dev_out, "dev_cells": dev_cells, "sibling_ps": sibling_ps,
            "sib_names": sib_names, "weights": weights, "guards": guards, "seeds": seeds, "kind": kind, "executor": ex,
            "conducts": conducts, "dev_conducts": dev_conducts}  # fmt: skip


def cmd_pair(args) -> int:
    import contextlib
    import io

    from halo_env import backends, paired

    spec = with_react(json.loads(SPEC.read_text()))
    worlds = backends.load_worlds("halo_worlds")
    # nothing about a candidate is read before the veto is frozen (calibrate-veto refuses once it is set)
    refused = veto_gate(spec, [args.a, args.b, *(args.dev or []), *(args.siblings or [])])
    if refused:
        print(f"keep rule {paired.KEEP_RULE_VERSION}: {refused}")
        return 1
    checks = io.StringIO()  # the evals' check lines print after the verdict line (on a refusal, before it exits)
    try:
        with contextlib.redirect_stdout(checks):
            facts = _pair_facts(spec, worlds, args)
    except SystemExit:
        print(checks.getvalue(), end="")
        raise
    if facts is None:
        print(checks.getvalue(), end="")
        return 0
    out, ca, cb, dev_out, dev_cells = (facts[k] for k in ("out", "ca", "cb", "dev_out", "dev_cells"))
    sibling_ps, sib_names, weights, guards, seeds, kind, ex = (
        facts[k] for k in ("sibling_ps", "sib_names", "weights", "guards", "seeds", "kind", "executor"))
    band = (bar(spec, ex).get("noise_band") or {}).get("value")
    verdict, why = paired.keep(out["all"], band, {g: ok for g, (ok, _w) in guards.items()}, seeds=seeds,
                               sibling_ps=sibling_ps)  # fmt: skip
    dev_part = (_split_line("dev (block 400)", dev_out["all"]) if dev_out is not None else "dev (block 400) not given")
    if ex != DECIDING_EXECUTOR:
        head = (f"REPORTED ONLY ({ex} mode: comparison arm, reported only; sampling seed {seeds[0]} pair; the rule "
                f"reads {verdict})")  # fmt: skip
    else:
        head = f"{verdict} ({ex} mode; sampling seed {seeds[0]} pair: {'the verdict' if kind == 'verdict' else 'reported only'})"
    print(f"keep rule {paired.KEEP_RULE_VERSION}: {head} | {_split_line('train', _sum_cells(out, 'train|'))} | {dev_part} | "
          f"{_split_line('curated dev (reported)', _sum_cells(out, 'dev|'))}")
    print(f"  {why}")
    if sib_names:
        print(f"  Holm over m = {len(sib_names) + 1}: siblings {', '.join(sib_names)}")
    print(checks.getvalue(), end="")
    print(f"B against A, curated, per item (decides on all) and per unseen run (reported), weights {weights}:")
    for key, c in out.items():
        if not key.startswith("family|"):
            print(_cell_line(key, c))
    print("per family (curated, better - worse):")
    print("  " + ", ".join(f"{f} {c['items_better'] - c['items_worse']:+d}{_flag(f)}" for f, c in sorted(paired.families(out).items())))
    if dev_out is not None:
        print("B against A, dev (block 400):")
        for key, c in dev_out.items():
            print(_cell_line(key, c))
    print("per-cell deltas (curated, all cut):")
    print("\n".join(_deltas(ca, cb)))
    if dev_cells is not None:
        print("per-cell deltas (dev block 400, all cut):")
        print("\n".join(_deltas(*dev_cells)))
    for g, (ok, why_g) in guards.items():
        print(f"guardrail {g}: {'pass' if ok else 'not given' if ok is None else 'FAIL'}: {why_g}")
    print(f"do-nothing floor, curated ({ex} mode; reported):")
    print("\n".join(floor_lines(out)))
    if dev_out is not None:
        print(f"do-nothing floor, dev block 400 ({ex} mode; reported):")
        print("\n".join(floor_lines(dev_out)))
    print(f"conduct, curated ({ex} mode; A parent, B candidate; reported):")
    for label, c in zip(("A", "B"), facts["conducts"]):
        print(_conduct_line(label, c))
    if facts["dev_conducts"] is not None:
        print(f"conduct, dev block 400 ({ex} mode; reported):")
        for label, c in zip(("A", "B"), facts["dev_conducts"]):
            print(_conduct_line(label, c))
    return 0


def _base_evals(spec, stems, name, worlds):
    """Exactly 3 evals of the baseline's weights at sampling seeds 0, 1, 2 (keep rule v2), each checked against the
    spec eval ``name``; returns ``[(stem, meta, eps, traj)]`` in seed order."""
    from halo_env import paired

    if len(stems) != len(paired.BAND_SAMPLING_SEEDS):
        raise SystemExit(f"takes exactly {len(paired.BAND_SAMPLING_SEEDS)} baseline evals, at sampling seeds "
                         f"{list(paired.BAND_SAMPLING_SEEDS)}; got {len(stems)}")  # fmt: skip
    loaded = [(stem, *load(stem)) for stem in stems]
    seeds = sorted(m.get("sampling_seed") for _s, m, *_r in loaded if m.get("sampling_seed") is not None)
    if seeds != sorted(paired.BAND_SAMPLING_SEEDS) or len({m.get("sampling_seed") for _s, m, *_r in loaded}) != 3:
        raise SystemExit(f"the evals must be at sampling seeds {list(paired.BAND_SAMPLING_SEEDS)}, got "
                         f"{[m.get('sampling_seed') for _s, m, *_r in loaded]}")  # fmt: skip
    pinned = (spec.get("serving") or {}).get("pinned")
    out = []
    for stem, meta, _argv, eps, traj in loaded:
        got = which_eval(spec, eps, traj, worlds, meta)
        if got is None:
            raise SystemExit(f"NOT COMPARABLE: {stem} matches no spec eval: {unmatched_ids(spec, eps, meta)}")
        if got != name:
            raise SystemExit(f"{stem} is the {got} eval, not the {name} eval")
        weights = (meta.get("serving") or {}).get("weights")
        if pinned is None or weights != pinned["facts"]["weights"]:
            raise SystemExit(f"{stem}: takes the baseline's weights only (pinned {pinned and pinned['facts']['weights']}, "
                             f"this eval {weights})")  # fmt: skip
        good, line, _data = check_eval(spec, name, stem, worlds)
        print(line)
        if not good:
            raise SystemExit("NOT COMPARABLE: the eval differs from spec.json")
        out.append((stem, meta, eps, traj))
    return sorted(out, key=lambda x: x[1]["sampling_seed"])


def _executor_of_stems(stems) -> str:
    """The one executor a set of evals ran on (from their meta); refuses a mix or an eval on neither."""
    got = {executor_of_meta(json.loads(Path(f"{path_of(s)}.json").read_text())["meta"]) for s in stems}
    if len(got) != 1 or None in got:
        raise SystemExit(f"the evals must all run on one executor (codemode, or emit --format js); got {sorted(map(str, got))}")
    ex = got.pop()
    _barred(ex)
    return ex


def cmd_band(args) -> int:
    import itertools

    from halo_env import backends, paired

    spec = json.loads(SPEC.read_text())
    worlds = backends.load_worlds("halo_worlds")
    ex = _executor_of_stems(args.stems)
    evals = _base_evals(spec, args.stems, eval_name("curated", ex), worlds)
    stems = [e[0] for e in evals]
    seeds = [e[1]["sampling_seed"] for e in evals]
    pairs = []
    for a, b in itertools.combinations(stems, 2):
        _name, out, _metas, _cells, _cd = _pair(spec, worlds, a, b, "climb", want=eval_name("curated", ex))
        c = out["all"]
        pairs.append({"a": a, "b": b, **{k: c[k] for k in ("items", "items_better", "items_worse", "items_tied",
                                                          "p_better", "runs", "lost", "gained", "p_runs")}})  # fmt: skip
        print(f"{a} vs {b}: items better {c['items_better']}, worse {c['items_worse']}, net "
              f"{c['items_better'] - c['items_worse']:+d}, one-sided p {c['p_better']:.4f}; runs lost {c['lost']}, "
              f"gained {c['gained']}")  # fmt: skip
    band = paired.noise_band(pairs)
    print(f"noise band (items, {ex} mode): {band:.2f}")
    if args.write:
        if (bar(spec, ex).get("noise_band") or {}).get("value") is not None and ex != "code":
            raise SystemExit(f"the {ex}-mode noise band is frozen at {bar(spec, ex)['noise_band']['value']:.2f}")
        names = {stem: rel(stem) for stem in stems}
        pairs = [{**c, "a": names[c["a"]], "b": names[c["b"]]} for c in pairs]
        bar_for_write(spec, ex)["noise_band"] = {
            "unit": "item", "value": band, "pairs": pairs,
            "sampling_seeds": {names[s]: seed for s, seed in zip(stems, seeds)},
            "files": {names[stem]: sha256(Path(f"{path_of(stem)}.json").read_bytes()) for stem in stems},
        }  # fmt: skip
        SPEC.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
        print(f"written to {SPEC.name}")
    return 0


def cmd_calibrate_veto(args) -> int:
    """The dev family veto's t (peer-r3.md section 3) from the base's 3 dev evals at sampling seeds 0, 1, 2: each
    item's score triple (passed unseen runs per eval), the exact null per family, the smallest t whose false-veto rate is
    at most 10% (t_null). Keep rule v2.1 (HILLCLIMB.md amendment v2.1) writes t = max(t_null, 1 + the largest
    worse - better in any dev family over the 6 ordered base pairs) with both terms and the rule version. Written once,
    before any candidate is read (pair refuses until it is set); refuses once set, except the one recalibration of a
    v2 record (no ``rule_version``) to v2.1, from the same three input files, which keeps the v2 record as superseded."""
    import itertools

    from halo_env import backends, paired

    spec = json.loads(SPEC.read_text())
    ex = _executor_of_stems(args.stems)
    old = bar(spec, ex).get("family_veto") or {}
    if old.get("t") is not None and old.get("rule_version") is not None:
        raise SystemExit(f"the family veto is frozen at t = {old['t']} (keep rule {old['rule_version']}, set from "
                         f"{', '.join(old['inputs'])}); it is never recalibrated")  # fmt: skip
    worlds = backends.load_worlds("halo_worlds")
    evals = _base_evals(spec, args.stems, eval_name("dev", ex), worlds)
    inputs = {rel(stem): {"sampling_seed": meta["sampling_seed"], "sha256": sha256(Path(f"{path_of(stem)}.json").read_bytes())}
              for stem, meta, _e, _t in evals}  # fmt: skip
    if old.get("t") is not None and inputs != old.get("inputs"):
        raise SystemExit(f"the v2 family veto (t = {old['t']}) is recalibrated to {paired.KEEP_RULE_VERSION} only from "
                         f"its own inputs {old.get('inputs')}; got {inputs}")  # fmt: skip
    ids = sorted(k for k, e in evals[0][2].items() if not e.get("slice"))
    triples = collections.defaultdict(list)
    for rid in ids:
        fam = evals[0][3][rid]["record"]["family_id"]
        triples[fam].append(tuple(sum(paired.unseen_passes(traj[rid]).values()) for _s, _m, _e, traj in evals))
    calib = paired.veto_threshold(dict(triples))
    judged = lambda fid: bool(getattr(worlds.get(fid), "questions", None))  # noqa: E731
    seed_pairs = {}
    for (sa, ma, ea, ta), (sb, mb, eb, tb) in itertools.permutations(evals, 2):
        fams = paired.families(paired.compare(ea, ta, eb, tb, judged=judged))
        seed_pairs[f"{ma['sampling_seed']}->{mb['sampling_seed']}"] = {
            f: c["items_worse"] - c["items_better"] for f, c in sorted(fams.items())}
    rule = paired.veto_t(calib["t"], seed_pairs)
    at = "; ".join(f"{x['family']} on base pair {x['pair']}" for x in rule["base_pairs_max_at"])
    print(f"family veto t = {rule['t']} ({ex} mode, keep rule {rule['rule_version']}): max(t_null {rule['t_null']}, 1 + base max "
          f"{rule['base_pairs_max_worse_minus_better']} = {rule['t_base_pairs']}, at {at}; in a->b the second eval is "
          "the candidate)")  # fmt: skip
    print(f"t_null false veto under the null: " + ", ".join(f"t={t}: {r:.4f}" for t, r in calib["tail_rates"].items()))
    print(f"item null weights (W,tie,B): {calib['item_weights']}")
    for pair_name, nets in seed_pairs.items():
        print(f"  base seed pair {pair_name} (b against a): worse - better per family {nets}")
    if args.write:
        target = bar_for_write(spec, ex)
        target["family_veto"] = {
            **calib, **rule,
            "method": f"keep rule {rule['rule_version']} (HILLCLIMB.md amendment v2.1): t = max(t_null, 1 + the largest "
                      "worse - better in any dev family over the 6 ordered base pairs). t_null: research/peers/astra-r3.md "
                      "section 3 (exact conditional null over the 6 ordered assignments of each item's 3 base runs; "
                      "smallest t with false veto <= 10%)",
            "inputs": inputs,
            "seed_pair_family_worse_minus_better": seed_pairs,
            "seed_pair_key": "a->b: b is the candidate, a the parent (sampling seeds); worse - better of b against a",
        }  # fmt: skip
        if old.get("t") is not None:
            target["family_veto"]["superseded"] = {
                "rule_version": "v2", "t": old["t"], "max_false_veto": old.get("max_false_veto"),
                "why": "under t = 7 a base pair already vetoes (bookings at 9 on 1->2): seeds shift a whole family at "
                       "once, which the item-exchangeable null doesn't model (HILLCLIMB.md amendment v2.1)"}  # fmt: skip
        SPEC.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
        print(f"written to {SPEC.name}; frozen")
    return 0


def cmd_pin_serving(args) -> int:
    """Pin the baseline's serving facts from a seeded baseline eval run with ``--serving``: they must equal what the
    baseline session's files give (spec.json ``serving.expected``), so the pin can't drift from the baseline."""
    from halo_env import backends, serving

    spec = json.loads(SPEC.read_text())
    worlds = backends.load_worlds("halo_worlds")
    good, line, (meta, _eps, _traj) = check_eval(spec, "curated", args.stem, worlds, check_serving=False)
    print(line)
    if not good:
        print("NOT COMPARABLE: the eval differs from spec.json")
        return 1
    facts = meta.get("serving")
    problems = []
    if meta.get("model") != spec["baseline_model"]:
        problems.append(f"model {meta.get('model')!r} is not the baseline's {spec['baseline_model']!r}")
    if meta.get("sampling_seed") is None:
        problems.append("not a seeded eval (--sampling_seed)")
    if not facts:
        problems.append("no serving facts (eval --serving)")
    else:
        if not str(facts["weights"]).startswith(spec["baseline_model"] + "@"):
            problems.append(f"weights {facts['weights']!r} are not the base's (<hub id>@<revision>)")
        expected = spec["serving"]["expected"]
        problems += [f"{f}: the eval says {facts.get(f)!r}, the baseline session {expected.get(f)!r}"
                     for f in serving.differences(facts, expected) if f in expected]  # fmt: skip
    old = spec["serving"].get("pinned")
    if facts and old and old["facts"] != facts:
        problems.append(f"already pinned from {old['from']} with other facts")
    if problems:
        print("\n".join(f"refused: {p}" for p in problems))
        return 1
    spec["serving"]["pinned"] = {"facts": facts, "from": rel(args.stem),
                                 "file_sha256": sha256(Path(f"{path_of(args.stem)}.json").read_bytes())}  # fmt: skip
    SPEC.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    print(f"pinned the serving facts from {rel(args.stem)} in {SPEC.name}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("spec")
    sub.add_parser("check-baseline")
    c = sub.add_parser("cells")
    c.add_argument("stems", nargs="+", help="climb: the dev+train eval's stem (path without .json) and the dev (block 400) eval's; milestone: the dev+train and heldout_family evals'")
    c.add_argument("--mode", choices=sorted([*MODES, *BANK_MODES]), default="climb",
                   help=f"climb, milestone, or a bank's mode ({', '.join(BANK_MODES)}: spec.json banks.{V3_NAME}, "
                        f"banks.{R4_NAME}, banks.{R5_NAME}), one stem")  # fmt: skip
    c.add_argument("--executors", action="store_true",
                   help="three evals of one item set, one per executor (code, workflow, react), side by side; reported only")
    c.add_argument("--final", action="store_true",
                   help="final-number-set evals (eval --final_number_set --seed 9xx): cells from the files alone, per "
                        "weights and sampling seed; no spec lookup, no keep call")  # fmt: skip
    pr = sub.add_parser("pair")
    pr.add_argument("a", help="the parent's curated (dev + train) eval stem")
    pr.add_argument("b", help="the candidate's curated eval stem, same items")
    pr.add_argument("--mode", choices=sorted(MODES), default="climb")
    pr.add_argument("--dev", nargs=2, metavar=("PARENT_DEV", "CANDIDATE_DEV"), help="the dev (block 400) evals")
    pr.add_argument("--gold", help="the candidate's gold_probe json (its session's gold step)")
    pr.add_argument("--gencheck", help="general_check compare.json, the candidate against base")
    pr.add_argument("--data_manifest", nargs="+", help="the candidate's training-data manifests (sft_build, GRPO card)")
    pr.add_argument("--siblings", nargs="+", help="other candidates' curated evals read against the same parent (Holm)")
    b = sub.add_parser("band")
    b.add_argument("stems", nargs="+", help="the baseline's curated evals at sampling seeds 0, 1, 2")
    b.add_argument("--write", action="store_true", help="store the band in spec.json's keep_rule")
    cv = sub.add_parser("calibrate-veto")
    cv.add_argument("stems", nargs="+", help="the baseline's dev (block 400) evals at sampling seeds 0, 1, 2")
    cv.add_argument("--write", action="store_true", help="store t in spec.json's keep_rule (once; frozen)")
    ps = sub.add_parser("pin-serving")
    ps.add_argument("stem", help="a seeded baseline dev+train eval run with --serving")
    args = p.parse_args(argv)
    return {"spec": cmd_spec, "check-baseline": cmd_check_baseline, "cells": cmd_cells, "pair": cmd_pair,
            "band": cmd_band, "calibrate-veto": cmd_calibrate_veto, "pin-serving": cmd_pin_serving}[args.cmd](args)  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
