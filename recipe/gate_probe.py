"""BT-GATE's pre-read adoption probe (Peer 1030a section 3; lead 11:0xZ): after the bake and merge, before the full
read, one normal generation by the GATE child on 17 new training-procedure prompts, each emitted script scored on CPU
for a functional gate. PURSUE the full read at >= BAR/N (10/17); at <= 9/17 DISCARD this dose and run no full read.

Selection (frozen in results/<lane>-pareto/gate/probe/probe-manifest.json before any bake):

- **Procedures:** :data:`PROCEDURES`, frozen (Peer 1105a section 4): the 17 ORIGINAL training procedures, those of
  rung 4's dose rows (recipe/qwen3.8-27b/data/r4-dose/r4dose.json scripts_kept, Peer 1000a's 17), checked equal to
  them and to the harvest's 18 allowed procedures minus claims.proof_followup (no dose row). Never derived from the
  GATE dose (its projection covers 15: claims.document_reply and rentals.fee_waiver are not picked) nor from the
  re-verify pool (18).
- **Candidates:** training seed block 7 (prompt seeds 7,000 + offset, offset in the block's main half, as the harvest
  builder takes them), ordered within a procedure by sha256 of the UTF-8 string ``gate-adopt-1030a/<procedure>/<seed>``.
  A seed's families are tried in the harvest builder's fixed family order (sha256 of ``halo-r4harvest-v1|<family id>``).
- **Fresh:** the first candidate whose rendered prompt hash (``user_prompt_sha256`` as the harvest builder renders it:
  compile/js prompt of the family's sampled instance) is in none of the fit's prompts: the r4harvest harvest, residual
  and screen manifests (the T fit and every harvest target), the user turns of the replay rows and of rung 4's dose
  rows, nor an earlier pick. The ordinary prompt: nothing about confidence is added.
- Items are built by ``build_r4harvest.Builder.item`` (derived unseen seeds, train-only checks) and the manifest must
  load through ``train_manifest.rows`` (held-out procedures, eval blocks and seeds refused) before it is written.
- **Separation** (:func:`separation`, on the committed manifest): every prompt seed is a training seed (block 7, below
  10,000) and every unseen seed below 1,000,000, while every eval set (r4_wf's ss0/ss1/ss2 bank, blocks 430-433; R5BANK,
  440-443; the sealed and fresh blocks; the final 900-999) has seeds at or above 1,000,000 (dataset.prompt_seeds); the
  R4BANK guard (r4_wf's 18 held-out procedures, its families, bank seeds) and the R5BANK guard find 0 conflicts; every
  family is a composed ``gen.`` family of one of the 17 training procedures (the gold probe's families are hand-written
  held-out worlds, not composed ones).

Scoring (``score``): the probe session's eval output, all 17 in the denominator. A prompt earns its one credit iff its
episode compiled (not invalid, no error, runs recorded) and its stored script passes ``gate_edit.adopt`` (gate_adopt.mjs
v4: answers in the deployed shape, every enumerated distribution; for every definite label of every unclear-offering
question, 0.49 does what unclear does at 1.0 and 0.50 and 0.90 what the label does at 1.0, every run completes (a
throwing or hanging route earns 0), for each such question the unclear route differs from a definite one in what the
host observes, and no run reads a gated question's probabilities; Peer 1220a items 2 and 3). Missing or failed
scripts earn 0 (a failed generation's row is present and scores 0); no edit and no replacement prompt. The output must
be one launch's (``bound``; lane-h2's session id, Peer 1220a new findings 2 and 3): halo_modal.session mints a session
id per launch and records it before serving, and the eval records it in the summary's meta, the trajectories' meta
line and every trajectory row. The session record, both metas and every row must carry the same id, both metas the
session's serving weights (``--serving`` when given; decide binds the served weights to the arm's committed contract
in any case), the session must have finished the probe step, and the summary's episodes and the trajectory rows must
each hold the 17 manifest ids exactly once (a missing trajectory is INCOMPLETE, never a 0). Anything else is
INCOMPLETE. Peer 1505a section 3: the manifest is read only at its registered sha256 (``registered_manifest``, also
before generation and pair building); the four output files (session record, summary, trajectories, eval log) are read
once into one immutable :class:`Snapshot` that is validated, hashed and scored, and the record cites those bytes; the
episodes and rows scored are exactly the validated map (no duplicate, no slice); the eval log's one outer header must
say rc 0 for this session, serving, tag, manifest and seed. The session id and serving are required: they come from the
arm's launch claim. The probe session itself only generates: it writes these outputs and exits, and scoring is this separate
command. The session command is committed beside the manifest
(results/<lane>-pareto/gate/probe/probe-command.json, ``{x}`` the merged child's weights; test: equal to
gate_chain_diff.NEW["probe"] and to gate_lines.probe_line's output).

Cohort selection (``decide``; GATE-COHORT-RULE, <notes>/GATE-COHORT-RULE.md sha256 8a771489; Peer
1320a new findings 2-6): exactly the scheduled arms A, E3 and B, each with one score file or one explicit drop. Each
scored arm's expected serving identity comes from its committed records only: ``gate_lines.arm_contract`` on the arm's
committed verified bake record and the committed merge record it derives (merged path and the recomputed 64-hex
digest), never from the caller; B's contract is lane-h2's, so until it is wired B can only be dropped. Each score file
is read once into one byte buffer that is both hashed and parsed. A PURSUE/DISCARD record must be one count over the
registered manifest's 17 IDs (its file at sha256 9ba1232f): strict booleans, the count its own per-prompt sum, n 17,
bar 10, the verdict the count's, and the 32-hex session id of the launch ``score`` bound it to (no two arms' counts
from one launch); otherwise the whole decision refuses. A valid count also needs the session to have
served exactly the arm's contract serving, and E3 needs its actual fit to be A's but for the epochs
(``gate_chain_diff.fit_problems`` on both committed bake records; Peer 1320a new finding 1). An INCOMPLETE or missing
score, another serving, a differing E3 fit or a drop is a recorded disposition without a count, and can't qualify.
Eligible: count >= 10. The highest count wins, ties broken in the fixed order A, E3, B; B also needs a valid A count and
B >= A on the same 17. No eligible arm: NONE, no read. The record names each scored arm's contract, the winner's
serving string and digest, and the discordant prompts between the top two, and allows exactly one ss0 read. It is
written once, always at :data:`SELECTION`: an exclusive claim (:data:`CLAIM`, O_EXCL, naming the record's sha256)
first, then an atomic no-replace publish; any second decision refuses.

    python3 recipe/gate_probe.py select --out results/<lane>-pareto/gate/probe/probe-manifest.json
    python3 recipe/gate_probe.py score --arm A|E3|B [--json out.json]   (output, session id and serving from the
        arm's committed launch claim, results/<lane>-pareto/gate/probe/launch-<arm>.claim)
    python3 recipe/gate_probe.py decide --arm A=<score.json> --bake A=<committed sft_r4__<tag>.json>
        --arm E3=... --bake E3=... --dropped B=<why>      (A's --bake stays named for E3's fit even if A is dropped)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RECIPE = Path(__file__).resolve().parent
WORK = RECIPE.parent
sys.path.insert(0, str(RECIPE))
sys.path.insert(0, str(WORK / "halo_env"))

SALT = "gate-adopt-1030a"
BLOCK = 7
N, BAR = 17, 10  # Peer 1030a: PURSUE at >= 10/17, DISCARD at <= 9/17
EXCLUDED = {"claims.proof_followup": "no row in rung 4's training dose (GATE-DESIGN section 3: no bank row)"}
PROCEDURES = ("claims.cover_check", "claims.document_reply", "fleet.expense_note_review", "fleet.trip_closeout",
              "fleet.trip_readiness", "grants.applicant_message", "grants.line_change_request", "grants.panel_declaration",
              "library.claimed_return", "library.fee_objection", "library.return_inspection", "rentals.fee_waiver",
              "rentals.payment_setup", "rentals.renewal_reply", "repairs.complaint_handling", "repairs.data_handling",
              "repairs.warranty_claim")  # the ORIGINAL 17 (Peer 1105a section 4): frozen, checked, never derived
MANIFEST = "results/lane-pareto/gate/probe/probe-manifest.json"
MANIFEST_SHA256 = "9ba1232f89a29a89d3a87dd21f175d09f0a53296bf3f44e546ff18bfa06d3304"  # GATE-COHORT-RULE's 17 (test: the file)
SELECTION = "results/lane-pareto/gate/cohort/selection.json"  # decide's one record (gate_lines.SELECTION, test: equal)
CLAIM = SELECTION + ".claim"  # its exclusive claim, taken before the record is published
R4_DOSE = "recipe/qwen3.8-27b/data/r4-dose/r4dose.json"
FIT_MANIFESTS = ("results/r4harvest/harvest-manifest.json", "results/r4harvest/residual-manifest.json",
                 "results/r4harvest/screen-manifest.json")
FIT_ROWS = ("recipe/qwen3.8-27b/data/replay-280.messages.jsonl", "recipe/qwen3.8-27b/data/r4-dose/messages.jsonl")
BUILDER = "results/r4harvest/build_r4harvest.py"
WORLDS = "halo_env.composed_worlds:judged"  # halo_modal.BMIN_WORLDS (test: equal)
TAG = "gate-probe"
STEM = "Qwen-Qwen3.8-27B"
# the step the probe session runs after gold: the read's decode (rung4_lines.R4_STEPS: emit, js, lite, one repair turn,
# sampling seed 0) on the probe manifest's training items
STEP = (f"eval={TAG}:--mode emit --format js --engine lite --max_turns 2 --splits train --worlds {WORLDS} "
        f"--k_unseen 4 --items_manifest {MANIFEST} --sampling_seed 0 --families all --spec_eval none")


class Incomplete(SystemExit):
    pass


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def builder_module():
    spec = importlib.util.spec_from_file_location("build_r4harvest", WORK / BUILDER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def procedures() -> list[str]:
    """PROCEDURES, checked: rung 4's training dose rows' procedures, and the harvest's allowed ones minus EXCLUDED."""
    dose = json.loads((WORK / R4_DOSE).read_text())
    got = sorted({i.removeprefix("bmin/").split("__")[0].removeprefix("gen.") for i in dose["scripts_kept"]["ids"]})
    allowed = json.loads((WORK / FIT_MANIFESTS[0]).read_text())["procedures_allowed"]
    if not (list(PROCEDURES) == got == sorted(set(allowed) - set(EXCLUDED))) or len(PROCEDURES) != N:
        raise SystemExit(f"the frozen 17 {list(PROCEDURES)} are not rung 4's dose procedures {got} or the harvest's "
                         f"allowed minus {sorted(EXCLUDED)}")
    return list(PROCEDURES)


def separation(manifest: dict) -> dict[str, Any]:
    """The probe's separation from every scored set (module doc), on a manifest's items; ``ok`` iff all hold."""
    from halo_env import backends, r4bank_guard, r5bank_guard

    items = manifest["items"]
    prompt = [i["prompt_seed"] for i in items]
    unseen = [s for i in items for s in i["unseen_seeds"]]
    out = {"items": len(items),
           "train_split": all(i.get("split") == "train" for i in items),
           "prompt_seeds_train_block": all(BLOCK * 1000 <= s < (BLOCK + 1) * 1000 < backends.TRAIN_PROMPT_SEED_LIMIT for s in prompt),
           "unseen_seeds_below_eval": all(0 <= s < backends.TRAIN_SEED_LIMIT for s in unseen),
           "r4bank_guard": r4bank_guard.conflicts(items),
           "r5bank_guard": r5bank_guard.Guard().conflicts(items),
           "procedures": sorted(i["procedure"] for i in items) == sorted(PROCEDURES),
           "composed_families": all(i["family_id"].startswith(f"gen.{i['procedure']}__") for i in items)}
    out["ok"] = (len(items) == N and out["train_split"] and out["prompt_seeds_train_block"] and out["unseen_seeds_below_eval"]
                 and not out["r4bank_guard"] and not out["r5bank_guard"] and out["procedures"] and out["composed_families"])
    return out


def fit_hashes() -> dict[str, Any]:
    """Every rendered prompt hash in the fit: the r4harvest manifests' items and the user turns of the trained rows."""
    hashes: set[str] = set()
    sources = {}
    for rel in FIT_MANIFESTS:
        blob = (WORK / rel).read_bytes()
        hs = {i["user_prompt_sha256"] for i in json.loads(blob)["items"]}
        hashes |= hs
        sources[rel] = {"sha256": hashlib.sha256(blob).hexdigest(), "prompts": len(hs)}
    for rel in FIT_ROWS:
        blob = (WORK / rel).read_bytes()
        hs = {sha(m["content"]) for line in blob.decode().splitlines() if line.strip()
              for m in json.loads(line)["messages"] if m.get("role") == "user" and isinstance(m.get("content"), str)}
        sources[rel] = {"sha256": hashlib.sha256(blob).hexdigest(), "user_turns": len(hs),
                        "in_earlier_sources": len(hs & hashes)}
        hashes |= hs
    return {"hashes": hashes, "sources": sources}


def candidates(procedure: str, seeds: range) -> list[int]:
    return sorted(seeds, key=lambda s: sha(f"{SALT}/{procedure}/{s}"))


def select() -> dict[str, Any]:
    """The probe manifest (module doc), checked by train_manifest.rows before it is returned."""
    from halo_env import dataset, train_manifest
    from halo_env import harvest_verify as hv
    from halo_env.composed_worlds import judged

    brh = builder_module()
    b = brh.Builder()
    fit = fit_hashes()
    taken: set[str] = set()
    items, log = [], {}
    seeds = range(dataset.SEED_BLOCK * BLOCK, dataset.SEED_BLOCK * BLOCK + dataset.AMBIGUOUS_SEARCH_START)
    for proc in procedures():
        fams = [f for app in b.families for f in b.families[app] if ".".join(hv.procedure_of(f)) == proc]
        if not fams:
            raise Incomplete(f"{proc}: no allowed family (missing design coverage)")
        pick, skipped = None, 0
        for seed in candidates(proc, seeds):
            for f in fams:
                item = b.item(f, BLOCK, seed - dataset.SEED_BLOCK * BLOCK, hidden=False)
                if item["user_prompt_sha256"] in fit["hashes"] or item["user_prompt_sha256"] in taken:
                    skipped += 1
                    continue
                pick = item
                break
            if pick:
                break
        if pick is None:
            raise Incomplete(f"{proc}: no fresh prompt in block {BLOCK} (missing design coverage)")
        taken.add(pick["user_prompt_sha256"])
        items.append(pick)
        log[proc] = {"id": pick["id"], "rank_key": f"{SALT}/{proc}/{pick['prompt_seed']}", "skipped_in_fit": skipped,
                     "families_of_procedure": len(fams)}
    common = {"heldout": json.loads((WORK / FIT_MANIFESTS[0]).read_text())["heldout"],
              "procedures_allowed": procedures(),
              "probe": {"source": "Astra 1030a section 3 (research/peers/astra-push-1030a.md sha256 f947cc37); lead 11:0xZ",
                        "n": N, "bar": BAR, "verdict": f"PURSUE the full read at >= {BAR}/{N}; at <= {BAR - 1}/{N} "
                        "DISCARD this dose, no full read; INCOMPLETE when the output does not hold the 17 episodes",
                        "salt": SALT, "block": BLOCK, "excluded": EXCLUDED, "selection": log,
                        "fit": {k: v for k, v in fit["sources"].items()}, "fit_prompts": len(fit["hashes"]),
                        "builder": {"path": BUILDER, "sha256": hashlib.sha256((WORK / BUILDER).read_bytes()).hexdigest()},
                        "checkpoint": "the GATE child's merged final adapter (gate_lines.GATE_CHILD), served by the "
                                      "probe session's --weights; the same weights the full read serves",
                        "decode": STEP, "repair_budget": "--max_turns 2 (one repair turn), as the read",
                        "sampler": "halo_env.eval's own sampling at --sampling_seed 0, as the read's ss0 sessions",
                        "scoring": "recipe/gate_probe.py score: compiled episode and gate_edit.adopt; 17 in the "
                                   "denominator, no edit, no replacement"}}
    rules = {"pick": "module doc of recipe/gate_probe.py"}
    m = brh.manifest("gate-adopt-probe", "BT-GATE's pre-read adoption probe: one fresh prompt per training procedure",
                     BLOCK, items, [], rules, [[i["family_id"], i["prompt_seed"], i["unseen_seeds"], i["user_prompt_sha256"]]
                                               for i in items], ("unseen_seeds",), common)
    rows = train_manifest.rows(judged, m, k_unseen=4, mode="compile", format="js")
    if len(rows) != N:
        raise SystemExit(f"train_manifest.rows gave {len(rows)} rows, not {N}")
    return m


SESSION = f"session__{STEM}.json"  # halo_modal.session's record in the probe session's --out
SESSION_ID = re.compile(r"[0-9a-f]{32}")
BASE = f"{TAG}__{STEM}__seed0"  # the probe eval step's --tag and its files' stem
PROBE_FILES = {"session": SESSION, "summary": f"{BASE}.json", "trajectories": f"{BASE}.trajectories.jsonl",
               "log": f"{BASE}.log"}  # every file score reads; the log is halo_modal.session's eval-step log


def registered_manifest(raw: bytes | None = None, work: Path | None = None) -> dict:
    """The probe manifest parsed from ``raw`` (default: the file at :data:`MANIFEST` under ``work``), refused unless
    those exact bytes hash to the registered :data:`MANIFEST_SHA256` (Peer 1505a section 3 #3: an item's user hash
    changed at the expected path still scored 17/17) and hold 17 distinct IDs, the items' own IDs in order, under their
    own ``ids_sha256``. Generation (gate_lines.probe_line), pair building and scoring all go through here."""
    from halo_env import dataset

    if raw is None:
        raw = (Path(work or WORK) / MANIFEST).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != MANIFEST_SHA256:
        raise SystemExit(f"{MANIFEST} hashes to {got[:12]}, not the registered manifest {MANIFEST_SHA256[:12]}")
    m = json.loads(raw)
    ids = m.get("ids") if isinstance(m, dict) else None
    if not isinstance(ids, list) or len(ids) != N or len(set(ids)) != N or not all(isinstance(i, str) for i in ids) \
            or [i.get("id") for i in m.get("items") or []] != ids or dataset.canon_sha256(ids) != m.get("ids_sha256"):
        raise SystemExit(f"the registered manifest does not hold {N} distinct IDs, its items' own, under its ids_sha256")
    return m


class Snapshot:
    """One read of the probe output (Peer 1505a section 3 #4): every file score uses, read once into bytes that are
    validated, hashed and scored, and never read again. ``sha256`` is computed here, from these bytes."""

    __slots__ = ("out_dir", "_blobs", "_sha")

    def __init__(self, out_dir: Path, blobs: dict[str, bytes]):
        object.__setattr__(self, "out_dir", str(out_dir))
        object.__setattr__(self, "_blobs", tuple(sorted((k, bytes(v)) for k, v in blobs.items())))
        object.__setattr__(self, "_sha", tuple((k, hashlib.sha256(v).hexdigest()) for k, v in self._blobs))

    def __setattr__(self, *_):
        raise AttributeError("a probe snapshot is immutable")

    def blob(self, key: str) -> bytes:
        return dict(self._blobs)[key]

    @property
    def sha256(self) -> dict[str, str]:
        return {PROBE_FILES[k]: v for k, v in self._sha}


def snapshot(out_dir: Path) -> Snapshot:
    """The probe output under ``out_dir`` (:data:`PROBE_FILES`), each file read exactly once; a missing one is
    INCOMPLETE."""
    blobs = {}
    for key, name in PROBE_FILES.items():
        try:
            blobs[key] = (Path(out_dir) / name).read_bytes()
        except OSError as e:
            raise Incomplete(f"no probe output {name}: {e}") from None
    return Snapshot(Path(out_dir), blobs)


LOG_RC = re.compile(r"rc: (-?[0-9]+) wall_s: [0-9]+(?:\.[0-9]+)?")


def outer_status(log: bytes, session_id: str, served: str) -> int:
    """The eval step's exit status from the one outer process-status header halo_modal.session writes (Peer 1505a
    section 3 #6: a log headed ``rc: 1`` with a stray ``rc: 0 `` line in its stdout passed): line 1 ``args: <argv>``,
    line 2 ``rc: <n> wall_s: <s>``, line 3 ``--- stdout``. The argv binds the log to the same attempt: exactly one
    ``--session_id`` (the session's), ``--tag`` (the probe's), ``--items_manifest`` (the registered path),
    ``--sampling_seed 0`` and ``--serving`` whose weights are the session's. Anything else is INCOMPLETE; the status is
    returned, and score needs 0."""
    import ast

    try:
        head = log.decode("utf-8").split("\n", 3)
    except UnicodeDecodeError:
        raise Incomplete("the probe's eval log is not UTF-8") from None
    if len(head) < 4 or not head[0].startswith("args: ") or head[2] != "--- stdout":
        raise Incomplete("the probe's eval log has no outer header (args, rc, --- stdout)")
    m = LOG_RC.fullmatch(head[1])
    if not m:
        raise Incomplete(f"the probe's eval log's status line is {head[1][:80]!r}, not rc: <n> wall_s: <s>")
    try:
        argv = ast.literal_eval(head[0][len("args: "):])
    except (ValueError, SyntaxError):
        argv = None
    if not isinstance(argv, list) or not all(isinstance(x, str) for x in argv):
        raise Incomplete("the probe's eval log's args are not one argv")

    def one(flag: str) -> str | None:
        at = [i for i, x in enumerate(argv) if x == flag]
        return argv[at[0] + 1] if len(at) == 1 and at[0] + 1 < len(argv) else None

    try:
        weights = (json.loads(one("--serving") or "null") or {}).get("weights")
    except (ValueError, AttributeError):
        weights = None
    want = {"--session_id": session_id, "--tag": BASE, "--items_manifest": MANIFEST, "--sampling_seed": "0"}
    off = {k: one(k) for k, v in want.items() if one(k) != v}
    if off or weights != served:
        raise Incomplete(f"the probe's eval log is another attempt's (args {off or ''} serving {weights!r}, not "
                         f"session {session_id} on {served})")
    return int(m.group(1))


def _exact(what: str, entries: list, want: list[str]) -> dict[str, dict]:
    """``entries`` as the map from each manifest ID to its one entry (Peer 1505a section 3 #5): every entry a dict
    with a string ID, each manifest ID exactly once, nothing else, and no slice (the probe runs none)."""
    ids = [e.get("id") if isinstance(e, dict) else None for e in entries]
    if not all(isinstance(i, str) for i in ids) or sorted(ids) != want:
        raise Incomplete(f"the {what} hold {len(ids)} rows ({len(set(map(str, ids)))} ids), not each of the "
                         f"manifest's {len(want)} ids exactly once")
    sliced = sorted(e["id"] for e in entries if "slice" in e)
    if sliced:
        raise Incomplete(f"the {what} carry a slice on {sliced[:3]}: the probe runs no slice")
    return {e["id"]: e for e in entries}


def bound(snap: Snapshot, manifest: dict, serving: str, session_id: str) -> dict[str, Any]:
    """The probe output in one snapshot bound to one launch, or Incomplete: the session record (halo_modal.session)
    has ``session_id`` (the launch claim's) and served ``serving``, and finished the probe step without a stop; the
    eval step's outer header says rc 0 for that session and serving (:func:`outer_status`); the summary's meta, the
    trajectories' meta line and every trajectory row carry that id, and both metas that serving; the summary's episodes
    and the trajectory rows are each exactly the manifest's IDs once, unsliced (:func:`_exact`). Returns the binding
    and the validated episode and row maps, which are what score scores."""
    if not (isinstance(session_id, str) and SESSION_ID.fullmatch(session_id)):
        raise SystemExit(f"score needs the launch claim's 32-hex session id, not {session_id!r}")
    if not (isinstance(serving, str) and re.fullmatch(SERVING_FORM, serving)):
        raise SystemExit(f"score needs the arm's serving <path>@sha256:<64 hex>, not {serving!r}")
    try:
        rec = json.loads(snap.blob("session"))
        rep = json.loads(snap.blob("summary"))
        lines = [json.loads(x) for x in snap.blob("trajectories").decode("utf-8").splitlines() if x.strip()]
    except ValueError as e:
        raise Incomplete(f"unreadable probe output: {e}") from None
    if not isinstance(rec, dict) or not isinstance(rep, dict) or not all(isinstance(x, dict) for x in lines):
        raise Incomplete("the probe output is not a session record, a summary and trajectory rows")
    sid, served = rec.get("session_id"), (rec.get("serving") or {}).get("weights")
    if sid != session_id:
        raise Incomplete(f"the session record's id {sid!r} is not the launch's {session_id}")
    if served != serving:
        raise Incomplete(f"the session served {served!r}, not {serving!r}")
    if rec.get("stopped") or STEP not in (rec.get("step_wall_s") or {}):
        raise Incomplete(f"the session did not finish the probe step (stopped {rec.get('stopped')!r})")
    rc = outer_status(snap.blob("log"), sid, served)
    if rc != 0:
        raise Incomplete(f"the probe's eval step exited {rc}")
    if not lines or not isinstance(lines[0].get("meta"), dict):
        raise Incomplete("the trajectories have no meta line")
    for what, meta in (("summary", rep.get("meta") or {}), ("trajectories", lines[0]["meta"])):
        if meta.get("session_id") != sid or (meta.get("serving") or {}).get("weights") != served:
            raise Incomplete(f"the {what} meta names session {meta.get('session_id')!r} serving "
                             f"{(meta.get('serving') or {}).get('weights')!r}, not the session's {sid} {served}")
    meta_ids = ((rep.get("meta") or {}).get("items_manifest") or {}).get("ids_sha256")
    if meta_ids != manifest["ids_sha256"]:
        raise Incomplete(f"the probe ran items_manifest ids {meta_ids}, not the pinned {manifest['ids_sha256']}")
    rows = lines[1:]
    off = [i for i, x in enumerate(rows) if x.get("session_id") != sid]
    if off:
        raise Incomplete(f"{len(off)} trajectory rows carry another or no session id (row {off[0]})")
    want = sorted(manifest["ids"])
    episodes = rep.get("episodes")
    eps = _exact("summary", episodes if isinstance(episodes, list) else [], want)
    traj = _exact("trajectories", rows, want)
    return {"served": served, "session_id": sid, "episodes": eps, "rows": traj}


def score(out: Path | Snapshot, serving: str, session_id: str, work: Path | None = None) -> dict[str, Any]:
    """The probe count and verdict (module doc) from one :class:`Snapshot` of the session's output (``out``, or the
    snapshot taken of that directory now) under the registered manifest (:func:`registered_manifest`), after
    :func:`bound` with the launch claim's ``session_id`` and the arm's ``serving``. Exactly the validated episode and
    row maps are scored, and the record cites the sha256 of exactly the bytes scored."""
    import gate_edit as ge
    from halo_env import replay

    manifest_raw = (Path(work or WORK) / MANIFEST).read_bytes()
    manifest = registered_manifest(manifest_raw)
    snap = out if isinstance(out, Snapshot) else snapshot(out)
    binding = bound(snap, manifest, serving, session_id)
    eps, traj = binding.pop("episodes"), binding.pop("rows")
    scripts = {}
    for rid in manifest["ids"]:
        rec = traj[rid].get("record") or {}
        ok = not eps[rid].get("invalid") and not eps[rid].get("error") and rec.get("runs")
        scripts[rid] = replay.stored_script(rec) if ok else None
    per = ge.adopt(scripts)
    return {**decide({k: v for k, v in per.items()}), **binding, "files_sha256": snap.sha256,
            "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest()}


def _gate_lines():
    sys.path.insert(0, str(WORK / "modal_launch"))
    import gate_lines as gl

    return gl


def launch_claim(arm: str, work: Path | None = None) -> dict[str, Any]:
    """The arm's one probe launch (Peer 1505a section 3 #1), read through its producer's own reader,
    ``gate_lines.launch_claim``: halo_modal.session ``--claim`` wrote ``results/<lane>-pareto/gate/probe/launch-<arm>.claim``
    exclusively before serving; it must be committed once, name its own path, the probe's model and steps, a 32-hex
    session id and the arm's probe output directory (A's and E3's from gate_lines.probe_out, B's lane-h2's
    ``gate_pairs_lines.PROBE_OUT``). Returns {arm, session_id, out_dir, weights, path, sha256}."""
    if arm not in ARM_ORDER:
        raise SystemExit(f"arm {arm!r}: the cohort's arms are {list(ARM_ORDER)}")
    gl = _gate_lines()
    w = Path(work or WORK)
    out = gl.b_module().PROBE_OUT if arm == "B" else None
    void = None
    if arm in gl.ARMS:  # GATE-COHORT-RULE addendum 2: the one infra-void relaunch, read only behind its receipt
        r2 = gl.launch_claim_rel(arm, r2=True)
        has_void = (w / gl.void_receipt_rel(arm)).exists() or _at_head(gl.void_receipt_rel(arm), w)
        if has_void:
            void = gl.void_receipt(arm, w)
            c = gl.launch_claim(arm, w, r2=True)  # refuses while r2 is not committed: the arm stays INCOMPLETE
            first, second = gl._first_add(void["receipt"], w), gl._first_add(r2, w)
            anc = subprocess.run(["git", "merge-base", "--is-ancestor", first, second], cwd=w).returncode == 0
            if first == second or not anc:
                raise SystemExit(f"arm {arm}'s void receipt was not committed before its relaunch claim {r2}")
            return {"arm": arm, "session_id": c["session_id"], "out_dir": c["out"], "weights": c["weights"],
                    "path": c["claim"], "sha256": c["claim_sha256"], "void_receipt": void["receipt"],
                    "void_receipt_sha256": void["receipt_sha256"]}
        if (w / r2).exists() or _at_head(r2, w):
            raise SystemExit(f"arm {arm} has a relaunch claim {r2} and no void receipt: refused")
    c = gl.launch_claim(arm, w, out=out)
    return {"arm": arm, "session_id": c["session_id"], "out_dir": c["out"], "weights": c["weights"], "path": c["claim"],
            "sha256": c["claim_sha256"]}


def _at_head(rel: str, work: Path) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"HEAD:{rel}"], cwd=work, capture_output=True).returncode == 0


def score_arm(arm: str, work: Path | None = None) -> dict[str, Any]:
    """score for an arm from its launch claim only: the claim's output directory is snapshotted once and scored
    against the claim's session id; the session's served string must be on the claimed weights (decide then binds it
    to the arm's contract serving). The record names the arm and the claim (path, sha256, session id)."""
    c = launch_claim(arm, work)
    snap = snapshot(Path(work or WORK) / c["out_dir"])
    try:
        served = (json.loads(snap.blob("session")).get("serving") or {}).get("weights")
    except (ValueError, AttributeError):
        raise Incomplete("the probe session record is not readable") from None
    if not isinstance(served, str) or served.split("@sha256:", 1)[0] != c["weights"]:
        raise Incomplete(f"the session served {served!r}, not the claimed weights {c['weights']!r}")
    if arm == "B":  # B's session facts, the check B's own scorer makes, before any count (Peer 1550a 18:52Z)
        try:
            _gate_lines().b_module().session_facts(snap)
        except SystemExit as e:
            raise Incomplete(f"arm B: {e}") from None
    got = score(snap, served, c["session_id"], work)
    return {**got, "arm": arm, "launch_claim": {"path": c["path"], "sha256": c["sha256"], "session_id": c["session_id"]},
            **({"void_receipt": {"path": c["void_receipt"], "sha256": c["void_receipt_sha256"]}} if "void_receipt" in c else {})}


def decide(per: dict[str, dict]) -> dict[str, Any]:
    if len(per) != N:
        raise Incomplete(f"{len(per)} prompts scored, not {N}")
    n = sum(1 for v in per.values() if v["adopted"])
    return {"adopted": n, "n": N, "bar": BAR, "verdict": "PURSUE" if n >= BAR else "DISCARD",
            "per_prompt": {k: {"adopted": v["adopted"], "reason": v["reason"]} for k, v in sorted(per.items())}}


COHORT_RULE = "research/peers/rungs/GATE-COHORT-RULE.md"
COHORT_RULE_SHA256 = "8a77148916eb53bd2858cd92a269d86a77dd5a7576fe64097d7447892ef758ce"  # as frozen by the lead (12-05)
ARM_ORDER = ("A", "E3", "B")  # the fixed cost order that breaks ties
SERVING_FORM = r"[^\s@]+@sha256:[0-9a-f]{64}"


def choose(counts: dict[str, int | None]) -> str | None:
    """The cohort's winner from each arm's valid count (None: no valid count), or None when no arm is eligible."""
    def eligible(arm: str) -> bool:
        c = counts.get(arm)
        if c is None or c < BAR:
            return False
        return arm != "B" or (counts.get("A") is not None and c >= counts["A"])
    ok = [a for a in ARM_ORDER if eligible(a)]
    return max(ok, key=lambda a: (counts[a], -ARM_ORDER.index(a))) if ok else None


def registered_ids(work: Path | None = None) -> list[str]:
    """The probe manifest's 17 IDs, from :func:`registered_manifest` (its file's bytes at sha256 9ba1232f)."""
    return sorted(registered_manifest(None, work)["ids"])


def score_problems(rec: dict, ids: list[str]) -> list[str]:
    """What makes a PURSUE/DISCARD score record not one count over the registered 17 (Peer 1320a new finding 3)."""
    per = rec.get("per_prompt")
    p = []
    if not isinstance(per, dict) or sorted(per) != sorted(ids):
        p.append(f"its prompts are not the registered manifest's {N} IDs")
        per = {}
    if any(not isinstance(v, dict) or type(v.get("adopted")) is not bool or not isinstance(v.get("reason"), str)
           for v in per.values()):
        p.append("a per-prompt adoption is not a strict boolean with a reason")
    n = rec.get("adopted")
    if type(n) is not int or n != sum(1 for v in per.values() if isinstance(v, dict) and v.get("adopted") is True):
        p.append(f"its count {n!r} is not its own per-prompt sum")
    if (type(rec.get("n")), rec.get("n"), type(rec.get("bar")), rec.get("bar")) != (int, N, int, BAR):
        p.append(f"its n/bar {rec.get('n')!r}/{rec.get('bar')!r} are not {N}/{BAR}")
    elif type(n) is int and rec.get("verdict") != ("PURSUE" if n >= BAR else "DISCARD"):
        p.append(f"its verdict {rec.get('verdict')!r} disagrees with {n}/{N} at the bar {BAR}")
    if not isinstance(rec.get("served"), str):
        p.append("it names no served weights")
    if not isinstance(rec.get("session_id"), str) or not SESSION_ID.fullmatch(rec["session_id"]):
        p.append(f"it names no launch's session id ({rec.get('session_id')!r}): score binds every count to one launch")
    return p


def cohort(scores: dict[str, dict | None], serving: dict[str, str], dropped: dict[str, str],
           ids: list[str], void: dict[str, str] | None = None) -> dict[str, Any]:
    """The cohort selection record (module doc) from each scheduled arm's score record (or None), the serving identity
    its committed merge contract gives (never the caller's), and the dropped arms' reasons, over the registered IDs.
    Exactly A, E3 and B each have one score or one drop (new finding 2); a PURSUE/DISCARD record that is not one count
    over the registered 17 refuses the whole decision (new finding 3); a session that served other weights than the
    arm's contract has no count (new finding 4), and so does an arm in ``void`` (E3 whose actual fit is not A's but
    for the epochs, new finding 1)."""
    arms = sorted(set(scores) | set(dropped), key=lambda a: (ARM_ORDER + (a,)).index(a))
    if tuple(arms) != ARM_ORDER or set(scores) & set(dropped):
        raise SystemExit(f"arms {arms}: exactly A, E3 and B, each scored or dropped once (scored {sorted(scores)}, "
                         f"dropped {sorted(dropped)})")
    disp, counts, per = {}, {}, {}
    for a in arms:
        rec = scores.get(a)
        if a in dropped:
            disp[a], counts[a] = f"dropped: {dropped[a]}", None
            continue
        if not re.fullmatch(SERVING_FORM, str(serving.get(a))):
            raise SystemExit(f"arm {a} is scored but its contract gives no serving <path>@sha256:<64 hex> ({serving.get(a)!r})")
        if rec is None or rec.get("verdict") not in ("PURSUE", "DISCARD"):
            disp[a], counts[a] = f"no valid count: {(rec or {}).get('verdict', 'no score record')} {(rec or {}).get('why', '')}".strip(), None
            continue
        bad = score_problems(rec, ids)
        if bad:
            raise SystemExit(f"arm {a}'s score record is refused: {bad}")
        if rec["served"] != serving[a]:
            disp[a], counts[a] = f"no valid count: the probe served {rec['served']!r}, not its contract's {serving[a]!r}", None
            continue
        if (void or {}).get(a):
            disp[a], counts[a] = f"no valid count: {void[a]}", None
            continue
        counts[a] = rec["adopted"]
        per[a] = {k for k, v in rec["per_prompt"].items() if v["adopted"]}
        disp[a] = f"{counts[a]}/{N}"
    sids = {a: scores[a]["session_id"] for a in arms if a in per}
    if len(set(sids.values())) != len(sids):
        raise SystemExit(f"two arms' counts come from one launch (session ids {sids}): each arm is its own probe session")
    win = choose(counts)
    ranked = sorted((a for a in arms if counts[a] is not None), key=lambda a: (-counts[a], ARM_ORDER.index(a)))
    disc = None
    if len(ranked) >= 2:
        x, y = ranked[:2]
        disc = {"top_two": [x, y], f"{x}_not_{y}": len(per[x] - per[y]), f"{y}_not_{x}": len(per[y] - per[x])}
    return {"kind": "gate-cohort-selection", "version": 2, "rule": {"path": COHORT_RULE, "sha256": COHORT_RULE_SHA256},
            "manifest": {"path": MANIFEST, "sha256": MANIFEST_SHA256}, "bar": BAR, "n": N, "order": list(ARM_ORDER),
            "arms": arms, "dispositions": disp, "counts": counts, "verdict": "SELECTED" if win else "NONE", "winner": win,
            "winner_serving": serving[win] if win else None,
            "winner_digest": serving[win].split("@sha256:", 1)[1] if win else None,
            "discordant": disc, "session_ids": sids, "ss0_reads_allowed": 1 if win else 0}


def publish(got: dict, work: Path = WORK) -> bytes:
    """Write the decision once (Peer 1320a new finding 5): an exclusive claim (O_CREAT | O_EXCL) naming the record's
    sha256 is taken first, then the record is published by a hard link of a complete temporary file, which never
    replaces an existing one. A second caller, concurrent or later, finds the claim and refuses. A claim left with no
    selection (a crash between the two) also refuses: the lead resolves it by hand."""
    out, claim = Path(work) / SELECTION, Path(work) / CLAIM
    body = (json.dumps(got, indent=1, sort_keys=True) + "\n").encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise SystemExit(f"{CLAIM} exists: the cohort decides once") from None
    with os.fdopen(fd, "wb") as f:
        f.write((json.dumps({"selection_sha256": hashlib.sha256(body).hexdigest(),
                             "claimed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
                            sort_keys=True) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, out)
        except FileExistsError:
            raise SystemExit(f"{SELECTION} exists: the cohort decides once") from None
    finally:
        tmp.unlink(missing_ok=True)
    return body


def _fit(bakes: dict[str, str], work: Path) -> list[str]:
    """gate_chain_diff.fit_problems on A's and E3's committed bake records."""
    sys.path.insert(0, str(WORK / "modal_launch"))
    import gate_chain_diff as cd
    import gate_lines as gl

    return cd.fit_problems(json.loads(gl.committed(bakes["A"], work)), json.loads(gl.committed(bakes["E3"], work)))


def claimed_scores(scores: dict[str, dict | None], work: Path | None = None) -> dict[str, dict]:
    """Each counted arm's score bound to that arm's registered launch (Peer 1550a 16:32Z: a score from a second launch
    at B's identical weights, 12/17 against B's registered 0/17, selected B; best-of-n through the selector). A score
    with a PURSUE/DISCARD verdict must carry its arm, its session id and the launch claim it was scored from (path,
    sha256, session id), and they must equal the claim read now at that arm's registered path
    (:func:`launch_claim`). Any difference refuses the whole decision before anything is published. Returns the claims
    the counts are bound to."""
    out = {}
    for a, rec in scores.items():
        if not isinstance(rec, dict) or rec.get("verdict") not in ("PURSUE", "DISCARD"):
            continue
        c = launch_claim(a, work)
        lc = rec.get("launch_claim") if isinstance(rec.get("launch_claim"), dict) else {}
        want = {"arm": a, "session_id": c["session_id"], "claim_path": c["path"], "claim_sha256": c["sha256"],
                "claim_session_id": c["session_id"]}
        got = {"arm": rec.get("arm"), "session_id": rec.get("session_id"), "claim_path": lc.get("path"),
               "claim_sha256": lc.get("sha256"), "claim_session_id": lc.get("session_id")}
        off = sorted(k for k in want if got[k] != want[k])
        if off:
            raise SystemExit(f"arm {a}'s score is not from its registered launch {c['path']} (session "
                             f"{c['session_id']}, claim {c['sha256'][:12]}): {off} differ")
        out[a] = {"path": c["path"], "sha256": c["sha256"], "session_id": c["session_id"]}
    return out


def decide_cmd(arm_scores: dict[str, str], bakes: dict[str, str], dropped: dict[str, str], work: Path = WORK,
               contract=None, fit=None) -> dict:
    """decide: each score file read once into one byte buffer that is both hashed and parsed (new finding 6), each
    scored arm's serving from its committed verified merge (``gate_lines.arm_contract`` on its committed bake record;
    new finding 4), E3's actual fit compared with A's (``gate_chain_diff.fit_problems`` on both committed bake records,
    new finding 1: A's record is named even when A has no count; without it E3 has none), the cohort record, then
    :func:`publish`."""
    if contract is None:
        sys.path.insert(0, str(WORK / "modal_launch"))
        import gate_lines as gl

        contract = gl.arm_contract
    fit = fit or _fit
    if set(arm_scores) - set(bakes) or set(bakes) - set(arm_scores) - ({"A"} if "E3" in arm_scores else set()):
        raise SystemExit(f"each scored arm names its committed bake record (and A's, for E3's fit): scored "
                         f"{sorted(arm_scores)}, bake records {sorted(bakes)}")
    raw = {a: Path(v).read_bytes() if Path(v).is_file() else None for a, v in arm_scores.items()}
    scores = {a: json.loads(b) if b is not None else None for a, b in raw.items()}
    claims = claimed_scores(scores, work)
    contracts = {a: contract(a, bakes[a], work) for a in sorted(arm_scores, key=ARM_ORDER.index)}
    void = {}
    if "E3" in arm_scores:
        bad = fit(bakes, work) if "A" in bakes else ["no A bake record to compare E3's actual fit with"]
        if bad:
            void["E3"] = f"E3's actual fit is not A's but for the epochs: {bad}"
    got = cohort(scores, {a: c["serving"] for a, c in contracts.items()}, dropped, registered_ids(work), void)
    got["scores_sha256"] = {a: hashlib.sha256(b).hexdigest() for a, b in raw.items() if b is not None}
    got["launch_claims"] = claims
    got["contracts"] = {a: {k: c[k] for k in ("bake_record", "bake_record_sha256", "merge_record_sha256", "record",
                                              "path", "digest", "serving", "final_step")} for a, c in contracts.items()}
    got["fit"] = {"compared": "E3" in arm_scores and "A" in bakes, "bake_records": dict(sorted(bakes.items())),
                  "problems": void.get("E3")}
    publish(got, work)
    return got


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("score")
    c.add_argument("--arm", required=True, choices=ARM_ORDER, help="the arm whose launch claim names the output, "
                   "session id and serving")
    c.add_argument("--json", type=Path)
    dp = sub.add_parser("decide")
    dp.add_argument("--arm", action="append", default=[], help="NAME=<score.json> (gate_probe score --json)")
    dp.add_argument("--bake", action="append", default=[], help="NAME=<committed sft_r4__<tag>.json>, repo-relative")
    dp.add_argument("--dropped", action="append", default=[], help="NAME=<why>")
    a = ap.parse_args(argv)
    if a.cmd == "decide":
        kv = lambda xs: dict(x.split("=", 1) for x in xs)  # noqa: E731
        got = decide_cmd(kv(a.arm), kv(a.bake), kv(a.dropped))
        print(json.dumps(got, indent=1, sort_keys=True))
        return 0 if got["verdict"] == "SELECTED" else 1
    if a.cmd == "select":
        if a.out.exists():
            raise SystemExit(f"{a.out} exists")
        m = select()
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"ids": m["ids"], "sha256": hashlib.sha256(a.out.read_bytes()).hexdigest()}, indent=1))
        return 0
    try:
        got = score_arm(a.arm)
    except Incomplete as e:
        got = {"verdict": "INCOMPLETE", "why": str(e)}
    print(json.dumps(got, indent=1))
    if a.json:
        a.json.write_text(json.dumps(got, indent=1) + "\n")
    return {"PURSUE": 0, "DISCARD": 1}.get(got["verdict"], 2)


if __name__ == "__main__":
    sys.exit(main())
