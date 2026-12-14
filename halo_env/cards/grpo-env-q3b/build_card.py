"""Build the grpo-env-q3b card from code: both sets (smoke n=1, real run n=64), each built twice, and the manifest
with its contamination ``gate``, the record ``evalspec.py pair --data_manifest`` reads.

    PYTHONPATH=halo_env:worlds:bridge python halo_env/cards/grpo-env-q3b/build_card.py --commit <sha> --data <dir> \
        [--write] [--install halo_env/data/grpo-env-q3b]

Run from the work tree root. The build reads a ``git archive`` of ``--commit`` (halo_env, worlds, bridge) in a
scratch directory and runs that commit's own copy of this file there, so other lanes' uncommitted edits in the work
tree never enter it; the manifest names the commit. ``--data`` receives ``compile-grpo`` (smoke) and
``real-run-n64/compile-grpo``. ``--write`` writes the card's manifest; ``--install`` copies both sets into the local
data directory the recipe tests read, after checking them against the manifest.

The gate, one section per check, each with ``pass``; ``gate.pass`` is all of them:

- ``provenance_allowlist``: train rows carry training seeds only (``dataset.is_training_seed``) and come from
  train-split families; test rows (the in-run checkpoint pick) carry seeds of the GRPO test block only, never the
  climb or final block, and come from dev-split families. No held-out family appears.
- ``bank_text``: no train or test prompt carries a hand-written eval bank text (``halo_env.bank_gate``). It reads the
  prompts; the bank hits in the training worlds are recorded by bank as information.
- ``judged_text``: Lane A's check (``worlds/tools/judged_text_check.py``) over this manifest's training worlds, both
  sets. Training text here is the worlds themselves (the prompt and every tool result a rollout reads), so ``pass``
  reads the worlds: the check is ``ok``, no source is stale and it read every training world.
- ``eval_overlap``: no set shares a world or a prompt with any eval-q3b eval or item bank (v3_wf included), and the
  R4BANK training guard (R4GUARD-WIRE, lead 12-02: Lane G's ``r4bank_worlds.training_conflicts``) finds nothing in
  any row of either split or in either set's data directory: no row names one of R4BANK's 18 families or carries a
  seed of its blocks 430 to 433 or their unseen pool, and no set sits under a source that conflicts with it.

``gate.version`` is ``paired.CONTAMINATION_GATE_VERSION`` (2): the pair guardrail requires eval_overlap from v2 on.
A card built before it has no version and is judged under v1.

Recorded, not gated: the judgment hand-over share of train instances (and of the climb's main rows), and how many
training worlds changed content against the reference card (``--reference``).

The Hub files (``export``): the real run's two splits as ``grpo/train.jsonl`` and ``grpo/test.jsonl``, which the
card's front matter names (config ``grpo``). The Hub's loader reads jsonl, not a ``save_to_disk`` directory. Exporting
builds nothing: it reads the installed real-run set, refuses it unless its files and row index equal the manifest's
``real_run``, and writes one row per line (JSON, sorted keys, UTF-8). ``--write`` records each file's sha256 in the
manifest's ``files``, the record ``halo_env.hf_stage`` checks before it stages a file::

    PYTHONPATH=halo_env:worlds:bridge python halo_env/cards/grpo-env-q3b/build_card.py export \
        --installed halo_env/data/grpo-env-q3b --out <dir> [--write]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

CARD_DIR = Path(__file__).resolve().parent
WORK = CARD_DIR.parents[2]
MANIFEST = CARD_DIR / "manifest.json"
EVAL_SPEC = CARD_DIR.parent / "eval-q3b" / "spec.json"

SETS = {"smoke": 1, "real_run": 64}
DATA_DIRS = {"smoke": "compile-grpo", "real_run": "real-run-n64/compile-grpo"}  # recipe/make_configs.py reads the real run
REFERENCE_CARD = "1c9ebc8"  # the card built on worlds 06efced2472849fb
N_TEST, K_UNSEEN, SEED, FORMAT = 1, 4, 0, "js"
HASH_SEEDS = ("101", "202")
READ_ONLY_KEY = f"{K_UNSEEN} (read-only families, exempt)"


def build_command(n: int) -> list[str]:
    return ["-m", "halo_env.dataset", "--grpo", "--format", FORMAT, "--n", str(n), "--n_test", str(N_TEST),
            "--k_unseen", str(K_UNSEEN), "--seed", str(SEED)]  # fmt: skip


def build_text(n: int) -> str:
    return "python " + " ".join(build_command(n)) + " --out <dir>/compile-grpo"


def files_sha256(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


def build_twice(n: int, out: Path, *, run: Callable[..., Any] = subprocess.run) -> dict[str, str]:
    """Build the set into ``out`` under PYTHONHASHSEED 101 and again under 202 into a scratch directory; every file
    must be byte-equal. Returns the files' sha256."""
    shas = []
    with tempfile.TemporaryDirectory() as scratch:
        for hash_seed, target in zip(HASH_SEEDS, (out, Path(scratch) / "compile-grpo")):
            path = os.pathsep.join(str(Path(p).resolve()) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p)
            env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": path}
            done = run([sys.executable, *build_command(n), "--out", str(target)], env=env, cwd=WORK, capture_output=True, text=True)
            if done.returncode:
                raise SystemExit(f"n={n} build failed ({done.returncode}):\n{done.stderr[-3000:]}")
            shas.append(files_sha256(target))
    if shas[0] != shas[1]:
        diff = sorted(k for k in set(shas[0]) | set(shas[1]) if shas[0].get(k) != shas[1].get(k))
        raise SystemExit(f"n={n}: the two builds differ in {diff}")
    return shas[0]


def read_splits(root: Path) -> dict[str, list[dict[str, Any]]]:
    from datasets import load_from_disk

    d = load_from_disk(str(root))
    return {name: [dict(r) for r in d[name]] for name in ("train", "test")}


def prompt_sha(row: Mapping[str, Any]) -> str:
    return hashlib.sha256(row["prompt"].encode()).hexdigest()


def row_index(splits: Mapping[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    return {name: [{"id": r["id"], "family_id": r["family_id"], "prompt_seed": r["prompt_seed"],
                    "unseen_seeds": list(r["unseen_seeds"]), "prompt_sha256": prompt_sha(r)} for r in rows]
            for name, rows in splits.items()}  # fmt: skip


# --- the gate ------------------------------------------------------------------------------------------------------


FAMILY_SCOPE = {"train": "train", "test": "dev"}  # the split each GRPO split's rows must come from; never heldout_family


def provenance_gate(splits: Mapping[str, list[dict[str, Any]]], family_split: Mapping[str, str]) -> dict[str, Any]:
    """Seeds and family scope. ``family_split``: each family id's worlds split (``train``, ``dev``,
    ``heldout_family``). Train rows: training seeds only, train-split families only. Test rows (the in-run checkpoint
    pick): seeds in the GRPO test block, dev-split families only. A family outside its scope, or unknown, refuses."""
    from halo_env import dataset

    refused = []
    for name, rows in splits.items():
        scope = FAMILY_SCOPE.get(name)
        for r in rows:
            seeds = [r["prompt_seed"], *r["unseen_seeds"]]
            if name == "train":
                bad = [s for s in seeds if not dataset.is_training_seed(s)]
            else:
                bad = [s for s in seeds if dataset.eval_block_of(s) != "grpo_test"]
            fam = family_split.get(r["family_id"])
            if bad or scope is None or fam != scope:
                refused.append({"split": name, "id": r["id"], "seeds": bad[:8], "family_split": fam,
                                "blocks": sorted({dataset.eval_block_of(s) or "outside training ranges" for s in bad})})  # fmt: skip
    checked = sum(len(rows) for rows in splits.values())
    return {"rows_checked": checked, "rows_refused": len(refused), "refused": refused[:20],
            "families": {name: sorted({r["family_id"] for r in rows}) for name, rows in splits.items()},
            "rule": "train: dataset.is_training_seed on the prompt seed and every unseen seed, train-split families "
                    f"only; test: every seed in eval block {dataset.GRPO_TEST_SEED} (grpo_test), none in the climb or "
                    "final blocks, dev-split families only; no held-out family in either",
            "pass": checked > 0 and not refused}  # fmt: skip


def bank_text_gate(splits: Mapping[str, list[dict[str, Any]]], gate: Any = None, *,
                   world_strings: Callable[[str, int], Iterable[tuple[str, str]]] | None = None) -> dict[str, Any]:  # fmt: skip
    """``pass`` reads the prompts: 0 hits. With ``world_strings``, the hits in every string of the training worlds are
    recorded by bank as information (lead ruling 12-02): the apps share background banks across splits by design,
    and judged_text, not this section, is the gate for meaning in the worlds."""
    if gate is None:
        from halo_env.bank_gate import Gate

        gate = Gate()
    hits = [{"split": name, "id": r["id"], "where": sorted({gate.keys[k] for k in found})}
            for name, rows in splits.items() for r in rows if (found := gate.hits(r["prompt"]))]  # fmt: skip
    summary = gate.summary()
    out = {"index": "hand-written eval bank texts (halo_env.bank_gate)", "match": f"first {summary.get('prefix')} chars",
           "keys": summary.get("keys", 0), "reads": "prompts", "prompts_checked": sum(len(rows) for rows in splits.values()),
           "hits": len(hits), "examples": hits[:20], "pass": summary.get("keys", 0) > 0 and not hits}  # fmt: skip
    if world_strings is not None:
        by: dict[str, dict[str, Any]] = {}
        worlds = sorted(training_worlds(splits.get("train", [])))
        for fam, seed in worlds:
            for _path, text in world_strings(fam, seed):
                for k in gate.hits(text) if isinstance(text, str) else ():
                    b = by.setdefault(gate.keys[k], {"strings": 0, "worlds": set(), "families": set()})
                    b["strings"] += 1
                    b["worlds"].add((fam, seed))
                    b["families"].add(fam)
        out["world_hits"] = {
            "worlds_read": len(worlds), "counts_in_pass": False,
            "note": "information only: the apps' background tickets, subjects and stock texts are shared across splits "
                    "by design; judged_text is the gate for meaning in the worlds",
            "by_bank": {bank: {"strings": v["strings"], "worlds": len(v["worlds"]), "families": sorted(v["families"])}
                        for bank, v in sorted(by.items(), key=lambda kv: -kv[1]["strings"])}}  # fmt: skip
    return out


def judged_text_check() -> Any:
    """Lane A's check, loaded from its file beside ``halo_worlds`` (the same check sft_build runs)."""
    origin = importlib.util.find_spec("halo_worlds").origin
    path = Path(origin).resolve().parents[1] / "tools" / "judged_text_check.py"
    spec = importlib.util.spec_from_file_location("judged_text_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def judged_text_gate(manifest_path: Path, worlds: int, *, check: Any = None) -> dict[str, Any]:
    """Lane A's record for this manifest, minus each finding's ``shared`` examples (evaluation text; the manifest is
    published, ``shared_count`` stays). ``pass``: ``ok``, no stale source, and the worlds read equal ``worlds``, the
    distinct training worlds of both sets (fails closed on a partial read)."""
    jt = check or judged_text_check()
    result = jt.run_check(manifests=[str(manifest_path)])
    for source in result["sources"]:
        source["source"] = Path(source["source"]).name
        source["findings"] = [{k: v for k, v in f.items() if k != "shared"} for f in source["findings"]]
    read = sum(s["units"] for s in result["sources"] if s["kind"] == "worlds")
    stale = any(s.get("stale") for s in result["sources"])
    return {**result, "check_sha256": hashlib.sha256(Path(jt.__file__).read_bytes()).hexdigest(), "pass_reads": "worlds",
            "worlds_expected": worlds, "pass": result["ok"] is True and not stale and read == worlds > 0}  # fmt: skip


def with_pass(sections: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return {**sections, "pass": bool(sections) and all(v.get("pass") is True for v in sections.values())}


def card_gate(sections: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The manifest's ``gate``: the sections, ``pass`` (all of them) and ``version``, the gate version whose required
    sections ``paired.contamination_guardrail`` checks (v2: eval_overlap among them)."""
    from halo_env.paired import CONTAMINATION_GATE_VERSION

    return {**with_pass(sections), "version": CONTAMINATION_GATE_VERSION}


# --- facts about the rows ------------------------------------------------------------------------------------------


def training_worlds(index: Iterable[Mapping[str, Any]]) -> set[tuple[str, int]]:
    return {(r["family_id"], s) for r in index for s in (r["prompt_seed"], *r["unseen_seeds"])}


def handover_share(worlds: Any, rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Judgment hand-overs: unseen instances the generator made ambiguous on purpose (``backends.is_ambiguous``, a
    label answered unsure, which the task says to hand over). A measurement, not a gate (lead, 12-02)."""
    from halo_env import backends

    total = amb = rows_with = 0
    by_family: Counter = Counter()
    for r in rows:
        fam = worlds.get(r["family_id"])
        flags = [backends.is_ambiguous(fam.sample(s)) is True for s in r["unseen_seeds"]]
        total += len(flags)
        amb += sum(flags)
        rows_with += any(flags)
        if any(flags):
            by_family[r["family_id"]] += sum(flags)
    return {"unseen_instances": total, "handover_instances": amb, "share": round(amb / total, 4) if total else None,
            "rows_with_one_or_more": rows_with, "by_family": dict(sorted(by_family.items()))}  # fmt: skip


def noop_facts(worlds: Any, train: list[dict[str, Any]]) -> dict[str, Any]:
    """Noop seeds per train row, and the rule check: every row's unseen seeds equal noop-cap-1's picks, recomputed."""
    from halo_env import backends, dataset

    per_row: Counter = Counter()
    same_rule = differ_base = 0
    for r in train:
        fam = worlds.get(r["family_id"])
        pool = backends.unseen_seed_pool(r["prompt_seed"])
        if all(backends.noop(fam.sample(s)) is True for s in pool):
            per_row[READ_ONLY_KEY] += 1
        else:
            per_row[str(sum(backends.noop(fam.sample(s)) is True for s in r["unseen_seeds"]))] += 1
        capped = backends.derive_unseen_seeds(r["prompt_seed"], K_UNSEEN, family=fam, max_noop=dataset.TRAIN_MAX_NOOP)
        same_rule += capped == list(r["unseen_seeds"])
        differ_base += backends.derive_unseen_seeds(r["prompt_seed"], K_UNSEEN, family=fam) != list(r["unseen_seeds"])
    return {"noop_seeds_per_train_row": dict(sorted(per_row.items())),
            "rule_check": f"train unseen seeds equal the {dataset.UNSEEN_RULE} picks, recomputed: {same_rule}/{len(train)}; "
                          f"{differ_base} differ from base",
            "rule_ok": same_rule == len(train), "train_rows_differing_from_base_picks": differ_base}  # fmt: skip


def eval_overlap(worlds: Any, index: Mapping[str, list[dict[str, Any]]], prompts: Mapping[str, set[str]]) -> dict[str, Any]:
    """Worlds and prompt text shared with the eval-q3b items (curated, heldout, dev block 400), rebuilt from the spec's
    metas. ``prompts``: the prompt sha256 of each split of this set. Each item bank (spec.json ``banks``: v3_wf, rung
    3's bar) is checked the same way under ``banks.<name>``, from its manifest's items (``dataset.bank_rows``), so the
    climb evals' numbers above it are what they were before banks existed."""
    from halo_env import dataset

    spec = json.loads(EVAL_SPEC.read_text())
    eval_worlds: set[tuple[str, int]] = set()
    eval_prompts: set[str] = set()
    for ev in spec["evals"].values():
        meta = ev["meta_fixed"]
        rows, _ = dataset.eval_rows(worlds, ev["splits"], meta["n_per_family"], seed=meta["seed"], k_unseen=meta["k_unseen"],
                                    mode="compile", ambiguous_n=meta["ambiguous_n"], format=FORMAT)  # fmt: skip
        eval_worlds |= training_worlds(rows)
        eval_prompts |= {prompt_sha(r) for r in rows}
    train_fams = {f.id for f in worlds.families("train")}
    return {"eval_items": "eval-q3b spec: curated, heldout and dev (block 400) items, rebuilt from their metas",
            "eval_worlds": len(eval_worlds),
            "train_world_overlap": len(training_worlds(index["train"]) & eval_worlds),
            "test_world_overlap": len(training_worlds(index["test"]) & eval_worlds),
            "train_prompt_overlap": len(prompts["train"] & eval_prompts),
            "test_prompt_overlap": len(prompts["test"] & eval_prompts),
            "non_train_family_rows": sum(r["family_id"] not in train_fams for r in index["train"]),
            "max_train_seed": max(s for r in index["train"] for s in (r["prompt_seed"], *r["unseen_seeds"])),
            "banks": {name: bank_overlap(worlds, bank, index, prompts) for name, bank in (spec.get("banks") or {}).items()}}  # fmt: skip


def bank_overlap(worlds: Any, bank: Mapping[str, Any], index: Mapping[str, list[dict[str, Any]]],
                 prompts: Mapping[str, set[str]]) -> dict[str, Any]:  # fmt: skip
    """One item bank's worlds (prompt and unseen seeds) and prompts, rendered as this set's rows are, shared with it."""
    from halo_env import dataset

    rows = dataset.bank_rows(worlds, bank, format=FORMAT)
    bank_worlds, bank_prompts = training_worlds(rows), {prompt_sha(r) for r in rows}
    return {"eval_items": f"{len(rows)} items from {bank['manifest']['path']} (ids {bank['manifest']['ids_sha256'][:12]})",
            "eval_worlds": len(bank_worlds),
            **{f"{k}_world_overlap": len(training_worlds(index[k]) & bank_worlds) for k in ("train", "test")},
            **{f"{k}_prompt_overlap": len(prompts[k] & bank_prompts) for k in ("train", "test")}}  # fmt: skip


OVERLAP_KEYS = ("train_world_overlap", "test_world_overlap", "train_prompt_overlap", "test_prompt_overlap")


def r4bank_guard(splits: Mapping[str, list[dict[str, Any]]], dirs: Mapping[str, Path]) -> dict[str, Any]:
    """The R4BANK training guard on every row of each split and on each set's data directory: on this rung-4 path the
    procedure rule (R4GUARD-B, ``halo_env.r4bank_guard``: any row naming one of the 18 held-out procedures, bare or any
    variant, plus Lane G's family-id, seed and source rules). A missing R4BANK manifest refuses the build."""
    from halo_env import r4bank_guard as procedure_guard

    conflicts = {name: found[:5] for name, rows in splits.items() if (found := procedure_guard.conflicts(rows))}
    conflicts.update({f"data {name}": found for name, path in dirs.items()
                      if (found := procedure_guard.conflicts([], Path(path) / "dataset_dict.json"))})  # fmt: skip
    return {"checks": "halo_env.r4bank_guard.conflicts (the 18 held-out procedures from R4BANK's manifest, bare or any "
                      "variant; Lane G's family ids, bank seeds and conflicting sources) on every row and each set's "
                      "data directory",
            "rows_checked": sum(len(rows) for rows in splits.values()), "dirs": {k: str(v) for k, v in dirs.items()},
            "mode": "refuse", "conflicts": conflicts, "pass": not conflicts}  # fmt: skip


def eval_overlap_gate(blocks: Mapping[str, Mapping[str, Any]], splits: Mapping[str, list[dict[str, Any]]],
                      dirs: Mapping[str, Path]) -> dict[str, Any]:  # fmt: skip
    """Passes when no set shares a world or a prompt with any eval-q3b item, the item banks' included (v3_wf: a rung-3
    card is checked against the bar's own items), and the R4BANK guard (:func:`r4bank_guard`) finds nothing in
    ``splits`` (both sets' rows) or ``dirs`` (each set's data directory). ``blocks``: each set's
    ``overlap_with_eval_banks``."""
    guard = r4bank_guard(splits, dirs)
    hits = {}
    for name, ov in blocks.items():
        for scope, counts in (("evals", ov), *((f"banks.{b}", v) for b, v in (ov.get("banks") or {}).items())):
            hits.update({f"{name} {scope} {k}": counts[k] for k in OVERLAP_KEYS if counts.get(k)})
    banks = sorted({b for ov in blocks.values() for b in (ov.get("banks") or {})})
    return {"checks": f"world and prompt overlap with the eval-q3b evals and banks ({', '.join(banks) or 'none'}), and the "
                      "R4BANK training guard",
            "hits": hits, "r4bank_guard": guard, "pass": not hits and guard["pass"] is True}  # fmt: skip


def against_previous(previous: Mapping[str, Any] | None, index: Mapping[str, list[dict[str, Any]]],
                     files: Mapping[str, str]) -> dict[str, Any] | None:  # fmt: skip
    if not previous:
        return None
    old = {name: {r["id"]: r for r in previous.get("row_index", {}).get(name, [])} for name in ("train", "test")}
    out: dict[str, Any] = {"worlds_fingerprint": previous.get("worlds_fingerprint"), "halo_env_commit": previous.get("halo_env_commit")}
    for name, rows in index.items():
        before = old[name]
        out[f"{name}_rows_prompt_changed"] = sum(r["id"] in before and before[r["id"]]["prompt_sha256"] != r["prompt_sha256"] for r in rows)
        out[f"{name}_rows_seeds_changed"] = sum(r["id"] in before and before[r["id"]]["unseen_seeds"] != r["unseen_seeds"] for r in rows)
        out[f"{name}_rows_new"] = sum(r["id"] not in before for r in rows)
    prev_files = previous.get("files_sha256") or {}
    out["files_changed"] = sorted(k for k in set(files) | set(prev_files) if files.get(k) != prev_files.get(k))
    return out


# --- world content against a reference build -----------------------------------------------------------------------

DIGEST_SCRIPT = """
import hashlib, json, sys
sys.path.insert(0, sys.argv[1])
import halo_worlds
out = {}
for fam, seed in json.load(sys.stdin):
    row = halo_worlds.get(fam).sample(seed).to_json()
    out[f"{fam}/{seed}"] = hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()
json.dump(out, sys.stdout)
"""


def world_digests(worlds: Iterable[tuple[str, int]], worlds_root: Path) -> dict[str, str]:
    """sha256 of each world's full item (``sample(seed).to_json()``, typos on, as a rollout sees it), generated by
    the ``halo_worlds`` under ``worlds_root`` in a separate process."""
    done = subprocess.run([sys.executable, "-I", "-c", DIGEST_SCRIPT, str(worlds_root)], input=json.dumps(sorted(worlds)),
                          text=True, capture_output=True)  # fmt: skip
    if done.returncode:
        raise SystemExit(f"world digests under {worlds_root} failed:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout)


def world_content_change(worlds: set[tuple[str, int]], new_root: Path, ref_root: Path, ref: Mapping[str, Any]) -> dict[str, Any]:
    new, old = world_digests(worlds, new_root), world_digests(worlds, ref_root)
    changed = sorted(k for k in new if new[k] != old.get(k))
    by_family = Counter(k.rsplit("/", 1)[0] for k in changed)
    return {"reference": {"worlds_fingerprint": ref.get("worlds_fingerprint"), "worlds_commit": ref.get("worlds_commit"),
                          "halo_env_commit": ref.get("halo_env_commit")},
            "measure": "sha256 of sample(seed).to_json() per (family, seed), this build's training worlds, generated by "
                       "each commit's halo_worlds",
            "worlds": len(new), "changed": len(changed), "by_family": dict(sorted(by_family.items()))}  # fmt: skip


# --- assembly ------------------------------------------------------------------------------------------------------

EXPORT_MARK = ".grpo-card-export"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=WORK, check=True, capture_output=True, text=True).stdout.strip()


def bank_manifests(commit: str) -> list[str]:
    """The item-bank manifests the eval spec at ``commit`` names (``banks.<name>.manifest.path``), which the build's
    eval-overlap check reads, so the export carries them."""
    spec = json.loads(git("show", f"{commit}:{EVAL_SPEC.relative_to(WORK)}"))
    return sorted({b["manifest"]["path"] for b in (spec.get("banks") or {}).values()})


def export(commit: str, dest: Path) -> Path:
    """``git archive`` of ``commit`` (halo_env, worlds, bridge, and the eval spec's item-bank manifests) into
    ``dest``: the build reads the commit, never the shared work tree other lanes edit."""
    dest.mkdir(parents=True)
    archive = subprocess.run(["git", "archive", "--format=tar", commit, "halo_env", "worlds", "bridge", *bank_manifests(commit)],
                             cwd=WORK, check=True, capture_output=True).stdout  # fmt: skip
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True)
    (dest / EXPORT_MARK).write_text(commit + "\n")
    return dest


def build(data: Path, *, commit: str, worlds_commit: str, previous: Mapping[str, Any] | None,
          reference: Mapping[str, Any] | None, reference_worlds: Path | None) -> dict[str, Any]:  # fmt: skip
    """Inside an export (``EXPORT_MARK`` beside ``halo_env/``): build both sets, read them back, write the manifest."""
    import halo_worlds
    from halo_env import backends, dataset
    from halo_env.sft_build import worlds_fingerprint
    from halo_env.sft_scripts import DIALECT_PIN

    mark = WORK / EXPORT_MARK
    if not mark.exists() or mark.read_text().strip() != commit:
        raise SystemExit(f"build runs inside an export of {commit} (build_card.py --commit), not a work tree")
    if Path(halo_worlds.__file__).resolve().parents[1] != WORK / "worlds":
        raise SystemExit(f"halo_worlds imported from {halo_worlds.__file__}, not the export")
    fingerprint = worlds_fingerprint(halo_worlds)
    jt = judged_text_check()
    if jt.worlds_fingerprint() != fingerprint:
        raise SystemExit(f"worlds fingerprint: halo_env {fingerprint} vs judged_text_check {jt.worlds_fingerprint()}")
    common = {"halo_env_commit": commit[:7], "build_source": f"git archive {commit[:12]} (halo_env, worlds, bridge)",
              "unseen_rule": dataset.UNSEEN_RULE, "dialect_pin": DIALECT_PIN, "worlds_fingerprint": fingerprint,
              "worlds_commit": worlds_commit, "prompt_version": dataset.prompt_version("compile", FORMAT)}  # fmt: skip
    worlds = backends.load_worlds("halo_worlds")
    family_split = {f.id: split for split in ("train", "dev", "heldout_family") for f in worlds.families(split)}
    spec = json.loads(EVAL_SPEC.read_text())
    cur = spec["evals"]["curated"]["meta_fixed"]
    climb, _ = dataset.eval_rows(worlds, spec["evals"]["curated"]["splits"], cur["n_per_family"], seed=cur["seed"],
                                 k_unseen=cur["k_unseen"], mode="compile", ambiguous_n=0, format=FORMAT)  # fmt: skip
    climb_share = handover_share(worlds, [r for r in climb if not r.get("slice")])
    blocks: dict[str, dict[str, Any]] = {}
    for name, n in SETS.items():
        out = data / DATA_DIRS[name]
        files = build_twice(n, out)
        splits = read_splits(out)
        index = row_index(splits)
        facts = noop_facts(worlds, splits["train"])
        if not facts.pop("rule_ok"):
            raise SystemExit(f"{name}: {facts['rule_check']}")
        prompts = {k: {r["prompt_sha256"] for r in v} for k, v in index.items()}
        prev = (previous or {}) if name == "smoke" else (previous or {}).get("real_run")
        blocks[name] = {"build": build_text(n), "data_dir": DATA_DIRS[name], **common,
                        "rows": {k: len(v) for k, v in splits.items()}, "files_sha256": files,
                        "determinism": f"built twice, PYTHONHASHSEED {HASH_SEEDS[0]} and {HASH_SEEDS[1]}: every file byte-equal",
                        **facts,
                        "handover_share": {"train": handover_share(worlds, splits["train"]),
                                           "climb_main_rows": climb_share,
                                           "measure": "unseen instances labeled unsure (backends.is_ambiguous); a "
                                                      "measurement, not a gate"},
                        "overlap_with_eval_banks": eval_overlap(worlds, index, prompts),
                        "against_previous_build": against_previous(prev, index, files), "row_index": index,
                        "_splits": splits}  # fmt: skip
    smoke, real = blocks["smoke"], blocks["real_run"]
    real["test_rows_same_as_smoke_set"] = real["row_index"]["test"] == smoke["row_index"]["test"]
    all_train = smoke["row_index"]["train"] + real["row_index"]["train"]
    if reference is not None and reference_worlds is not None:
        real["world_content_vs_reference"] = world_content_change(training_worlds(real["row_index"]["train"]), WORK / "worlds",
                                                                  reference_worlds, reference.get("real_run") or {})  # fmt: skip
    keep = {k: (previous or {}).get(k) for k in ("unseen_rule_commit", "unseen_rule_text", "config_source")}
    test_split = {"seed_block": dataset.GRPO_TEST_SEED, "rows": smoke["rows"]["test"],
                  "use": "monitoring only: dev families at block 300, logged in-run, never used to select a checkpoint; "
                         "every rung takes the final checkpoint at the recipe's fixed step count (lead, 12-02)",
                  **{k: v for k, v in ((previous or {}).get("test_split") or {}).items() if k in ("prompt_seeds", "rule", "replaces")}}
    manifest = {"name": "grpo-env-q3b smoke set, n=1 (lead C-GRPO-DATA, 12-02); the real-run set is under real_run",
                "builder": "halo_env/cards/grpo-env-q3b/build_card.py", **{k: v for k, v in keep.items() if v is not None},
                **{k: v for k, v in smoke.items() if k != "_splits"},
                "test_split": test_split,
                "real_run": {"name": "grpo-env-q3b real run, n=64 (lead C-GRPO-DATA, 12-02)",
                             **{k: v for k, v in real.items() if k != "_splits"}}}  # fmt: skip
    with tempfile.TemporaryDirectory() as scratch:  # the judged-text check reads the manifest file, gate not yet in it
        path = Path(scratch) / "manifest.json"
        path.write_text(json.dumps(manifest))
        judged = judged_text_gate(path, len(training_worlds(all_train)), check=jt)
    both = {k: smoke["_splits"][k] + real["_splits"][k] for k in ("train", "test")}
    manifest["gate"] = card_gate({"provenance_allowlist": provenance_gate(both, family_split),
                                  "bank_text": bank_text_gate(both, world_strings=jt.world_strings),
                                  "judged_text": judged,
                                  "eval_overlap": eval_overlap_gate({"smoke": smoke["overlap_with_eval_banks"],
                                                                     "real_run": real["overlap_with_eval_banks"]}, both,
                                                                    {name: data / DATA_DIRS[name] for name in SETS})})  # fmt: skip
    return manifest


EXPORT_DIR = "grpo"


def export_jsonl(src: Path, out: Path, real_run: Mapping[str, Any]) -> dict[str, str]:
    """Write the real-run set at ``src`` as ``<out>/grpo/<split>.jsonl``; ``{file: sha256}``. Refuses a set whose files
    or row index differ from ``real_run`` (the manifest's), so the exported rows are the ones the card describes."""
    if files_sha256(src) != real_run["files_sha256"]:
        raise SystemExit(f"{src} does not match the manifest's real_run.files_sha256")
    splits = read_splits(src)
    if row_index(splits) != real_run["row_index"]:
        raise SystemExit(f"{src}: its rows differ from the manifest's real_run.row_index")
    (out / EXPORT_DIR).mkdir(parents=True, exist_ok=True)
    shas = {}
    for name, rows in splits.items():
        text = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)
        path = out / EXPORT_DIR / f"{name}.jsonl"
        path.write_text(text, encoding="utf-8")
        shas[f"{EXPORT_DIR}/{name}.jsonl"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return shas


def export_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="build_card.py export", description="write the real run's Hub files (jsonl)")
    p.add_argument("--installed", required=True, type=Path, help="the data directory --install wrote")
    p.add_argument("--out", required=True, type=Path, help="directory receiving grpo/train.jsonl and grpo/test.jsonl")
    p.add_argument("--write", action="store_true", help="record the files' sha256 in the manifest's files")
    args = p.parse_args(argv)
    manifest = json.loads(MANIFEST.read_text())
    shas = export_jsonl(args.installed / DATA_DIRS["real_run"], args.out, manifest["real_run"])
    for name, sha in shas.items():
        print(f"{name} sha256 {sha}")
    if args.write:
        manifest["files"] = shas
        text = json.dumps(manifest, indent=1) + "\n"
        MANIFEST.write_text(text)
        print(f"wrote {MANIFEST.relative_to(WORK)} sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    return 0


def summary(manifest: Mapping[str, Any]) -> str:
    gate = manifest["gate"]
    lines = [f"gate.pass {gate['pass']}: " + ", ".join(f"{k} {'pass' if v['pass'] else 'FAIL'}" for k, v in gate.items() if isinstance(v, dict))]
    for name, block in (("smoke", manifest), ("real_run", manifest["real_run"])):
        prev = {k: v for k, v in (block.get("against_previous_build") or {}).items() if k != "files_changed"}
        lines.append(f"{name}: rows {block['rows']}, {block['rule_check']}, noop {block['noop_seeds_per_train_row']}, "
                     f"handover {block['handover_share']['train']['share']} (climb {block['handover_share']['climb_main_rows']['share']}), "
                     f"vs previous {json.dumps(prev)}")  # fmt: skip
    wc = manifest["real_run"].get("world_content_vs_reference")
    if wc:
        lines.append(f"world content vs {wc['reference']['worlds_fingerprint']}: {wc['changed']}/{wc['worlds']} changed")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["export"]:
        return export_main(argv[1:])
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--commit", required=True, help="the commit to build from; exported with git archive")
    p.add_argument("--data", required=True, type=Path, help="directory receiving compile-grpo/ and real-run-n64/")
    p.add_argument("--reference", default=REFERENCE_CARD, help="commit whose card the world content is compared against")
    p.add_argument("--write", action="store_true", help=f"write {MANIFEST.relative_to(WORK)}")
    p.add_argument("--install", type=Path, help="also copy the built sets into this directory (replacing them there)")
    p.add_argument("--inner", type=Path, help=argparse.SUPPRESS)  # set by the outer run inside the export
    args = p.parse_args(argv)
    if args.inner:
        meta = json.loads(args.inner.read_text())
        manifest = build(args.data, commit=meta["commit"], worlds_commit=meta["worlds_commit"], previous=meta["previous"],
                         reference=meta["reference"], reference_worlds=Path(meta["reference_worlds"]))  # fmt: skip
        Path(meta["out"]).write_text(json.dumps(manifest, indent=1) + "\n")
        return 0
    commit = git("rev-parse", "--verify", f"{args.commit}^{{commit}}")
    with tempfile.TemporaryDirectory() as scratch:
        root = export(commit, Path(scratch) / "export")
        reference = json.loads(git("show", f"{args.reference}:{MANIFEST.relative_to(WORK)}"))
        ref_root = Path(scratch) / "reference"
        ref_root.mkdir()
        ref_tar = subprocess.run(["git", "archive", "--format=tar", reference["real_run"]["worlds_commit"], "worlds"], cwd=WORK,
                                 check=True, capture_output=True).stdout  # fmt: skip
        subprocess.run(["tar", "-x", "-C", str(ref_root)], input=ref_tar, check=True)
        meta = {"commit": commit, "worlds_commit": git("log", "-1", "--format=%h", commit, "--", "worlds/halo_worlds"),
                "previous": reference, "reference": reference,
                "reference_worlds": str(ref_root / "worlds"), "out": str(Path(scratch) / "manifest.json")}  # fmt: skip
        (Path(scratch) / "meta.json").write_text(json.dumps(meta))
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(root / d) for d in ("halo_env", "worlds", "bridge"))}
        inner = root / MANIFEST.parent.relative_to(WORK) / "build_card.py"
        subprocess.run([sys.executable, str(inner), "--commit", commit, "--data", str(args.data.resolve()),
                        "--inner", str(Path(scratch) / "meta.json")], cwd=root, env=env, check=True)  # fmt: skip
        text = Path(meta["out"]).read_text()
    manifest = json.loads(text)
    print(summary(manifest))
    if args.write:
        MANIFEST.write_text(text)
        print(f"wrote {MANIFEST.relative_to(WORK)} sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    if args.install:
        for rel in DATA_DIRS.values():
            src, dst = args.data / rel, args.install / rel
            if files_sha256(src) != (manifest if rel == DATA_DIRS["smoke"] else manifest["real_run"])["files_sha256"]:
                raise SystemExit(f"{src} does not match the manifest")
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            print(f"installed {dst}")
    return 0 if manifest["gate"]["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
