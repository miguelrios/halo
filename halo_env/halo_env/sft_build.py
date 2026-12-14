"""SFT data v1: verified compile rows plus general-capability rows, deduplicated, as HF-ready JSONL and a card.

    python -m halo_env.sft_build --out data/sft-v1 \
        --teacher results/teachers/<run>.trajectories.jsonl ... \
        --verify_base_url http://localhost:8000/v1 --verify_model <judge model> \
        --general_pool data/general-pool.jsonl --general_harmony data/general-pool.harmony.jsonl \
        --general_frac 0.15 --decontam data/decontam/*.jsonl

Compile rows (the task itself, ``category`` compile), from two sources:

- ``composed``: the procedurally composed train families (``halo_worlds.compose``, ids ``gen.*``) with the workflow the
  composer's program emits for each.
- ``teacher:<model>``: workflows open-weights teacher models wrote in zero-shot (or composed-few-shot) emit runs of the
  eval command (its ``.trajectories.jsonl[.gz]``). Only train-split families; each distinct workflow is re-run here
  through the env's own check and runs on ``k`` outcome-balanced instances from the training seed pool and kept only
  if it passes every one (``--verify_base_url`` answers the workflow's own judge and model nodes). ``--verify all``
  re-runs composed targets the same way.

The curated gold workflows of the hand-written families are never a row, and never a few-shot example in a prompt
that produced one: they were written with a closed model. A teacher file whose prompts carried few-shot examples
from any source but ``composed`` is refused whole. Every row's ``source`` (``composed``, ``teacher:<model>``,
``general:<dataset>``) and ``teacher_model`` (who wrote the trained answer) must be on the ``--sources`` allowlist
(``configs/sft-sources.json``); any other row is refused and counted in the manifest.

Every target is written the way the compile prompt asks (result schemas stripped; the host restores them) in the
chosen emission format, under the zero-shot compile prompt of a training-seed instance (seeds ``block * 1,000 + i``,
below 10,000; evaluation seeds start at 1,000,000).

General rows (``category`` instruction_following, math, knowledge, tool_use) come from :mod:`halo_env.general_pool`,
``--general_frac`` of the final set, balanced over the four categories.

Checks before writing:

- a family whose task text is a near duplicate (word 5-gram Jaccard >= ``--family_jaccard``) of a dev or held-out
  family's is dropped with all its rows;
- a general row sharing a 13-gram with any item of the ``--decontam`` files (the general-capability check items and
  benchmark test sets: ``{"id", "text"}`` per line) is dropped;
- exact duplicate conversations are dropped;
- the R4BANK guard (R4GUARD-WIRE, lead 12-02; ``r4bank_worlds.training_conflicts``): every input file
  (``--teacher``, ``--general_pool``, ``--general_harmony``), read whole with its path, and ``--out`` before any
  verification runs, then the built rows before the provenance allowlist. A row naming one of R4BANK's 18 families or
  carrying a seed of its blocks 430 to 433 or their unseen pool, or a path under a source that conflicts with it
  (``halo_env/data/sft-v1``), stops the build. R4GUARD-B's procedure rule (``halo_env.r4bank_guard``: one of R4BANK's
  18 held-out procedures, bare or any variant) is REPORT ONLY here (``gate.r4bank_guard.mode`` report,
  ``procedure_rule``: rows naming one per input file and in the built rows): no rung-4 child trains on sft_build's
  output (lead 12-02, ruling (C)); b-min reaches training through bmin_select and the R4LOADER, which refuse it.
- the R5BANK guard (R5GUARD-WIRE, lead 12-03; ``halo_env.r5bank_guard``): the committed R5 bank
  (``results/r5bank/manifest.json``, blob and canon pinned) is read first and a missing or changed bank stops the build;
  then the same files and ``--out``, and the built rows, are checked with ``r5bank_worlds.training_conflicts`` (a seed
  of blocks 440 to 443 or their unseen pools, plus everything r4bank's rule refuses) and ``text_conflicts`` (judged
  text shared with a bank world, gate's eight-word rule). Any conflict stops the build. The six-word count is recorded,
  not refused (``gate.r5bank_guard.rows_sharing_six_words``).

Two renders of the same rows: ``<out>/qwen.jsonl`` (thinking off: no reasoning anywhere) and ``<out>/gptoss.jsonl``
(harmony: compile rows carry a plan made from the workflow's node labels as ``thinking``, general rows the gpt-oss
re-answers with their own reasoning, and every row ``reasoning_effort`` low). ``manifest.json`` records every count
and drop; ``README.md`` is the dataset card draft.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from halo_env import backends, bank_gate, equivalence, sft_scripts
from halo_env import r4bank_guard as procedure_guard
from halo_env import r5bank_guard
from halo_env.dataset import TRAIN_PROMPT_SEEDS, TRAIN_UNSEEN_SEEDS, eval_block_of, is_training_seed, prompt_seeds, prompt_version, renderer
from halo_env.decontam import NgramIndex, ngrams, normalize, shingle_jaccard
from halo_env.emission import get_format
from halo_env.general_pool import read_jsonl, write_jsonl
from halo_env.prompt import PROMPT_VERSION, build_compile_system_prompt
from halo_env.sft_data import label_plan

GENERAL_CATEGORIES = ("instruction_following", "math", "knowledge", "tool_use")
EVAL_SPLITS = ("dev", "heldout_family")
# Training seed blocks (prompt seed = block * 1,000 + i): rows and verification never share a block.
COMPOSED_BLOCK, TEACHER_BLOCK, VERIFY_BLOCK = 9, 8, 7
SOURCES_PATH = Path(__file__).resolve().parents[1] / "configs" / "sft-sources.json"


def provenance_seeds(provenance: Any) -> list[int]:
    """Every seed a row's provenance names: any integer (or list of integers) under a key containing ``seed``, at any
    depth, and the prompt seed of the ``episode`` id (``<family>/<seed>``) a teacher script was harvested from."""
    if isinstance(provenance, str):
        try:
            provenance = json.loads(provenance)
        except ValueError:
            return []
    seeds: list[int] = []

    def walk(value: Any, key: str = "") -> None:
        if isinstance(value, Mapping):
            for k, v in value.items():
                walk(v, str(k))
        elif isinstance(value, list | tuple):
            for v in value:
                walk(v, key)
        elif isinstance(value, bool):
            return
        elif isinstance(value, int) and "seed" in key:
            seeds.append(value)
        elif key == "episode" and isinstance(value, str) and value.rpartition("/")[2].isdigit():
            seeds.append(int(value.rpartition("/")[2]))

    walk(provenance)
    return seeds


def off_allowlist_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The rows whose provenance carries any seed outside the training ranges (``dataset.is_training_seed``): the
    allowlist refuses an eval block's seed, the judge blocks' and any block added later, named or not. ``blocks``
    names the reserved eval block of each refused seed where it has one (``dataset.eval_block_of``), else
    ``outside training ranges``. No training row may come from an eval item (lead G-RESOURCE, 12-02)."""
    out = []
    for row in rows:
        bad = sorted({s for s in provenance_seeds(row.get("provenance")) if not is_training_seed(s)})
        if bad:
            out.append({"id": row.get("id"), "source": row.get("source"), "seeds": bad[:8],
                        "blocks": sorted({eval_block_of(s) or "outside training ranges" for s in bad})})
    return out


def _judged_text_check() -> Any:
    """The judged-text check (``worlds/tools/judged_text_check.py`` beside ``halo_worlds``), loaded from its file: the same
    check over training worlds and over rows, not a copy."""
    import importlib.util

    origin = importlib.util.find_spec("halo_worlds").origin
    path = Path(origin).resolve().parents[1] / "tools" / "judged_text_check.py"
    spec = importlib.util.spec_from_file_location("judged_text_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.__file__ = str(path)
    return module


def judged_text_gate(rows_path: str | Path, *, check: Any = None) -> dict[str, Any]:
    """Structural check, recorded, never a build failure (lead G-RESOURCE, 12-02): the judged-text check's ``run_check`` over the
    written rows, both their rendered text (``kind: rows``) and the worlds their provenance names (``row_worlds``).
    Its record is kept as it returns it (``check``, ``ok``, ``cases``, ``sources``), minus each finding's ``shared``
    examples: those are evaluation text, and the manifest is published (``shared_count`` stays). Added are the check
    file's sha256 and the cases per kind. ``pass`` reads the rendered rows only: the row worlds pick which scripts
    are kept and never enter a row, so their cases are recorded and named on the card (lead, 12-02). It fails closed: the rows source must have read
    every written row."""
    jt = check or _judged_text_check()
    result = jt.run_check(rows_files=[str(rows_path)])
    cases: Counter = Counter()
    for source in result["sources"]:
        source["source"] = Path(source["source"]).name
        source["findings"] = [{k: v for k, v in f.items() if k != "shared"} for f in source["findings"]]
        cases[source["kind"]] += source["cases"]
    read = sum(s["units"] for s in result["sources"] if s["kind"] == "rows")
    written = sum(1 for line in Path(rows_path).read_text(encoding="utf-8").split("\n") if line.strip())  # "\n" only: U+2028 sits raw in a row
    return {**result, "check_sha256": hashlib.sha256(Path(jt.__file__).read_bytes()).hexdigest(),
            "cases_by_kind": dict(cases), "pass_reads": "rows", "rows_written": written,
            "pass": read == written > 0 and cases["rows"] == 0}  # fmt: skip


HUB_LICENSES = {"mit": "mit", "apache-2.0": "apache-2.0", "cc-by-4.0": "cc-by-4.0"}  # license name -> Hub id


def _hub_licenses(manifest: Mapping[str, Any]) -> list[str]:
    """The Hub license ids of the teachers and general datasets whose rows are in the set (``other`` for a license
    the Hub has no id for). Composed rows are this repo's own and add none."""
    allow = manifest.get("sources_allowlist") or {}
    names = []
    for source in manifest["renders"]["qwen"]["by_source"]:
        kind, _, name = source.partition(":")
        table = {"teacher": allow.get("teachers"), "general": allow.get("general_datasets")}.get(kind)
        if table is not None:
            names.append(str((table.get(name) or {}).get("license", "")).strip().lower())
    return sorted({HUB_LICENSES.get(n, "other") for n in names}) or ["other"]


def _license_cell(entry: Mapping[str, Any]) -> str:
    """A source's license, linked to the file it was read from when the allowlist records one."""
    name = entry.get("license", "?")
    return f"[{name}]({entry['license_source']})" if entry.get("license_source") else name


def _judged_text_line(manifest: Mapping[str, Any]) -> str:
    jt = (manifest.get("gate") or {}).get("judged_text")
    if not jt:
        return ""
    units = Counter()
    for source in jt["sources"]:
        units[source["kind"]] += source["units"]
    worlds = [f for s in jt["sources"] if s["kind"] == "row_worlds" for f in s["findings"]]
    named = "; ".join(f"`{f['train_field']}` against `{f['judged_in']}` ({f.get('worlds', '?')} worlds)" for f in worlds)
    tail = (f" The worlds the rows' provenance names (prompt and verification worlds, {units['row_worlds']} worlds) carry "
            f"{jt['cases_by_kind'].get('row_worlds', 0)} cases: {named}. Those worlds pick which scripts are kept and "
            f"never enter a row." if worlds else
            f" The {units['row_worlds']} worlds the rows' provenance names carry none.")  # fmt: skip
    return (f"- Judged text (gate, the judged-text check, sha256 `{jt['check_sha256'][:12]}`): the text an evaluation item's "
            f"classify node judges, searched in every message of {units['rows']} rendered rows, "
            f"{jt['cases_by_kind'].get('rows', 0)} cases.{tail}\n")  # fmt: skip


ALLOWLIST_RANGES = {
    "prompt_seeds": [TRAIN_PROMPT_SEEDS.start, TRAIN_PROMPT_SEEDS.stop - 1],
    "unseen_seeds": f"backends.unseen_seed_pool(p) for a training prompt seed p, within "
                    f"[{TRAIN_UNSEEN_SEEDS.start}, {TRAIN_UNSEEN_SEEDS.stop - 1}]",
}


@dataclass
class Target:
    family_id: str
    source: str  # composed | teacher
    workflow: dict[str, Any]
    provenance: dict[str, Any] = field(default_factory=dict)
    verify: dict[str, Any] | None = None
    script: str | None = None  # --format js: the raw script body (no prelude); ``workflow`` is then empty
    dialect_gate: dict[str, Any] | None = None  # --format js: the dialect checker's verdict (DIALECT_PIN)

    @property
    def key(self) -> str:
        if self.script is not None:
            return hashlib.sha256(self.script.encode()).hexdigest()[:16]
        return hashlib.sha256(json.dumps(self.workflow, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


# --- worlds with the composed families ----------------------------------------------------------------------------


class WorldsView:
    """``families``/``get`` over the hand-written families plus the composed ones (``halo_worlds.compose``)."""

    def __init__(self, worlds: Any, composed: Sequence[Any] = ()):
        self.base = worlds
        self.composed = {f.id: f for f in composed}

    def families(self, split: str | None = None) -> list[Any]:
        extra = [f for f in self.composed.values() if split is None or f.split == split]
        return list(self.base.families(split)) + extra

    def get(self, family_id: str) -> Any:
        if family_id in self.composed:
            return self.composed[family_id]
        return self.base.get(family_id)


def worlds_fingerprint(*objs: Any) -> str:
    """sha256 over the source files of the top-level packages that define ``objs`` (modules, families or worlds
    objects): sorted relative paths and bytes of every ``.py``, ``.json`` and ``.jsonl`` file. That includes the bank
    texts (``.jsonl``) training items draw. A worlds change, such as new composed families, new per-seed contents or an
    edited bank text, changes the fingerprint, so cached verdicts can't outlive it."""
    import inspect

    roots: set[Path] = set()
    for obj in objs:
        mod = obj if inspect.ismodule(obj) else sys.modules.get(getattr(obj, "__module__", None) or type(obj).__module__)
        if mod is None or not getattr(mod, "__file__", None):
            continue
        top = sys.modules.get(mod.__name__.split(".")[0], mod)
        f = Path(top.__file__).resolve()
        roots.add(f.parent if f.name == "__init__.py" else f)
    h = hashlib.sha256()
    for root in sorted(roots):
        files = sorted(x for x in root.rglob("*") if x.suffix in (".py", ".json", ".jsonl") and "__pycache__" not in x.parts) \
            if root.is_dir() else [root]  # fmt: skip
        for x in files:
            h.update(f"{root.name}/{x.relative_to(root) if root.is_dir() else x.name}".encode() + b"\0")
            h.update(x.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def load_composed() -> list[Any]:
    try:
        from halo_worlds import compose
    except ImportError:
        return []
    return list(compose.composed())


# --- sources --------------------------------------------------------------------------------------------------------


def composed_targets(composed: Iterable[Any]) -> list[Target]:
    out = []
    for family in composed:
        returns = {t.name: getattr(t, "returns", None) for t in family.tools}
        compact = backends.strip_result_schemas(family.workflow(), returns)
        out.append(Target(family.id, "composed", compact, {"by": "halo_worlds.compose"}))
    return out


def _final_assistant(messages: Sequence[Mapping[str, Any]]) -> str | None:
    for message in reversed(messages):
        if message.get("role") == "assistant":
            return message.get("content") or ""
    return None


def teacher_targets(
    paths: Iterable[str | Path], worlds: Any, *, require_solved: bool = True, teachers: Iterable[str] | None = None
) -> tuple[list[Target], Counter]:
    """Distinct workflows from eval trajectory files, train and composed families only. ``require_solved``: only
    episodes whose own unseen runs all passed (the re-verification below is the gate; this saves its runs). A file is
    refused whole when its model is not in ``teachers`` or its prompts carried few-shot examples not from ``composed``."""
    seen: set[tuple[str, str]] = set()
    out: list[Target] = []
    stats: Counter = Counter()
    allowed = None if teachers is None else set(teachers)
    for path in paths:
        lines = read_jsonl(path)
        meta = lines[0].get("meta", {}) if lines and "meta" in lines[0] else {}
        fmt = get_format(meta.get("format") or "json")
        model = meta.get("model") or "unknown"
        if allowed is not None and model not in allowed:
            stats["refused_file_teacher_not_allowed"] += 1
            continue
        if int(meta.get("few_shot") or 0) > 0 and meta.get("few_shot_source") != "composed":
            stats["refused_file_fewshot_source"] += 1
            continue
        for line in lines[1:] if meta else lines:
            stats["episodes"] += 1
            family_id = line.get("family_id") or ""
            try:
                family = worlds.get(family_id)
            except KeyError:
                stats["unknown_family"] += 1
                continue
            if family.split != "train":
                stats["not_train_split"] += 1
                continue
            record = line.get("record") or {}
            runs = [r for r in record.get("runs") or [] if r.get("role") == "unseen"]
            if require_solved and not (runs and all(r.get("passed") for r in runs)):
                stats["not_solved_in_run"] += 1
                continue
            text = _final_assistant(line.get("messages") or [])
            workflow, why = fmt.parse(text or "")
            if workflow is None:
                stats["unparseable"] += 1
                continue
            returns = {t.name: getattr(t, "returns", None) for t in family.tools}
            compact = backends.strip_result_schemas(workflow, returns)
            target = Target(family_id, "teacher", compact, {"by": model, "episode": line.get("id"), "file": Path(path).name,
                                                            "repairs": max(0, len(record.get("attempts") or []) - 1)})  # fmt: skip
            if (family_id, target.key) in seen:
                stats["duplicate_workflow"] += 1
                continue
            seen.add((family_id, target.key))
            out.append(target)
    stats["distinct_workflows"] = len(out)
    return out, stats


# --- verification ---------------------------------------------------------------------------------------------------


def verify_target(core: Any, target: Target, prompt_seed: int) -> dict[str, Any]:
    """The env's own check and runs on ``core.k_unseen`` outcome-balanced training-pool instances."""
    record, _ = core.new_record(target.family_id, prompt_seed)
    attempt = core.check(json.dumps(target.workflow), record)
    core.record_attempt(record, attempt)
    result: dict[str, Any] = {"prompt_seed": prompt_seed, "unseen_seeds": record["unseen_seeds"], "stage": attempt["stage"]}
    if attempt["stage"] != "ran":
        result.update(passed=False, errors=[str(e)[:200] for e in attempt["errors"][:3]])
        return result
    core.finish(record, attempt)
    runs = core.runs(record, "unseen")
    infra = [r for r in runs if r.status == "infra_error"]
    result.update(
        passed=bool(runs) and not infra and all(r.passed for r in runs),
        infra=bool(infra),
        pass_rate=sum(r.passed for r in runs) / len(runs) if runs else 0.0,
        model_calls=sum((r.counters or {}).get("model_calls", 0) + (r.counters or {}).get("judge_calls", 0) for r in runs) / max(1, len(runs)),
    )  # fmt: skip
    return result


def verify_all(core: Any, targets: list[Target], *, max_workers: int = 8) -> None:
    by_family: dict[str, int] = defaultdict(int)
    plan = []
    for target in targets:
        plan.append((target, VERIFY_BLOCK * 1_000 + by_family[target.family_id] % 1_000))
        by_family[target.family_id] += 1

    def one(item):
        target, seed = item
        try:
            target.verify = verify_target(core, target, seed)
        except Exception as exc:  # noqa: BLE001 - one broken target is dropped and recorded, never the whole build
            target.verify = {"passed": False, "stage": "error", "errors": [repr(exc)[:200]], "prompt_seed": seed}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(one, plan))


class VerifyCache:
    """Verification verdicts by (family, workflow, K, judge model and request body, worlds fingerprint), in a JSONL
    file that a rebuild reuses. Infra failures and errors are never cached: those targets run again."""

    def __init__(self, path: str | Path | None, *, k_unseen: int, judge: tuple[Any, ...], worlds: str = ""):
        self.path = Path(path) if path else None
        self.suffix = json.dumps([k_unseen, *judge, worlds])
        self.entries: dict[str, dict[str, Any]] = {}
        if self.path and self.path.exists():
            for row in read_jsonl(self.path):
                self.entries[row["key"]] = row["verify"]

    def _key(self, target: Target) -> str:
        return f"{target.family_id}/{target.key}/{self.suffix}"

    def fill(self, target: Target) -> bool:
        hit = self.entries.get(self._key(target))
        if hit is None:
            return False
        target.verify = dict(hit, cached=True)
        return True

    def save(self, targets: Iterable[Target]) -> None:
        if not self.path:
            return
        fresh = [t for t in targets if t.verify and not t.verify.get("infra") and t.verify.get("stage") != "error"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            for t in fresh:
                self.entries[self._key(t)] = t.verify
                fh.write(json.dumps({"key": self._key(t), "verify": t.verify}, ensure_ascii=False) + "\n")


def unrenderable_tools(tools: Any) -> str | None:
    """Why the gpt-oss harmony chat template can't render these tool schemas, or None. The template concatenates an
    ``enum`` or ``oneOf`` parameter's ``default`` as a string, so a number, boolean or null default there fails."""
    for tool in tools or []:
        fn = tool.get("function", tool) if isinstance(tool, Mapping) else {}
        for name, spec in ((fn.get("parameters") or {}).get("properties") or {}).items():
            if isinstance(spec, Mapping) and (spec.get("enum") or spec.get("oneOf")) and "default" in spec \
                    and not isinstance(spec["default"], str):  # fmt: skip
                return "non-string default on an enum parameter"
    return None


# --- contamination --------------------------------------------------------------------------------------------------


def family_overlaps(worlds: Any, family_ids: Iterable[str], *, threshold: float) -> dict[str, dict[str, Any]]:
    """Per training family: its most similar dev or held-out family by task text, and whether it crosses ``threshold``."""
    held = [f for split in EVAL_SPLITS for f in worlds.families(split)]
    report = {}
    for family_id in sorted(set(family_ids)):
        family = worlds.get(family_id)
        best = max(((shingle_jaccard(family.task, h.task), h.id) for h in held), default=(0.0, None))
        report[family_id] = {"nearest": best[1], "jaccard": round(best[0], 4), "dropped": best[0] >= threshold}
    return report


def prompt_overlaps(worlds: Any, rows: Sequence[Mapping[str, Any]], fmt: Any, *, threshold: float) -> dict[str, Any]:
    """Measured, never a gate: each compile row's rendered user turn against one rendered user turn of every dev and
    held-out family (at a training seed). The family gate scores task text; a rendered prompt also carries the app's
    tool declarations, which families of one app share, so it can cross ``threshold`` where the task text does not."""
    user_prompt = renderer("compile", fmt.name)
    held = [(h.id, h.split, ngrams(normalize(user_prompt(backends.task_spec(h, h.sample(TEACHER_BLOCK * 1_000)))), 5))
            for split in EVAL_SPLITS for h in worlds.families(split)]  # fmt: skip
    crossing: Counter = Counter()
    by_split: Counter = Counter()
    task_text: dict[str, float] = {}
    best_seen = (0.0, None, None)
    for row in rows:
        if row["category"] != "compile":
            continue
        mine = ngrams(normalize(row["messages"][1]["content"]), 5)
        best = max(((len(mine & s) / len(mine | s) if mine and s else 0.0, hid, split) for hid, split, s in held),
                   default=(0.0, None, None))  # fmt: skip
        best_seen = max(best_seen, (best[0], row["family_id"], best[1]), key=lambda b: b[0])
        if best[0] >= threshold:
            pair = f"{row['family_id']} -> {best[1]}"
            crossing[pair] += 1
            by_split[best[2]] += 1
            if pair not in task_text:
                task_text[pair] = round(shingle_jaccard(worlds.get(row["family_id"]).task, worlds.get(best[1]).task), 4)
    return {"threshold": threshold, "rows": sum(crossing.values()), "by_split": dict(by_split),
            "pairs": dict(sorted(crossing.items())), "pair_task_jaccard": task_text,
            "highest": {"jaccard": round(best_seen[0], 4), "family_id": best_seen[1], "nearest": best_seen[2]}}  # fmt: skip


def load_decontam(paths: Iterable[str | Path]) -> NgramIndex:
    index = NgramIndex(13)
    for path in paths:
        for i, row in enumerate(read_jsonl(path)):
            index.add(str(row.get("id") or f"{Path(path).stem}/{i}"), str(row.get("text") or ""))
    return index


def _conversation_text(messages: Sequence[Mapping[str, Any]]) -> str:
    return "\n".join(str(m.get("content") or "") for m in messages if m.get("role") in ("user", "assistant"))


def load_sources(path: str | Path) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "composed": list(raw.get("composed") or []),
        "teachers": dict(raw.get("teachers") or {}),
        "general_datasets": dict(raw.get("general_datasets") or {}),
        "answer_models": dict(raw.get("answer_models") or {}),
    }


def refusal(row: Mapping[str, Any], allow: Mapping[str, Any]) -> str | None:
    """Why a rendered row may not be published, or None: its source and the model that wrote its trained answer must
    both be on the allowlist."""
    source, model = str(row.get("source") or ""), str(row.get("teacher_model") or "")
    kind, _, name = source.partition(":")
    if kind == "composed" and not name:
        by = json.loads(row.get("provenance") or "{}").get("by")
        return None if by in allow["composed"] and not model else f"composed by {by!r}"
    if kind == "teacher":
        return None if name in allow["teachers"] and model == name else f"teacher {name!r}"
    if kind == "general":
        if name not in allow["general_datasets"]:
            return f"general dataset {name!r}"
        return None if model in allow["answer_models"] else f"answer model {model!r}"
    return f"source {source!r}"


# --- rows -----------------------------------------------------------------------------------------------------------


def compile_rows(worlds: Any, targets: Sequence[Target], fmt: Any, *, n_per_target: Mapping[str, int]) -> list[dict[str, Any]]:
    """Rows of the neutral shape: ``messages`` [system, user, assistant] plus provenance; renders are applied later."""
    system = build_compile_system_prompt((), fmt)
    user_prompt = renderer("compile", fmt.name)
    rows = []
    teacher_index: dict[str, int] = defaultdict(int)
    for target in targets:
        family = worlds.get(target.family_id)
        n = n_per_target[target.source]
        if target.source == "teacher":
            start = teacher_index[target.family_id] * n
            teacher_index[target.family_id] += 1
            seeds = [TEACHER_BLOCK * 1_000 + start + i for i in range(n)]
        else:
            seeds = prompt_seeds(COMPOSED_BLOCK, n, purpose="train")
        answer = target.script if target.script is not None else fmt.encode(target.workflow)
        teacher = target.provenance.get("by", "") if target.source == "teacher" else ""
        source = f"teacher:{teacher}" if target.source == "teacher" else target.source
        for seed in seeds:
            user = user_prompt(backends.task_spec(family, family.sample(seed)))
            rows.append({
                "id": f"compile/{target.source}/{target.family_id}/{target.key}/{seed}",
                "source": source,
                "teacher_model": teacher,
                "category": "compile",
                "family_id": target.family_id,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                             {"role": "assistant", "content": answer}],
                "tools": None,
                "plan": label_plan(target.workflow) if target.script is None else None,
                # Without the cache flag: a row's bytes don't depend on whether its verdict was cached.
                "provenance": {**target.provenance, "prompt_seed": seed,
                               "verify": {k: v for k, v in target.verify.items() if k != "cached"} if target.verify is not None else None},
            })  # fmt: skip
    return rows


def pick_general(pool: Sequence[Mapping[str, Any]], harmony: Mapping[str, Mapping[str, Any]], n: int, *, seed: int) -> list[Mapping[str, Any]]:
    """``n`` pool rows that also have a harmony re-answer, round-robin over the categories in a seeded order."""
    rng = random.Random(f"general/{seed}")
    by_cat: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in pool:
        if row["id"] in harmony:
            by_cat[row["category"]].append(row)
    for rows in by_cat.values():
        rng.shuffle(rows)
    picked: list[Mapping[str, Any]] = []
    order = [c for c in GENERAL_CATEGORIES if by_cat.get(c)]
    while len(picked) < n and any(by_cat[c] for c in order):
        for c in order:
            if by_cat[c] and len(picked) < n:
                picked.append(by_cat[c].pop())
    return picked


def _message_out(message: Mapping[str, Any], *, thinking: str | None) -> dict[str, Any]:
    """Every message with the same keys, so the Arrow schema is one across rows."""
    return {
        "role": message["role"],
        "content": message.get("content") or "",
        "thinking": thinking,
        "tool_calls": message.get("tool_calls") or None,
        "tool_call_id": message.get("tool_call_id"),
    }


def render(row: Mapping[str, Any], template: str, *, harmony_row: Mapping[str, Any] | None = None, fmt_name: str = "json",
           version: str = PROMPT_VERSION) -> dict[str, Any]:  # fmt: skip
    """The row in one render: ``qwen`` (no reasoning anywhere) or ``gptoss`` (final assistant turn with ``thinking``)."""
    if template == "gptoss" and row["category"] != "compile":
        messages = (harmony_row or {})["messages"]
        final_thinking = messages[-1].get("thinking")
    else:
        messages = row["messages"]
        final_thinking = row.get("plan") if template == "gptoss" else None
    out_messages = [_message_out(m, thinking=None) for m in messages[:-1]]
    out_messages.append(_message_out(messages[-1], thinking=final_thinking))
    provenance = dict(row["provenance"])
    if template == "gptoss" and harmony_row is not None:
        provenance = dict(harmony_row.get("source") or provenance)
    teacher_model = row.get("teacher_model") or ""
    if template == "gptoss" and harmony_row is not None:
        teacher_model = (harmony_row.get("source") or {}).get("answer_generator") or ""
    out = {
        "id": row["id"],
        "source": row["source"],
        "teacher_model": teacher_model,
        "category": row["category"],
        "family_id": row.get("family_id") or "",
        "messages": out_messages,
        "tools": json.dumps(row.get("tools")) if row.get("tools") else "null",
        "format": fmt_name if row["category"] == "compile" else "",
        "prompt_version": version if row["category"] == "compile" else "",
        "provenance": json.dumps(provenance, sort_keys=True),
    }
    if template == "gptoss":
        out["reasoning_effort"] = "low"
    return out


def conversation_hash(messages: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(json.dumps([[m["role"], m.get("content")] for m in messages]).encode()).hexdigest()


# --- build ----------------------------------------------------------------------------------------------------------


def r4bank_conflicts(rows: Iterable[Mapping[str, Any]], path: Any = None) -> list[str]:
    """The family-id rule (a), which refuses here; the procedure rule (R4GUARD-B) is reported in the manifest, not refused."""
    from halo_env import r4bank_worlds

    return r4bank_worlds.training_conflicts([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows], path)


def r4bank_refuse(found: Sequence[str]) -> None:
    if found:
        more = f" (and {len(found) - 5} more)" if len(found) > 5 else ""
        raise SystemExit(f"R4BANK guard: {len(found)} conflicts while r4bank is live: " + "; ".join(found[:5]) + more)


def build(args: argparse.Namespace, *, core: Any = None, composed: Sequence[Any] | None = None,
          log=lambda s: print(s, file=sys.stderr)) -> dict[str, Any]:  # fmt: skip
    """``composed``: the composed families to use instead of ``halo_worlds.compose`` (tests)."""
    from halo_env.compile_core import CompileCore

    base = backends.load_worlds(args.worlds)
    if composed is None:
        composed = load_composed() if args.composed else []
    worlds = WorldsView(base, composed)
    fmt = get_format(args.format)
    scripts = fmt.encode is None  # js: targets are scripts (sft_scripts), not encoded workflows
    if scripts and fmt.name != "js":
        raise SystemExit(f"the {fmt.name} format has no encoder, so sft_build cannot write its targets")
    if scripts:
        _check_script_args(args)
    version = prompt_version("compile", fmt.name)
    fingerprint = worlds_fingerprint(base, *composed[:1])
    manifest: dict[str, Any] = {"format": fmt.name, "prompt_version": version, "args": _public_args(args),
                                "worlds_fingerprint": fingerprint, "change": args.change}  # fmt: skip
    gate = bank_gate.Gate() if args.bank_gate else None  # fails closed before any verification runs
    # Every input file is read before the verification runs, so a bad file fails in seconds, not after them.
    pool = read_jsonl(args.general_pool) if args.general_pool else []
    harmony = {r["id"]: r for r in read_jsonl(args.general_harmony)} if args.general_harmony else {}
    index = load_decontam(args.decontam or [])
    allow = load_sources(args.sources)
    guard_inputs = [*(args.teacher or []), *(f for f in (args.general_pool, args.general_harmony) if f)]
    r4bank_refuse([c for f in guard_inputs for c in r4bank_conflicts(read_jsonl(f), f)]
                  + r4bank_conflicts([], Path(args.out) / "messages.jsonl"))  # a file the build writes there  # fmt: skip
    r5 = r5bank_guard.Guard()  # fails closed: no bank, no build
    r5bank_guard.refuse([c for f in guard_inputs for c in r5.conflicts(read_jsonl(f), f)] + r5.conflicts([], Path(args.out) / "messages.jsonl"))
    composed_train = [f for f in composed if getattr(f, "split", "train") == "train"]
    manifest["composed_families"] = {"train": len(composed_train), "other_splits_left_out": len(composed) - len(composed_train)}

    if scripts:
        targets, composed_stats = sft_scripts.composed_script_targets(composed_train, args.script_gate, Target)
        manifest["composed_scripts"] = dict(composed_stats)
        teachers, teacher_stats = sft_scripts.teacher_script_targets(args.teacher or [], worlds, Target, read_jsonl=read_jsonl,
                                                                     require_solved=not args.teacher_all)  # fmt: skip
    else:
        targets = composed_targets(composed_train)
        teachers, teacher_stats = teacher_targets(args.teacher or [], worlds, require_solved=not args.teacher_all,
                                                  teachers=allow["teachers"])  # fmt: skip
    manifest["teacher_files"] = {"files": [Path(p).name for p in args.teacher or []], **teacher_stats}
    if scripts and args.teacher:
        manifest["teacher_files"]["harvests"] = sft_scripts.harvest_summary(args.teacher, read_jsonl=read_jsonl)
    targets += teachers
    log(f"targets: {Counter(t.source for t in targets)}")

    to_verify = [t for t in targets if t.source == "teacher" or args.verify == "all"]
    if to_verify and scripts:
        checker = sft_scripts.checker_command(args.checker_node, args.checker)
        judge = backends.load_node_adapters("text-match", base_url=args.equivalence_base_url, model=args.equivalence_model)[1] \
            if args.equivalence_base_url else None
        cache = VerifyCache(args.verify_cache, k_unseen=args.k_unseen, worlds=fingerprint, judge=(
            "js", version, equivalence.WORDING_VERSION, sft_scripts.checker_pin(args.checker), args.equivalence_model,
            args.script_gate))  # fmt: skip
        pending = [t for t in to_verify if not cache.fill(t)]
        log(f"verify: {len(to_verify) - len(pending)} cached, {len(pending)} to run")
        sft_scripts.verify_targets(pending, worlds, k_unseen=args.k_unseen, seed_block=VERIFY_BLOCK, checker=checker,
                                   equivalence_judge=judge, max_workers=args.max_workers)  # fmt: skip
        cache.save(pending)
        if args.equivalence_calibration:
            if judge is None:
                raise SystemExit("--equivalence_calibration needs --equivalence_base_url")
            manifest["equivalence_calibration"] = sft_scripts.calibrate(
                [t for t in targets if t.source == "composed"], worlds, judge, k_unseen=args.k_unseen,
                seed_block=VERIFY_BLOCK, checker=checker, max_workers=args.max_workers)
    elif to_verify:
        core = core or CompileCore(
            worlds=args.worlds, runner=args.runner, node_adapters=args.node_adapters,
            node_base_url=args.verify_base_url, node_model=args.verify_model, k_unseen=args.k_unseen, format="json",
            node_adapter_kwargs={"extra_body": json.loads(args.verify_extra_body)} if args.verify_extra_body else None,
        )  # fmt: skip
        core._worlds = worlds  # the hand-written and the composed families (the core builds its worlds lazily)
        cache = VerifyCache(args.verify_cache, k_unseen=args.k_unseen, judge=(args.verify_model, args.verify_extra_body, args.node_adapters),
                            worlds=fingerprint)  # fmt: skip
        pending = [t for t in to_verify if not cache.fill(t)]
        log(f"verify: {len(to_verify) - len(pending)} cached, {len(pending)} to run")
        verify_all(core, pending, max_workers=args.max_workers)
        cache.save(pending)
    verified = [t for t in targets if t.verify is None or t.verify.get("passed")]
    manifest["verification"] = {
        "checked": len(to_verify),
        "passed": sum(1 for t in to_verify if t.verify and t.verify.get("passed")),
        "infra": sum(1 for t in to_verify if t.verify and t.verify.get("infra")),
        "extra_questions": dict(Counter(f"{t.source}: {rule}" for t in to_verify for rule in ((t.verify or {}).get("extra_rules") or {}).values())),
        "crossed_targets": dict(Counter(t.source for t in to_verify if (t.verify or {}).get("crossed"))),
        "off_label_targets": dict(Counter(t.source for t in to_verify if (t.verify or {}).get("off_labels"))),
        "dropped_by_reason": dict(Counter(f"{t.source}: {t.verify['drop_reason']}" for t in to_verify
                                          if t.verify and t.verify.get("drop_reason"))),
        "k_unseen": args.k_unseen,
        **({"judge": "oracle (instance labels)", "equivalence_model": args.equivalence_model,
            "equivalence_wording": equivalence.WORDING_VERSION, "equivalence_threshold": equivalence.THRESHOLD,
            "equivalence_calibrated": False, "checker": sft_scripts.checker_pin(args.checker), "script_gate": args.script_gate,
            "checker_cli_sha256": sft_scripts.CHECKER_CLI_SHA256, "checker_node_version": sft_scripts.CHECKER_NODE_VERSION,
            "policy": {"composed": "oracle runs; equivalence by construction", "teacher": "oracle runs, then eq-v2 equivalence through 1017"}}
           if scripts else {"judge_model": args.verify_model, "node_adapters": args.node_adapters,
                            "judge_adapter": backends.judge_adapter_name(args.node_adapters),
                            "policy": verification_policy(args.verify)}),
        "failed": [{"family_id": t.family_id, "source": t.source, "by": t.provenance.get("by"), **(t.verify or {})}
                   for t in to_verify if not (t.verify and t.verify.get("passed"))][:200],
    }  # fmt: skip

    if scripts:
        # Before the per-family cap, so a refused teacher script leaves its place to one the dialect accepts.
        manifest["dialect_gate"] = sft_scripts.dialect_gate(
            verified, worlds, sft_scripts.checker_command(args.checker_node, args.dialect_checker),
            pin=sft_scripts.checker_pin(args.dialect_checker), max_workers=args.max_workers)
        manifest["dialect_gate"]["cli_sha256"] = sft_scripts.cli_sha256(args.dialect_checker)
        verified = [t for t in verified if t.dialect_gate["ok"]]
        log(f"dialect gate {manifest['dialect_gate']['pin']}: refused {manifest['dialect_gate']['refused']}, "
            f"rescued {manifest['dialect_gate']['rescued']}")

    # A family may hold several teacher workflows: keep the cheapest few (fewest model calls, then shortest).
    by_family: dict[str, list[Target]] = defaultdict(list)
    for t in verified:
        if t.source == "teacher":
            by_family[t.family_id].append(t)
    keep_teacher = set()
    for family_id, items in by_family.items():
        items.sort(key=lambda t: ((t.verify or {}).get("model_calls", 0), len(t.script) if t.script is not None else len(json.dumps(t.workflow))))
        keep_teacher.update(id(t) for t in items[: args.max_teacher_per_family])
    verified = [t for t in verified if t.source != "teacher" or id(t) in keep_teacher]

    overlaps = family_overlaps(worlds, [t.family_id for t in verified], threshold=args.family_jaccard)
    manifest["family_overlap"] = overlaps
    verified = [t for t in verified if not overlaps[t.family_id]["dropped"]]

    rows = compile_rows(worlds, verified, fmt, n_per_target={"composed": args.n_composed, "teacher": args.n_teacher})
    manifest["prompt_overlap"] = prompt_overlaps(worlds, rows, fmt, threshold=args.family_jaccard)
    manifest["compile_targets"] = dict(Counter(t.source for t in verified))
    manifest["compile_families"] = len({t.family_id for t in verified})

    general: list[Mapping[str, Any]] = []
    if args.general_pool:
        clean, dropped = [], []
        for row in pool:
            hits = index.hits(_conversation_text(row["messages"]))
            if row["id"] in harmony:
                hits += index.hits(_conversation_text(harmony[row["id"]]["messages"]))
            (dropped if hits else clean).append((row, hits))
        manifest["decontam"] = {"reference_items": index.items, "ngrams": len(index), "pool": len(pool),
                                "dropped": [{"id": r["id"], "hits": h[:3]} for r, h in dropped]}  # fmt: skip
        # Off-allowlist rows, and tool schemas a chat template can't render, leave before the pick, so the fraction
        # holds; the allowlist check on every written row stays.
        allowed_pool, refused_pool = [], Counter()
        for row, _ in clean:
            upstream = row.get("source") or {}
            answer_models = [upstream.get("generator") or ""]
            if row["id"] in harmony:
                answer_models.append((harmony[row["id"]].get("source") or {}).get("answer_generator") or "")
            unrenderable = unrenderable_tools(row.get("tools")) or (
                unrenderable_tools(harmony[row["id"]].get("tools")) if row["id"] in harmony else None)
            if unrenderable:
                refused_pool[f"tool schema: {unrenderable}"] += 1
            elif upstream.get("dataset") not in allow["general_datasets"]:
                refused_pool[f"general dataset {upstream.get('dataset')!r}"] += 1
            elif any(m not in allow["answer_models"] for m in answer_models):
                refused_pool[f"answer model {next(m for m in answer_models if m not in allow['answer_models'])!r}"] += 1
            else:
                allowed_pool.append((row, _))
        clean = allowed_pool
        manifest["general_refused"] = dict(refused_pool)
        n_general = round(args.general_frac / (1 - args.general_frac) * len(rows))
        # With re-answers, only rows that have one, so both renders hold the same general rows.
        general = pick_general([r for r, _ in clean], harmony or {r["id"]: r for r, _ in clean}, n_general, seed=args.seed)
        if len(general) < n_general:
            log(f"general: only {len(general)} of {n_general} rows available")
        for row in general:
            upstream = row.get("source") or {}
            rows.append({"id": f"general/{row['id']}", "source": f"general:{upstream.get('dataset', '?')}",
                         "teacher_model": upstream.get("generator") or "", "category": row["category"], "family_id": "",
                         "messages": row["messages"], "tools": row.get("tools"), "provenance": row["source"],
                         "_pool_id": row["id"]})  # fmt: skip

    r4bank_refuse(r4bank_conflicts(rows))  # before the allowlist, so a bank row is named as one
    r5bank_guard.refuse(r5.conflicts(rows))
    built = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    manifest.setdefault("gate", {})["r5bank_guard"] = {
        **r5.record(), "input_files": [Path(f).name for f in guard_inputs], "rows_checked": len(rows), "conflicts": 0, "pass": True,
        "rows_sharing_six_words": {**{Path(f).name: r5.six_word_rows(read_jsonl(f)) for f in guard_inputs}, "built": r5.six_word_rows(built)},
        "six_words": "reported, does not refuse"}  # fmt: skip
    manifest.setdefault("gate", {})["r4bank_guard"] = {
        "checks": "halo_env.r4bank_worlds.training_conflicts on each input file (rows and path), --out and the built rows",
        "input_files": [Path(f).name for f in guard_inputs], "rows_checked": len(rows), "conflicts": 0, "pass": True,
        "mode": "report",  # the procedure rule (R4GUARD-B): not a rung-4 path, so counted, never refused
        "procedure_rule": procedure_guard.report({**{Path(f).name: read_jsonl(f) for f in guard_inputs}, "built": built}, built)}  # fmt: skip
    refused_rows = off_allowlist_rows(rows)
    if refused_rows:  # before any file is written
        raise SystemExit(f"provenance allowlist: {len(refused_rows)} rows carry a seed outside the training ranges, "
                         f"e.g. {refused_rows[:3]}")
    manifest.setdefault("gate", {})["provenance_allowlist"] = {
        "rows_checked": len(rows), "rows_refused": 0, "ranges": ALLOWLIST_RANGES, "pass": True}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    renders = {}
    refused: dict[str, Counter] = {"qwen": Counter(), "gptoss": Counter()}
    templates = ("qwen",) if scripts else ("qwen", "gptoss")
    if scripts:
        manifest["gptoss_render"] = "skipped: script rows carry no plan to put in the reasoning channel"
    bank_rows: list[dict[str, Any]] = []
    for template in templates:
        seen: set[str] = set()
        rendered = []
        duplicates = 0
        skipped = 0
        for row in rows:
            h_row = harmony.get(row.get("_pool_id", "")) if row["category"] != "compile" else None
            if template == "gptoss" and row["category"] != "compile" and h_row is None:
                skipped += 1  # harmony renders an answer without reasoning outside the trained final channel
                continue
            r = render(row, template, harmony_row=h_row, fmt_name=fmt.name, version=version)
            why = refusal(r, allow)
            if why:
                refused[template][why] += 1
                continue
            digest = conversation_hash(r["messages"])
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            if gate is not None:
                found = gate.row_hits(r)
                if found:
                    bank_rows.append({"template": template, "id": r["id"], "source": r["source"],
                                      "where": sorted({gate.keys[k] for k in found})})  # fmt: skip
            rendered.append(r)
        random.Random(f"order/{args.seed}").shuffle(rendered)
        write_jsonl(rendered, out / f"{template}.jsonl")
        renders[template] = {"rows": len(rendered), "duplicates_dropped": duplicates,
                             "by_category": dict(Counter(r["category"] for r in rendered)),
                             "by_source": dict(Counter(r["source"] for r in rendered)), "general_without_reanswer": skipped,
                             "by_teacher_model": dict(Counter(r["teacher_model"] for r in rendered if r["teacher_model"])),
                             "refused": dict(refused[template])}  # fmt: skip
        if refused[template]:
            log(f"{template}: refused {sum(refused[template].values())} rows not on the sources allowlist: {dict(refused[template])}")
    manifest["renders"] = renders
    if scripts:
        # The rows are plain messages (no chat template), so the model-agnostic name is the one the card and the
        # trainer use; qwen.jsonl stays as a byte-identical copy for now (lead C6-NEXT, 12-01).
        data = (out / "qwen.jsonl").read_bytes()
        (out / "messages.jsonl").write_bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        manifest["files"] = {"messages.jsonl": sha, "qwen.jsonl": sha}
    manifest["bank_texts"] = {"gate": bool(gate), **(gate.summary() if gate else {}), "rows": len(bank_rows),
                              "examples": bank_rows[:50]}  # fmt: skip
    if args.judged_text_check:
        written = out / ("messages.jsonl" if scripts else "qwen.jsonl")
        manifest["gate"]["judged_text"] = judged_text_gate(written)
        log(f"judged text: ok={manifest['gate']['judged_text']['ok']} cases {manifest['gate']['judged_text']['cases_by_kind']}")
    bt, dec = manifest["bank_texts"], manifest.get("decontam") or {}
    manifest["gate"]["bank_text"] = {"index": "hand-written eval bank texts (halo_env.bank_gate)", "match": f"first {bt.get('prefix')} chars",
                                     "keys": bt.get("keys", 0), "hits": len(bank_rows), "pass": bool(gate) and not bank_rows}  # fmt: skip
    if args.general_pool:
        manifest["gate"]["general_ngram"] = {"index": [Path(p).name for p in args.decontam or []], "ngram": 13,
                                             "items": dec.get("reference_items", 0), "hits": len(dec.get("dropped", [])),
                                             "dropped_before_pick": True, "pass": True}  # fmt: skip
    manifest["gate"]["pass"] = all(v["pass"] for k, v in manifest["gate"].items() if isinstance(v, dict))
    manifest["sources_allowlist"] = allow
    total = renders["qwen"]["rows"]
    manifest["general_fraction"] = round((total - renders["qwen"]["by_category"].get("compile", 0)) / total, 4) if total else 0.0
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    if bank_rows:  # the v2 hard gate: the files stay for inspection, the build fails
        raise SystemExit(f"bank-text gate: {len(bank_rows)} rows carry a hand-written bank text (manifest bank_texts)")
    (out / "README.md").write_text(dataset_card(manifest), encoding="utf-8")
    return manifest


def _check_script_args(args: argparse.Namespace) -> None:
    """Script rows (Q3b): the checker is required (classify coverage), 1017 is the only equivalence model."""
    if not args.checker or not args.checker_node:
        raise SystemExit("--format js needs --checker (the pinned cli.mjs) and --checker_node")
    if sft_scripts.checker_pin(args.checker) != sft_scripts.CHECKER_PIN:
        raise SystemExit(f"--checker must be the pinned build {sft_scripts.CHECKER_PIN} (.../{sft_scripts.CHECKER_PIN}/dist/cli.mjs)")
    got = sft_scripts.cli_sha256(args.checker) if Path(args.checker).is_file() else "no such file"
    if got != sft_scripts.CHECKER_CLI_SHA256:  # before it is used
        raise SystemExit(f"--checker sha256 is {got}, the {sft_scripts.CHECKER_PIN} pin is {sft_scripts.CHECKER_CLI_SHA256}")
    if not Path(args.checker_node).is_absolute():
        raise SystemExit(f"--checker_node must be an absolute path to Node {sft_scripts.CHECKER_NODE_VERSION}, not {args.checker_node!r}")
    if (version := sft_scripts.node_version(args.checker_node)) != sft_scripts.CHECKER_NODE_VERSION:
        raise SystemExit(f"--checker_node is Node {version}; the checker pin runs on {sft_scripts.CHECKER_NODE_VERSION}")
    if not args.dialect_checker or sft_scripts.checker_pin(args.dialect_checker) != sft_scripts.DIALECT_PIN:
        raise SystemExit(f"--format js needs --dialect_checker, the pinned build {sft_scripts.DIALECT_PIN} "
                         f"(the bridge's vendor/bin/agentrun-host.mjs, or .../{sft_scripts.DIALECT_PIN}/dist/cli.mjs)")
    got = sft_scripts.cli_sha256(args.dialect_checker) if Path(args.dialect_checker).is_file() else "no such file"
    if got != sft_scripts.DIALECT_CLI_SHA256:  # before it is used
        raise SystemExit(f"--dialect_checker sha256 is {got}, the {sft_scripts.DIALECT_PIN} pin is {sft_scripts.DIALECT_CLI_SHA256}")
    if args.equivalence_model != sft_scripts.EQUIVALENCE_MODEL:
        raise SystemExit(f"--equivalence_model must be {sft_scripts.EQUIVALENCE_MODEL}")
    if args.teacher and not args.equivalence_base_url:
        raise SystemExit("teacher scripts are gated by question equivalence: pass --equivalence_base_url")


def _public_args(args: argparse.Namespace) -> dict[str, Any]:
    """The build arguments as recorded in the manifest: file names, never machine paths or endpoints."""
    shown = {}
    for key, value in vars(args).items():
        if key in ("verify_base_url", "equivalence_base_url"):
            shown[key] = bool(value)
        elif key in ("teacher", "decontam") and value:
            shown[key] = [Path(v).name for v in value]
        elif key in ("checker", "dialect_checker") and value:
            shown[key] = sft_scripts.checker_pin(value)
        elif key in ("out", "general_pool", "general_harmony", "verify_cache", "sources", "checker_node") and value:
            shown[key] = Path(value).name
        else:
            shown[key] = value
    return shown


VERIFIED_BY_EXECUTION = "verified by execution with a real judge"
VERIFIED_BY_ORACLE = "verified with the oracle judge"


def verification_policy(verify: str) -> dict[str, str]:
    """How each source's rows were verified. ``--verify teacher`` leaves composed rows to the worlds' vetting (the
    emitted workflow run through the interpreter on every case, judge nodes answered by the oracle from the instance
    labels; only families that pass are served). A real judge's calibration on ``unclear`` items is a separate
    question from whether the composed workflow is right."""
    return {"composed": VERIFIED_BY_EXECUTION if verify == "all" else VERIFIED_BY_ORACLE, "teacher": VERIFIED_BY_EXECUTION}


def _js_compile_section(manifest: Mapping[str, Any]) -> str:
    """The compile-rows section for ``--format js`` (Q3b script rows)."""
    ver = manifest.get("verification", {})
    cal = manifest.get("equivalence_calibration")
    composed_rows = manifest["renders"]["qwen"]["by_source"].get("composed", 0)
    composed_train = (manifest.get("composed_families") or {}).get("train", "?")
    gate_line = ("\nAmbiguity convention (lead 12-01): Q3b's variable is the js-v3 surface, including its ambiguity convention "
                 "('unclear' option vs v1's confidence gate at 0.7). A gate-only ablation is "
                 "family.script(gate='confidence', threshold=0.7) on the composed rows.\n"
                 if ver.get("script_gate") == "unclear" else "")  # fmt: skip
    dg = manifest.get("dialect_gate") or {}
    dialect_line = (f" Training scripts are gated on the dialect: the compiler build `{dg.get('pin')}` must accept each one, so "
                    f"every target is inside the subset both executors run (lead 12-01). It refused "
                    f"{sum((dg.get('refused') or {}).values())} verified targets "
                    f"({', '.join(f'{k} {v}' for k, v in sorted((dg.get('codes') or {}).items())) or 'none'}).") if dg else ""
    cal_line = (f" A calibration of the equivalence check over the composed scripts that classify (not a gate): "
                f"{cal['passed']} of {cal['checked']} pass.") if cal else ""  # fmt: skip
    harvests = (manifest.get("teacher_files") or {}).get("harvests") or []
    source_line = "".join(
        f" `{h['file']}` (sha256 `{h['sha256']}`): a `--mode {h.get('mode')}` run of {h.get('model')} on "
        + (f"training items of the train-split families at seed block {h['train_block']}" if h.get("purpose") == "train"
           else f"evaluation items ({', '.join(h.get('splits') or [])} splits)")
        + (f", prompt seeds {h['prompt_seeds'][0]:,} to {h['prompt_seeds'][1]:,}" if h.get("prompt_seeds") else "")
        + (f", unseen seeds {h['unseen_seeds'][0]:,} to {h['unseen_seeds'][1]:,}" if h.get("unseen_seeds") else "")
        + "." for h in harvests)  # fmt: skip
    allow = (manifest.get("gate") or {}).get("provenance_allowlist")
    gate_blocks = (f" Every seed a row's provenance names is a training seed: a prompt seed in "
                   f"{allow['ranges']['prompt_seeds'][0]:,} to {allow['ranges']['prompt_seeds'][1]:,}, or an unseen seed one of them derives; "
                   f"the build refuses a row with any other seed, an evaluation block's or not "
                   f"({allow['rows_checked']:,} rows checked, {allow['rows_refused']} refused).") if allow else ""  # fmt: skip
    return f"""## Compile rows (scripts)

A compile row's system prompt and user turn are the workflow-mode surface (`{manifest['prompt_version']}`), byte-equal
to what `--mode codemode` and `--format js` show: Pi codemode's tool description layout, one run of a task family
(task text, tool declarations, input and output schemas, the run's input). The answer is the raw script, the body of an
async function in Pi codemode's JavaScript dialect, without the host prelude (`input`, `JUDGE`, `dates`). Every script
passes `JUDGE` as the classify model, so no vendor id is in a row. Instances come from training seeds (below 10,000);
the evaluation uses seeds from 1,000,000 and the dev and held-out families never appear.

- composed-script: `family.script(gate="{ver.get('script_gate', 'unclear')}")` of the procedurally composed train families, a
  script written from the procedure's plan. Its classify questions are the procedure's own
  (`equivalence: by_construction`); it is still run on {ver.get('k_unseen', 'k')} outcome-balanced instances with
  oracle answers and kept only when all pass. These answers are program-written: the composer emits the script from
  the procedure and no model writes it, which is why `teacher_model` is empty on composed rows.
- 1017-codemode: scripts DeepSeek-V4.1-Flash-1017 (the only script teacher) wrote zero-shot in `--mode codemode` runs.
  Where they come from:{source_line or ' (no teacher file).'} Each kept script is rendered on fresh training
  instances (seeds 8,000 and up) for its rows.{gate_blocks} The scripts were
  re-run on {ver.get('k_unseen', 'k')} instances they never saw, then gated by a question-equivalence check
  (`{ver.get('equivalence_wording', 'eq-v2')}`, every classify question against the procedure's, answered by 1017
  uncalibrated, kept at p >= 0.5).{cal_line}

Every script is checked by the compiler's checker (build `{ver.get('checker')}`) for classify coverage and the dialect.{dialect_line} Verification
runs every script with the oracle's answers ({ver.get('judge', 'oracle')}); only the equivalence check asks 1017. Verification passed {ver.get('passed', 0)} of {ver.get('checked', 0)} targets (composed and
teacher). Script rows are plain messages with no chat template, in `messages.jsonl`; `qwen.jsonl` is a byte-identical
copy (same sha256) kept for now.

Known difference from v1 (JSON): v1 had 960 composed rows (320 composed train families x 3). This build has
{composed_rows} ({composed_train} composed train families x {manifest['args'].get('n_composed')}). The composed train set is
smaller now, and the lead kept x3 rather than padding (12-01).
{gate_line}
"""


def _prompt_overlap_line(manifest: Mapping[str, Any]) -> str:
    po = manifest.get("prompt_overlap")
    if not po:
        return ""
    if not po["rows"]:
        return (f"- Rendered prompts (measured, not a gate): no compile row's prompt reaches {po['threshold']} against a "
                f"dev or held-out family's; highest {po['highest']['jaccard']:.2f}. This counts this dataset's rows only; the "
                f"GRPO dataset's prompt overlap is on its own card.\n")  # fmt: skip
    pairs = "; ".join(f"`{pair}` {n} rows, task text {po['pair_task_jaccard'].get(pair, 0):.2f}" for pair, n in po["pairs"].items())
    splits = ", ".join(f"{n} against {split}" for split, n in sorted(po["by_split"].items()))
    return (f"- Rendered prompts (measured, not a gate): {po['rows']} compile rows ({splits}) reach {po['threshold']} "
            f"against a dev or held-out family's prompt, highest {po['highest']['jaccard']:.2f}: {pairs}. The overlap is "
            f"app-shared: families of one app carry the same tool declarations in their prompt. The family gate above "
            f"scores task text, where these pairs stay under the threshold. This counts this dataset's rows only; the "
            f"GRPO dataset's prompt overlap is on its own card.\n")  # fmt: skip


def dataset_card(manifest: Mapping[str, Any]) -> str:
    q = manifest["renders"]["qwen"]
    g = manifest["renders"].get("gptoss") or {"by_category": {}, "duplicates_dropped": "not rendered"}  # js: qwen only
    cats = "\n".join(f"| {c} | {q['by_category'].get(c, 0)} | {g['by_category'].get(c, 0)} |" for c in ("compile", *GENERAL_CATEGORIES))
    srcs = "\n".join(f"| {s} | {n} |" for s, n in sorted(q["by_source"].items()))
    ver = manifest.get("verification", {})
    dec = manifest.get("decontam", {})
    overlap = manifest.get("family_overlap", {})
    dropped_fams = sorted(f for f, o in overlap.items() if o["dropped"])
    nearest = max(overlap.values(), key=lambda o: o["jaccard"], default={"jaccard": 0.0})
    allow = manifest.get("sources_allowlist") or {"teachers": {}, "answer_models": {}}
    used = sorted(set(q.get("by_teacher_model", {})) | set(g.get("by_teacher_model", {})))
    teachers = "\n".join(
        f"| {m} | {', '.join(r for r, d in (('compile teacher', allow['teachers']), ('general answers', allow['answer_models'])) if m in d)} | "
        f"{_license_cell(allow['teachers'].get(m) or allow['answer_models'].get(m) or {})} | "
        f"{q.get('by_teacher_model', {}).get(m, 0)} | {g.get('by_teacher_model', {}).get(m, 0)} |"
        for m in used
    ) or "| none | | | | |"
    js = manifest.get("format") == "js"
    gptoss_config = "" if js else "- config_name: gptoss\n  data_files: gptoss.jsonl\n"
    data_config = "- config_name: messages\n  data_files: messages.jsonl\n" if js else "- config_name: qwen\n  data_files: qwen.jsonl\n"
    compile_section = _js_compile_section(manifest) if js else f"""## Compile rows

A compile row's system prompt is the compiler prompt (`{manifest['prompt_version']}`), its user turn one run of a
task family (task text, tool schemas, input and output schemas, the run's input), and its answer a workflow in the
`{manifest['format']}` format. Instances come from training seeds (below 10,000); the evaluation uses seeds from
1,000,000 and the dev and held-out families never appear.

- composed: procedurally composed train families and the workflow their composer emits
  ({ver.get('policy', {}).get('composed', 'unverified')}).
- teacher: workflows written zero-shot by open-weights teacher models in emit runs, re-run through the environment on
  {ver.get('k_unseen', 'k')} outcome-balanced instances they never saw and kept only when all passed
  ({ver.get('passed', 0)} of {ver.get('checked', 0)} distinct workflows; judge and model nodes answered by
  `{ver.get('judge_model') or 'n/a'}`).

In `gptoss`, a compile answer carries a one-line plan made from the workflow's node labels as reasoning, so the
harmony template renders it in the final channel the way the served model answers; the plan is not trained on.

"""
    licenses = "".join(f"- {name}\n" for name in _hub_licenses(manifest))
    return f"""---
license:
{licenses}language:
- en
task_categories:
- text-generation
tags:
- agentrun
- workflow-compilation
- tool-use
- sft
configs:
{data_config}{gptoss_config}---

# AgentRun compile SFT, v1 (draft)

Supervised rows for teaching a small model to compile a recurring business task into an AgentRun workflow in one
pass, plus general-capability rows that keep its ordinary behaviour. Built by `halo_env.sft_build`; every count
below is from `manifest.json`.

## Rows

| category | qwen | gptoss |
| --- | ---: | ---: |
{cats}

General rows are {manifest.get('general_fraction', 0):.1%} of the qwen render.

| source | rows (qwen) |
| --- | ---: |
{srcs}

## Columns

`id`, `source` (`composed`, `teacher:<model>`, `general:<dataset>`), `teacher_model` (the model that wrote the trained
answer; empty for composed rows, whose answer a program emits), `category`, `family_id` (compile rows), `messages` (`role`,
`content`, `thinking`, `tool_calls`, `tool_call_id`), `tools` (JSON text of the tool declarations, `null` for none),
`format` (emission format of the compile answer), `prompt_version`, `provenance` (JSON text: who wrote the answer,
the prompt seed, the verification result or the upstream dataset row), and in `gptoss` `reasoning_effort`.

{compile_section}## General rows

| category | dataset | license | answers (qwen) |
| --- | --- | --- | --- |
| instruction_following | HuggingFaceTB/smoltalk (smol-constraints) | Apache-2.0 | Qwen2.5-72B-Instruct |
| math | nvidia/Nemotron-Post-Training-Dataset-v1 (math) | CC-BY-4.0 | DeepSeek-R1-0528, Qwen3-235B-A22B |
| knowledge | nvidia/Nemotron-Post-Training-Dataset-v1 (stem) | CC-BY-4.0 | DeepSeek-R1-0528, Qwen3-235B-A22B |
| tool_use | nvidia/Nemotron-Post-Training-Dataset-v1 (tool_calling) | CC-BY-4.0 | Qwen3-235B-A22B |

The qwen render keeps the upstream final answer (reasoning removed: the Qwen recipe trains thinking off). The
gptoss render re-answers the same prompt with gpt-oss-120b at low reasoning effort (a tool-use row re-answers only
its last turn, after the upstream tool calls and results). Every answer in this dataset was written by an
open-weights model.

## Teachers and answer models

Every row's source and answer model is on the allowlist the build enforces (`configs/sft-sources.json`); rows
refused: {sum(q.get('refused', {}).values())} (qwen), {sum(g.get('refused', {}).values())} (gptoss). No row's answer was
written by a closed model, and no prompt that produced one carried an example written by a closed model.

| model | role | license | rows (qwen) | rows (gptoss) |
| --- | --- | --- | ---: | ---: |
{teachers}

## Decontamination

- Families: each training family's task text against every dev and held-out family's (word 5-gram Jaccard,
  threshold {manifest['args'].get('family_jaccard')}); highest {nearest['jaccard']:.2f}; dropped:
  {', '.join(dropped_fams) or 'none'}.
- General rows: any shared word 13-gram with {dec.get('reference_items', 0)} reference items (the local
  general-capability check and the benchmark test sets listed in the manifest) drops the row;
  {len(dec.get('dropped', []))} of {dec.get('pool', 0)} pool rows dropped.
{_prompt_overlap_line(manifest)}{_judged_text_line(manifest)}- Exact duplicate conversations: {q['duplicates_dropped']} (qwen), {g['duplicates_dropped']} (gptoss).

## Limits

- Compile targets repeat within a family (one workflow per source, many instances), so the rows teach the format and
  the decomposition more than variety; GRPO on the environment is the main training signal.
- In `gptoss`, tool calls render in the commentary channel, which the final-channel marker does not train; tool use
  is replayed through the final answers that read tool results.

## Attribution

Contains data from nvidia/Nemotron-Post-Training-Dataset-v1 (CC-BY-4.0, NVIDIA) and HuggingFaceTB/smoltalk
(Apache-2.0, Hugging Face).
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--worlds", default="halo_worlds")
    p.add_argument("--runner", default="agentrun_bridge:Runner")
    p.add_argument("--format", default="json", help="emission format of the compile answers (halo_env.emission)")
    p.add_argument("--change", default=None,
                   help="the one thing this build changes from the previous one, recorded in the manifest")
    p.add_argument("--sources", default=str(SOURCES_PATH), help="allowlist of row sources and answer models (JSON)")
    p.add_argument("--composed", action=argparse.BooleanOptionalAction, default=True, help="halo_worlds.compose when present")
    p.add_argument("--teacher", nargs="*", default=[], help="eval .trajectories.jsonl files from teacher emit runs")
    p.add_argument("--teacher_all", action="store_true", help="also re-verify episodes that did not solve in their run")
    p.add_argument("--max_teacher_per_family", type=int, default=3)
    p.add_argument("--verify", choices=("teacher", "all"), default="teacher")
    p.add_argument("--verify_base_url", default=None)
    p.add_argument("--verify_model", default=None)
    p.add_argument("--verify_extra_body", default=None, help="JSON for the workflow's own model calls")
    p.add_argument("--node_adapters", default="openai", help="'openai' (logprob judge), 'text-match', or module:factory")
    p.add_argument("--verify_cache", default=None, help="JSONL of verification verdicts to reuse and extend")
    p.add_argument("--k_unseen", type=int, default=4)
    p.add_argument("--n_composed", type=int, default=6, help="instances per composed target")
    p.add_argument("--n_teacher", type=int, default=6, help="instances per teacher target")
    p.add_argument("--family_jaccard", type=float, default=0.5)
    p.add_argument("--general_pool", default=None)
    p.add_argument("--general_harmony", default=None, help="the pool re-answered by gpt-oss (general_pool harmony)")
    p.add_argument("--general_frac", type=float, default=0.15)
    p.add_argument("--decontam", nargs="*", default=[], help='JSONL files of {"id","text"} reference items')
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bank_gate", action=argparse.BooleanOptionalAction, default=True,
                   help="fail the build when any row carries a hand-written bank text (halo_env.bank_gate)")
    p.add_argument("--script_gate", default="unclear", choices=("unclear", "confidence"),
                   help="--format js: how composed scripts catch an unclear text (family.script(gate=...))")
    p.add_argument("--checker", default=None, help="--format js: the pinned checker cli.mjs (<checker build>/<sha>/dist/cli.mjs)")
    p.add_argument("--checker_node", default=None, help="--format js: the Node the checker runs on")
    p.add_argument("--dialect_checker", default=None,
                   help="--format js: the build every training script must pass (<checker build>/<DIALECT_PIN>/dist/cli.mjs)")
    p.add_argument("--equivalence_base_url", default=None, help="--format js: the 1017 endpoint for question equivalence")
    p.add_argument("--equivalence_model", default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    p.add_argument("--equivalence_calibration", action="store_true",
                   help="--format js: also run eq-v2 over the composed scripts that classify (recorded, never a gate)")
    p.add_argument("--judged_text_check", action=argparse.BooleanOptionalAction, default=True,
                   help="run the judged_text_check over every row and record it in the manifest gate (never fails the build)")
    p.add_argument("--max_workers", type=int, default=8)
    args = p.parse_args(argv)
    if not 0 <= args.general_frac < 0.5:
        p.error("--general_frac must be in [0, 0.5)")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    manifest = build(args)
    print(json.dumps({"renders": manifest["renders"], "verification": {k: v for k, v in manifest.get("verification", {}).items() if k != "failed"},
                      "general_fraction": manifest.get("general_fraction")}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
