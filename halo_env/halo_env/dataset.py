"""Rows for training and eval: one per (family, prompt seed). The prompt is rendered from a freshly sampled instance;
the context carries what the environment needs to rebuild that instance and to pick the graded unseen ones.

    python -m halo_env.dataset --split train --n 64 --out data/train.jsonl
    python -m halo_env.dataset --grpo --n 64 --n_test 8 --out data/compile-grpo   # the training configs' dataset

A training config names the context columns in ``context_fields`` (see configs/). Training rows never carry the
held-out families: ``halo_worlds.families(split)`` decides which family is in which split.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from halo_env import backends
from halo_env.prompt import PROMPT_VERSION, render_compile_user_prompt, render_react_user_prompt

CONTEXT_FIELDS = ("family_id", "app", "split", "prompt_seed", "unseen_seeds")
COMPOSED_PREFIX = "gen."  # halo_worlds.compose's family ids: train split only, never on an eval seed (eval_rows)
# Prompt seeds of one --seed fill a block this wide, so different seeds give disjoint instance sets.
SEED_BLOCK = 1_000
# The training reward's unseen-seed rule, noop-cap-1 (lead C-CAP, 12-02): a GRPO train row's K unseen seeds hold at
# most one noop item (no expected writes), so a script that does nothing scores at most 0.325; a read-only family
# (no writing item in the row's pool) keeps the base picks. Eval rows and the in-run test split keep the base picks.
TRAIN_MAX_NOOP = 1
UNSEEN_RULE = "noop-cap-1"
EVAL_SEED_BASE = backends.TRAIN_SEED_LIMIT


def prompt_seeds(seed: int, n: int, *, purpose: str = "train") -> list[int]:
    """``train``: ``seed * 1,000 + i``, below 10,000 (seed 0..9), so training items and their graded unseen items
    stay below halo_worlds' 1,000,000 line. ``eval``: ``1,000,000 + seed * 1,000 + i``, never a training seed; seed 900..999 is the final-number set
    (``backends.refuse_final``)."""
    if not 0 <= n <= SEED_BLOCK:
        raise ValueError(f"n must be in [0, {SEED_BLOCK}]")
    if purpose == "train":
        seeds = [seed * SEED_BLOCK + i for i in range(n)]
        if seeds and not (0 <= seeds[0] and seeds[-1] < backends.TRAIN_PROMPT_SEED_LIMIT):
            raise ValueError(f"training --seed must be in 0..{backends.TRAIN_PROMPT_SEED_LIMIT // SEED_BLOCK - 1}")
        return seeds
    if purpose == "eval":
        if seed < 0:
            raise ValueError("seed must be >= 0")
        seeds = [EVAL_SEED_BASE + seed * SEED_BLOCK + i for i in range(n)]
        backends.refuse_final(*seeds)
        return seeds
    raise ValueError(f"purpose must be train or eval, got {purpose!r}")


def renderer(mode: str = "compile", format: str | None = None) -> Any:
    """The user turn's renderer: ``react``'s, or ``compile``'s, which an emission format may replace (``js`` renders
    Pi codemode's user turn, the one ``--mode codemode`` shows)."""
    if mode == "react":
        return render_react_user_prompt
    if mode != "compile":
        raise ValueError(f"mode must be compile or react, got {mode!r}")
    if format:
        from halo_env.emission import get_format

        return get_format(format).user_prompt or render_compile_user_prompt
    return render_compile_user_prompt


def prompt_version(mode: str = "compile", format: str | None = None) -> str:
    """The version rows of ``mode`` and ``format`` carry: the format's own when it renders its own prompt."""
    if mode == "compile" and format:
        from halo_env.emission import get_format

        return get_format(format).prompt_version or PROMPT_VERSION
    return PROMPT_VERSION


def build_rows(
    worlds: Any,
    split: str,
    n: int,
    *,
    seed: int = 0,
    k_unseen: int = 3,
    mode: str = "compile",
    family_ids: Iterable[str] | None = None,
    purpose: str = "train",
    format: str | None = None,
    max_noop: int | None = None,
) -> list[dict[str, Any]]:
    """``mode``: ``compile`` renders the compiler's user turn (``format``'s when it has its own), ``react`` the
    baseline's. Both modes give the same family and prompt seed the same instance, so the two evals score the same
    runs."""
    render = renderer(mode, format)
    wanted = set(family_ids) if family_ids is not None else None
    rows = []
    for family in worlds.families(split):
        if wanted is not None and family.id not in wanted:
            continue
        for prompt_seed in prompt_seeds(seed, n, purpose=purpose):
            rows.append(_row(family, family.sample(prompt_seed), split, prompt_seed, render, k_unseen, prompt_version(mode, format),
                             max_noop))  # fmt: skip
    return rows


def _row(family: Any, instance: Any, split: str, prompt_seed: int, render: Any, k_unseen: int, version: str = PROMPT_VERSION,
         max_noop: int | None = None) -> dict[str, Any]:  # fmt: skip
    backends.refuse_final(prompt_seed)
    return {
        "id": f"{family.id}/{prompt_seed}",
        "prompt": render(backends.task_spec(family, instance)),
        "family_id": family.id,
        "app": getattr(family, "app", None),
        "split": split,
        "prompt_seed": prompt_seed,
        "unseen_seeds": backends.derive_unseen_seeds(prompt_seed, k_unseen, family=family, max_noop=max_noop),
        "prompt_version": version,
    }


AMBIGUOUS_SLICE = "ambiguous"
AMBIGUOUS_SEARCH_START = SEED_BLOCK // 2  # slice seeds sit in the top half of the eval block, apart from the main rows


def ambiguous_rows(
    worlds: Any,
    split: str,
    k: int,
    *,
    seed: int = 0,
    k_unseen: int = 3,
    mode: str = "compile",
    family_ids: Iterable[str] | None = None,
    format: str | None = None,
    purpose: str = "eval",
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The ambiguous slice: for each judged family (its instances carry judgment labels), the first ``k`` eval seeds
    in the top half of the seed block whose instance is ambiguous (a label answered ``unsure``). Rows carry
    ``slice: "ambiguous"``; the aggregation counts them in column (c) only, so they add hand-over items without
    moving solved %, cost or columns (a) and (b). The seeds do not depend on ``--n`` (which must stay below the
    search start), so runs with different ``n`` share the slice. Returns ``(rows, found)``: ``found`` maps each judged
    family to how many it got, which is under ``k`` when its generator rarely makes ambiguous items."""
    if k <= 0:
        return [], {}
    render = renderer(mode, format)
    wanted = set(family_ids) if family_ids is not None else None
    base = prompt_seeds(seed, SEED_BLOCK, purpose=purpose)[0]  # eval: 1,000,000 + seed * 1,000; train: seed * 1,000
    rows: list[dict[str, Any]] = []
    found: dict[str, int] = {}
    for family in worlds.families(split):
        if wanted is not None and family.id not in wanted:
            continue
        if not getattr(family.sample(base + AMBIGUOUS_SEARCH_START), "labels", None):
            continue  # not a judged family: no ambiguous items to find
        found[family.id] = 0
        for i in range(AMBIGUOUS_SEARCH_START, SEED_BLOCK):
            instance = family.sample(base + i)
            if backends.is_ambiguous(instance):
                rows.append({**_row(family, instance, split, base + i, render, k_unseen, prompt_version(mode, format)), "slice": AMBIGUOUS_SLICE})
                found[family.id] += 1
                if found[family.id] == k:
                    break
    return rows, found


def eval_rows(
    worlds: Any,
    splits: Iterable[str],
    n: int,
    *,
    seed: int = 0,
    k_unseen: int = 3,
    mode: str = "compile",
    family_ids: Iterable[str] | None = None,
    ambiguous_n: int = 0,
    format: str | None = None,
    purpose: str = "eval",
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    """An eval's rows: ``n`` per family per split at eval seeds, plus the ambiguous slice of ``ambiguous_n`` per
    judged family (:func:`ambiguous_rows`). Returns ``(rows, {split: {family_id: slice rows found}})``.
    ``purpose="train"`` takes the same rows at training seed block ``seed`` (a teacher harvest on training seeds,
    ``eval --train_block``); unseen seeds then come from the training pool. Composed families (ids ``gen.*``) are
    refused at eval seeds (ValueError): they are train split only and never scored on an eval seed."""
    if ambiguous_n > 0 and n > AMBIGUOUS_SEARCH_START:
        raise ValueError(f"--n must be at most {AMBIGUOUS_SEARCH_START} with --ambiguous_n, so the slice seeds stay apart")
    family_ids = list(family_ids) if family_ids is not None else None
    splits = list(splits)
    if purpose == "eval":
        composed = sorted(f.id for split in splits for f in worlds.families(split)
                          if f.id.startswith(COMPOSED_PREFIX) and (family_ids is None or f.id in family_ids))  # fmt: skip
        if composed:
            raise ValueError(f"composed families ({COMPOSED_PREFIX}*) run on training seeds only (eval --train_block), "
                             f"never on eval seeds: {', '.join(composed[:3])}" + (f" and {len(composed) - 3} more" if len(composed) > 3 else ""))  # fmt: skip
    rows: list[dict[str, Any]] = []
    found: dict[str, dict[str, int]] = {}
    for split in splits:
        rows += build_rows(worlds, split, n, seed=seed, k_unseen=k_unseen, mode=mode, family_ids=family_ids, purpose=purpose,
                           format=format)  # fmt: skip
        extra, found[split] = ambiguous_rows(worlds, split, ambiguous_n, seed=seed, k_unseen=k_unseen, mode=mode,
                                             family_ids=family_ids, format=format, purpose=purpose)  # fmt: skip
        rows += extra
    return rows, found


# --- an explicit item list (an items manifest, e.g. results/v3bank/manifest.json) ---------------------------

WORK = Path(__file__).resolve().parents[2]  # the tree that holds halo_env/, worlds/ and results/
MANIFEST_ITEM_FIELDS = ("id", "family_id", "split", "prompt_seed", "unseen_seeds", "slice", "ambiguous", "judged", "user_prompt_sha256")


def canon_sha256(value: Any) -> str:
    """sha256 of ``value`` as canonical JSON (sorted keys, no spaces, UTF-8): how a manifest pins its ``ids`` (in
    order) and its ``spec_items_sha256``."""
    import hashlib

    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def load_manifest(path: str | Path) -> dict[str, Any]:
    """An items manifest: a relative path is read from the work tree, wherever the eval runs from."""
    p = Path(path)
    return json.loads((p if p.is_absolute() else WORK / p).read_text())


def manifest_rows(worlds: Any, manifest: dict[str, Any], *, k_unseen: int, mode: str = "compile",
                  format: str | None = None) -> list[dict[str, Any]]:  # fmt: skip
    """An eval's rows from an explicit item list, in the manifest's order: each item's family and prompt seed, and its
    unseen seeds as the manifest lists them (read, never derived). Raises ValueError, before any row is built, when the
    manifest is not self-consistent: ``ids`` not the items' ids in order, a duplicate id, an id that is not
    ``<family>/<prompt seed>``, a hash (``ids_sha256`` over the ordered ids, ``spec_items_sha256`` over the items' spec
    fields) the content does not reproduce, an item not ``k_unseen`` distinct unseen seeds, a training seed, a family
    the worlds do not have or in another split."""
    items = manifest.get("items") or []
    ids = [i.get("id") for i in items]
    problems = []
    if manifest.get("ids") != ids:
        problems.append("ids is not the items' ids in order")
    if len(set(ids)) != len(ids):
        problems.append(f"duplicate ids: {sorted(i for i, n in Counter(ids).items() if n > 1)[:3]}")
    if canon_sha256(ids) != manifest.get("ids_sha256"):
        problems.append(f"the ordered ids hash to {canon_sha256(ids)[:12]}, the manifest says {str(manifest.get('ids_sha256'))[:12]}")
    spec_items = [{k: i.get(k) for k in MANIFEST_ITEM_FIELDS} for i in items]
    if canon_sha256(spec_items) != manifest.get("spec_items_sha256"):
        problems.append(f"the items hash to {canon_sha256(spec_items)[:12]}, the manifest says {str(manifest.get('spec_items_sha256'))[:12]}")
    for i in items:
        seeds = [int(s) for s in i.get("unseen_seeds") or []]
        if i.get("id") != f"{i.get('family_id')}/{i.get('prompt_seed')}":
            problems.append(f"{i.get('id')}: not <family>/<prompt seed>")
        if len(seeds) != k_unseen or len(set(seeds)) != len(seeds):
            problems.append(f"{i.get('id')}: {len(seeds)} unseen seeds ({len(set(seeds))} distinct), --k_unseen is {k_unseen}")
        if any(is_training_seed(s) for s in [int(i.get("prompt_seed") or 0), *seeds]):
            problems.append(f"{i.get('id')}: a training seed")
    if problems:
        raise ValueError(f"items manifest refused ({len(problems)}): " + "; ".join(problems[:5]))
    render = renderer(mode, format)
    rows = []
    for i in items:
        family = worlds.get(i["family_id"])
        if family.split != i["split"]:
            raise ValueError(f"items manifest refused: {i['id']} is in split {i['split']}, the family is {family.split}")
        prompt_seed = int(i["prompt_seed"])
        backends.refuse_final(prompt_seed, *[int(s) for s in i["unseen_seeds"]])
        rows.append({"id": i["id"], "prompt": render(backends.task_spec(family, family.sample(prompt_seed))), "family_id": family.id,
                     "app": getattr(family, "app", None), "split": i["split"], "prompt_seed": prompt_seed,
                     "unseen_seeds": [int(s) for s in i["unseen_seeds"]], "prompt_version": prompt_version(mode, format)})  # fmt: skip
    return rows


def bank_worlds(bank: dict[str, Any], worlds: Any) -> Any:
    """The worlds a spec.json item bank is served by: its own (``meta_fixed.worlds``, e.g. r4_wf's
    ``halo_env.r4bank_worlds:bank``) when it names other worlds than the climb's, else ``worlds``."""
    name = (bank.get("meta_fixed") or {}).get("worlds")
    return backends.load_worlds(name) if name and name != "halo_worlds" else worlds


def bank_rows(worlds: Any, bank: dict[str, Any], *, mode: str = "compile", format: str | None = None) -> list[dict[str, Any]]:
    """The rows of a spec.json item bank (``banks.<name>``: its ``manifest`` path and pins), from the manifest, in its
    order, through the bank's own worlds (:func:`bank_worlds`): what the eval runs, for readers that check training data
    against it (contamination, the GRPO card, sft_gate). Raises
    ValueError when the manifest is not the one the bank pins (its ordered ids hash or its spec items hash)."""
    worlds = bank_worlds(bank, worlds)
    pin = bank["manifest"]
    manifest = load_manifest(pin["path"])
    got = (manifest.get("ids_sha256"), manifest.get("spec_items_sha256"))
    if got != (pin["ids_sha256"], pin["spec_items_sha256"]):
        raise ValueError(f"items manifest {pin['path']} is not the one spec.json pins: ids/items "
                         f"{str(got[0])[:12]}/{str(got[1])[:12]}, pinned {pin['ids_sha256'][:12]}/{pin['spec_items_sha256'][:12]}")  # fmt: skip
    return manifest_rows(worlds, manifest, k_unseen=bank["meta_fixed"]["k_unseen"], mode=mode, format=format)


def eval_rows_for(args: Any, worlds: Any, *, mode: str, format: str | None, purpose: str = "eval",
                  seed: int | None = None) -> tuple[list[dict[str, Any]], Any]:  # fmt: skip
    """An eval run's rows and its ambiguous count: from ``--items_manifest`` when the run names one (its splits must
    hold every item's split; ``--n``, ``--seed`` and ``--families all`` don't choose items then), else
    :func:`eval_rows`. The eval runners and prompt_parity build rows here, so a session gate resolves what a run runs."""
    path = getattr(args, "items_manifest", None)
    if not path:
        return eval_rows(worlds, args.splits, args.n, seed=args.seed if seed is None else seed, k_unseen=args.k_unseen,
                         mode=mode, family_ids=args.families, ambiguous_n=args.ambiguous_n, format=format, purpose=purpose)  # fmt: skip
    manifest = load_manifest(path)
    missing = sorted({i.get("split") for i in manifest.get("items") or []} - set(args.splits))
    if missing:
        raise ValueError(f"items manifest {path}: its items are in splits {missing}, not in --splits {args.splits}")
    if manifest.get("purpose") == "train":  # training seeds (R4HARVEST): the train-side loader, R4BANK's hold-out applied
        from halo_env import train_manifest

        return train_manifest.rows(worlds, manifest, k_unseen=args.k_unseen, mode=mode, format=format), None
    return manifest_rows(worlds, manifest, k_unseen=args.k_unseen, mode=mode, format=format), None


def to_examples(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows as Halo's ``collect_results`` takes them: ``{prompt, context, group, id}``."""
    return [
        {
            "id": row["id"],
            "group": row["family_id"],
            "prompt": row["prompt"],
            "context": {key: row[key] for key in CONTEXT_FIELDS if key in row},
        }
        for row in rows
    ]


def write_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


# Eval seed blocks (``prompt_seeds(seed, purpose="eval")``): the climb eval is block 0 (halo_env/cards/eval-q3b, its
# ambiguous slice in the block's top half); the GRPO test split, which picks checkpoints inside a run, is block 300, so
# no in-run pick sees a climb item (lead, 12-02); 900..999 is the final-number set (backends.FINAL_PROMPT_SEEDS).
CLIMB_EVAL_SEED = 0
GRPO_TEST_SEED = 300


def _eval_block_ranges(block: int) -> tuple[range, range]:
    """An eval block's prompt seeds (main rows and the ambiguous slice) and the span of their unseen pools."""
    lo = EVAL_SEED_BASE + block * SEED_BLOCK
    return range(lo, lo + SEED_BLOCK), range(backends.unseen_seed_pool(lo)[0], backends.unseen_seed_pool(lo + SEED_BLOCK - 1)[-1] + 1)


def eval_block_of(seed: int) -> str | None:
    """The reserved eval block a seed (prompt or unseen) belongs to: ``climb`` (block ``CLIMB_EVAL_SEED``, ambiguous
    slice included), ``grpo_test`` (block ``GRPO_TEST_SEED``) or ``final`` (``backends.FINAL_PROMPT_SEEDS`` and
    ``FINAL_UNSEEN_SEEDS``); None for any other seed. Reporting only: sft_build's provenance allowlist (:func:`is_training_seed`) decides."""
    seed = int(seed)
    if seed in backends.FINAL_PROMPT_SEEDS or seed in backends.FINAL_UNSEEN_SEEDS:
        return "final"
    for name, block in (("climb", CLIMB_EVAL_SEED), ("grpo_test", GRPO_TEST_SEED)):
        prompts, unseen = _eval_block_ranges(block)
        if seed in prompts or seed in unseen:
            return name
    return None


# Training seed ranges, the provenance allowlist (lead G-RESOURCE, 12-02): a training row may carry only a training
# prompt seed (below 10,000) or an unseen seed a training prompt seed derives (``backends.unseen_seed_pool``). Any
# other seed is refused, named block or not.
TRAIN_PROMPT_SEEDS = range(0, backends.TRAIN_PROMPT_SEED_LIMIT)
TRAIN_UNSEEN_SEEDS = range(backends.unseen_seed_pool(0)[0], backends.unseen_seed_pool(backends.TRAIN_PROMPT_SEED_LIMIT - 1)[-1] + 1)


def is_training_seed(seed: int) -> bool:
    """True for a seed in :data:`TRAIN_PROMPT_SEEDS`, or in the unseen pool of one of them (the pool function decides;
    the span of :data:`TRAIN_UNSEEN_SEEDS` also holds seeds no pool contains)."""
    seed = int(seed)
    if seed in TRAIN_PROMPT_SEEDS:
        return True
    if seed not in TRAIN_UNSEEN_SEEDS:
        return False
    owner = (seed - TRAIN_UNSEEN_SEEDS.start) // _TRAIN_POOL_STRIDE  # the one prompt seed whose pool could hold it
    return owner in TRAIN_PROMPT_SEEDS and seed in backends.unseen_seed_pool(owner)


_TRAIN_POOL_STRIDE = backends.unseen_seed_pool(1)[0] - backends.unseen_seed_pool(0)[0]


def build_grpo_splits(worlds: Any, n: int, n_test: int, *, seed: int = 0, k_unseen: int = 3,
                      format: str | None = None, test_seed: int = GRPO_TEST_SEED) -> dict[str, list[dict]]:  # fmt: skip
    """The GRPO dataset: ``train`` = the train families at training seeds (``seed``), ``test`` = the dev families at
    eval seed block ``test_seed`` (the in-run eval that picks a checkpoint), never the climb eval's block. Held-out
    families appear in neither. Train rows' unseen seeds follow ``UNSEEN_RULE`` (``TRAIN_MAX_NOOP``); test rows keep
    the base picks, like every eval."""
    if test_seed == CLIMB_EVAL_SEED:
        raise ValueError(f"the GRPO test split can't use eval seed block {CLIMB_EVAL_SEED}: it holds the climb items")
    test = build_rows(worlds, "dev", n_test, seed=test_seed, k_unseen=k_unseen, purpose="eval", format=format)
    lo = EVAL_SEED_BASE + CLIMB_EVAL_SEED * SEED_BLOCK
    climb_prompts = range(lo, lo + SEED_BLOCK)  # main rows and the ambiguous slice
    climb_unseen = range(backends.unseen_seed_pool(lo)[0], backends.unseen_seed_pool(lo + SEED_BLOCK - 1)[-1] + 1)
    clash = [r["id"] for r in test if r["prompt_seed"] in climb_prompts or any(s in climb_unseen for s in r["unseen_seeds"])]
    if clash:
        raise ValueError(f"GRPO test rows overlap the climb items: {clash[:3]}")
    return {
        "train": build_rows(worlds, "train", n, seed=seed, k_unseen=k_unseen, purpose="train", format=format,
                            max_noop=TRAIN_MAX_NOOP),
        "test": test,
    }


def save_grpo_dataset(splits: dict[str, list[dict]], out_dir: str | Path) -> None:
    """A ``save_to_disk`` DatasetDict, which Halo reads with its own train/test split (a local jsonl is train only)."""
    from datasets import Dataset, DatasetDict

    DatasetDict({name: Dataset.from_list(rows) for name, rows in splits.items()}).save_to_disk(str(out_dir))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--worlds", default="halo_worlds", help="worlds backend import spec")
    p.add_argument("--split", default="train")
    p.add_argument("--n", type=int, default=64, help="prompt seeds per family")
    p.add_argument("--seed", type=int, default=0, help="instance set; each seed gives a disjoint set")
    p.add_argument("--purpose", choices=("train", "eval"), default="train", help="seed range (see prompt_seeds)")
    p.add_argument("--k_unseen", type=int, default=3)
    p.add_argument("--mode", choices=("compile", "react"), default="compile")
    p.add_argument("--format", default=None, help="emission format whose user turn compile rows show (js: Pi codemode's)")
    p.add_argument("--out", required=True, help="a .jsonl file, or with --grpo a save_to_disk directory")
    p.add_argument("--grpo", action="store_true", help="train families (train seeds) + dev families at eval block GRPO_TEST_SEED as the test split")
    p.add_argument("--n_test", type=int, default=8, help="with --grpo: prompt seeds per dev family")
    args = p.parse_args(argv)
    if args.grpo:
        splits = build_grpo_splits(backends.load_worlds(args.worlds), args.n, args.n_test, seed=args.seed, k_unseen=args.k_unseen,
                                   format=args.format)  # fmt: skip
        save_grpo_dataset(splits, args.out)
        print(f"wrote {len(splits['train'])} train and {len(splits['test'])} test rows to {args.out}")
        return
    rows = build_rows(
        backends.load_worlds(args.worlds), args.split, args.n, seed=args.seed, k_unseen=args.k_unseen, mode=args.mode,
        purpose=args.purpose, format=args.format,
    )
    print(f"wrote {write_jsonl(rows, args.out)} rows to {args.out}")


if __name__ == "__main__":
    main()
