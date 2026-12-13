"""R4LOADER: rows from an items manifest on training seeds (R4HARVEST's harvest pool and residual set, the panels).

``dataset.manifest_rows`` serves eval manifests and refuses training seeds; ``eval --train_block`` serves every family
of a view at offsets 0..n-1, which would reach R4BANK's held-out procedures. This module is the train-side twin of
``manifest_rows``: the same item fields (``dataset.MANIFEST_ITEM_FIELDS``), the same self-consistency checks and the
same row shape, but every seed must be a training seed, and it refuses, before any row is built:

- a prompt or world seed in a reserved eval block (``dataset.eval_block_of``: climb, grpo_test, final) or not a
  training seed at all (``dataset.is_training_seed``);
- a world (``unseen_seeds``, and ``hidden`` where an item has verification worlds) outside its prompt seed's own unseen
  pool, or a verification world shared with the graded ones;
- any item that names a procedure R4BANK holds out, bare or as any variant id, or that r4bank_worlds.training_conflicts
  refuses (``r4bank_guard.refuse``, the one procedure rule; raises ``r4bank_guard.Refused``, first, on the items);
- a manifest whose ``purpose`` is not ``train``.

After those, each item's prompt is rendered and must hash to its ``user_prompt_sha256``.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

from halo_env import backends, dataset, r4bank_guard, train_fence


class Refused(ValueError):
    """The manifest is not a train-only, self-consistent item list. No row was built."""


def load(path: str | Path) -> dict[str, Any]:
    """A manifest; a relative path is read from the work tree (``dataset.load_manifest``)."""
    return dataset.load_manifest(path)


def _seed_problems(item: dict[str, Any]) -> list[str]:
    iid, out = item.get("id"), []
    prompt_seed = int(item.get("prompt_seed") or 0)
    worlds = {"unseen": [int(s) for s in item.get("unseen_seeds") or []]}
    if "hidden" in item:
        worlds["hidden"] = [int(s) for s in item.get("hidden") or []]
        shared = sorted(set(worlds["unseen"]) & set(worlds["hidden"]))
        if shared:
            out.append(f"{iid}: unseen and hidden worlds share {shared[:3]}")
        if len(set(worlds["hidden"])) != len(worlds["hidden"]) or not worlds["hidden"]:
            out.append(f"{iid}: hidden worlds empty or repeated")
    if dataset.eval_block_of(prompt_seed):
        out.append(f"{iid}: prompt seed {prompt_seed} is in the {dataset.eval_block_of(prompt_seed)} eval block")
    if prompt_seed not in dataset.TRAIN_PROMPT_SEEDS:
        out.append(f"{iid}: prompt seed {prompt_seed} is not a training prompt seed")
        pool: set[int] = set()
    else:
        pool = set(backends.unseen_seed_pool(prompt_seed))
    for seed in worlds["unseen"] + worlds.get("hidden", []):
        block = dataset.eval_block_of(seed)
        if block:
            out.append(f"{iid}: seed {seed} is in the {block} eval block")
        elif not dataset.is_training_seed(seed):
            out.append(f"{iid}: world seed {seed} is not a training seed")
        elif pool and seed not in pool:
            out.append(f"{iid}: world seed {seed} is not in prompt seed {prompt_seed}'s own unseen pool")
    return out


def rows(worlds: Any, manifest: dict[str, Any], *, k_unseen: int | None = None, mode: str = "compile",
         format: str | None = None) -> list[dict[str, Any]]:  # fmt: skip
    """The manifest's rows, in its order, in ``dataset.manifest_rows``' shape. ``k_unseen`` and ``format`` default to
    the manifest's own. Raises ``r4bank_guard.Refused`` when an item names a held-out procedure (checked first), else
    :class:`Refused` (all problems, before any row is built) as the module doc lists."""
    k_unseen = int(manifest.get("k_unseen") if k_unseen is None else k_unseen)
    format = format or manifest.get("format")
    items = manifest.get("items") or []
    r4bank_guard.refuse(items)
    train_fence.refuse(items)  # the FRESH-BLOCK fence: no item on fenced training block 8 (a r4bank_guard.Refused)
    ids = [i.get("id") for i in items]
    problems = []
    if manifest.get("purpose") != "train":
        problems.append(f"purpose {manifest.get('purpose')!r}, not 'train': an eval manifest runs through dataset.manifest_rows")
    if not items:
        problems.append("no items")
    if manifest.get("ids") != ids:
        problems.append("ids is not the items' ids in order")
    if len(set(ids)) != len(ids):
        problems.append(f"duplicate ids: {sorted(i for i, n in Counter(ids).items() if n > 1)[:3]}")
    if dataset.canon_sha256(ids) != manifest.get("ids_sha256"):
        problems.append(f"the ordered ids hash to {dataset.canon_sha256(ids)[:12]}, the manifest says {str(manifest.get('ids_sha256'))[:12]}")
    spec = [{k: i.get(k) for k in dataset.MANIFEST_ITEM_FIELDS} for i in items]
    if dataset.canon_sha256(spec) != manifest.get("spec_items_sha256"):
        problems.append(f"the items hash to {dataset.canon_sha256(spec)[:12]}, the manifest says {str(manifest.get('spec_items_sha256'))[:12]}")
    families = {}
    for i in items:
        iid = i.get("id")
        if iid != f"{i.get('family_id')}/{i.get('prompt_seed')}":
            problems.append(f"{iid}: not <family>/<prompt seed>")
        seeds = [int(s) for s in i.get("unseen_seeds") or []]
        if len(seeds) != k_unseen or len(set(seeds)) != len(seeds):
            problems.append(f"{iid}: {len(seeds)} unseen seeds ({len(set(seeds))} distinct), k_unseen is {k_unseen}")
        problems += _seed_problems(i)
        try:
            family = worlds.get(i["family_id"])
        except Exception as e:  # noqa: BLE001  (an unknown family, named)
            problems.append(f"{iid}: family not in the worlds ({type(e).__name__})")
            continue
        if i.get("split") != "train" or family.split != "train":
            problems.append(f"{iid}: split {i.get('split')!r}, family split {family.split!r}; both must be train")
        families[iid] = family
    if problems:
        raise Refused(f"train items manifest refused ({len(problems)}): " + "; ".join(problems[:6]))
    render, version = dataset.renderer(mode, format), dataset.prompt_version(mode, format)
    out = []
    for i in items:
        family, prompt_seed = families[i["id"]], int(i["prompt_seed"])
        prompt = render(backends.task_spec(family, family.sample(prompt_seed)))
        out.append({"id": i["id"], "prompt": prompt, "family_id": family.id, "app": getattr(family, "app", None),
                    "split": "train", "prompt_seed": prompt_seed, "unseen_seeds": [int(s) for s in i["unseen_seeds"]],
                    "prompt_version": version})  # fmt: skip
    bad = [f"{r['id']}: renders to {hashlib.sha256(r['prompt'].encode()).hexdigest()[:12]}, the item says "
           f"{str(i.get('user_prompt_sha256'))[:12]}" for r, i in zip(out, items)
           if hashlib.sha256(r["prompt"].encode()).hexdigest() != i.get("user_prompt_sha256")]  # fmt: skip
    if bad:
        raise Refused(f"train items manifest refused ({len(bad)}): " + "; ".join(bad[:6]))
    return out
