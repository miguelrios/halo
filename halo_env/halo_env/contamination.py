"""What a stock overlap scan of the published training sets against our eval and fresh items finds, and why.

    python -m halo_env.contamination --sft <messages.jsonl> [--grpo <DatasetDict dir | jsonl>] [--fresh_seed 700]
                                     [--out report.json]

**Eval side.** Every eval in spec.json (curated, heldout, dev), rendered exactly as the eval shows it: the items are
rebuilt from the worlds and must reproduce spec.json's prompt hashes, or the command stops. With ``--fresh_seed s``,
also fresh items from eval seed block ``s`` (one per family, every split), rendered the same way. Every item bank in
spec.json (``banks``: v3_wf, rung 3's bar) is scanned too, from its manifest's items in order, and reported apart under
``banks.<name>`` (its own measures and scored findings), so the report's top level stays the climb evals' scan.

**Training side.** Each SFT row's user turn and each GRPO row's prompt. Every row enters the text measures. A row
that carries ``family_id`` (the published card rows) keeps its family and seeds. A row without one is read by its
``source``: a script row (``bmin-self``, id ``bmin/<family>/<prompt seed>#<subseed>``) has that family and seed; a
replay row (``self-replay``) answers an external dataset prompt, so it has no business-world family and no seed, and
every eval family is another family to it. Any other source is refused. The report then counts rows per kind
(``row_kinds``). The file is only read.

**Measures**, per training row against every eval and fresh item:

- *exact*: the sha256 of the prompt equals an eval prompt's;
- *seed*: the row shares (family, prompt seed) with an eval item; a teacher row's seeds are its own and those of the
  episode its script was written on;
- *near duplicate*: Jaccard of word 5-gram shingles (``decontam.shingle_jaccard``), the best per eval family;
- *13-gram*: the row shares a normalized word 13-gram with an eval prompt;
- *longest run*: the longest contiguous run of words the row shares with any one other family's eval prompt, over
  the task part only (the text before the tool declarations, which every family of an app shares word for word).

**Why a stock scan flags our rows.** A compile prompt is the family's procedure, the app's tool declarations and one
run's input. Two prompts of one family at different seeds differ only in the input, so every same-family row sits at
Jaccard 0.8 or more to that family's eval items, and the shared frame and tool declarations put a 13-gram in most rows,
against every family. That is template overlap, the same task at another seed, not a leaked item. The report groups
every finding by the eval item's family relative to the row's (the same family, or another family in the train, dev
or held-out split) and gives, per pair, the longest shared run and its text: generic phrasing runs about 15 words,
a copied policy or message runs far longer. Whether a run is leaked content is the reader's call; the report shows it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from halo_env.decontam import ngrams, normalize

SPLITS = ("train", "dev", "heldout_family")
LABEL = {"train": "train", "dev": "dev", "heldout_family": "held-out"}
THRESHOLDS = (0.5, 0.8)
RUN_WORDS = (25, 50)  # a shared run this long (in normalized words) is reported; generic phrasing runs about 15
ROW_KINDS = {"bmin-self": "script", "bmin-self-gated": "script", "self-replay": "replay"}  # a row without family_id, by its source (DOSE3's file: bmin-self-gated)
SCRIPT_ID = re.compile(r"bmin/(?P<family>[^/]+)/(?P<seed>\d+)#(?P<subseed>\d+)")
DECLARATIONS = "\nNested tools:"  # what follows is the app's tool declarations, the same for every family of the app


def task_part(prompt: str) -> str:
    """A compile prompt without its tool declarations: the task, this run's input and the schemas."""
    return prompt.split(DECLARATIONS, 1)[0]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sft_rows(path: str | Path) -> list[dict[str, Any]]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").split("\n"):  # "\n" only: U+2028 sits raw in a row
        if not line.strip():
            continue
        r = json.loads(line)
        user = next(m["content"] for m in r["messages"] if m["role"] == "user")
        prov = r.get("provenance") or {}
        prov = json.loads(prov) if isinstance(prov, str) else prov  # the published rows carry it as a JSON string
        if "family_id" not in r:
            out.append(_unfamilied(path, r, user))
            continue
        seeds = [prov[k] for k in ("prompt_seed", "episode_prompt_seed") if prov.get(k) is not None]  # a teacher row's
        out.append({"set": "sft", "id": r["id"], "family_id": r["family_id"], "prompt_seeds": seeds, "text": user})  # episode too
    return out


def _unfamilied(path: str | Path, r: Mapping[str, Any], user: str) -> dict[str, Any]:
    """A row with no ``family_id``, read by its ``source``: a script row's family and seed come from its id; a replay
    row has neither."""
    kind = ROW_KINDS.get(r.get("source"))
    if kind is None:
        raise ValueError(f"{path}: row {r.get('id')!r} has no family_id and source {r.get('source')!r} is not one of {sorted(ROW_KINDS)}")
    if kind == "replay":
        return {"set": "sft", "id": r["id"], "kind": kind, "family_id": None, "prompt_seeds": [], "text": user}
    m = SCRIPT_ID.fullmatch(r["id"])
    if m is None:
        raise ValueError(f"{path}: script row id {r['id']!r} is not bmin/<family>/<prompt seed>#<subseed>")
    return {"set": "sft", "id": r["id"], "kind": kind, "family_id": m["family"], "prompt_seeds": [int(m["seed"])],
            "text": user}  # fmt: skip


def _family(r: Mapping[str, Any]) -> str:
    """The row's side of a pair label: its family, or ``(replay)`` for a row that has none."""
    return r["family_id"] if r["family_id"] is not None else f"({r.get('kind', 'no family')})"


def grpo_rows(path: str | Path) -> list[dict[str, Any]]:
    """A ``save_to_disk`` DatasetDict (needs ``datasets``) or a jsonl of rows with ``prompt``."""
    path = Path(path)
    if path.is_dir():
        from datasets import load_from_disk

        splits = {name: list(ds) for name, ds in load_from_disk(str(path)).items()}
    else:
        splits = {"train": [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]}
    return [{"set": f"grpo:{name}", "id": r["id"], "family_id": r["family_id"], "prompt_seeds": [r["prompt_seed"]],
             "text": r["prompt"]} for name, rows in splits.items() for r in rows]  # fmt: skip


def relation(row_family: str, eval_family: str, split_of: Mapping[str, str]) -> str:
    return "same family" if row_family == eval_family else f"other {LABEL.get(split_of.get(eval_family), '?')} family"


def overlap(train: Iterable[Mapping[str, Any]], evals: list[Mapping[str, Any]], split_of: Mapping[str, str], *,
            examples: int = 5) -> dict[str, Any]:  # fmt: skip
    """The four measures for every training row against ``evals`` (items with ``id``, ``eval``, ``family_id``,
    ``prompt_seed`` and ``text``), grouped by relation."""
    by_sha = defaultdict(list)
    by_seed = defaultdict(list)
    shingles: list[set] = []
    owners = defaultdict(list)
    grams13: dict[tuple, set] = defaultdict(set)  # every family holding the 13-gram, not just the first
    task13: dict[tuple, set] = defaultdict(set)  # the same, over the task part only
    for i, e in enumerate(evals):
        by_sha[_sha(e["text"])].append(e["id"])
        by_seed[(e["family_id"], str(e["prompt_seed"]))].append(e["id"])
        s = ngrams(normalize(e["text"]), 5)
        shingles.append(s)
        for g in s:
            owners[g].append(i)
        for g in ngrams(normalize(e["text"]), 13):
            grams13[g].add(e["family_id"])
        for g in ngrams(normalize(task_part(e["text"])), 13):
            task13[g].add(e["family_id"])

    exact, seed = [], []
    near = {t: defaultdict(lambda: {"rows": 0, "max": 0.0, "pairs": defaultdict(int)}) for t in THRESHOLDS}
    ngram = defaultdict(lambda: {"rows": 0, "pairs": defaultdict(int)})
    runs = defaultdict(lambda: {t: 0 for t in RUN_WORDS} | {"max": 0, "pairs": {}})
    rows = 0
    kinds: dict[str, int] = defaultdict(int)
    for r in train:
        rows += 1
        if "kind" in r:
            kinds[r["kind"]] += 1
        if hit := by_sha.get(_sha(r["text"])):
            exact.append({"row": r["id"], "set": r["set"], "eval": hit})
        if hit := [i for s in r.get("prompt_seeds", ()) for i in by_seed.get((r["family_id"], str(s)), ())]:
            seed.append({"row": r["id"], "set": r["set"], "eval": hit})
        mine = ngrams(normalize(r["text"]), 5)
        inter = defaultdict(int)
        for g in mine:
            for i in owners.get(g, ()):
                inter[i] += 1
        best: dict[str, tuple[float, str]] = {}
        for i, n in inter.items():
            j = n / (len(mine) + len(shingles[i]) - n)
            fam = evals[i]["family_id"]
            if j > best.get(fam, (0.0, ""))[0]:
                best[fam] = (j, evals[i]["id"])
        for t in THRESHOLDS:
            seen = set()
            for fam, (j, _) in best.items():
                if j >= t:
                    rel = relation(r["family_id"], fam, split_of)
                    cell = near[t][rel]
                    cell["max"] = max(cell["max"], round(j, 3))
                    cell["pairs"][f"{_family(r)} -> {fam}"] += 1
                    if rel not in seen:
                        cell["rows"] += 1
                        seen.add(rel)
        words = normalize(r["text"])
        seen = set()
        for fam in sorted(set().union(*(grams13.get(g, ()) for g in ngrams(words, 13)))):
            rel = relation(r["family_id"], fam, split_of)
            ngram[rel]["pairs"][f"{_family(r)} -> {fam}"] += 1
            if rel not in seen:
                ngram[rel]["rows"] += 1
                seen.add(rel)
        words = normalize(task_part(r["text"]))
        longest: dict[str, tuple[int, int]] = {}  # other family -> (words, start) of the row's longest shared run
        streak: dict[str, int] = {}
        for i in range(len(words) - 12):
            fams = task13.get(tuple(words[i : i + 13]), ())
            streak = {f: streak.get(f, 0) + 1 for f in fams if f != r["family_id"]}
            for f, n in streak.items():
                if n + 12 > longest.get(f, (0, 0))[0]:
                    longest[f] = (n + 12, i - n + 1)
        best_rel: dict[str, int] = {}
        for fam, (n, start) in longest.items():
            rel = relation(r["family_id"], fam, split_of)
            best_rel[rel] = max(best_rel.get(rel, 0), n)
            pair = f"{_family(r)} -> {fam}"
            cell = runs[rel]
            if n > cell["pairs"].get(pair, {}).get("words", 0):
                cell["pairs"][pair] = {"words": n, "row": r["id"], "text": " ".join(words[start : start + min(n, 40)])}
        for rel, n in best_rel.items():
            runs[rel]["max"] = max(runs[rel]["max"], n)
            for t in RUN_WORDS:
                runs[rel][t] += n >= t

    def top(pairs):
        return dict(sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))[:examples])

    return {
        "rows": rows, **({"row_kinds": dict(sorted(kinds.items()))} if kinds else {}), "eval_items": len(evals),
        "exact": exact, "seed": seed,
        "near_duplicate": {str(t): {rel: {"rows": c["rows"], "max": c["max"], "top_pairs": top(c["pairs"])}
                                    for rel, c in sorted(cells.items())} for t, cells in near.items()},
        "ngram13": {rel: {"rows": c["rows"], "top_pairs": top(c["pairs"])} for rel, c in sorted(ngram.items())},
        "longest_run": {rel: {"max_words": c["max"], **{f"rows>={t}": c[t] for t in RUN_WORDS},
                              "top_pairs": dict(sorted(c["pairs"].items(), key=lambda kv: (-kv[1]["words"], kv[0]))[:examples])}
                        for rel, c in sorted(runs.items())},
    }  # fmt: skip


def scored(report: Mapping[str, Any], threshold: float = 0.5) -> dict[str, int]:
    """The findings a reader of a stock scan has to account for: exact matches (against any eval or fresh item: the
    grader scans fresh items too), shared (family, seed), and other-family dev or held-out overlap: near duplicates and
    rows sharing a contiguous run of at least ``RUN_WORDS[0]`` words. The raw 13-gram counts are in the report."""
    other = ("other dev family", "other held-out family")
    near = report["near_duplicate"][str(threshold)]
    return {"exact": len(report["exact"]), "seed": len(report["seed"]),
            **{f"near>={threshold} {rel}": near.get(rel, {}).get("rows", 0) for rel in other},
            **{f"run>={RUN_WORDS[0]} words {rel}": report["longest_run"].get(rel, {}).get(f"rows>={RUN_WORDS[0]}", 0) for rel in other}}  # fmt: skip


def eval_items(spec: Mapping[str, Any], worlds: Any, fresh_seed: int | None = None) -> list[dict[str, Any]]:
    """Every spec eval's items, rendered and checked against spec.json, plus fresh items from block ``fresh_seed``."""
    from halo_env import dataset
    from halo_env.codemode_mode import CodemodeCore
    from halo_env.eval_command import _evalspec
    from halo_env.eval_data import rendered

    es = _evalspec()
    out = []
    for name in spec["evals"]:
        rows, _ = rendered(spec, worlds, name, es)
        out += [{"id": f"{name}:{r['id']}", "eval": name, "family_id": r["family_id"], "prompt_seed": r["prompt_seed"],
                 "text": r["user_prompt"]} for r in rows]  # fmt: skip
    if fresh_seed is not None:
        meta = spec["evals"]["heldout"]["meta_fixed"]
        core = CodemodeCore(worlds=meta["worlds"], run_judge=es._refuse, run_node=es._refuse, k_unseen=meta["k_unseen"])
        rows, _ = dataset.eval_rows(worlds, list(SPLITS), 1, seed=fresh_seed, k_unseen=meta["k_unseen"], mode="compile",
                                    format=meta["format"])  # fmt: skip
        out += [{"id": f"fresh{fresh_seed}:{r['id']}", "eval": f"fresh{fresh_seed}", "family_id": r["family_id"],
                 "prompt_seed": r["prompt_seed"], "text": core.user_prompt(r)} for r in rows]  # fmt: skip
    return out


def bank_items(spec: Mapping[str, Any], worlds: Any) -> dict[str, list[dict[str, Any]]]:
    """Each item bank's items (spec.json ``banks``), rendered from its manifest and checked against spec.json."""
    from halo_env.eval_command import _evalspec
    from halo_env.eval_data import rendered

    es = _evalspec()
    out = {}
    for name in spec.get("banks") or {}:
        rows, _ = rendered(spec, worlds, name, es)
        out[name] = [{"id": f"{name}:{r['id']}", "eval": name, "family_id": r["family_id"], "prompt_seed": r["prompt_seed"],
                      "text": r["user_prompt"]} for r in rows]  # fmt: skip
    return out


def with_banks(report: dict[str, Any], train: list[Mapping[str, Any]], banks: Mapping[str, list[dict[str, Any]]],
               split_of: Mapping[str, str]) -> dict[str, Any]:  # fmt: skip
    """``report`` with ``banks.<name>``: the four measures and the scored findings against each bank's items alone."""
    report["banks"] = {}
    for name, items in banks.items():
        sub = overlap(train, items, split_of)
        report["banks"][name] = {**sub, "scored": scored(sub)}
    return report


def main(argv: list[str] | None = None) -> int:
    from halo_env import backends
    from halo_env.eval_command import load_spec
    from halo_env.eval_data import _ensure_codemode

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sft", required=True, help="the SFT rows (messages.jsonl)")
    p.add_argument("--grpo", help="the GRPO DatasetDict directory, or a jsonl of its rows")
    p.add_argument("--fresh_seed", type=int, help="also check fresh items from this eval seed block")
    p.add_argument("--out", help="write the full report here (JSON)")
    a = p.parse_args(argv)
    _ensure_codemode()
    worlds = backends.load_worlds("halo_worlds")
    split_of = {f.id: s for s in SPLITS for f in worlds.families(s)}
    train = sft_rows(a.sft) + (grpo_rows(a.grpo) if a.grpo else [])
    report = {"sft": Path(a.sft).name, "grpo": Path(a.grpo).name if a.grpo else None, "fresh_seed": a.fresh_seed,
              **overlap(train, eval_items(load_spec(), worlds, a.fresh_seed), split_of)}  # fmt: skip
    report["scored"] = scored(report)
    with_banks(report, train, bank_items(load_spec(), worlds), split_of)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"rows": report["rows"], "eval_items": report["eval_items"], "scored": report["scored"]}))
    for name, b in report["banks"].items():
        print(json.dumps({"bank": name, "eval_items": b["eval_items"], "scored": b["scored"]}))
    for t in THRESHOLDS:
        for rel, c in report["near_duplicate"][str(t)].items():
            print(f"near duplicate >= {t}, {rel}: {c['rows']} rows (max {c['max']})")
    for rel, c in report["ngram13"].items():
        print(f"13-gram, {rel}: {c['rows']} rows")
    for rel, c in report["longest_run"].items():
        print(f"longest shared run, {rel}: max {c['max_words']} words; " + ", ".join(f"{c[f'rows>={t}']} rows >= {t}" for t in RUN_WORDS))
        if rel != "same family":
            for pair, p in c["top_pairs"].items():
                print(f"  {pair}: {p['words']} words ({p['row']}): {p['text'][:150]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
