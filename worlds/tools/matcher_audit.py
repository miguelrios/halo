"""What the judged-text matcher stopped flagging when it went from six-word runs to eight-word runs.

The check (`judged_text_check.py`) first matched whole sentences and six-word runs (commit aa35fc6). It now matches
whole sentences and eight-word runs, and leaves out the filler lines a family passes to `textgen.message`
(commit 973ca14). This audit runs both matchers over the same training sources and writes down:

- `dropped`: every (training field, eval family/question) pair the six-word matcher flags and the current one
  does not, with each shared fragment, the training sentence and the judged sentence it sits in, and the longest
  word run those two sentences share.
- `kept`: the pairs both matchers flag, with unit counts under each.
- `chance`: how often two texts that are known to be unrelated share a fragment under each matcher. Two controls:
  1017 bank texts of two different apps, and a 1017 bank text against the judged text of an eval family of another
  app. Neither pair can share judged content, so a shared fragment there is stock phrasing.

    python tools/matcher_audit.py --manifest <grpo manifest.json> --rows <messages.jsonl> --bank --out audit.json

Sources are the check's own: `--manifest`, `--worlds`, `--rows`, plus `--bank` for every 1017 bank text.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import judged_text_check as check  # noqa: E402

halo_worlds = check.halo_worlds

SIX = {"name": "six-word runs (aa35fc6)", "run_words": 6, "run_real_words": 4, "family_filler": False}
EIGHT = {"name": "eight-word runs, family filler left out (current)", "run_words": check.RUN_WORDS,
         "run_real_words": check.RUN_REAL_WORDS, "family_filler": True}


@contextlib.contextmanager
def matcher(spec: dict):
    saved = check.RUN_WORDS, check.RUN_REAL_WORDS
    check.RUN_WORDS, check.RUN_REAL_WORDS = spec["run_words"], spec["run_real_words"]
    try:
        yield
    finally:
        check.RUN_WORDS, check.RUN_REAL_WORDS = saved


def judged_texts(seeds=check.EVAL_SEEDS):
    """([(judged text, family/question)], family filler lines): what `check.judged_fragments` reads, kept as text."""
    texts = set()
    with check.no_typos(), check.recorded_filler() as filler:
        for family in halo_worlds.families():
            if family.split not in check.EVAL_SPLITS or not family.questions:
                continue
            keys = {spec["question"]: key for key, spec in family.questions.items()}
            for seed in seeds:
                for label in family.sample(seed).labels:
                    texts.add((label["text"], f"{family.id}/{keys.get(label['question'], '?')}"))
    return sorted(texts), frozenset(filler)


def bank_texts() -> list[tuple[str, str, str]]:
    """(app, question, text) for every row of the 1017 bank."""
    from halo_worlds import bank

    out = []
    for file in sorted(bank.ROOT.glob(f"*/{bank.FILE}")):
        for line in file.read_text().splitlines():
            row = json.loads(line)
            out.append((file.parent.name, row["question"], row["text"]))
    return out


def sentence_with(text: str, fragment: str) -> str:
    """The sentence of `text` that holds `fragment`, as written."""
    for part in re.split(r"(?<=[.!?;:])\s+|\n+", text):
        if fragment in check._norm(part):
            return part.strip()
    return text.strip()


def longest_shared_run(a: str, b: str) -> int:
    """Words in the longest word run two sentences share after normalizing."""
    x, y = check._norm(a).split(), check._norm(b).split()
    best, row = 0, [0] * (len(y) + 1)
    for i in range(1, len(x) + 1):
        new = [0] * (len(y) + 1)
        for j in range(1, len(y) + 1):
            if x[i - 1] == y[j - 1]:
                new[j] = row[j - 1] + 1
                best = max(best, new[j])
        row = new
    return best


def slot_words() -> frozenset:
    """Words that are values a generator fills in, not wording: department and product names, and the masked number."""
    from halo_worlds import textgen

    names = [*textgen.CATALOG, *(item for items in textgen.CATALOG.values() for item in items)]
    return frozenset(word for name in names for word in check._norm(name).split()) | {"0", "and"}


def source_units(manifests, worlds_files, rows_files, bank):
    """[(source, kind, [(unit id, field, text)])] for every source, generated once and read by both matchers."""
    out = []

    def worlds_units(worlds):
        return [(f"{family}@{seed}", path, text) for family, seed in worlds for path, text in check.world_strings(family, seed)]

    for path in manifests:
        out.append((path, "worlds", worlds_units(check.manifest_worlds(path))))
    for path in worlds_files:
        out.append((path, "worlds", worlds_units(sorted({(f, s) for f, s in json.loads(pathlib.Path(path).read_text())}))))
    for path in rows_files:
        rows = check.read_rows(path)
        out.append((path, "rows", [(row["id"], field, text) for row in rows for field, text in check.row_strings(row)]))
        worlds = check.rows_worlds(rows)
        if worlds:
            out.append((path, "row_worlds", worlds_units(worlds)))
    if bank:
        out.append(("halo_worlds/banks", "bank_texts", [(f"{question}#{n}", f"bank.{question}", text) for n, (_, question, text) in enumerate(bank_texts())]))
    return out


def cells(units, judged, filler, spec) -> dict:
    """(field, eval family/question) -> {units: {unit: fragments}, fragments: {fragment: (training text, judged text)}}
    under a matcher."""
    with matcher(spec):
        index: dict[str, dict[str, str]] = collections.defaultdict(dict)
        for text, where in judged:
            for fragment in check.fragments(text, skip=filler if spec["family_filler"] else frozenset()):
                index[fragment].setdefault(where, text)
        found: dict[tuple[str, str], dict] = {}
        cache: dict[str, set[str]] = {}
        for unit, field, text in units:
            if text not in cache:
                cache[text] = check.fragments(text) & index.keys()
            for fragment in cache[text]:
                for where, judged_text in index[fragment].items():
                    cell = found.setdefault((field, where), {"units": collections.defaultdict(set), "fragments": {}})
                    cell["units"][unit].add(fragment)
                    cell["fragments"].setdefault(fragment, (text, judged_text))
    return found


def compare(units, judged, filler) -> dict:
    six, eight = cells(units, judged, filler, SIX), cells(units, judged, filler, EIGHT)
    slots = slot_words()

    def matches(cell, of_units) -> list[dict]:
        """One entry per fragment the given units share, with the sentence on each side."""
        count = collections.Counter(fragment for unit in of_units for fragment in cell["units"][unit])
        out = []
        for fragment, n in sorted(count.items()):
            train_text, judged_text = cell["fragments"][fragment]
            train, held = sentence_with(train_text, fragment), sentence_with(judged_text, fragment)
            out.append({"shared": fragment, "units": n, "train_sentence": train, "judged_sentence": held,
                        "whole_sentence": fragment == check._norm(train) == check._norm(held),
                        "family_filler": check._norm(held) in filler,
                        "longest_shared_run": longest_shared_run(train, held),
                        "shared_words_not_slot_values": sum(word not in slots for word in fragment.split())})
        return out

    dropped, kept = [], []
    for (field, where), cell in sorted(six.items()):
        if (field, where) not in eight:
            dropped.append({"train_field": field, "judged_in": where, "units_at_six": len(cell["units"]), "matches": matches(cell, cell["units"])})
            continue
        lost = sorted(cell["units"].keys() - eight[field, where]["units"].keys())
        kept.append({"train_field": field, "judged_in": where, "units_at_six": len(cell["units"]),
                     "units_at_eight": len(eight[field, where]["units"]), "units_only_at_six": len(lost), "matches_only_at_six": matches(cell, lost)})
    only_eight = [{"train_field": field, "judged_in": where} for field, where in sorted(eight.keys() - six.keys())]
    return {"flagged_at_six": len(six), "flagged_at_eight": len(eight), "dropped": dropped, "kept": kept, "only_at_eight": only_eight}


def chance(judged, filler, examples=5) -> dict:
    """Pairs of unrelated texts that share a fragment, under each matcher."""
    bank = bank_texts()
    apps = sorted({app for app, _, _ in bank})
    eval_by_app: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for text, where in judged:
        eval_by_app[where.split(".")[0]].append((text, where))
    out = {"bank_texts": len(bank), "apps": apps, "judged_texts": len(judged), "matchers": []}
    for spec in (SIX, EIGHT):
        with matcher(spec):
            skip = filler if spec["family_filler"] else frozenset()
            of_bank = [check.fragments(text) for _, _, text in bank]
            of_eval = {text: check.fragments(text, skip=skip) for text, _ in judged}
        holders: dict[str, set[int]] = collections.defaultdict(set)
        for n, found in enumerate(of_bank):
            for fragment in found:
                holders[fragment].add(n)
        # control 1: two bank texts of different apps
        pairs, hit, shown = 0, set(), []
        count = collections.Counter(app for app, _, _ in bank)
        pairs = (len(bank) ** 2 - sum(c * c for c in count.values())) // 2
        for fragment, texts in sorted(holders.items()):
            ordered = sorted(texts)
            for i, a in enumerate(ordered):
                for b in ordered[i + 1:]:
                    if bank[a][0] != bank[b][0]:
                        if (a, b) not in hit and len(shown) < examples:
                            shown.append({"shared": fragment, "a": [bank[a][1], sentence_with(bank[a][2], fragment)], "b": [bank[b][1], sentence_with(bank[b][2], fragment)]})
                        hit.add((a, b))
        in_a_pair = {n for pair in hit for n in pair}
        control_1 = {"pairs": pairs, "pairs_sharing": len(hit), "rate": len(hit) / pairs,
                     "texts_in_a_sharing_pair": len(in_a_pair), "text_rate": len(in_a_pair) / len(bank), "examples": shown}
        # control 2: a bank text against the judged texts of eval families of other apps
        pairs2, hit2, shown2, texts2 = 0, 0, [], set()
        for app, items in sorted(eval_by_app.items()):
            index: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
            for text, where in items:
                for fragment in of_eval[text]:
                    index[fragment].append((text, where))
            others = [n for n in range(len(bank)) if bank[n][0] != app]
            pairs2 += len(others) * len(items)
            for n in others:
                partners = {}
                for fragment in of_bank[n] & index.keys():
                    for text, where in index[fragment]:
                        partners.setdefault(text, (fragment, where))
                if partners:
                    texts2.add(n)
                    hit2 += len(partners)
                    if len(shown2) < examples:
                        text, (fragment, where) = sorted(partners.items())[0]
                        shown2.append({"shared": fragment, "bank": [bank[n][1], sentence_with(bank[n][2], fragment)], "judged": [where, sentence_with(text, fragment)]})
        control_2 = {"pairs": pairs2, "pairs_sharing": hit2, "rate": hit2 / pairs2 if pairs2 else None,
                     "bank_texts_sharing": len(texts2), "text_rate": len(texts2) / len(bank), "examples": shown2}
        out["matchers"].append({"matcher": spec["name"], "bank_text_vs_bank_text_of_another_app": control_1,
                                "bank_text_vs_judged_text_of_another_app": control_2})
    return out


def run(manifests=(), worlds_files=(), rows_files=(), bank=False, with_chance=True) -> dict:
    judged, filler = judged_texts()
    result = {"audit": "judged_text matcher, six-word runs against eight-word runs", "matchers": [SIX, EIGHT],
              "worlds_fingerprint": check.worlds_fingerprint(), "judged_texts": len(judged), "family_filler_lines": len(filler), "sources": []}
    for source, kind, units in source_units(manifests, worlds_files, rows_files, bank):
        entry = {"source": source, "kind": kind, "units": len({unit for unit, _, _ in units})}
        if kind in ("rows", "worlds") and pathlib.Path(source).is_file():
            entry["sha256"] = hashlib.sha256(pathlib.Path(source).read_bytes()).hexdigest()
        result["sources"].append({**entry, **compare(units, judged, filler)})
    if with_chance:
        result["chance"] = chance(judged, filler)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", action="append", default=[])
    parser.add_argument("--worlds", action="append", default=[])
    parser.add_argument("--rows", action="append", default=[])
    parser.add_argument("--bank", action="store_true", help="every 1017 bank text, as a training source")
    parser.add_argument("--no-chance", action="store_true", help="leave out the chance-rate controls")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    result = run(args.manifest, args.worlds, args.rows, args.bank, with_chance=not args.no_chance)
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    for source in result["sources"]:
        print(f"{source['kind']:10} {source['units']:6} units  six {source['flagged_at_six']}  eight {source['flagged_at_eight']}  dropped {len(source['dropped'])}  {source['source']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
