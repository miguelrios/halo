"""Training worlds must not contain text that a classify node judges in a dev or held-out item.

A judged text is the `text` of an item label: what the script hands to `classify`. This check takes every dev and
held-out family with questions, samples eval items, and cuts each judged text into fragments: its sentences of three
words or more, and every run of eight words inside a sentence. It then walks every string of each training world
(inputs, request, tables) and reports any fragment both sides share. The runs are there because generators glue
parts together ("<description><tail>", "anything outside <categories> can be returned..."): two texts built from
the same part rarely agree on a whole sentence, but they do agree on a run. Case, punctuation and digits are
removed and typos switched off, so a changed amount or id, or the 30% typo pass, cannot hide a shared fragment.
The greeting, sign-off and filler that `textgen.message` puts around the meaningful sentence are not judged content
and are left out. That includes the filler lines a family passes to it (`filler=`, `extra=`), which are recorded
while the eval items are sampled. Eight words, because independently written texts do share shorter stock runs
("let me know if you need", "before the end of the month").

World counts are lower bounds: a training text built from a judged part shorter than eight words is found only when
the sampled eval items happen to carry the same whole sentence. The pass/fail answer per field does not depend on that.

    python tools/judged_text_check.py --manifest <grpo manifest.json>      # smoke and real_run training worlds
    python tools/judged_text_check.py --worlds pairs.json                   # [[family_id, seed], ...]
    python tools/judged_text_check.py --rows messages.jsonl                 # rendered rows and their worlds

The sources can be combined and repeated. The printed JSON is the gate record: `check`, `ok`, `cases`, `sources`.
A manifest, or a rows file with a `manifest.json` beside it, that records another worlds fingerprint than the
generators the check runs on is stale and fails: its worlds are not the ones checked here.

Exit status 1 when a training world shares a judged fragment. `--known` accepts the cases in KNOWN_OPEN and fails
only on a new one.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import contextlib
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import halo_worlds  # noqa: E402
from halo_worlds import textgen  # noqa: E402

EVAL_SPLITS = ("dev", "heldout_family")
EVAL_SEEDS = range(1_000_000, 1_000_600)
MIN_WORDS = 3  # a shared sentence this long counts
RUN_WORDS = 8  # so does a shared run of this many words inside longer sentences
RUN_REAL_WORDS = 5  # of which at least this many are not masked numbers
# The bank is built to a stricter rule than the gate reads: a model-written text is refused when it shares a
# sentence or a six-word run with a judged text, family filler included. See `bank_shared`.
BANK_RUN_WORDS = 6
BANK_RUN_REAL_WORDS = 4

# (training-world field, eval family/question) pairs that are known and not yet fixed. Empty since the train-only
# pools (2026-12-02): expense descriptions and the orders policy text of training items come from the 1017 bank.
# An entry here needs the lead's say-so; the test fails if a listed pair stops occurring.
KNOWN_OPEN: tuple[tuple[str, str], ...] = ()

_GREETINGS = sorted((g.lower() for g in textgen._GREET if g), key=len, reverse=True)


def _norm(text: str) -> str:
    text = re.sub(r"(?<=[a-z])['\u2019](?=[a-z])", "", text.lower())  # "won't" is one word
    return re.sub(r"\d+", "0", re.sub(r"[^a-z0-9]+", " ", text)).strip()


def sentences(text: str, skip=frozenset()) -> list[str]:
    """The normalized sentences of a text, without the greeting, sign-off and general filler of `textgen.message`."""
    text = text.strip()
    for greeting in _GREETINGS:
        if text.lower().startswith(greeting):
            text = text[len(greeting):]
            break
    out = []
    for part in re.split(r"(?<=[.!?;:])\s+|\n+", text):
        sentence = _norm(part)
        if not sentence or sentence in _CLUTTER or sentence in skip:
            continue
        if any(sentence == sign or (sentence.startswith(sign + " ") and len(sentence.split()) == len(sign.split()) + 1) for sign in _SIGNS):
            continue  # "Thanks", "Thanks, Ana"
        out.append(sentence)
    return out


def fragments(text: str, skip=frozenset(), run_words: int | None = None, run_real_words: int | None = None) -> set[str]:
    """What two texts can share: whole sentences of MIN_WORDS or more, and RUN_WORDS-word runs inside a sentence."""
    run_words = RUN_WORDS if run_words is None else run_words
    run_real_words = RUN_REAL_WORDS if run_real_words is None else run_real_words
    out: set[str] = set()
    for sentence in sentences(text, skip):
        words = sentence.split()
        if len(words) >= MIN_WORDS:
            out.add(sentence)
        for start in range(len(words) - run_words + 1):
            run = words[start:start + run_words]
            if sum(word != "0" for word in run) >= run_real_words:
                out.add(" ".join(run))
    return out


_SIGNS = sorted({_norm(s) for s in textgen._SIGN if s}, key=len, reverse=True)
_CLUTTER = {_norm(part) for name in ("_GREET", "_SIGN", "_FILLER") for text in getattr(textgen, name) for part in re.split(r"(?<=[.!?;:])\s+", text)} - {""}


@contextlib.contextmanager
def no_typos():
    """Sample with the typo pass returning its input. It still draws from the rng, so everything else is unchanged."""
    real = textgen._typo

    def passthrough(rng, text):
        real(rng, text)
        return text

    textgen._typo = passthrough
    try:
        yield
    finally:
        textgen._typo = real


@contextlib.contextmanager
def recorded_filler():
    """Collect the `filler` and `extra` lines every `textgen.message` call is given, as normalized sentences."""
    lines: set[str] = set()
    real = textgen.message

    def message(rng, core, name=None, extra=(), filler=textgen._FILLER):
        for line in (*extra, *filler):
            lines.update(_norm(part) for part in re.split(r"(?<=[.!?;:])\s+", line))
        return real(rng, core, name, extra, filler)

    holders = [m for name, m in list(sys.modules.items()) if name.startswith("halo_worlds") and getattr(m, "message", None) is real]
    for module in holders:
        module.message = message
    try:
        yield lines
    finally:
        for module in holders:
            module.message = real


def judged_fragments(seeds=EVAL_SEEDS, splits=EVAL_SPLITS, run_words: int | None = None, run_real_words: int | None = None,
                     family_filler: bool = True) -> dict[str, set[str]]:
    """fragment -> the `family/question` ids of dev and held-out items whose judged text contains it.
    `family_filler=False` keeps the filler lines a family passes to `textgen.message` as fragments."""
    texts: list[tuple[str, str]] = []
    with no_typos(), recorded_filler() as filler:
        for family in halo_worlds.families():
            if family.split not in splits or not family.questions:
                continue
            keys = {spec["question"]: key for key, spec in family.questions.items()}
            for seed in seeds:
                for label in family.sample(seed).labels:
                    texts.append((label["text"], f"{family.id}/{keys.get(label['question'], '?')}"))
    found: dict[str, set[str]] = collections.defaultdict(set)
    for text, where in texts:
        for fragment in fragments(text, filler if family_filler else frozenset(), run_words, run_real_words):
            found[fragment].add(where)
    return dict(found)


def judged_for_bank() -> dict[str, set[str]]:
    """The judged fragments a bank text is held against: sentences and six-word runs, family filler included."""
    return judged_fragments(run_words=BANK_RUN_WORDS, run_real_words=BANK_RUN_REAL_WORDS, family_filler=False)


def bank_shared(text: str, spec: dict, judged: dict[str, set[str]]) -> list[str]:
    """The fragments a bank text shares with judged text under the bank rule; a kept text shares none.
    A template is read with its spec's example slot values filled in, as the blind reader saw it."""
    shown = text.format(**spec["slots"]) if spec.get("slots") else text
    return sorted(fragments(shown, run_words=BANK_RUN_WORDS, run_real_words=BANK_RUN_REAL_WORDS) & judged.keys())


def strings(value, path: str = ""):
    """Every string in a JSON value, with its field path (list indexes left out)."""
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from strings(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for item in value:
            yield from strings(item, path)


def world_strings(family_id: str, seed: int):
    """The strings a training world shows: everything in the item except tool declarations and recorded returns."""
    with no_typos():
        row = halo_worlds.get(family_id).sample(seed).to_json()
    for key in ("tools", "tool_returns", "labels"):
        row.pop(key, None)
    yield from strings(row)


def shared(worlds, judged: dict[str, set[str]], strings_of=world_strings) -> list[dict]:
    """One finding per (training field, eval family/question): the worlds and the fragments they share."""
    cells: dict[tuple[str, str], dict] = {}
    for family_id, seed in worlds:
        for path, text in strings_of(family_id, seed):
            for fragment in fragments(text) & judged.keys():
                for where in judged[fragment]:
                    cell = cells.setdefault((path, where), {"worlds": set(), "families": set(), "shared": set()})
                    cell["worlds"].add((family_id, seed))
                    cell["families"].add(family_id)
                    cell["shared"].add(fragment)
    return [
        {"train_field": path, "judged_in": where, "worlds": len(cell["worlds"]),
         "train_families": sorted(cell["families"]), "shared": sorted(cell["shared"])}
        for (path, where), cell in sorted(cells.items(), key=lambda kv: (-len(kv[1]["worlds"]), kv[0]))
    ]


def new_findings(findings: list[dict], known=None) -> list[dict]:
    known = set(KNOWN_OPEN if known is None else known)
    return [f for f in findings if (f["train_field"], f["judged_in"]) not in known]


def manifest_worlds(path: str) -> list[tuple[str, int]]:
    """(family, seed) for every training world of a GRPO manifest, smoke set and real run: each training row's
    prompt seed and its unseen seeds. The `test` rows are evaluation items and are not training worlds."""
    manifest = json.loads(pathlib.Path(path).read_text())
    rows = [r for block in (manifest, manifest.get("real_run") or {}) for r in (block.get("row_index") or {}).get("train", [])]
    if not rows:
        raise SystemExit(f"{path}: no row_index.train")
    return sorted({(r["family_id"], seed) for r in rows for seed in (r["prompt_seed"], *r["unseen_seeds"])})


def worlds_fingerprint(root: pathlib.Path | None = None) -> str:
    """The fingerprint artifacts record for the worlds they were built from: sha256 over the sorted relative paths
    and bytes of every `.py`, `.json` and `.jsonl` file of the `halo_worlds` package, bank texts included, first 16
    hex digits. The same value as
    `halo_env.sft_build.worlds_fingerprint(halo_worlds)`; a test holds the two together."""
    root = root or pathlib.Path(halo_worlds.__file__).resolve().parent
    digest = hashlib.sha256()
    for file in sorted(x for x in root.rglob("*") if x.suffix in (".py", ".json", ".jsonl") and "__pycache__" not in x.parts):
        digest.update(f"{root.name}/{file.relative_to(root)}".encode() + b"\0")
        digest.update(file.read_bytes() + b"\0")
    return digest.hexdigest()[:16]


def recorded_fingerprints(path: str, kind: str) -> list[str]:
    """The worlds fingerprints an artifact says it was built from: a GRPO manifest's own fields, or the
    `manifest.json` beside a rows file. Empty when it records none."""
    file = pathlib.Path(path) if kind == "manifest" else pathlib.Path(path).with_name("manifest.json")
    if not file.exists():
        return []
    manifest = json.loads(file.read_text())
    return sorted({block["worlds_fingerprint"] for block in (manifest, manifest.get("real_run") or {}) if block.get("worlds_fingerprint")})


def read_rows(path: str) -> list[dict]:
    rows = [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"{path}: no rows")
    return rows


def row_strings(row: dict):
    """The rendered text of a training row: every message's content, by role, and the text of its tool calls."""
    for message in row["messages"]:
        role = message.get("role", "?")
        if isinstance(message.get("content"), str):
            yield f"messages.{role}", message["content"]
        else:
            yield from strings(message.get("content"), f"messages.{role}")
        yield from strings(message.get("tool_calls"), f"messages.{role}.tool_calls")


def rows_shared(rows: list[dict], judged: dict[str, set[str]]) -> list[dict]:
    """`shared` over rendered rows. A row's typos are baked in, so a count here is a lower bound as well."""
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise SystemExit("rows: an id occurs twice")
    return shared([(row.get("family_id", "?"), row["id"]) for row in rows], judged, strings_of=lambda family, row_id: row_strings(by_id[row_id]))


def rows_worlds(rows: list[dict]) -> list[tuple[str, int]]:
    """The worlds a row's provenance names: its prompt seed, and the prompt seed and run seeds of its verify record."""
    out = set()
    for row in rows:
        provenance = row.get("provenance") or {}
        provenance = json.loads(provenance) if isinstance(provenance, str) else provenance
        verify = provenance.get("verify") or {}
        seeds = [provenance.get("prompt_seed"), provenance.get("seed"), verify.get("prompt_seed"), *(run.get("seed") for run in verify.get("runs") or [])]
        out |= {(row["family_id"], seed) for seed in seeds if isinstance(seed, int)}
    return sorted(out)


def run_check(manifests=(), worlds_files=(), rows_files=(), known=False, examples=3) -> dict:
    """Every source checked against one judged index. The result is the gate record:
    `{"check": "judged_text", "ok": bool, "cases": int, "worlds_fingerprint": str, "sources": [{source, kind, units,
    cases, findings, recorded_worlds_fingerprint, stale}]}`. `cases` counts (field, eval family/question) pairs that
    fail, plus one for a stale source; `ok` is `cases == 0`.

    Worlds are generated here, from the generators as they are now. So a verdict on a manifest or a rows file says
    something about that artifact only if it was built from these generators: a source that records another worlds
    fingerprint is `stale` and fails, whatever its findings."""
    judged = judged_fragments()
    current = worlds_fingerprint()
    sources = []

    def built_from(path: str, kind: str) -> dict:
        recorded = recorded_fingerprints(path, kind)
        return {"recorded_worlds_fingerprint": recorded, "stale": bool(recorded) and recorded != [current]}

    for path in manifests:
        worlds = manifest_worlds(path)
        sources.append({"source": path, "kind": "worlds", "units": len(worlds), "findings": shared(worlds, judged), **built_from(path, "manifest")})
    for path in worlds_files:
        worlds = sorted({(family, seed) for family, seed in json.loads(pathlib.Path(path).read_text())})
        sources.append({"source": path, "kind": "worlds", "units": len(worlds), "findings": shared(worlds, judged)})
    for path in rows_files:
        rows = read_rows(path)
        sources.append({"source": path, "kind": "rows", "units": len(rows), "findings": rows_shared(rows, judged), **built_from(path, "rows")})
        worlds = rows_worlds(rows)
        if worlds:
            sources.append({"source": path, "kind": "row_worlds", "units": len(worlds), "findings": shared(worlds, judged)})
    cases = 0
    for source in sources:
        failing = new_findings(source["findings"]) if known else source["findings"]
        source["cases"] = len(failing) + bool(source.get("stale"))
        cases += source["cases"]
        for f in source["findings"]:
            f["known_open"] = (f["train_field"], f["judged_in"]) in set(KNOWN_OPEN)
            f["shared_count"], f["shared"] = len(f["shared"]), f["shared"][:examples]
    return {"check": "judged_text", "ok": cases == 0, "cases": cases, "worlds_fingerprint": current, "judged_fragments": len(judged), "sources": sources}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", action="append", default=[], help="GRPO manifest: row_index.train and real_run.row_index.train")
    parser.add_argument("--worlds", action="append", default=[], help="JSON file: [[family_id, seed], ...]")
    parser.add_argument("--rows", action="append", default=[], help="training rows (messages.jsonl): rendered messages, plus the worlds their provenance names")
    parser.add_argument("--known", action="store_true", help="fail only on cases outside KNOWN_OPEN")
    parser.add_argument("--examples", type=int, default=3)
    parser.add_argument("--out", help="also write the result JSON here")
    args = parser.parse_args(argv)
    if not (args.manifest or args.worlds or args.rows):
        parser.error("give at least one of --manifest, --worlds, --rows")
    result = run_check(args.manifest, args.worlds, args.rows, known=args.known, examples=args.examples)
    text = json.dumps(result, indent=1)
    if args.out:
        pathlib.Path(args.out).write_text(text + "\n")
    print(text)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
