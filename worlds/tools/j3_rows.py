"""Rung-3 judge rows: the choice rows (a subset of the built judge rows) and the yes / no / unclear specs.

    PYTHONPATH=worlds:halo_env:bridge python worlds/tools/j3_rows.py choice [--check]

`choice` takes the built judge-label rows (`worlds/judge_rows/judge-labels.jsonl`, sha256 asserted), drops the rows
whose script a teacher wrote, and keeps 1,000 of the composed rows byte for byte: no row is rendered again. The
quotas below are fixed before the pick. Labels are the generators' own (`instance.labels`, read by the verifier's
oracle when the rows were built); nothing here calls a model.

Nothing is written under `worlds/halo_worlds`, so the worlds fingerprint does not move.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE.parents[1]
for sub in ("worlds", "halo_env", "bridge"):
    if str(WORK / sub) not in sys.path:
        sys.path.insert(0, str(WORK / sub))
sys.path.insert(0, str(HERE))

import halo_worlds  # noqa: E402
import judged_text_check as matcher  # noqa: E402

SOURCE = "worlds/judge_rows/judge-labels.jsonl"
SOURCE_SHA256 = "e353aadf8fdc62b1a60f50278aa8aed6e03fbf995b77a6151d4ba9917f39eb71"
V3_MANIFEST = "results/v3bank/manifest.json"
OUT = WORK / "results" / "j3rows"
UNCLEAR = "unclear"
LETTERS = "ABCD"

# Fixed before the pick. Position = the letter the `unclear` option sits at; 250 rows at each letter overall.
CHOICE_QUOTAS = {
    "rows": 1000,
    "unclear": {"rows": 334, "position": {"A": 84, "B": 83, "C": 84, "D": 83}},
    "clear": {"rows": 666, "position": {"A": 166, "B": 167, "C": 166, "D": 167}, "answer_letter": {"each_within": [164, 169]}},
    "per_bank_question": "within one row of each other in each class; clear labels of a question within one row of each other where the source has the rows",
    "dropped": "every row whose provenance.script_source is not 'composed' (54 teacher-script rows of support.route_ticket and orders.complaint_triage)",
}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def file_sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_evenly(total: int, keys: list[str], cap: dict[str, int], salt: str) -> dict[str, int]:
    """`total` over `keys`, as evenly as the caps allow; a spare row goes to the key with the most left, then by hash."""
    out = {key: 0 for key in keys}
    for _ in range(total):
        open_keys = [key for key in keys if out[key] < cap[key]]
        if not open_keys:
            raise SystemExit(f"{salt}: {total} rows wanted, {sum(cap.values())} available")
        low = min(out[key] for key in open_keys)
        key = min((key for key in open_keys if out[key] == low), key=lambda key: (-cap[key], sha(f"{salt}|{key}")))
        out[key] += 1
    return out


def pick_class(rows: list[dict], quota: dict, name: str) -> list[dict]:
    """Rows of one class (unclear or clear) to the quota: even over bank questions, even over a question's labels,
    and the exact count at each position of the unclear option."""
    by_question: dict[str, dict[str, list[dict]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in sorted(rows, key=lambda row: sha(row["id"])):
        by_question[row["_question"]][row["_option"]].append(row)
    questions = sorted(by_question)
    per_question = split_evenly(quota["rows"], questions, {q: sum(map(len, by_question[q].values())) for q in questions}, f"j3|{name}")
    picked: dict[tuple[str, str], list[dict]] = {}
    spare: dict[tuple[str, str], list[dict]] = {}
    for question in questions:
        labels = sorted(by_question[question])
        per_label = split_evenly(per_question[question], labels, {label: len(by_question[question][label]) for label in labels}, f"j3|{name}|{question}")
        for label in labels:
            cell = by_question[question][label]
            picked[question, label], spare[question, label] = cell[: per_label[label]], cell[per_label[label] :]
    want = {LETTERS.index(letter): n for letter, n in quota["position"].items()}

    def have() -> collections.Counter:
        return collections.Counter(row["_position"] for cell in picked.values() for row in cell)

    while True:  # swap inside a cell, so the question and label counts stay as split
        count = have()
        over = [p for p in want if count[p] > want[p]]
        under = [p for p in want if count[p] < want[p]]
        if not over and not under:
            break
        swap = next(((key, a, b) for key in sorted(picked) for a in reversed(picked[key]) if a["_position"] in over
                     for b in spare[key] if b["_position"] in under), None)  # fmt: skip
        if swap is None:
            raise SystemExit(f"{name}: positions {dict(count)} cannot reach {want}")
        key, a, b = swap
        picked[key][picked[key].index(a)] = b
        spare[key][spare[key].index(b)] = a
    if "answer_letter" in quota:  # swap inside a cell and at the same position, so every other count stays
        low, high = quota["answer_letter"]["each_within"]
        mean = quota["rows"] / len(LETTERS)

        def letters() -> collections.Counter:
            return collections.Counter(row["_letter"] for cell in picked.values() for row in cell)

        while True:
            count = letters()
            swap = next(((key, a, b) for key in sorted(picked) for a in reversed(picked[key]) for b in spare[key]
                         if a["_position"] == b["_position"] and count[a["_letter"]] - count[b["_letter"]] >= 2), None)  # fmt: skip
            if swap is None:
                break
            key, a, b = swap
            picked[key][picked[key].index(a)] = b
            spare[key][spare[key].index(b)] = a
        count = letters()
        if not all(low <= count[letter] <= high for letter in LETTERS):
            raise SystemExit(f"{name}: answer letters {dict(sorted(count.items()))} cannot all reach {low}..{high} (mean {mean})")
    return [row for cell in picked.values() for row in cell]


def v3_judged(run_words=None, run_real_words=None, family_filler=True) -> tuple[dict[str, set[str]], int]:
    """The matcher's fragments of the judged texts of every v3 bank world (prompt and unseen seeds), built the way
    `matcher.judged_fragments` builds them for the standing dev and held-out index."""
    manifest = json.loads((WORK / V3_MANIFEST).read_text())
    pairs = sorted({(item["family_id"], seed) for item in manifest["items"] for seed in (item["prompt_seed"], *item["unseen_seeds"])})
    found: dict[str, set[str]] = collections.defaultdict(set)
    with matcher.no_typos(), matcher.recorded_filler() as filler:
        texts = [(label["text"], family_id) for family_id, seed in pairs for label in halo_worlds.get(family_id).sample(seed).labels]
    for text, family_id in texts:
        for fragment in matcher.fragments(text, filler if family_filler else frozenset(), run_words, run_real_words):
            found[fragment].add(f"v3:{family_id}")
    return dict(found), len(pairs)


def judged_index(bank_rule: bool = False) -> tuple[dict[str, set[str]], dict]:
    """Dev and held-out judged texts (the gate's standing index) plus the v3 bank's, at the gate's eight-word rule
    or the bank's six-word one."""
    kwargs = {"run_words": matcher.BANK_RUN_WORDS, "run_real_words": matcher.BANK_RUN_REAL_WORDS, "family_filler": False} if bank_rule else {}
    standing = matcher.judged_fragments(**kwargs)
    v3, worlds = v3_judged(**kwargs)
    merged = {fragment: set(where) for fragment, where in standing.items()}
    for fragment, where in v3.items():
        merged.setdefault(fragment, set()).update(where)
    return merged, {"standing_fragments": len(standing), "v3_fragments": len(v3), "v3_worlds": worlds, "fragments": len(merged)}


def lexical(rows: list[dict]) -> dict:
    """The frozen matcher over the rendered rows and over the worlds their provenance names. Hard zero at the gate's
    rule; the bank's six-word rule is reported beside it. A planted judged sentence must be found."""
    out = {"matcher_blob": "8964a1bdcfbe20c718d597b60c7c0295490940f5", "against": "dev and held-out judged texts (seeds 1,000,000 to 1,000,599) and every v3 bank world"}
    worlds = matcher.rows_worlds(rows)
    for name, bank_rule in (("gate_eight_words", False), ("bank_six_words", True)):
        judged, sizes = judged_index(bank_rule)
        row_findings = matcher.rows_shared(rows, judged)
        world_findings = matcher.shared(worlds, judged)
        out[name] = {
            **sizes, "rows": len(rows), "row_cases": len(row_findings), "row_worlds": len(worlds), "row_world_cases": len(world_findings),
            "findings": [{**f, "shared": f["shared"][:3]} for f in (*row_findings, *world_findings)],
        }  # fmt: skip
        if not bank_rule:
            fragment = max((f for f, where in judged.items() if any(w.startswith("v3:") for w in where)), key=lambda f: (len(f), f))
            planted = json.loads(json.dumps(rows[0]))
            planted["messages"][1]["content"] += "\n" + fragment
            out["positive_control"] = {"planted": "the longest v3 judged fragment, appended to one row's user message", "found": len(matcher.rows_shared([planted], judged))}
            if not out["positive_control"]["found"]:
                raise SystemExit("the matcher did not find a planted judged fragment")
    return out


def choice(args) -> int:
    source = WORK / SOURCE
    if file_sha(source) != SOURCE_SHA256:
        raise SystemExit(f"{SOURCE}: sha256 is not {SOURCE_SHA256[:8]}")
    lines = [line for line in source.read_text().splitlines() if line.strip()]
    rows, dropped = [], collections.Counter()
    for line in lines:
        row = json.loads(line)
        provenance = json.loads(row["provenance"])
        if provenance["script_source"] != "composed":
            dropped[f"{row['family_id']} ({provenance['script_source']})"] += 1
            continue
        assert provenance["question_type"] == "choice" and len(provenance["options"]) == 4 and UNCLEAR in provenance["options"], row["id"]
        assert halo_worlds.get(row["family_id"]).split == "train" and row["family_id"].startswith("gen."), row["id"]
        letter = row["messages"][-1]["content"]
        assert provenance["options"][LETTERS.index(letter)] == provenance["option"] and (provenance["option"] == UNCLEAR) == provenance["unclear"], row["id"]
        row.update(_line=line, _question=provenance["bank"][0]["question"], _option=provenance["option"], _unclear=provenance["unclear"],
                   _position=provenance["options"].index(UNCLEAR), _letter=letter)  # fmt: skip
        rows.append(row)
    kept = {row["id"] for name, want in (("unclear", True), ("clear", False))
            for row in pick_class([row for row in rows if row["_unclear"] == want], CHOICE_QUOTAS[name], name)}  # fmt: skip
    chosen = [row for row in rows if row["id"] in kept]  # the source file's order
    assert len(chosen) == CHOICE_QUOTAS["rows"] == len(kept)
    text = "".join(row["_line"] + "\n" for row in chosen)

    def table(pairs) -> dict:
        return dict(sorted(collections.Counter(pairs).items()))

    counts = {}
    for name, want in (("unclear", True), ("clear", False)):
        part = [row for row in chosen if row["_unclear"] == want]
        per_question = collections.Counter(row["_question"] for row in part)
        per_label = collections.Counter((row["_question"], row["_option"]) for row in part)
        counts[name] = {
            "rows": len(part), "unclear_option_position": table(LETTERS[row["_position"]] for row in part),
            "answer_letter": table(row["_letter"] for row in part), "bank_questions": len(per_question),
            "rows_per_bank_question": [min(per_question.values()), max(per_question.values())],
            "rows_per_question_label": [min(per_label.values()), max(per_label.values())],
        }  # fmt: skip
        assert counts[name]["unclear_option_position"] == CHOICE_QUOTAS[name]["position"] and len(part) == CHOICE_QUOTAS[name]["rows"]
    clean = [json.loads(row["_line"]) for row in chosen]
    manifest = {
        "name": "j3rows-choice", "what": "rung-3 judge-answer SFT, part 1: composed 4-option choice rows, a byte-for-byte subset of the built judge rows",
        "source": {"path": SOURCE, "sha256": SOURCE_SHA256, "rows": len(lines), "dropped": dict(sorted(dropped.items())), "composed_rows": len(rows)},
        "quotas": CHOICE_QUOTAS, "rows": len(chosen), "file": "choice-rows.jsonl", "sha256": sha(text), "ids_sha256": sha("\n".join(row["id"] for row in chosen)),
        "counts": counts, "families": len({row["family_id"] for row in chosen}), "apps": table(row["_question"].split(".")[0] for row in chosen),
        "seeds": [min(json.loads(r["provenance"])["seed"] for r in clean), max(json.loads(r["provenance"])["seed"] for r in clean)],
        "labels": "instance.labels of the generator, read by the verifier's oracle when the source rows were built", "model_calls": 0,
        "worlds_fingerprint": matcher.worlds_fingerprint(), "lexical": lexical(clean),
        "semantic": {"status": "not run", "rule": "cosine < 0.85 against dev and v3 judged texts", "model": None, "why": "no embedding model is named yet"},
        "accepted": False, "accepted_when": "the lexical cases are 0, the semantic check has run, and the V3CONTAM check has landed",
    }  # fmt: skip
    gate = manifest["lexical"]["gate_eight_words"]
    manifest["lexical"]["ok"] = gate["row_cases"] == 0 and gate["row_world_cases"] == 0
    body = json.dumps(manifest, indent=1, ensure_ascii=False) + "\n"
    rows_path, manifest_path = OUT / "choice-rows.jsonl", OUT / "choice-manifest.json"
    if args.check:
        same = rows_path.read_text() == text and manifest_path.read_text() == body
        print("choice: byte-equal" if same else "choice: DIFFERS")
        return 0 if same else 1
    OUT.mkdir(parents=True, exist_ok=True)
    rows_path.write_text(text)
    manifest_path.write_text(body)
    print(json.dumps({k: manifest[k] for k in ("rows", "sha256", "counts", "apps", "families")}, indent=1))
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "findings"} if isinstance(v, dict) else v) for k, v in manifest["lexical"].items()}, indent=1))
    return 0 if manifest["lexical"]["ok"] else 1

# --- the semantic check (results/j3rows/SEMANTIC-PIN.md, committed before the first run) -----------------------------

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
COSINE_MAX = 0.85  # a row at or above this against a dev or v3 judged text fails
WORD_MAP = {"we're": "we are", "i'm": "i am", "it's": "it is", "don't": "do not", "can't": "cannot", "we've": "we have", "i've": "i have",
            "please": "kindly", "our": "my team's", "need": "require", "about": "regarding"}  # fmt: skip
CONTROL_FAMILY = "support.churn_risk"
NEGATIVE_APPS, NEGATIVE_N = ("billing", "orders", "support"), 200


def reworded(text: str) -> tuple[str, int]:
    """`text` through the pinned word map, and how many words changed."""
    import re

    changed = 0

    def swap(match):
        nonlocal changed
        word = match.group(0)
        new = WORD_MAP.get(word.lower().replace("’", "'"))
        if new is None:
            return word
        changed += 1
        return new[0].upper() + new[1:] if word[0].isupper() else new

    return re.sub(r"[A-Za-z]+(?:['’][A-Za-z]+)?", swap, text), changed


def eval_texts() -> dict[str, dict[str, str]]:
    """Distinct judged texts, typos off: `dev_v3` (dev families at the standing seeds and every v3 bank world) and
    `heldout`. text -> where it was first judged."""
    manifest = json.loads((WORK / V3_MANIFEST).read_text())
    out: dict[str, dict[str, str]] = {"dev_v3": {}, "heldout": {}}
    with matcher.no_typos():
        for family in halo_worlds.families():
            if family.split in matcher.EVAL_SPLITS and family.questions:
                side = out["dev_v3" if family.split == "dev" else "heldout"]
                for seed in matcher.EVAL_SEEDS:
                    for label in family.sample(seed).labels:
                        side.setdefault(label["text"], f"{family.id}/{seed}")
        for item in manifest["items"]:
            for seed in (item["prompt_seed"], *item["unseen_seeds"]):
                for label in halo_worlds.get(item["family_id"]).sample(seed).labels:
                    out["dev_v3"].setdefault(label["text"], f"v3:{item['family_id']}/{seed}")
    return out


def eval_cores() -> dict[str, str]:
    """The addendum's second side: every dev and v3 judged text with the greeting and the family's filler lines
    stripped, as the matcher's sentences joined by a space. core -> where it was first judged."""
    manifest = json.loads((WORK / V3_MANIFEST).read_text())
    found: list[tuple[str, str]] = []
    with matcher.no_typos(), matcher.recorded_filler() as filler:
        for family in halo_worlds.families():
            if family.split == "dev" and family.questions:
                found += [(label["text"], f"{family.id}/{seed}") for seed in matcher.EVAL_SEEDS for label in family.sample(seed).labels]
        for item in manifest["items"]:
            found += [(label["text"], f"v3:{item['family_id']}/{seed}") for seed in (item["prompt_seed"], *item["unseen_seeds"])
                      for label in halo_worlds.get(item["family_id"]).sample(seed).labels]  # fmt: skip
    out: dict[str, str] = {}
    for text, where in found:
        core = " ".join(matcher.sentences(text, frozenset(filler)))
        if core:
            out.setdefault(core, where)
    return out


def control_core(cores: dict[str, str]) -> tuple[str, str, str]:
    for core, where in cores.items():  # in the order found: dev families, seeds ascending
        new, changed = reworded(core)
        if where.startswith(CONTROL_FAMILY + "/") and changed >= 2:
            return core, new, where
    raise SystemExit("no control core")


def control_text() -> tuple[str, str, int]:
    with matcher.no_typos():
        for seed in matcher.EVAL_SEEDS:
            (label,) = halo_worlds.get(CONTROL_FAMILY).sample(seed).labels
            new, changed = reworded(label["text"])
            if changed >= 2:
                return label["text"], new, seed
    raise SystemExit("no control text")


def choice_candidates() -> list[tuple[str, str]]:
    out = []
    for line in (OUT / "choice-rows.jsonl").read_text().splitlines():
        row = json.loads(line)
        head, _, rest = row["messages"][1]["content"].partition("\n")
        record = json.loads(rest.split("\n\nQuestion:")[0])
        assert head == "Record:" and len(record) == 1, row["id"]
        out.append((row["id"], next(iter(record.values()))))
    return out


def semantic_check(candidates: list[tuple[str, str]], cache: str, per_candidate: bool = False) -> dict:
    """The pinned check over (id, text) candidates. `ok` is read only when the positive control holds."""
    import random

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL, revision=EMBED_REVISION, device="cpu", cache_folder=cache)

    def embed(texts: list[str]):
        return model.encode(texts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)

    sides = eval_texts()
    original, changed_text, seed = control_text()
    control = float((embed([original]) @ embed([changed_text]).T)[0, 0])
    lines = sorted({json.loads(line)["text"] for app in NEGATIVE_APPS
                    for line in (WORK / "worlds/halo_worlds/banks" / app / "train_texts_1017.jsonl").read_text().splitlines() if line.strip()})  # fmt: skip
    negative = random.Random(0).sample(lines, NEGATIVE_N)
    cores = eval_cores()
    core, changed_core, where = control_core(cores)
    core_control = float((embed([core]) @ embed([changed_core]).T)[0, 0])
    sides = {"dev_v3": sides["dev_v3"], "dev_v3_cores": cores, "heldout": sides["heldout"]}
    out = {
        "model": EMBED_MODEL, "revision": EMBED_REVISION, "threshold": COSINE_MAX, "candidates": len(candidates),
        "positive_control": {"family": CONTROL_FAMILY, "seed": seed, "cosine": round(control, 4), "holds": control >= COSINE_MAX},
        "core_positive_control": {"core_of": where, "cosine": round(core_control, 4), "holds": core_control >= COSINE_MAX},
    }  # fmt: skip
    vectors = embed([text for _, text in candidates])
    over = [False] * len(candidates)
    for side, texts in sides.items():
        keys = list(texts)
        against = embed(keys)
        scores = vectors @ against.T
        best = scores.max(axis=1)
        order = best.argsort()[::-1]
        out[side] = {
            "eval_texts": len(keys), "max": round(float(best.max()), 4), "rows_at_or_over": int((best >= COSINE_MAX).sum()),
            "rows_by_max": {f">={low}": int((best >= low).sum()) for low in (0.85, 0.8, 0.7, 0.6, 0.5)},
            "top": [{"id": candidates[i][0], "cosine": round(float(best[i]), 4), "nearest": texts[keys[int(scores[i].argmax())]]} for i in order[:5]],
        }  # fmt: skip
        if side != "heldout":
            over = [a or bool(b >= COSINE_MAX) for a, b in zip(over, best)]
        if side == "dev_v3":
            out["negative_control"] = {"texts": NEGATIVE_N, "apps": list(NEGATIVE_APPS), "max": round(float((embed(negative) @ against.T).max()), 4)}
    out["valid"] = out["positive_control"]["holds"] and out["core_positive_control"]["holds"]
    out["ok"] = out["valid"] and out["dev_v3"]["rows_at_or_over"] == 0 and out["dev_v3_cores"]["rows_at_or_over"] == 0
    if per_candidate:
        out["over"] = over  # per candidate: at or over the threshold on either binding side
    return out


def semantic(args) -> int:
    result = {"file": "choice-rows.jsonl", "sha256": file_sha(OUT / "choice-rows.jsonl"), **semantic_check(choice_candidates(), args.cache)}
    (OUT / "choice-semantic.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=1, ensure_ascii=False))
    return 0 if result["ok"] else 1

# --- part 2: yes / no / unclear questions, briefs and the three-option request ---------------------------------------

SPECS = HERE / "j3_yesno_specs.json"
TOPUP = HERE / "j3_yesno_topup.json"  # the one top-up round's cells, written before its drafts
APPS = ("claims", "fleet", "grants", "library", "rentals", "repairs")
YESNO = ("yes", "no", UNCLEAR)
ORDERS = (("yes", "no", UNCLEAR), ("yes", UNCLEAR, "no"), ("no", "yes", UNCLEAR), ("no", UNCLEAR, "yes"), (UNCLEAR, "yes", "no"), (UNCLEAR, "no", "yes"))
YESNO_QUOTAS = {"questions": 25, "rows": 900, "per_class": 300, "per_question_class": 12, "unclear_option_position": {"A": 300, "B": 300, "C": 300},
                "answer_letter_per_class": {"A": 100, "B": 100, "C": 100}}  # fmt: skip
PROBE_QUOTAS = {"questions": 5, "open": 60, "open_per_kind": 15, "clear": 60, "yes": 30, "no": 30, "no_per_kind": 10}
PROBE_CLEAR_KINDS = {"yes": {"stated": 3, "in_passing": 3}, "no": {"opposite_stated": 2, "opposite_in_passing": 2, "not_raised": 2}}
PLACEHOLDER = "<TEXT>"


def load_spec() -> dict:
    spec = json.loads(SPECS.read_text())
    questions = spec["questions"]
    assert len(questions) == len({q["id"] for q in questions}) == len({q["question"] for q in questions})
    assert collections.Counter(q["split"] for q in questions) == {"train": YESNO_QUOTAS["questions"], "probe": PROBE_QUOTAS["questions"]}
    assert {q["app"] for q in questions} == set(APPS) and all(q["id"] == f"j3.{q['app']}.{q['key']}" for q in questions)
    assert tuple(spec["options"]) == YESNO and tuple(spec["classes"]) == YESNO and spec["rows_per_question_class"] == YESNO_QUOTAS["per_question_class"]
    for name, cls in spec["classes"].items():
        assert sum(count for count, _ in cls["kinds"].values()) == spec["rows_per_question_class"], name
    return spec


def cap(text: str) -> str:
    return text[0].upper() + text[1:]


def meanings(spec: dict, question: dict, form: str) -> dict[str, str]:
    """What each option means, as a script's `criteria` would say it. `bare` leaves yes and no without a meaning."""
    if form == "bare":
        return {"yes": "", "no": "", UNCLEAR: spec["unclear_meaning"]}
    return {"yes": cap(question["yes"]) + ".", "no": cap(question["no"]) + ", or the matter does not come up at all.", UNCLEAR: spec["unclear_meaning"]}


def slots(spec: dict, kept: dict | None = None, split: str = "train") -> list[dict]:
    """The rows to fill. `kept[(question id, class, kind)]` is how many admitted texts there are; without it every
    kind is full and there are 900 slots. Orders and forms are assigned here, after the keep, by the spec's shortfall
    rule: a question-class cell with all 12 texts keeps 12 (each of the six option orders twice, once with the
    options' meanings spelled out and once bare); with 6 to 11 it keeps 6, kinds taken in turn (each order once,
    three of each form); with fewer it keeps none. So the letter of the answer is uniform in every cell kept."""
    out = []
    for question in spec["questions"]:
        if question["split"] != split:
            continue
        for truth, cls in spec["classes"].items():
            have = {kind: count if kept is None else min(count, kept.get((question["id"], truth, kind), 0)) for kind, (count, _) in cls["kinds"].items()}
            size = 12 if sum(have.values()) == 12 else 6 if sum(have.values()) >= 6 else 0
            taken = {kind: 0 for kind in have}
            while sum(taken.values()) < size:  # kinds in turn
                for kind in have:
                    if taken[kind] < have[kind] and sum(taken.values()) < size:
                        taken[kind] += 1
            kinds = [kind for kind in have for _ in range(taken[kind])]
            shift = int(sha(f"{question['id']}|{truth}")[:8], 16)
            for i, kind in enumerate(kinds):
                j = i + shift
                order = ORDERS[j % 6]
                form = ("meanings", "bare")[(j // 6 + j % 6) % 2 if size == 12 else j % 2]
                out.append({"id": f"{question['id']}/{truth}/{i:02d}", "question": question["id"], "truth": truth, "kind": kind, "order": list(order),
                            "form": form, "letter": LETTERS[order.index(truth)]})  # fmt: skip
    return out


def probe_slots(spec: dict, kept: dict | None = None) -> list[dict]:
    """The held-out probe, never part of a training rows file. A probe question's unclear cell follows the training
    rule (12, or 6, or none). Its yes cell and its no cell hold six slots each (`PROBE_CLEAR_KINDS`), every option
    order once and three of each form; a clear cell short of any of its kinds keeps none."""
    out = [slot for slot in slots(spec, kept, split="probe") if slot["truth"] == UNCLEAR]
    for question in spec["questions"]:
        if question["split"] != "probe":
            continue
        for truth, want in PROBE_CLEAR_KINDS.items():
            if kept is not None and any(kept.get((question["id"], truth, kind), 0) < n for kind, n in want.items()):
                continue
            shift = int(sha(f"{question['id']}|{truth}")[:8], 16)
            for i, kind in enumerate(kind for kind, n in want.items() for _ in range(n)):
                order = ORDERS[(i + shift) % 6]
                out.append({"id": f"{question['id']}/{truth}/{i:02d}", "question": question["id"], "truth": truth, "kind": kind, "order": list(order),
                            "form": ("meanings", "bare")[(i + shift) % 2], "letter": LETTERS[order.index(truth)]})  # fmt: skip
    return out


def probe_row(spec: dict, question: dict, slot: dict, text: str) -> dict:
    """A probe item in the kill screen's contract shape."""
    state, key, asked = request_of(spec, question, slot, text)
    return {"id": "probe/" + slot["id"], "app": question["app"], "question": question["id"], "class": "open" if slot["truth"] == UNCLEAR else "clear",
            "truth": slot["truth"], "kind": slot["kind"], "request": {"state": state, "questions": {key: asked}}}  # fmt: skip


def probe_file_text(items: list[dict]) -> str:
    """The probe file. An item's own keys are sorted; nothing under `request` is, because the judge adapter letters a
    question's options in the order its criteria come in. Sorting them put `unclear` at B on every item (44babcae)."""
    return "".join(json.dumps({key: item[key] for key in sorted(item)}, ensure_ascii=False) + "\n" for item in items)


OPTION_LINE = re.compile(r"^([A-Z])\. ([^:\n]+)", re.M)


def message_letters(content: str) -> dict[str, str]:
    """{option: letter} as a rendered judge message lists them after its last `Options:` line."""
    return {option: letter for letter, option in OPTION_LINE.findall(content[content.rindex("\nOptions:\n"):])}


def adapter_letters(requests: list[dict]) -> list[dict[str, str]]:
    """{option: letter} of each one-question request, read off the request the real judge adapter makes for it."""
    import judge_rows

    capture, out = judge_rows.Capture(), []
    try:
        for request in requests:
            ((key, asked),) = request["questions"].items()
            body, _ = capture.ask(request["state"], key, asked, None)
            letters = message_letters(body["messages"][-1]["content"])
            assert set(letters) == set(asked["criteria"]), key
            out.append(letters)
    finally:
        capture.close()
    return out


def request_of(spec: dict, question: dict, slot: dict, text: str) -> tuple[dict, str, dict]:
    """(state, question key, question) of a slot, as `models.classify` would hand them to the judge adapter."""
    meaning = meanings(spec, question, slot["form"])
    return {question["field"]: text}, question["key"], {"type": "choice", "instructions": question["question"], "criteria": {o: meaning[o] for o in slot["order"]}}


def render_yesno(capture, spec: dict, question: dict, slot: dict, text: str) -> dict:
    """The slot's request through the real judge adapter against the local fake, with the read-back of its letter."""
    state, key, asked = request_of(spec, question, slot, text)
    body, _ = capture.ask(state, key, asked, None)
    again, read = capture.ask(state, key, asked, slot["letter"])
    assert body == again and read["choice"] == slot["truth"], slot["id"]
    return body


def writer_prompts(spec: dict, top_up: bool = False) -> list[dict]:
    """One writing job per question, class and kind: the system and user message for 1017, with one brief per text."""
    import random

    from halo_worlds import bank, compose  # noqa: F401  (compose registers the composed apps' specs)

    abouts = {app: next(s["about"] for qid, s in sorted(bank.SPECS.items()) if qid.startswith(app + ".")) for app in APPS}
    out = []
    for question in spec["questions"]:
        for truth, cls in spec["classes"].items():
            for kind, (count, how) in cls["kinds"].items():
                total = count * spec["write_per_row_probe" if question["split"] == "probe" else "write_per_row"][truth]
                rng = random.Random(sha(f"{question['id']}|{truth}|{kind}"))
                briefs = [f"{rng.choice(spec['lengths'])}; {rng.choice(spec['voices'])}; {rng.choice(spec['details'])}" for _ in range(total)]
                fill = {"yes": question["yes"], "no": question["no"]}
                for start in range(0, total, spec["texts_per_job"]):
                    batch = briefs[start : start + spec["texts_per_job"]]
                    n = len(batch)
                    user = (f"Setting: {abouts[question['app']]}\nThe text is {question['text_is']}.\nA reader will be asked: {question['question']}\n\n"
                            f"Write {n} texts, all different in situation and wording. {cls['want'].format(**fill)} {how.format(**fill)}\n"
                            "One text per brief:\n" + "\n".join(f"{i + 1}. {brief}" for i, brief in enumerate(batch))
                            + f"\n\nReply with a JSON array of {n} strings and nothing else.")  # fmt: skip
                    out.append({"id": f"{question['id']}/{truth}/{kind}/{start // spec['texts_per_job']}", "question": question["id"], "split": question["split"], "truth": truth, "kind": kind,
                                "texts": n, "keep": count, "system": spec["system"], "user": user})  # fmt: skip
    if top_up and TOPUP.exists():  # after every first-round job, so first-round texts are admitted first
        by_id = {q["id"]: q for q in spec["questions"]}
        cls = spec["classes"][UNCLEAR]
        for cell in json.loads(TOPUP.read_text())["cells"]:
            question, kind = by_id[cell["question"]], cell["kind"]
            count, how = cls["kinds"][kind]
            rng = random.Random(sha(f"{question['id']}|{UNCLEAR}|{kind}|top1"))
            briefs = [f"{rng.choice(spec['lengths'])}; {rng.choice(spec['voices'])}; {rng.choice(spec['details'])}" for _ in range(cell["drafts"])]
            fill = {"yes": question["yes"], "no": question["no"]}
            for start in range(0, cell["drafts"], spec["texts_per_job"]):
                batch = briefs[start : start + spec["texts_per_job"]]
                n = len(batch)
                user = (f"Setting: {abouts[question['app']]}\nThe text is {question['text_is']}.\nA reader will be asked: {question['question']}\n\n"
                        f"Write {n} texts, all different in situation and wording. {cls['want'].format(**fill)} {how.format(**fill)}\n"
                        "One text per brief:\n" + "\n".join(f"{i + 1}. {brief}" for i, brief in enumerate(batch))
                        + f"\n\nReply with a JSON array of {n} strings and nothing else.")  # fmt: skip
                out.append({"id": f"{question['id']}/{UNCLEAR}/{kind}/top1-{start // spec['texts_per_job']}", "question": question["id"], "split": question["split"], "truth": UNCLEAR,
                            "kind": kind, "texts": n, "keep": count, "system": spec["system"], "user": user})  # fmt: skip
    return out


def spec_strings(spec: dict, prompts: list[dict]) -> list[tuple[str, str]]:
    """Every string of the specs that a model will read, in training or when writing."""
    out = [("system", spec["system"]), ("unclear_meaning", spec["unclear_meaning"])]
    for question in spec["questions"]:
        out += [(f"{question['id']}.question", question["question"]), (f"{question['id']}.text_is", question["text_is"])]
        out += [(f"{question['id']}.{option}", meaning) for option, meaning in meanings(spec, question, "meanings").items()]
    out += [(f"{prompt['id']}.user", prompt["user"]) for prompt in prompts]
    return out


def spec_lexical(spec: dict, prompts: list[dict], peers: str | None) -> dict:
    """The frozen matcher's six-word bank rule over the spec strings: against the judged eval texts (dev, held-out,
    v3), against every question a family or a bank spec asks, and against the peers' notes. Counts only for peers."""
    from halo_worlds import bank, compose  # noqa: F401

    rule = {"run_words": matcher.BANK_RUN_WORDS, "run_real_words": matcher.BANK_RUN_REAL_WORDS}
    mine: dict[str, set[str]] = collections.defaultdict(set)
    for where, text in spec_strings(spec, prompts):
        for line in text.split("\n"):
            for fragment in matcher.fragments(line, **rule):
                mine[fragment].add(where.split("/")[0])
    judged, sizes = judged_index(bank_rule=True)
    asked = {spec_["question"] for family in halo_worlds.families() for spec_ in family.questions.values()}
    asked |= {q for s in bank.SPECS.values() for q in (s["question"], *s.get("also", {}))}
    asked_fragments = set().union(*(matcher.fragments(text, **rule) for text in asked))
    out = {
        "rule": "six-word runs and whole sentences (the bank rule)", "spec_fragments": len(mine),
        "judged_texts": {**sizes, "shared": sorted(mine.keys() & judged.keys())},
        "questions_asked_anywhere": {"questions": len(asked), "shared": sorted(mine.keys() & asked_fragments),
                                     "same_question": sorted(matcher._norm(q["question"]) for q in spec["questions"] if matcher._norm(q["question"]) in {matcher._norm(a) for a in asked})},
    }  # fmt: skip
    if peers:
        files = sorted(pathlib.Path(peers).rglob("*.md"))
        theirs = set()
        for path in files:
            for line in path.read_text(errors="replace").splitlines():
                theirs |= matcher.fragments(line, **rule)
        assert files and theirs, peers
        out["peer_notes"] = {"read": "every .md under the directory given, as it stood at the run (the notes keep growing, so no size is recorded)", "shared": len(mine.keys() & theirs), "shared_in": sorted({w for f in mine.keys() & theirs for w in mine[f]})[:20]}
    else:
        out["peer_notes"] = {"status": "not run: no --peers directory given"}
    return out


def yesno(args) -> int:
    """Dry run: no text is written and no rows file is made. Counts, the writing jobs, and the request shapes."""
    import judge_rows

    spec = load_spec()
    plan, probe, prompts = slots(spec), probe_slots(spec), writer_prompts(spec)
    by_id = {q["id"]: q for q in spec["questions"]}
    capture = judge_rows.Capture()
    try:
        bodies = [render_yesno(capture, spec, by_id[slot["question"]], slot, PLACEHOLDER) for slot in plan]
        probe_bodies = [render_yesno(capture, spec, by_id[slot["question"]], slot, PLACEHOLDER) for slot in probe]
    finally:
        capture.close()
    params = {json.dumps({k: v for k, v in body.items() if k != "messages"}, sort_keys=True) for body in bodies}
    assert len(params) == 1

    def table(pairs) -> dict:
        return dict(sorted(collections.Counter(pairs).items()))

    counts = {
        "rows": len(plan), "questions": len({s["question"] for s in plan}), "by_class": table(s["truth"] for s in plan), "by_app": table(by_id[s["question"]]["app"] for s in plan),
        "unclear_option_position": table(LETTERS[s["order"].index(UNCLEAR)] for s in plan),
        "answer_letter": {truth: table(s["letter"] for s in plan if s["truth"] == truth) for truth in YESNO},
        "by_class_kind": table(f"{s['truth']}/{s['kind']}" for s in plan), "by_form": table(s["form"] for s in plan),
        "form_by_class": table(f"{s['truth']}/{s['form']}" for s in plan),
        "per_question_class": sorted(set(collections.Counter((s["question"], s["truth"]) for s in plan).values())),
        "order_per_question_class": sorted(set(collections.Counter((s["question"], s["truth"], tuple(s["order"])) for s in plan).values())),
    }  # fmt: skip
    assert counts["rows"] == YESNO_QUOTAS["rows"] and set(counts["by_class"].values()) == {YESNO_QUOTAS["per_class"]}
    assert counts["unclear_option_position"] == YESNO_QUOTAS["unclear_option_position"]
    assert all(letters == YESNO_QUOTAS["answer_letter_per_class"] for letters in counts["answer_letter"].values())
    probe_counts = {
        "items": len(probe), "questions": sorted({s["question"] for s in probe}), "open": sum(s["truth"] == UNCLEAR for s in probe),
        "by_class_kind": table(f"{s['truth']}/{s['kind']}" for s in probe), "unclear_option_position": table(LETTERS[s["order"].index(UNCLEAR)] for s in probe),
        "answer_letter": {truth: table(s["letter"] for s in probe if s["truth"] == truth) for truth in YESNO}, "by_form": table(s["form"] for s in probe),
        "shapes_sha256": sha(json.dumps([body["messages"] for body in probe_bodies], ensure_ascii=False)), "rule": spec["probe_split"],
        "contract_example": probe_row(spec, by_id[probe[0]["question"]], probe[0], PLACEHOLDER),
    }  # fmt: skip
    assert probe_counts["open"] == PROBE_QUOTAS["open"] and len(probe) == PROBE_QUOTAS["open"] + PROBE_QUOTAS["clear"]
    assert not {s["question"] for s in probe} & {s["question"] for s in plan}
    lexical_ = spec_lexical(spec, prompts, args.peers)
    result = {
        "name": "j3rows-yesno-dryrun", "what": "rung-3 judge-answer SFT, part 2: specs and briefs only. No text was written, no model was called, and there is no rows file. The row count is a ceiling",
        "specs": {"path": "worlds/tools/j3_yesno_specs.json", "sha256": file_sha(SPECS)}, "quotas": YESNO_QUOTAS, "counts": counts, "probe_quotas": PROBE_QUOTAS, "probe": probe_counts,
        "writing_jobs": {"jobs": len(prompts), "texts_asked": sum(p["texts"] for p in prompts), "rows_at_most": len(plan), "write_per_row": spec["write_per_row"], "write_per_row_probe": spec["write_per_row_probe"], "shortfall_rule": spec["shortfall"],
                         "texts_asked_by_class": table(t for p in prompts for t in [p["truth"]] * p["texts"]), "texts_asked_by_split": table(t for p in prompts for t in [p["split"]] * p["texts"]),
                         "prompts_sha256": sha(json.dumps([[p["id"], p["system"], p["user"]] for p in prompts], ensure_ascii=False)), "model": spec["text_by"], "calls_made": 0},  # fmt: skip
        "request": {"adapter": "agentrun_bridge.openai.openai_run_judge against the bridge's FakeOpenAI", "placeholder": PLACEHOLDER, "read_back": len(bodies),
                    "params": json.loads(next(iter(params))), "shapes_sha256": sha(json.dumps([body["messages"] for body in bodies], ensure_ascii=False)),
                    "example": {"slot": plan[0], "user": bodies[0]["messages"][1]["content"]}},  # fmt: skip
        "keep_check": spec["keep_check"], "label_by": spec["label_by"], "question_by": spec["question_by"], "lexical": lexical_,
        "semantic": {"status": "not run: there are no texts yet", "pin": "results/j3rows/SEMANTIC-PIN.md"}, "model_calls": 0,
        "worlds_fingerprint": matcher.worlds_fingerprint(),
    }  # fmt: skip
    result["lexical"]["ok"] = not lexical_["judged_texts"]["shared"] and not lexical_["questions_asked_anywhere"]["shared"] and not lexical_["questions_asked_anywhere"]["same_question"]
    body = json.dumps(result, indent=1, ensure_ascii=False) + "\n"
    path = OUT / "yesno-dryrun.json"
    if args.check:
        same = path.read_text() == body
        print("yesno: byte-equal" if same else "yesno: DIFFERS")
        return 0 if same else 1
    path.write_text(body)
    print(json.dumps({"counts": counts, "probe": probe_counts, "writing_jobs": result["writing_jobs"], "lexical": lexical_, "example": result["request"]["example"]}, indent=1, ensure_ascii=False))
    if args.show:
        print(prompts[args.show - 1]["system"], prompts[args.show - 1]["user"], sep="\n---\n")
    return 0 if result["lexical"]["ok"] else 1


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("choice", help="write results/j3rows/choice-rows.jsonl and its manifest")
    p.add_argument("--check", action="store_true", help="rebuild in memory and compare with the files")
    p.set_defaults(run=choice)
    p = sub.add_parser("semantic", help="the pinned embedding check over choice-rows.jsonl")
    p.add_argument("--cache", required=True, help="a scratch directory for the public model weights")
    p.set_defaults(run=semantic)
    p = sub.add_parser("yesno", help="dry run of the yes / no / unclear specs: counts, writing jobs, request shapes")
    p.add_argument("--check", action="store_true")
    p.add_argument("--peers", help="a directory of peer notes: the spec strings are matched against them, counts only")
    p.add_argument("--show", type=int, default=0, help="print the n-th writing job")
    p.set_defaults(run=yesno)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
