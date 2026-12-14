#!/usr/bin/env python3
"""Write the judged texts that training items draw, with an open model, and keep the ones it labels back as intended.

    python tools/write_train_texts.py --base_url http://HOST/v1 --model MODEL [--only APP[.KEY]] [--target 60] [--jobs 8]

For every registered question (`halo_worlds.bank.SPECS`) and every label, the program picks briefs (length, voice,
detail; for an unclear text also the two answers it should be torn between) and the model writes one text per brief.
The same model then answers the question about each text blind, at temperature 0, with an "unclear" option. A text is
kept only when the blind answer is the intended one, it is not a duplicate, it is not one of the hand-written
evaluation texts, and it shares no sentence and no six-word run with any text a dev or held-out item has judged
(`judged_text_check.bank_shared`; the count refused is in the stats as `shared_with_judged`). Kept rows go to `halo_worlds/banks/<app>/train_texts_1017.jsonl` with their provenance; the counts
written and kept per question and label go to `train_texts_1017.stats.json` beside it. The run is resumable: labels
that already have `--target` rows are skipped. The key, if needed, comes from OPENAI_API_KEY. Greeting, sign-off and
typos are not the model's job: `textgen.message` adds them when an item is sampled.

`--examples N --rounds R` is a top-up for labels still short after the cap: the writer is also shown N kept texts of
that label (its own, never the hand-written ones nor another model's: `own_rows` refuses a file holding any) as
examples of what works, for at most R more rounds. Rows
written this way carry `examples`, with the model that wrote the examples and how many were shown.

`--rewrite QID` throws away the kept texts and the stats of a question before writing, for a spec whose prompt
changed. `--refill` applies the rules to the bank as it stands: rows that no longer pass are dropped, and each label
is written back up to the count it had.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import halo_worlds  # noqa: E402,F401  (registers the hand-written apps' questions)
from halo_worlds import bank, compose  # noqa: E402,F401  (registers the composed apps' questions)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judged_text_check  # noqa: E402

LENGTHS = ("a few words, not a full sentence", "one short sentence", "one sentence", "two sentences", "two or three sentences", "three or four sentences")
VOICES = ("curt", "polite", "irritated", "chatty", "formal", "apologetic", "matter-of-fact", "hurried", "worried", "dry")
DETAILS = ("names a specific day or date", "mentions an amount or a number", "mentions another person", "gives no specifics",
           "starts with a bit of background", "refers to something that happened earlier", "includes one irrelevant aside")
UNCLEAR_CRITERIA = "The text does not settle the question: it fits two of the answers equally well, or the information that would decide it is missing."
SYSTEM = ("You write realistic texts for testing a back-office system. Write only the body the person would write: no greeting, no sign-off, "
          "no name, no subject line. Plain, natural English. Never mention the answer names or the question.")
BATCH = 6


def chat(args, messages: list, temperature: float, seed: int) -> str:
    body = json.dumps({"model": args.model, "messages": messages, "temperature": temperature, "max_tokens": 6000, "seed": seed}).encode()
    headers = {"Content-Type": "application/json"}
    if os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['OPENAI_API_KEY']}"
    last: Exception | None = None
    for _ in range(3):
        try:
            req = urllib.request.Request(args.base_url.rstrip("/") + "/chat/completions", data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                return (json.load(resp)["choices"][0]["message"].get("content") or "").strip()
        except Exception as exc:
            last = exc
    raise RuntimeError(f"request failed: {type(last).__name__}")


def options_block(spec: dict) -> str:
    return "\n".join(f"- {o}: {c}" for o, c in spec["options"].items())


def write_prompt(spec: dict, label: str, briefs: list[dict], examples: tuple = ()) -> str:
    extra = spec.get("extra", {}).get(label)
    if label == bank.UNCLEAR:
        want = ("Each text must leave a careful reader unable to settle the question between the two answers named in its brief: either the "
                "information that would decide it is missing, or two signals of equal weight point to the two answers. The writer is not being "
                "coy; they just wrote what was on their mind. Do not have the writer say they are unsure which it is.")
    elif extra:
        want = f"For every text the answer is clearly '{extra['as']}', and in addition {extra['brief']}."
    else:
        want = f"For every text the answer is clearly '{label}' ({spec['options'][label]}), and no other answer fits."
    slots = spec.get("slots")
    slot_line = ("" if not slots else f"\nThe texts are templates: write {spec['slot_note']}. Write the placeholders exactly like that, with the braces, every one of them "
                 "in each text, and never fill one in yourself." if spec.get("slot_note") else "\nThe texts are templates: write " + " and ".join("{" + s + "}" for s in slots) + " exactly like that, with the braces, "
                 "where the " + " / ".join({"item": "product concerned", "other": "different product"}.get(s, s) for s in slots) + " would be named, with an article as the sentence needs it (the {item}, a {other}); never name a product yourself.")
    lines = [f"{i + 1}. {b['length']}; {b['voice']}; {b['detail']}" + (f"; torn between '{b['between'][0]}' and '{b['between'][1]}'" if b.get("between") else "")
             for i, b in enumerate(briefs)]
    shown = ("" if not examples else "\nTexts that worked before, to show the kind of text wanted. Write about different situations, and do not reuse "
             "their wording:\n" + "\n".join(f"- {t}" for t in examples) + "\n")
    return (f"Setting: {spec['about']}\nThe text is {spec['source']}.\nA reader will be asked: {spec['question']}\nAnswers:\n{options_block(spec)}\n\n"
            f"Write {len(briefs)} texts, all different in content and wording. {want}{slot_line}\n{shown}One text per brief:\n" + "\n".join(lines)
            + f"\n\nReply with a JSON array of {len(briefs)} strings and nothing else.")


def blind_prompt(question: str, options: dict, text: str) -> str:
    block = "\n".join(f"- {o}: {c}" for o, c in options.items())
    return (f"Question: {question}\nAnswers:\n{block}\n- unclear: {UNCLEAR_CRITERIA}\n\nText:\n{text}\n\n"
            'Reply as JSON and nothing else: {"answer": "<one answer name>"}')


def parse(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = min((i for i in (text.find("["), text.find("{")) if i >= 0), default=0)
    return json.loads(text[start:])


def blind(args, spec: dict, text: str, seed: int) -> dict:
    shown = text.format(**spec["slots"]) if spec.get("slots") else text
    out = {"answer": parse(chat(args, [{"role": "user", "content": blind_prompt(spec["question"], spec["options"], shown)}], 0.0, seed)).get("answer")}
    for question in spec.get("also", {}):
        out[question] = parse(chat(args, [{"role": "user", "content": blind_prompt(question, {"yes": "The text says so.", "no": "The text does not say so."}, shown)}], 0.0, seed)).get("answer")
    return out


def intended(spec: dict, label: str) -> dict:
    want = {"answer": spec.get("extra", {}).get(label, {}).get("as", label)}
    for question, yes_label in spec.get("also", {}).items():
        want[question] = "yes" if label == yes_label else None if label == bank.UNCLEAR else "no"
    return want


def one_batch(args, spec: dict, label: str, round_no: int, pool: tuple = ()) -> list[dict]:
    rng = random.Random(f"{spec['id']}|{label}|{round_no}")
    seed = rng.randrange(1, 2**31)
    pairs = list(itertools.combinations(spec["options"], 2))
    briefs = [{"length": rng.choice(spec.get("lengths", LENGTHS)), "voice": rng.choice(spec.get("voices", VOICES)), "detail": rng.choice(spec.get("details", DETAILS)),
               **({"between": list(rng.choice(pairs))} if label == bank.UNCLEAR else {})} for _ in range(BATCH)]
    examples = tuple(rng.sample(sorted(pool), min(args.examples, len(pool)))) if args.examples else ()
    prompt = write_prompt(spec, label, briefs, examples)
    digest = hashlib.sha256((SYSTEM + "\n" + prompt).encode()).hexdigest()[:16]
    try:
        texts = parse(chat(args, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], 1.0, seed))
        assert isinstance(texts, list)
    except Exception:
        return []
    out, want = [], intended(spec, label)
    for brief, text in zip(briefs, texts):
        if not isinstance(text, str) or not 8 <= len(text) <= 700:
            continue
        text = re.sub(r"\s*\u2014\s*", ", ", text).translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2013: "-"}).strip()
        if spec.get("slots"):
            try:
                text.format(**spec["slots"])
            except (KeyError, IndexError, ValueError):
                continue
            if spec.get("all_slots") and not all("{" + s + "}" in text for s in spec["slots"]):
                continue
        elif "{" in text or "}" in text:
            continue
        try:
            got = blind(args, spec, text, seed)
        except Exception:
            continue
        out.append({"question": spec["id"], "intended": label, "between": brief.get("between"), "text": text, "blind": got,
                    "kept": all(got.get(k) == v for k, v in want.items() if v is not None),
                    "model": args.model, "prompt_hash": digest, "seed": seed, "brief": {k: brief[k] for k in ("length", "voice", "detail")},
                    **({"examples": {"written_by": args.model, "shown": len(examples)}} if examples else {})})
    return out


def own_rows(rows: list[dict], model: str, where: str) -> list[dict]:
    """The kept rows of one writer's file, refused unless every one was written by that writer and none was written
    while shown another model's texts. Top-up examples come from these rows, so no other model's text (the 1017
    bank's, say) can reach the writer through them."""
    foreign = [r for r in rows if r.get("model") != model or (r.get("examples") or {}).get("written_by", model) != model]
    if foreign:
        raise SystemExit(f"{where}: {len(foreign)} rows were not written by {model} alone (first: {foreign[0].get('model')!r}, "
                         f"examples by {(foreign[0].get('examples') or {}).get('written_by')!r}); one file per writer, and its "
                         "examples are its own")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base_url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--only", default="", help="an app name or a question id prefix")
    ap.add_argument("--target", type=int, default=60, help="kept texts per question and label")
    ap.add_argument("--max_written", type=int, default=0, help="stop a label after this many written texts (default 6 x target)")
    ap.add_argument("--examples", type=int, default=0, help="top-up: show the writer this many kept texts of the label")
    ap.add_argument("--rounds", type=int, default=30, help="top-up: at most this many more rounds per label")
    ap.add_argument("--rewrite", action="append", default=[], help="question id (or prefix) whose kept texts and stats are discarded first")
    ap.add_argument("--refill", action="store_true", help="each label's target is the count it has now, before rows that fail the rules are dropped")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=300.0)
    args = ap.parse_args()
    registered = {w["model"] for w in bank.WRITERS.values()}
    if args.model in registered and args.model != bank.WRITERS[bank.writer()]["model"]:  # one file per writer model
        raise SystemExit(f"--model {args.model} is not the {bank.writer()} bank's writer {bank.WRITERS[bank.writer()]['model']}; "
                         "set HALO_TEXT_BANK to the writer you mean")
    cap = args.max_written or 6 * args.target
    judged = judged_text_check.judged_for_bank()

    specs = [s for qid, s in sorted(bank.SPECS.items()) if qid.startswith(args.only)]
    for app in sorted({s["id"].split(".")[0] for s in specs}):
        file, stats_file = bank.path(app), bank.path(app).with_suffix(".stats.json")
        file.parent.mkdir(parents=True, exist_ok=True)
        kept = [json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []
        kept = own_rows(kept, args.model, str(file))
        stats = json.loads(stats_file.read_text()) if stats_file.exists() else {}
        mine = [s for s in specs if s["id"].split(".")[0] == app]
        had = {(s["id"], label): sum(1 for r in kept if r["question"] == s["id"] and r["intended"] == label) for s in mine for label in bank.labels(s)}
        if args.rewrite:
            gone = lambda qid: any(qid.startswith(prefix) for prefix in args.rewrite)  # noqa: E731
            kept = [r for r in kept if not gone(r["question"])]
            stats = {k: v for k, v in stats.items() if not gone(k.split("|")[0])}
        taken = {bank.norm(t) for s in mine for t in bank.eval_texts(s)}
        long_ones = [t for t in taken if len(t) >= 20]

        def borrowed(text: str) -> bool:
            """The text is a hand-written one, or has one inside it."""
            n = bank.norm(text)
            return n in taken or any(t in n for t in long_ones)

        def shares(row: dict) -> bool:
            """The text shares a sentence or a six-word run with a judged text of a dev or held-out item."""
            return bool(judged_text_check.bank_shared(row["text"], bank.SPECS[row["question"]], judged))

        before = len(kept) if not args.rewrite else -1  # a rewrite always saves the file
        kept = [r for r in kept if not borrowed(r["text"])]
        if before > len(kept):
            print(f"{app}: dropped {before - len(kept)} kept texts that repeat a hand-written one", flush=True)
        for row in [r for r in kept if shares(r)]:
            kept.remove(row)
            st = stats.setdefault(f"{row['question']}|{row['intended']}", {"written": 0, "kept": 0, "blind": {}})
            st["kept"] = max(0, st.get("kept", 0) - 1)
            st["shared_with_judged"] = st.get("shared_with_judged", 0) + 1
            print(f"{app}: dropped a kept text of {row['question']}|{row['intended']} that shares wording with a judged text", flush=True)
        start_written = {k: v.get("written", 0) for k, v in stats.items()}

        def target(spec, label) -> int:
            return had[spec["id"], label] if args.refill else args.target

        def limit(spec, label) -> int:
            """Written texts after which a label is given up. A refill gets room in proportion to what is missing."""
            key = f"{spec['id']}|{label}"
            return start_written.get(key, 0) + 40 * (had[spec["id"], label] - count0[spec["id"], label]) if args.refill else cap

        seen = {(r["question"], bank.norm(r["text"])) for r in kept}
        todo = [(s, label) for s in mine for label in bank.labels(s)]

        def count(spec, label):
            return sum(1 for r in kept if r["question"] == spec["id"] and r["intended"] == label)

        count0 = {(s["id"], label): count(s, label) for s, label in todo}

        round_no = max((v.get("rounds", 0) for v in stats.values()), default=0)
        if args.examples:  # top-up rounds get their own seeds, also when a top-up is resumed
            round_no += 1000 + max((v.get("topup", {}).get("rounds", 0) for v in stats.values()), default=0)
        while True:
            def is_open(s, label):
                st = stats.get(f"{s['id']}|{label}", {})
                if count(s, label) >= target(s, label):
                    return False
                if args.examples:  # a top-up has its own round limit and needs kept texts to show
                    return count(s, label) > 0 and st.get("topup", {}).get("rounds", 0) < args.rounds
                return st.get("written", 0) < limit(s, label)

            open_ = [(s, label) for s, label in todo if is_open(s, label)]
            if not open_:
                if before != len(kept):
                    file.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in kept))
                    stats_file.write_text(json.dumps(dict(sorted(stats.items())), indent=1, sort_keys=True) + "\n")
                break
            jobs = [(s, label, round_no * 16 + k) for s, label in open_
                    for k in range(max(1, min(4, (target(s, label) - count(s, label) + BATCH - 1) // BATCH)))]
            with ThreadPoolExecutor(args.jobs) as pool:
                shown = {(s["id"], label): tuple(r["text"] for r in kept if r["question"] == s["id"] and r["intended"] == label) for s, label in open_}
                for (s, label, _), got in zip(jobs, pool.map(lambda j: one_batch(args, j[0], j[1], j[2], shown[j[0]["id"], j[1]]), jobs)):
                    st = stats.setdefault(f"{s['id']}|{label}", {"written": 0, "kept": 0, "blind": {}})
                    if args.examples:
                        st = st.setdefault("topup", {"written": 0, "kept": 0, "blind": {}, "rounds": 0})
                    for row in got:
                        st["written"] += 1
                        answer = str(row["blind"].get("answer"))
                        st["blind"][answer] = st["blind"].get(answer, 0) + 1
                        key = (row["question"], bank.norm(row["text"]))
                        passed = row.pop("kept") and key not in seen and not borrowed(row["text"])
                        if passed and shares(row):
                            st["shared_with_judged"] = st.get("shared_with_judged", 0) + 1
                        elif passed and count(s, label) < target(s, label):
                            seen.add(key)
                            kept.append(row)
                            st["kept"] += 1
                    if not got:
                        st["written"] += 1  # a failed batch still counts toward the cap, so a broken label cannot loop for ever
            round_no += 1
            if args.examples:
                for s, label in open_:
                    stats[f"{s['id']}|{label}"]["topup"]["rounds"] += 1
            else:
                for st in stats.values():
                    st["rounds"] = round_no
            kept.sort(key=lambda r: (r["question"], r["intended"]))
            file.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in kept))
            stats_file.write_text(json.dumps(dict(sorted(stats.items())), indent=1, sort_keys=True) + "\n")
            done = sum(1 for s, label in todo if count(s, label) >= target(s, label))
            print(f"{app}: round {round_no}, {len(kept)} texts kept, {done}/{len(todo)} labels at target", flush=True)
        for s, label in todo:
            st = stats.get(f"{s['id']}|{label}", {})
            print(f"  {s['id']:24} {label:18} kept {count(s, label):3} of {st.get('written', 0):4} written  blind {st.get('blind', {})}"
                  + (f"  top-up {st['topup']}" if st.get("topup") else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
