"""Rung-3 yes / no / unclear texts: write them with 1017, admit them with the current blind check, build the rows.

    PYTHONPATH=worlds:halo_env:bridge python worlds/tools/j3_texts.py draft --base_url http://HOST/v1 --model deepseek-ai/DeepSeek-V4.1-Flash-1017
    PYTHONPATH=worlds:halo_env:bridge python worlds/tools/j3_texts.py admit --cache <scratch dir for the embedding weights>

`draft` sends each writing job of `j3_rows.writer_prompts` once (temperature 1.0), then asks the same model the
question about each text blind at temperature 0 with the check `write_train_texts.py` uses, imported unchanged:
`blind_prompt(question, {"yes": "The text says so.", "no": "The text does not say so."}, text)`. Every draft and its
blind answer is appended to `results/j3rows/yesno-drafts.jsonl`; a job already in the file is not sent again.

`admit` calls no model. A draft is admitted when, in this order:
1. it is a usable text (8 to 700 characters, no braces) and the blind answer is the class its brief was written to;
2. it is not the same text (bank.norm) as an earlier admitted one;
3. it shares no sentence and no six-word run with a dev, held-out or v3 judged text (the frozen matcher's bank rule);
4. its cosine is under 0.85 against every dev and v3 judged text and every stripped core (SEMANTIC-PIN.md).
Each question, class and kind then takes its first admitted texts in draft order, up to the count the spec sets, and
`j3_rows.slots` / `j3_rows.probe_slots` assign option orders by the shortfall rule. Nothing is refilled.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import j3_rows  # noqa: E402
from j3_rows import OUT, UNCLEAR, WORK, matcher, sha  # noqa: E402

from halo_worlds import bank  # noqa: E402

TEACHER = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
BLIND_OPTIONS = {"yes": "The text says so.", "no": "The text does not say so."}  # as write_train_texts.blind asks a yes/no question
DRAFTS = OUT / "yesno-drafts.jsonl"
TRIES = 3


def job_seed(job_id: str) -> int:
    return int(sha(job_id)[:8], 16) % (2**31 - 1) + 1


def clean(text) -> str | None:
    """The writer's own tidy-up of a draft (`write_train_texts.one_batch`); None for an unusable one."""
    if not isinstance(text, str) or not 8 <= len(text) <= 700:
        return None
    text = re.sub(r"\s*—\s*", ", ", text).translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2013: "-"}).strip()
    return None if "{" in text or "}" in text else text


def run_job(args, wtt, job: dict, question: dict) -> dict:
    seed = job_seed(job["id"])
    out = {"job": job["id"], "split": job["split"], "question": job["question"], "truth": job["truth"], "kind": job["kind"], "asked": job["texts"],
           "seed": seed, "prompt_sha256": sha(job["system"] + "\n" + job["user"]), "model": args.model, "texts": [], "error": None}  # fmt: skip
    texts = None
    for _ in range(TRIES):
        try:
            texts = wtt.parse(wtt.chat(args, [{"role": "system", "content": job["system"]}, {"role": "user", "content": job["user"]}], 1.0, seed))
            assert isinstance(texts, list)
            break
        except Exception as error:  # the same request again: a failed call is not another draft
            out["error"], texts = type(error).__name__, None
    if texts is None:
        return out
    out["error"] = None
    for n, raw in enumerate(texts[: job["texts"]]):
        text = clean(raw)
        entry = {"n": n, "text": text if text is not None else (raw if isinstance(raw, str) else None), "blind": None, "status": "ok" if text is not None else "unusable"}
        if text is not None:
            for _ in range(TRIES):
                try:
                    entry["blind"] = wtt.parse(wtt.chat(args, [{"role": "user", "content": wtt.blind_prompt(question["question"], BLIND_OPTIONS, text)}], 0.0, seed)).get("answer")
                    entry["status"] = "ok"
                    break
                except Exception as error:
                    entry["status"] = f"blind_error:{type(error).__name__}"
        out["texts"].append(entry)
    return out


def draft(args) -> int:
    import write_train_texts as wtt

    if args.model != TEACHER:
        raise SystemExit(f"--model must be {TEACHER}")
    spec = j3_rows.load_spec()
    by_id = {q["id"]: q for q in spec["questions"]}
    jobs = j3_rows.writer_prompts(spec, top_up=True)
    done = {json.loads(line)["job"] for line in DRAFTS.read_text().splitlines()} if DRAFTS.exists() else set()
    todo = [job for job in jobs if job["id"] not in done][: args.limit or None]
    lock = threading.Lock()
    print(f"{len(jobs)} jobs, {len(done)} done, sending {len(todo)}", flush=True)

    def one(job):
        result = run_job(args, wtt, job, by_id[job["question"]])
        if result["error"] is None:  # a job that never got an answer stays unsent, for the next run
            with lock, DRAFTS.open("a") as handle:
                handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
        return result

    failed = 0
    with ThreadPoolExecutor(args.jobs) as pool:
        for i, result in enumerate(pool.map(one, todo)):
            failed += result["error"] is not None
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(todo)} jobs, {failed} without an answer", flush=True)
    print(f"done: {len(todo) - failed} written, {failed} without an answer", flush=True)
    return 0 if not failed else 1


def read_drafts(spec: dict) -> list[dict]:
    """The draft file in the order of the writing jobs (the file itself is in completion order)."""
    by_job = {}
    for line in DRAFTS.read_text().splitlines():
        row = json.loads(line)
        assert row["job"] not in by_job and row["model"] == TEACHER, row["job"]
        by_job[row["job"]] = row
    jobs = j3_rows.writer_prompts(spec, top_up=True)
    for job in jobs:
        if job["id"] in by_job:
            assert by_job[job["id"]]["prompt_sha256"] == sha(job["system"] + "\n" + job["user"]), f"{job['id']}: written to another prompt"
    return [by_job[job["id"]] for job in jobs if job["id"] in by_job], len(jobs)


def admit(args) -> int:
    import judge_rows

    spec = j3_rows.load_spec()
    by_id = {q["id"]: q for q in spec["questions"]}
    drafts, n_jobs = read_drafts(spec)
    judged, _ = j3_rows.judged_index(bank_rule=True)
    rule = {"run_words": matcher.BANK_RUN_WORDS, "run_real_words": matcher.BANK_RUN_REAL_WORDS}
    stage = collections.Counter()  # (split, truth, kind, stage) -> texts
    seen: set[str] = set()
    passed: list[dict] = []
    for job in drafts:
        cell = (job["split"], job["truth"], job["kind"])
        stage[(*cell, "asked")] += job["asked"]
        stage[(*cell, "returned")] += len(job["texts"])
        for entry in job["texts"]:
            if entry["status"] != "ok":
                stage[(*cell, "unusable_or_no_blind_answer")] += 1
                continue
            stage[(*cell, f"blind_{entry['blind'] if entry['blind'] in j3_rows.YESNO else 'other'}")] += 1
            if entry["blind"] != job["truth"]:
                continue
            stage[(*cell, "blind_agrees")] += 1
            norm = bank.norm(entry["text"])
            if norm in seen:
                stage[(*cell, "duplicate")] += 1
                continue
            seen.add(norm)
            if matcher.fragments(entry["text"], **rule) & judged.keys():
                stage[(*cell, "shares_judged_text")] += 1
                continue
            passed.append({"id": f"{job['job']}#{entry['n']}", "split": job["split"], "question": job["question"], "truth": job["truth"], "kind": job["kind"], "text": entry["text"],
                           "blind": entry["blind"], "seed": job["seed"], "prompt_sha256": job["prompt_sha256"]})  # fmt: skip
    semantic = j3_rows.semantic_check([(t["id"], t["text"]) for t in passed], args.cache, per_candidate=True)
    if not semantic["valid"]:
        raise SystemExit("the semantic check's positive controls do not hold: no verdict")
    admitted, used, every = [], collections.Counter(), collections.Counter()
    for text, over in zip(passed, semantic.pop("over")):
        cell = (text["split"], text["truth"], text["kind"])
        if over:
            stage[(*cell, "semantic_0.85_or_over")] += 1
            continue
        stage[(*cell, "admitted")] += 1
        key = (text["question"], text["truth"], text["kind"])
        every[key] += 1
        want = spec["classes"][text["truth"]]["kinds"][text["kind"]][0]
        if text["split"] == "probe" and text["truth"] != UNCLEAR:
            want = j3_rows.PROBE_CLEAR_KINDS[text["truth"]][text["kind"]]
        if used[key] < want:
            used[key] += 1
            admitted.append(text)
    kept = dict(used)
    pools = collections.defaultdict(list)
    for text in admitted:
        pools[text["question"], text["truth"], text["kind"]].append(text)
    capture = judge_rows.Capture()
    rows, probe, row_texts = [], [], []
    try:
        for split, plan in (("train", j3_rows.slots(spec, kept)), ("probe", j3_rows.probe_slots(spec, kept))):
            taken = collections.Counter()
            for slot in plan:
                key = (slot["question"], slot["truth"], slot["kind"])
                text = pools[key][taken[key]]
                taken[key] += 1
                question = by_id[slot["question"]]
                assert question["split"] == split == text["split"]
                stage[(split, slot["truth"], slot["kind"], "in_file")] += 1
                if split == "probe":
                    probe.append({**j3_rows.probe_row(spec, question, slot, text["text"]), "form": slot["form"], "text_id": text["id"]})
                    continue
                row_texts.append(("judge/j3/" + slot["id"], text["text"]))
                body = j3_rows.render_yesno(capture, spec, question, slot, text["text"])
                provenance = {
                    "kind": "judge-label", "label_by": spec["label_by"], "text_by": TEACHER, "question_by": spec["question_by"], "admitted_by": "write_train_texts.blind_prompt, unchanged, temperature 0",
                    "question_id": question["id"], "key": question["key"], "question_type": "choice", "options": slot["order"], "option": slot["truth"], "unclear": slot["truth"] == UNCLEAR,
                    "text_kind": slot["kind"], "form": slot["form"], "text_id": text["id"], "text_sha256": sha(text["text"]), "writer_seed": text["seed"], "writer_prompt_sha256": text["prompt_sha256"],
                }  # fmt: skip
                rows.append({"id": "judge/j3/" + slot["id"], "source": "brief-label", "teacher_model": TEACHER, "category": "judge", "family_id": question["id"],
                             "messages": [*body["messages"], {"role": "assistant", "content": slot["letter"]}], "tools": "null", "format": "judge-first-token",
                             "prompt_version": "j3-yesno-1", "provenance": json.dumps(provenance, ensure_ascii=False, sort_keys=True)})  # fmt: skip
    finally:
        capture.close()
    assert not {row["family_id"] for row in rows} & {item["question"] for item in probe}
    assert not {json.loads(row["provenance"])["text_sha256"] for row in rows} & {sha(next(iter(item["request"]["state"].values()))) for item in probe}

    def table(pairs) -> dict:
        return dict(sorted(collections.Counter(pairs).items()))

    def by_kind(split: str) -> dict:
        out = {}
        for truth, cls in spec["classes"].items():
            for kind in cls["kinds"]:
                counts = {name: stage[split, truth, kind, name] for name in ("asked", "returned", "blind_yes", "blind_no", "blind_unclear", "blind_other", "blind_agrees", "duplicate",
                                                                            "shares_judged_text", "semantic_0.85_or_over", "admitted", "in_file")}  # fmt: skip
                counts["admission_rate"] = round(counts["admitted"] / counts["returned"], 4) if counts["returned"] else None
                out[f"{truth}/{kind}"] = counts
        return out

    rows_text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    probe_text = j3_rows.probe_file_text(probe)
    # positions are counted on what was serialized: the rows' rendered messages, and the probe file's own bytes sent
    # through the judge adapter (a criteria dict's key order is its letters, so a re-sorted file moves them)
    row_letters = [j3_rows.message_letters(json.loads(line)["messages"][1]["content"]) for line in rows_text.splitlines()]
    probe_read = [json.loads(line) for line in probe_text.splitlines()]
    probe_letters = j3_rows.adapter_letters([item["request"] for item in probe_read])
    probe_position = {cls: table(letters[UNCLEAR] for item, letters in zip(probe_read, probe_letters) if item["class"] == cls) for cls in ("open", "clear")}
    assert [list(next(iter(i["request"]["questions"].values()))["criteria"]) for i in probe_read] == [list(next(iter(i["request"]["questions"].values()))["criteria"]) for i in probe], "the probe file lost its option orders"
    manifest = {
        "name": "j3rows-yesno", "accepted": False, "accepted_when": "the pre-GPU data gate has read these files (V3CONTAM landed at f1b46ca)",
        "specs": {"path": "worlds/tools/j3_yesno_specs.json", "sha256": j3_rows.file_sha(j3_rows.SPECS)}, "drafts": {"file": DRAFTS.name, "sha256": j3_rows.file_sha(DRAFTS), "jobs": len(drafts), "jobs_planned": n_jobs},
        "source": {"name": "brief-label", "means": "the label is the class of the brief the text was written to, fixed at construction; the text is admitted only when the same model's blind answer under the current check agrees",
                   "not": "oracle-label, the source of the choice rows, whose label is the generator's instance.labels"},
        "writer": {"model": TEACHER, "temperature": 1.0}, "keep_check": "write_train_texts.blind_prompt with its yes/no meanings, unchanged, same model, temperature 0 (KEEPCHECK verdict: SHELVE)",
        "train": {"file": "yesno-rows.jsonl", "sha256": sha(rows_text), "rows": len(rows), "by_class": table(json.loads(r["provenance"])["option"] for r in rows),
                  "questions": len({r["family_id"] for r in rows}), "cells": table(f"{n} rows" for n in collections.Counter((r["family_id"], json.loads(r["provenance"])["option"]) for r in rows).values()),
                  "unclear_option_position": table(letters[UNCLEAR] for letters in row_letters),
                  "answer_letter": {truth: table(r["messages"][-1]["content"] for r in rows if json.loads(r["provenance"])["option"] == truth) for truth in j3_rows.YESNO},
                  "by_form": table(json.loads(r["provenance"])["form"] for r in rows), "by_kind": by_kind("train")},  # fmt: skip
        "probe": {"file": "yesno-probe.jsonl", "sha256": sha(probe_text), "items": len(probe), "by_class": table(i["class"] for i in probe), "by_truth": table(i["truth"] for i in probe),
                  "questions": sorted({i["question"] for i in probe}), "unclear_option_position": table(letters[UNCLEAR] for letters in probe_letters),
                  "unclear_option_position_by_class": probe_position, "truth_letter": {truth: table(letters[truth] for item, letters in zip(probe_read, probe_letters) if item["truth"] == truth) for truth in j3_rows.YESNO},
                  "positions_counted_from": "the file's bytes, each request sent through the judge adapter (agentrun_bridge.openai.openai_run_judge) and the letters read off the request it makes",
                  "by_kind": by_kind("probe")},  # fmt: skip
        "open_evidence_by_question": {q["id"]: {"split": q["split"], "admitted": {kind: every[q["id"], UNCLEAR, kind] for kind in spec["classes"][UNCLEAR]["kinds"]},
                                                 "in_file": sum(1 for r in rows if r["family_id"] == q["id"] and json.loads(r["provenance"])["option"] == UNCLEAR)
                                                 + sum(1 for i in probe if i["question"] == q["id"] and i["truth"] == UNCLEAR)} for q in spec["questions"]},
        "semantic": semantic, "lexical": "the frozen matcher's bank rule (sentences and six-word runs) against dev, held-out and v3 judged texts: a sharing draft is refused; counts are in by_kind as shares_judged_text",
        "model_calls_in_admit": 0, "worlds_fingerprint": matcher.worlds_fingerprint(),
    }  # fmt: skip
    body = json.dumps(manifest, indent=1, ensure_ascii=False) + "\n"
    # the same pinned check again over exactly the texts of the rows that train, one per row, bound to the file
    of_rows = {"file": "yesno-rows.jsonl", "sha256": sha(rows_text), **j3_rows.semantic_check(row_texts, args.cache)}
    assert of_rows["candidates"] == len(rows) and [i for i, _ in row_texts] == [r["id"] for r in rows]
    paths = {OUT / "yesno-rows.jsonl": rows_text, OUT / "yesno-probe.jsonl": probe_text, OUT / "yesno-manifest.json": body,
             OUT / "yesno-semantic.json": json.dumps(of_rows, indent=1, ensure_ascii=False) + "\n"}
    if args.check:
        same = all(path.read_text() == text for path, text in paths.items())
        print("admit: byte-equal" if same else "admit: DIFFERS")
        return 0 if same else 1
    for path, text in paths.items():
        path.write_text(text)
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk not in ("top",)} if isinstance(v, dict) else v) for k, v in manifest.items()}, indent=1, ensure_ascii=False))
    return 0


def final(args) -> int:
    """The one judge-rows file judge_sft reads: the choice rows, then the yes / no / unclear rows, each as exactly
    {id, source, messages, tools} (recipe/judge_sft_row.schema.json). A row's metadata stays in the part it came
    from, under the same id."""
    parts, rows = [], []
    for name in ("choice-rows.jsonl", "yesno-rows.jsonl"):
        text = (OUT / name).read_text()
        part = [json.loads(line) for line in text.splitlines()]
        parts.append({"file": name, "sha256": sha(text), "rows": len(part), "sources": dict(sorted(collections.Counter(r["source"] for r in part).items()))})
        for row in part:
            assert row["tools"] == "null" and [m["role"] for m in row["messages"]] == ["system", "user", "assistant"], row["id"]
            rows.append({"id": row["id"], "source": row["source"], "tools": row["tools"],
                         "messages": [{"role": m["role"], "content": m["content"], "thinking": None, "tool_calls": None, "tool_call_id": None} for m in row["messages"]]})  # fmt: skip
    assert len({row["id"] for row in rows}) == len(rows)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    yesno = json.loads((OUT / "yesno-manifest.json").read_text())
    manifest = {
        "name": "j3rows-judge-rows", "file": "judge-rows.jsonl", "sha256": sha(text), "rows": len(rows), "parts": parts,
        "row_schema": "recipe/judge_sft_row.schema.json", "sources": dict(sorted(collections.Counter(r["source"] for r in rows).items())),
        "source_meanings": {"oracle-label": "the label is the generator's instance.labels, read by the verifier's oracle", "brief-label": yesno["source"]["means"]},
        "answers": dict(sorted(collections.Counter(r["messages"][-1]["content"] for r in rows).items())),
        "metadata": "each row's provenance is in its part file under the same id (choice-manifest.json and yesno-manifest.json describe the parts)",
        "accepted": False, "accepted_when": yesno["accepted_when"],
    }  # fmt: skip
    (OUT / "judge-rows.jsonl").write_text(text)
    (OUT / "judge-rows-manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=1))
    return 0


def topup_plan(args) -> int:
    """The one top-up round the lead ruled, written before any new draft: for every open-evidence cell that is not
    full, more drafts for the kinds still short of their count. Same prompts; no admission rule changes."""
    spec = j3_rows.load_spec()
    manifest = json.loads((OUT / "yesno-manifest.json").read_text())
    assert manifest["drafts"]["jobs"] == manifest["drafts"]["jobs_planned"] and not j3_rows.TOPUP.exists()
    kinds = spec["classes"][UNCLEAR]["kinds"]
    cells = []
    for question in spec["questions"]:
        have = manifest["open_evidence_by_question"][question["id"]]["admitted"]
        if all(have[kind] >= count for kind, (count, _) in kinds.items()):
            continue
        per_row = spec["top_up"]["drafts_per_row"][question["split"]]
        cells += [{"question": question["id"], "split": question["split"], "kind": kind, "admitted_before": have[kind], "drafts": count * per_row}
                  for kind, (count, _) in kinds.items() if have[kind] < count]  # fmt: skip
    plan = {"round": 1, "rule": spec["top_up"]["rule"], "from": {"drafts_sha256": manifest["drafts"]["sha256"], "rows_sha256": manifest["train"]["sha256"], "probe_sha256": manifest["probe"]["sha256"]},
            "cells_not_full": len({c["question"] for c in cells}), "kinds_short": len(cells), "drafts": sum(c["drafts"] for c in cells),
            "drafts_by_split": dict(sorted(collections.Counter({s: sum(c["drafts"] for c in cells if c["split"] == s) for s in ("train", "probe")}).items())), "cells": cells}  # fmt: skip
    j3_rows.TOPUP.write_text(json.dumps(plan, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in plan.items() if k != "cells"}, indent=1))
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("draft")
    p.add_argument("--base_url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--timeout", type=int, default=240)
    p.set_defaults(run=draft)
    p = sub.add_parser("admit")
    p.add_argument("--cache", required=True)
    p.add_argument("--check", action="store_true")
    p.set_defaults(run=admit)
    p = sub.add_parser("topup-plan")
    p.set_defaults(run=topup_plan)
    p = sub.add_parser("final")
    p.set_defaults(run=final)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
