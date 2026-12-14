"""The contamination report's measures on synthetic prompts, where the right answer is known by construction: a
same-family row at another seed is template overlap, a copy of a dev item is exact and seed contamination, and a row
that reuses a held-out family's procedure is other-family overlap of a scored eval."""

from __future__ import annotations

import json

from halo_env import contamination as c


def _words(tag: str, n: int) -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


PROC = {fam: _words(fam.replace(".", ""), 60) for fam in ("a.train", "h.held", "d.dev", "b.train")}
SPLIT = {"a.train": "train", "b.train": "train", "h.held": "heldout_family", "d.dev": "dev"}


def _item(fam, seed, run):
    return {"id": f"curated:{fam}/{seed}", "eval": "curated", "family_id": fam, "prompt_seed": seed,
            "text": f"{PROC[fam]} input {_words(run, 2)}"}  # fmt: skip


EVALS = [_item("a.train", 1000000, "x"), _item("h.held", 1000000, "y"), _item("d.dev", 1000000, "z")]


def _row(rid, fam, seed, text):
    return {"set": "sft", "id": rid, "family_id": fam, "prompt_seeds": [seed], "text": text}


def test_template_overlap_is_same_family_and_not_scored():
    rows = [_row("r1", "a.train", 7, f"{PROC['a.train']} input {_words('q', 2)}")]
    rep = c.overlap(rows, EVALS, SPLIT)
    near = rep["near_duplicate"]["0.8"]
    assert near["same family"]["rows"] == 1 and near["same family"]["max"] >= 0.8 and set(near) == {"same family"}
    assert rep["ngram13"] == {"same family": {"rows": 1, "top_pairs": {"a.train -> a.train": 1}}}
    assert set(c.scored(rep).values()) == {0}


def test_a_copied_dev_item_is_exact_and_seed_contamination():
    rows = [_row("r2", "d.dev", 1000000, EVALS[2]["text"])]
    rep = c.overlap(rows, EVALS, SPLIT)
    assert rep["exact"] == [{"row": "r2", "set": "sft", "eval": ["curated:d.dev/1000000"]}]
    assert rep["seed"] == [{"row": "r2", "set": "sft", "eval": ["curated:d.dev/1000000"]}]
    assert c.scored(rep)["exact"] == 1 and c.scored(rep)["seed"] == 1


def test_a_row_reusing_a_held_out_procedure_is_scored_other_family_overlap():
    half = " ".join(PROC["h.held"].split()[:40])
    rows = [_row("r3", "b.train", 9, f"{half} {PROC['b.train']}")]
    rep = c.overlap(rows, EVALS, SPLIT)
    held = rep["near_duplicate"]["0.5"].get("other held-out family")
    assert held is None  # 40 of 60 procedure words, padded with 60 others: Jaccard well under 0.5
    assert rep["ngram13"]["other held-out family"] == {"rows": 1, "top_pairs": {"b.train -> h.held": 1}}
    run = rep["longest_run"]["other held-out family"]["top_pairs"]["b.train -> h.held"]
    assert run["words"] == 40 and run["row"] == "r3" and run["text"].split()[0] == "hheld0"
    assert rep["longest_run"]["other held-out family"]["max_words"] == 40
    assert c.scored(rep)["run>=25 words other held-out family"] == 1
    close = [_row("r4", "b.train", 9, f"{PROC['h.held']} input {_words('w', 2)}")]
    rep = c.overlap(close, EVALS, SPLIT)
    assert rep["near_duplicate"]["0.5"]["other held-out family"]["rows"] == 1
    assert c.scored(rep)["near>=0.5 other held-out family"] == 1


def test_a_13_gram_shared_by_a_train_and_a_held_out_item_counts_for_both():
    shared = _words("s", 13)
    evals = [{**EVALS[0], "text": f"{shared} {EVALS[0]['text']}"}, {**EVALS[1], "text": f"{shared} {EVALS[1]['text']}"}]
    rep = c.overlap([_row("r5", "b.train", 3, f"{shared} {PROC['b.train']}")], evals, SPLIT)
    assert set(rep["ngram13"]) == {"other train family", "other held-out family"}


def test_rows_are_read_from_the_published_shapes(tmp_path):
    sft = tmp_path / "messages.jsonl"
    sft.write_text(json.dumps({"id": "s1", "family_id": "a.train", "provenance": json.dumps({"prompt_seed": 9002}),
                               "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "the task"},
                                            {"role": "assistant", "content": "x"}]}) + "\n")  # fmt: skip
    grpo = tmp_path / "grpo.jsonl"
    grpo.write_text(json.dumps({"id": "g1", "family_id": "b.train", "prompt_seed": "3", "prompt": "a prompt"}) + "\n")
    assert c.sft_rows(sft) == [{"set": "sft", "id": "s1", "family_id": "a.train", "prompt_seeds": [9002], "text": "the task"}]
    assert c.grpo_rows(grpo) == [{"set": "grpo:train", "id": "g1", "family_id": "b.train", "prompt_seeds": ["3"], "text": "a prompt"}]


def test_a_short_shared_phrase_is_counted_by_13_gram_but_not_scored():
    """Generic phrasing every family shares hits the 13-gram count against every family; under 25 words, it isn't scored."""
    frame = _words("frame", 15)
    evals = [{**e, "text": f"{frame} {e['text']}"} for e in EVALS]
    rep = c.overlap([_row("r6", "b.train", 3, f"{frame} {PROC['b.train']}")], evals, SPLIT)
    assert rep["ngram13"]["other held-out family"]["rows"] == 1 and rep["ngram13"]["other dev family"]["rows"] == 1
    assert rep["longest_run"]["other held-out family"]["max_words"] == 15
    assert set(c.scored(rep).values()) == {0}


def test_a_long_run_shared_with_a_dev_family_is_scored_whatever_else_shares_it():
    """The control GRADERPATH's first pre-check found: a policy text a train family and a dev family both carry. The
    curated train items carry it too, so it is in several families' prompts, and it still counts."""
    policy = _words("policy", 98)
    evals = [{**EVALS[0], "text": f"{policy} {EVALS[0]['text']}"}, {**EVALS[2], "text": f"{policy} {EVALS[2]['text']}"}]
    rep = c.overlap([_row("r7", "a.train", 5, f"{PROC['a.train']} {policy}")], evals, SPLIT)
    assert rep["longest_run"]["other dev family"]["max_words"] == 98
    assert c.scored(rep)["run>=25 words other dev family"] == 1


def test_a_teacher_rows_episode_seed_counts_as_its_seed(tmp_path):
    sft = tmp_path / "messages.jsonl"
    sft.write_text(json.dumps({"id": "t1", "family_id": "d.dev", "provenance": json.dumps({"prompt_seed": 8000, "episode_prompt_seed": 1000000}),
                               "messages": [{"role": "user", "content": "other words entirely"}]}) + "\n")  # fmt: skip
    rep = c.overlap(c.sft_rows(sft), EVALS, SPLIT)
    assert rep["seed"] == [{"row": "t1", "set": "sft", "eval": ["curated:d.dev/1000000"]}]


def test_two_short_pieces_with_a_gap_are_not_one_long_run():
    held = PROC["h.held"].split()
    rows = [_row("r8", "b.train", 3, f"{' '.join(held[:20])} {_words('gap', 30)} {' '.join(held[30:50])}")]
    rep = c.overlap(rows, EVALS, SPLIT)
    assert rep["longest_run"]["other held-out family"]["max_words"] == 20
    assert c.scored(rep)["run>=25 words other held-out family"] == 0


def test_tool_declarations_an_app_shares_are_not_a_run():
    decls = "\nNested tools:\n" + _words("decl", 300)
    evals = [{**e, "text": e["text"] + decls} for e in EVALS]
    rep = c.overlap([_row("r9", "b.train", 3, PROC["b.train"] + decls)], evals, SPLIT)
    assert rep["ngram13"]["other held-out family"]["rows"] == 1
    assert "other held-out family" not in rep["longest_run"] and c.scored(rep)["run>=25 words other held-out family"] == 0
