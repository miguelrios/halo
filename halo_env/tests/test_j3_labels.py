"""J3-LABELS (R20): a stratified 50/50 unclear/ambiguous over the J3 rows, P's verbatim same-family descriptions on half
the eligible choice rows, and the probe under five renderings. Expected counts are chosen from the ruling, not read off
the implementation: 917/917 rows, 42 open and 60 clear per rendering, every cell within one."""

import collections
import hashlib
import json
import re

import pytest

from halo_env import j3_labels as jl
from halo_env import r4bank_guard

ROWS = jl.ROWS
PROBE = jl.PROBE
pytestmark = pytest.mark.skipif(not (ROWS.is_file() and PROBE.is_file() and jl.TRAJECTORIES.is_file()), reason="results/ is not checked out")


def rows():
    return [json.loads(line) for line in ROWS.read_text().splitlines()]


def probe():
    return [json.loads(line) for line in PROBE.read_text().splitlines()]


@pytest.fixture(scope="module")
def pool():
    return jl.p_pool()


@pytest.fixture(scope="module")
def info(pool):
    return jl.assign_rows(rows(), pool[0])


def options(row):
    return re.findall(r"^([A-Z])\. ([^:\n]+)(?:: (.*))?$", row["messages"][1]["content"], re.M)


def test_the_strata_of_the_file():
    s = [jl.parse_row(r) for r in rows()]
    assert collections.Counter(x["source"] for x in s) == {"choice": 1000, "yesno": 834}
    assert sum(x["class"] == "open" for x in s) == 568  # rows whose answer is the abstention option
    assert {x["form"] for x in s if x["source"] == "yesno"} == {"meanings", "bare"}


def test_halves_split_every_cell_within_one_and_the_whole_within_one():
    cells = {("c", n): [f"id/{n}/{i}" for i in range(n)] for n in range(1, 12)}
    got = jl.halves(cells, "u", "a", "label")
    assert got == jl.halves(cells, "u", "a", "label")
    for ids in cells.values():
        c = collections.Counter(got[i] for i in ids)
        assert abs(c["u"] - c["a"]) <= 1
    total = collections.Counter(got.values())
    assert abs(total["u"] - total["a"]) <= 1 and sum(total.values()) == sum(range(1, 12))
    interleaved = {("a", "x"): ["p"], ("b", "y"): ["r"], ("c", "x"): ["q"], ("d", "y"): ["s"]}
    plain = jl.halves(interleaved, "u", "a", "label")
    assert plain["p"] == plain["q"]  # by the whole alone, group x gets one side twice
    by_margin = jl.halves(interleaved, "u", "a", "label", margin=lambda c: c[1])
    assert by_margin["p"] != by_margin["q"] and by_margin["r"] != by_margin["s"]  # each margin group within one
    ids = cells[("c", 4)]
    order = sorted(ids, key=lambda i: hashlib.sha256(f"j3-label-v2|label|{i}".encode()).hexdigest())
    assert [got[i] for i in order][0::2] == [got[order[0]]] * 2  # alternating in hash order


def test_rows_are_917_917_and_balanced_inside_every_cell(info):
    assert collections.Counter(s["label"] for s in info.values()) == {"unclear": 917, "ambiguous": 917}
    cells = collections.defaultdict(collections.Counter)
    for s in info.values():
        cells[(s["source"], s["class"], s["slot"], s["answer"], s["form"], s["kind"], s["p_word"])][s["label"]] += 1
    assert all(abs(c["unclear"] - c["ambiguous"]) <= 1 for c in cells.values())
    coarse = collections.defaultdict(collections.Counter)  # R20: the label balanced across description kind and P's word
    for s in info.values():
        coarse[(s["source"], s["kind"], s["p_word"])][s["label"]] += 1
    assert all(abs(c["unclear"] - c["ambiguous"]) <= 1 for c in coarse.values()), coarse
    for key in ("source", "class", "kind", "p_word", "answer", "slot", "form"):  # every margin within the number of cells
        by = collections.defaultdict(collections.Counter)
        for s in info.values():
            by[s[key]][s["label"]] += 1
        for value, c in by.items():
            n_cells = sum(1 for k in cells if k[("source", "class", "slot", "answer", "form", "kind", "p_word").index(key)] == value)
            assert abs(c["unclear"] - c["ambiguous"]) <= n_cells, (key, value, c)


def test_descriptions_are_canonical_or_a_verbatim_p_string_of_the_same_non_held_out_family(info, pool):
    strings, _ = pool
    held = {s["family"] for s in info.values() if s["family"] and r4bank_guard.named_procedure({"f": s["family"]})}
    assert len(held) == 54
    assert not held & set(strings)
    for rid, s in info.items():
        if s["source"] == "yesno" or s["family"] in held:
            assert s["kind"] == "canonical" and s["description"] == jl.CANONICAL
        if s["kind"] == "p_string":
            assert s["description"] in strings[s["family"]]
    kinds = collections.Counter((s["kind"], s["why"]) for s in info.values() if s["source"] == "choice")
    assert kinds[("canonical", "R4BANK held-out procedure's family")] == 500
    eligible = kinds[("p_string", None)] + kinds[("canonical", "drawn canonical")]
    assert eligible == 500 - kinds[("canonical", "no P description in the family")] and abs(kinds[("p_string", None)] - eligible / 2) <= 1


def test_the_p_strings_are_verbatim_in_the_scripts_they_came_from(pool):
    strings, _ = pool
    scripts = collections.defaultdict(str)
    for line in jl.TRAJECTORIES.read_text().splitlines():
        t = json.loads(line)
        if "meta" not in t:
            scripts[t["family_id"]] += t["record"].get("script") or ""
    for family, texts in strings.items():
        for text in texts:
            assert f'"{text}"' in scripts[family] or f"'{text}'" in scripts[family]


def test_script_descriptions_take_plain_literals_of_sent_labels_only():
    script = """
      x({ criteria: { yes: "a", unclear: "Two fit equally.", } });
      y({ criteria: { no: 'b', ambiguous: 'Cannot be told.' } });
      z({ criteria: { unclear: `T ${v}` } }); w({ criteria: { unclear: DESC } });
      e({ criteria: { unclear: "It\\'s open" } }); n({ criteria: { unclear: "" } });
      o({ criteria: { open: "Still open." } }); s({ unclear: "not in a criteria object" });
    """
    found, refused = jl.script_descriptions(script, {"unclear", "ambiguous", "open"})
    assert found == ["Two fit equally.", "Cannot be told."]
    assert refused == {"not a plain one-line literal": 2, "empty": 1}  # DESC and the escaped one; the template's ${} braces
    # put its object outside the no-nested-braces rule, so it is never read at all
    found, refused = jl.script_descriptions(script, {"unclear"})
    assert found == ["Two fit equally."] and refused["label never sent to the judge"] == 1


def test_a_held_out_family_and_a_dev_trajectory_are_kept_out(tmp_path):
    proc = r4bank_guard.procedures()[0]
    traj = lambda family, split="train": json.dumps({"family_id": family, "split": split, "record": {  # noqa: E731
        "script": 'c({ criteria: { unclear: "Fits two." } })',
        "runs": [{"judge_calls": [{"questions": {"q": {"type": "choice", "options": ["a", "unclear"]}}}]}]}})
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join([traj(proc + "__v1"), traj("gen.x.y__z")]) + "\n")
    strings, counts = jl.p_pool(p)
    assert strings == {"gen.x.y__z": ["Fits two."]} and counts["held_out_families"] == 1
    p.write_text(traj("gen.x.y__z", "dev") + "\n")
    with pytest.raises(ValueError, match="train"):
        jl.p_pool(p)


def test_a_row_changes_in_its_abstention_line_only(info):
    for before in rows()[::23]:
        s = info[before["id"]]
        after = jl.relabel_row(before, s["label"], s["description"])
        assert after["messages"][2] == before["messages"][2] and after["messages"][0] == before["messages"][0]
        a, b = options(before), options(after)
        assert [x[0] for x in a] == [x[0] for x in b]
        for x, y in zip(a, b):
            assert y == ((x[0], s["label"], s["description"]) if x[1] == "unclear" else x)
        strip = lambda r: [line for line in r["messages"][1]["content"].splitlines() if not re.match(r"^[A-Z]\. ", line)]  # noqa: E731
        assert strip(after) == strip(before)


def test_the_one_row_whose_record_says_unclear_keeps_that_word():
    before = next(r for r in rows() if r["messages"][1]["content"].count("unclear") == 2)
    after = jl.relabel_row(before, "ambiguous")
    assert after["messages"][1]["content"].count("unclear") == 1 and "budget line remains unclear" in after["messages"][1]["content"]


SEEN = "A P string from the rows: does not settle it."
BUILT = {"judge-rows.jsonl": "2cc69b599b1884a2b1d0a64c583a0a04ebd62eeb2c492a727966978d68023e08",  # 0d38d0a, as ruled
         "yesno-probe.unclear.jsonl": "6baf0c86992a74fbb2617f588840c54c89b279574d97ac16e163854c33f8c50f",
         "yesno-probe.ambiguous.jsonl": "fb0dae1c73b014940b45671d2cbd195da45826f70af32349ad4a123d9b78396d",
         "yesno-probe.unsure.jsonl": "6601dc70b024c683f93e0731fb3a534a11821ec8ee9a8b75e8e99f1ccacc9476",
         "yesno-probe.unclear-bare.jsonl": "1323870fbcf8bc794fb975c4119abd4ae4b0379ef81430fd6cafd6c94434c26b",
         "yesno-probe.ambiguous-bare.jsonl": "a08c42a67d43e6e9fcc4cc37e042b5dd29e09abf8a1994f90114cac70728b789"}


def test_the_seven_probe_renderings():
    src = probe()
    assert list(jl.RENDERINGS) == ["unclear", "ambiguous", "unsure", "unclear-bare", "ambiguous-bare", "unclear-seen", "ambiguous-seen"]
    for name, (label, description, binding) in jl.RENDERINGS.items():
        out = [jl.render_probe(i, name, seen=SEEN) for i in src]
        assert collections.Counter(i["class"] for i in out) == {"open": 42, "clear": 60}
        for before, after in zip(src, out):
            (qb,), (qa,) = before["request"]["questions"].values(), after["request"]["questions"].values()
            assert list(qa["criteria"]) == [label if k == "unclear" else k for k in qb["criteria"]]  # same slot
            assert qa["criteria"][label] == {"bare": "", "seen": SEEN, "canonical": jl.CANONICAL}[description]
            assert {k: v for k, v in qa["criteria"].items() if k != label} == {k: v for k, v in qb["criteria"].items() if k != "unclear"}
            assert after["truth"] == (label if before["truth"] == "unclear" else before["truth"])
            assert after["id"] == f"{before['id']}#{name}" and after["source_id"] == before["id"]
            assert after["abstain"] == label and after["binding"] is binding and after["rendering"] == name
            assert after["request"]["state"] == before["request"]["state"] and after["kind"] == before["kind"]
    assert [n for n, (_, _, b) in jl.RENDERINGS.items() if b] == ["unclear", "ambiguous"]
    assert {n: r[:2] for n, r in jl.RENDERINGS.items() if r[1] == "seen"} == {"unclear-seen": ("unclear", "seen"), "ambiguous-seen": ("ambiguous", "seen")}
    with pytest.raises(ValueError, match="needs the seen P string"):
        jl.render_probe(src[0], "unclear-seen")


def test_dev_ids_are_refused():
    with pytest.raises(ValueError, match="not a train family"):
        jl.check_train_id("judge/composed/billing.expense_categorize/x/1/category")
    with pytest.raises(ValueError, match="a dev id"):
        jl.check_train_id("probe/dev/whatever")


def test_p_word_and_a_family_with_no_p_string(pool):
    assert [jl.p_word(t) for t in ("It is genuinely Ambiguous.", "Truly unclear.", "Unclear, even ambiguous.", "Fits two.")] == \
        ["ambiguous", "unclear", "both", "neither"]
    strings = dict(pool[0])
    gone = sorted(strings)[0]
    del strings[gone]
    info = jl.assign_rows(rows(), strings)
    mine = [s for s in info.values() if s["family"] == gone]
    assert mine and all(s["kind"] == "canonical" and s["why"] == "no P description in the family" for s in mine)


def test_build_writes_every_file_with_its_sha_and_reproduces(tmp_path):
    m = jl.build(tmp_path)
    assert m["rows"]["by_label"] == {"ambiguous": 917, "unclear": 917}
    assert m["rows"]["sha256"] == hashlib.sha256((tmp_path / "judge-rows.jsonl").read_bytes()).hexdigest()
    for name, p in m["probe"].items():
        assert p["sha256"] == hashlib.sha256((tmp_path / p["file"]).read_bytes()).hexdigest() and p["by_class"] == {"open": 42, "clear": 60}
    assert len({p["sha256"] for p in m["probe"].values()}) == 7
    out_rows = [json.loads(line) for line in (tmp_path / "judge-rows.jsonl").read_text().splitlines()]
    assert [r["id"] for r in out_rows] == [r["id"] for r in rows()]
    assert not any(re.search(r"^[A-Z]\. (unsure|unclear|ambiguous)$", r["messages"][1]["content"], re.M) for r in out_rows)  # never bare
    assert not any(re.search(r"^[A-Z]\. unsure\b", r["messages"][1]["content"], re.M) for r in out_rows)
    assert m["alternative_considered"]["share_by_prompt_wording"] == {"ambiguous": 0.6471, "unclear": 0.3529}
    again = tmp_path / "again"
    jl.build(again)
    assert all((again / f).read_bytes() == (tmp_path / f).read_bytes() for f in ["judge-rows.jsonl", "manifest.json"] + [p["file"] for p in m["probe"].values()])


def test_the_unclear_rendering_is_the_old_probe_byte_for_byte_but_the_id_suffix_and_added_keys():
    added = ("source_id", "abstain", "rendering", "binding")
    for before in probe():
        after = jl.render_probe(before, "unclear")
        assert after["id"] == before["id"] + "#unclear"
        rest = {k: v for k, v in after.items() if k not in added and k != "id"}
        assert json.dumps(rest, ensure_ascii=False) == json.dumps({k: v for k, v in before.items() if k != "id"}, ensure_ascii=False)


def test_the_manifest_records_siblings_per_description_kind_and_the_held_out_counts(tmp_path):
    m = jl.build(tmp_path)
    assert m["rows"]["choice_by_kind_sibling"] == {"canonical": {"False": 250, "True": 500}, "p_string": {"False": 250}}
    assert "p_share" not in m and any("500/500" in a for a in m["alternatives_considered_not_used"])
    held = m["p_pool"]["in_held_out_families_counted_not_read"]
    assert m["p_pool"]["held_out_families"] == 54 and held["strings_not_used"] > 0


def test_the_rows_and_the_five_ruled_renderings_are_the_committed_bytes_and_the_seen_string_is_the_rows_most_used(tmp_path):
    """Lead 17:56: two report-only renderings carry ONE P string that is in the training rows (the most used, verbatim)
    under unclear and ambiguous. Adding them changes no byte of the rows or of the five ruled renderings."""
    m = jl.build(tmp_path)
    assert {f: hashlib.sha256((tmp_path / f).read_bytes()).hexdigest() for f in BUILT} == BUILT
    uses = collections.Counter(d for r in (tmp_path / "judge-rows.jsonl").read_text().splitlines()
                               for d in re.findall(r"^[A-Z]\. (?:unclear|ambiguous): (.*)$", json.loads(r)["messages"][1]["content"], re.M))
    del uses[jl.CANONICAL]
    (top, n), (_, second) = uses.most_common(2)
    assert n > second  # one most-used string: no tie to break on these rows
    seen = m["seen_p_string"]
    assert seen["string"] == top and seen["uses_in_rows"] == n and seen["family"] in jl.p_pool()[0]
    assert top in jl.p_pool()[0][seen["family"]]
    for name in ("unclear-seen", "ambiguous-seen"):
        p = m["probe"][name]
        assert (p["description"], p["binding"]) == ("seen", False)
        items = [json.loads(line) for line in (tmp_path / p["file"]).read_text().splitlines()]
        assert all(next(iter(i["request"]["questions"].values()))["criteria"][p["label"]] == top for i in items)


def test_jsonl_readers_keep_a_line_separator_inside_a_reply(tmp_path):
    """Writers use ensure_ascii=False, so U+2028, U+2029 and U+0085 reach the file raw; str.splitlines() splits there."""
    odd = "Fits two. Or none. \u0085"
    p = tmp_path / "rows.jsonl"
    p.write_text("".join(json.dumps({"id": i, "text": odd}, ensure_ascii=False) + "\n" for i in range(2)))
    assert [r["text"] for r in jl._jsonl(p)] == [odd, odd]
    t = tmp_path / "t.jsonl"
    t.write_text(json.dumps({"family_id": "gen.x.y__z", "split": "train", "messages": [{"role": "assistant", "content": odd}],
                             "record": {"script": 'c({ criteria: { unclear: "Fits two." } })', "runs": [{"judge_calls": [
                                 {"questions": {"q": {"type": "choice", "options": ["a", "unclear"]}}}]}]}}, ensure_ascii=False) + "\n")
    assert jl.p_pool(t)[0] == {"gen.x.y__z": ["Fits two."]}
