"""SPAN-PANEL (recipe/span_panel.py): the held-out rows of the real gate dose, their trained positions and the positions
of the text the gate edit inserted.

The edit-span tests need HALO_NODE (the pinned editor runs in Node). The token tests also need HALO_ROOT and the pinned
revision's tokenizer and config files (the HF cache); no GPU, no weights. They read the committed gate dose
(recipe/qwen3.8-27b/data/gate-dose) and the gate selection it was built from, which the work repository keeps under
results/ and the fork does not ship (there they skip)."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

import pytest

RECIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe_load  # noqa: E402
WORK = RECIPE.parent
DOSE = RECIPE / "qwen3.8-27b" / "data" / "gate-dose"
SELECT = WORK / "results" / "lane-pareto" / "gate" / "select-clean"  # the clean gate dose's selection

needs_node = pytest.mark.skipif(not os.environ.get("HALO_NODE") or not SELECT.is_dir(),
                                reason="set HALO_NODE to node >= 22.19, in the work repository (the selection is not shipped)")
needs_halo = pytest.mark.skipif(not (os.environ.get("HALO_ROOT") and os.environ.get("HALO_NODE")) or not SELECT.is_dir(),
                                reason="set HALO_ROOT and HALO_NODE, in the work repository (the selection is not shipped)")

sp = recipe_load.load("span_panel", RECIPE / "span_panel.py")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _targets() -> list[dict]:
    return [json.loads(x) for x in (SELECT / "targets.jsonl").read_bytes().decode().split("\n") if x.strip()]


# The inserted text, as review 2040a counts it: the opening parenthesis with the confidence condition and fallback, and
# the closing parenthesis; never the original read.
OPEN = re.compile(r'^\((?:[A-Za-z_$][\w$]*)(?:\??\.[A-Za-z_$][\w$]*)*\.confidence < 0\.5 \? "unclear" : $')


@needs_node
def test_the_inserted_text_is_the_edit_and_removing_it_gives_the_original():
    for t in _targets()[:12]:
        ranges, sites = sp.inserted_ranges(t)
        texts = [t["reply"][a:b] for a, b in ranges]
        assert len(texts) == 2 * sites >= 2
        assert all(OPEN.match(x) for x in texts[0::2]), texts[0::2]
        assert texts[1::2] == [")"] * sites
        kept, at = [], 0
        for a, b in ranges:
            kept.append(t["reply"][at:a])
            at = b
        original = "".join(kept) + t["reply"][at:]
        assert _sha(original.encode()) == t["gate"]["reply_sha256_before"]


@needs_node
def test_a_target_whose_original_is_not_the_recorded_one_is_refused():
    t = json.loads(json.dumps(_targets()[0]))
    t["gate"]["reply_sha256_before"] = "0" * 64
    with pytest.raises(sp.PanelRefused, match="not the original reply"):
        sp.inserted_ranges(t)
    t = json.loads(json.dumps(_targets()[0]))
    t["gate"]["script_sha256_before"] = "0" * 64
    with pytest.raises(sp.PanelRefused, match="not the original script"):
        sp.inserted_ranges(t)


def test_the_byte_alphabet_is_gpt2s():
    dec = sp.byte_decoder()
    assert sorted(dec.values()) == list(range(256)) and len(dec) == 256
    assert dec["A"] == 65 and dec["Ġ"] == 32 and dec["Ċ"] == 10  # Ġ is a space, Ċ a newline


@pytest.fixture(scope="module")
def halo():
    if not (os.environ.get("HALO_ROOT") and os.environ.get("HALO_NODE")):
        pytest.skip("set HALO_ROOT and HALO_NODE")
    from halo_text import HaloText

    try:
        h = HaloText(RECIPE / "qwen3.8-27b" / "r4_sft.yaml")
    except OSError:
        pytest.skip("the pinned revision's tokenizer and config files are not reachable")
    assert h.problems == []
    h.prepare(h.load([DOSE / "messages.jsonl"]))
    return h


@pytest.fixture(scope="module")
def panel(halo):
    return sp.build(halo, DOSE / "r4dose.json", DOSE / "messages.jsonl", SELECT, 3, RECIPE / "qwen3.8-27b" / "r4_sft.yaml")


@needs_halo
def test_the_panel_is_held_out_and_names_its_inputs(halo, panel):
    trained = {json.loads(x)["id"] for x in (DOSE / "messages.jsonl").read_text().splitlines() if x.strip()}
    dose = json.loads((DOSE / "r4dose.json").read_text())
    # held out: not in the training file, or in Halo's seeded test split of it (which trains nothing)
    assert panel["n"] == len(panel["rows"]) == 3 and set(panel["ids"]) & trained == set(panel["test_split_ids"])
    assert all(r["group"] == "held_out" for r in panel["rows"])
    assert panel["held_out"] == dose["targets"]["rows"] - len(dose["scripts_kept"]["ids"]) + len(
        [i for i in dose["scripts_kept"]["ids"] if i in {r["id"] for r in halo.load([DOSE / "messages.jsonl"])["test"]}])
    assert (panel["dose_sha256"], panel["rows_sha256"]) == (_sha((DOSE / "r4dose.json").read_bytes()),
                                                            dose["built"]["sha256"])
    assert panel["model"] == dose["targets"]["parent"]
    # one target per prompt: no panel prompt is a trained prompt
    prompt = lambda i: i.rsplit("#", 1)[0]  # noqa: E731
    assert not {prompt(i) for i in panel["ids"]} & {prompt(i) for i in trained - set(panel["test_split_ids"])}


@needs_halo
def test_labeled_positions_are_what_the_collator_trains_and_span_tokens_spell_the_edit(halo, panel):
    by = {f"bmin/{t['prompt_id']}#{t['subseed']}": t for t in _targets()}
    for r in panel["rows"]:
        ids = r["input_ids"]
        assert len(r["labeled"]) == halo.trained(ids)  # the collator's own count of this row alone
        assert set(r["span"]) <= set(r["labeled"])
        groups, cur = [], [r["span"][0]]
        for x in r["span"][1:]:
            if x == cur[-1] + 1:
                cur.append(x)
            else:
                groups.append(cur)
                cur = [x]
        groups.append(cur)
        texts = [halo.tokenizer.decode([ids[i] for i in g]) for g in groups]
        inserted = [by[r["id"]]["reply"][a:b] for a, b in r["ranges"]]
        assert len(texts) == r["sites"] * 2  # the condition, then the closing parenthesis, the read between them
        for piece in inserted:
            assert any(piece in x for x in texts), (piece, texts)
        # each run is the inserted text plus at most the tokens it shares a boundary with
        assert sum(len(x) for x in texts) < sum(len(p) for p in inserted) + 40 * len(texts)
        # every span token overlaps an inserted byte (a token that only touches a boundary is not in the span), and
        # every token that overlaps one is in it; byte offsets from the tokenizer's own decode of each prefix
        dec = lambda k: halo.tokenizer.decode(ids[:k], skip_special_tokens=False, clean_up_tokenization_spaces=False).encode()  # noqa: E731
        full = dec(len(ids))
        reply = by[r["id"]]["reply"]
        base = full.index(reply.encode())
        ins = [(base + len(reply[:a].encode()), base + len(reply[:b].encode())) for a, b in r["ranges"]]
        near = sorted({j for i in r["span"] for j in (i - 1, i, i + 1)})
        for i in near:
            lo, hi = len(dec(i)), len(dec(i + 1))
            assert (i in r["span"]) == any(lo < b and a < hi for a, b in ins), (i, lo, hi, ins)


@needs_halo
def test_a_collator_that_masks_the_edit_is_refused(halo, panel):
    t = {f"bmin/{t['prompt_id']}#{t['subseed']}": t for t in _targets()}[panel["ids"][0]]
    row = sp.row_of(t, "bmin-self-gated")
    ranges, _ = sp.inserted_ranges(t)
    real = halo.collator
    span = set(panel["rows"][0]["span"])

    def masking(batch):
        out = real(batch)
        for i in span:
            out["labels"][0, i] = -100
        return out

    halo.collator = masking
    try:
        with pytest.raises(sp.PanelRefused, match="span tokens are masked"):
            sp.span_positions(halo, row, t["reply"], ranges)
    finally:
        halo.collator = real


@needs_halo
def test_rows_other_than_the_doses_are_refused(halo, tmp_path):
    rows = tmp_path / "messages.jsonl"
    rows.write_bytes((DOSE / "messages.jsonl").read_bytes() + b"\n")
    with pytest.raises(sp.PanelRefused, match="built file"):
        sp.build(halo, DOSE / "r4dose.json", rows, SELECT, 2, RECIPE / "qwen3.8-27b" / "r4_sft.yaml")


# --- SFT-DOSE3 (lead 12-05): the 0.60 dose's edit-token share, measured, committed and floored at 1.0% -------------

DOSE3 = RECIPE / "qwen3.8-27b" / "data" / "dose3"


@pytest.fixture(scope="module")
def dose3_halo():
    if not (os.environ.get("HALO_ROOT") and os.environ.get("HALO_NODE")):
        pytest.skip("set HALO_ROOT and HALO_NODE")
    from halo_text import HaloText

    h = HaloText(RECIPE / "qwen3.8-27b" / "r4_sft.yaml")
    h.prepare(h.load([DOSE3 / "messages.jsonl"]))
    return h


@needs_halo
def test_dose3s_edit_token_share_is_the_committed_measure(dose3_halo):
    got = sp.edit_share(dose3_halo, DOSE3 / "r4dose.json", DOSE3 / "messages.jsonl", SELECT,
                        RECIPE / "qwen3.8-27b" / "r4_sft.yaml")
    # the exact numbers the build measured (lead: assert the number the build gives): the clean DOSE3 v2, 76 scripts
    assert (got["scripts"], got["span"], got["trained"]) == (
        76, {"whole_file": 1537, "train_packed": 1498}, {"whole_file": 89629, "train_packed": 88065})
    assert got["share"]["train_packed"] == 1498 / 88065 >= sp.EDIT_FLOOR == 0.01
    committed = json.loads((WORK / "results" / "clean-step3" / "edit-share.json").read_text())
    assert {k: committed[k] for k in ("dose_sha256", "rows_sha256", "span", "trained", "share", "per_row")} == \
        {k: got[k] for k in ("dose_sha256", "rows_sha256", "span", "trained", "share", "per_row")}
    assert sum(v["span"] for v in got["per_row"].values()) == 1537 and all(v["span"] > 0 for v in got["per_row"].values())


@needs_halo
def test_a_share_under_the_floor_is_refused_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sp, "EDIT_FLOOR", 0.02)
    out = tmp_path / "edit-share.json"
    rc = sp.main(["share", "--dose", str(DOSE3 / "r4dose.json"), "--rows", str(DOSE3 / "messages.jsonl"),
                  "--targets", str(SELECT), "--out", str(out)])
    assert rc == 1 and not out.exists()
    assert "under 0.02" in capsys.readouterr().out


@needs_halo
def test_dose3s_panel_holds_out_halos_test_split_and_scores_trained_rows_beside_it(dose3_halo):
    if not (DOSE3 / "panel.json").is_file():
        pytest.skip("the clean DOSE3 ships no span panel (only BA4's DOSE3 bake scored one)")
    panel = json.loads((DOSE3 / "panel.json").read_text())
    test_ids = {r["id"] for r in dose3_halo.load([DOSE3 / "messages.jsonl"])["test"]}
    trained = {json.loads(x)["id"] for x in (DOSE3 / "messages.jsonl").read_text().splitlines() if x.strip()}
    groups = [r["group"] for r in panel["rows"]]
    assert groups == ["held_out"] + ["trained"] * 7
    held = [r["id"] for r in panel["rows"] if r["group"] == "held_out"]
    assert set(held) <= test_ids and panel["test_split_ids"] == held
    assert all(r["id"] in trained and r["id"] not in test_ids for r in panel["rows"] if r["group"] == "trained")
    again = sp.build(dose3_halo, DOSE3 / "r4dose.json", DOSE3 / "messages.jsonl", SELECT, 8,
                     RECIPE / "qwen3.8-27b" / "r4_sft.yaml", 7, True)
    assert json.dumps(again, separators=(",", ":")) + "\n" == (DOSE3 / "panel.json").read_text()
    with pytest.raises(sp.PanelRefused, match="held-out"):
        sp.build(dose3_halo, DOSE3 / "r4dose.json", DOSE3 / "messages.jsonl", SELECT, 8,
                 RECIPE / "qwen3.8-27b" / "r4_sft.yaml", 7, False)
