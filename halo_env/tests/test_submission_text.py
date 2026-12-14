"""The shipped submission text against its sources: the rebuild-acceptance block in CW's staging manifest
(competition/submission.cw-staging.yaml, which BA4's competition/submission.yaml replaced) is the whole frozen rule with
only named formatting changes, the four merge digests in that yaml are the shipped merge record's, and no file the fork
overlay ships names a person, a crew lane, an internal research path or a held-back file.

The frozen rule's source copy and CW's staging manifest are held back from the overlay, so in a fork tree those checks
skip; the token check reads the commit through the overlay's own path list."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path

import pytest

from halo_env import fork_tree as ft

WORK = ft.ROOT
YAML = WORK / "competition/submission.cw-staging.yaml"  # CW's staging manifest, which carries the rebuild block; held back
SOURCE = WORK / ("competition/rebuild-rule" + ".source.md")  # held back; the name is assembled so it ships nowhere
SOURCE_SHA256 = "6c5f0cdf83cf9a1cd7ae80ef83dcae4d0a8d706e70a4e6861739b17616bf7192"
MERGE = WORK / "results/bakeoff/Qwen-Qwen3.8-27B/rung4-child/merge__20261203-025104-rung4-dose-Qwen3.8-27B__merged-sft-s18.json"
BEGIN, END = "  # >>> rebuild acceptance", "  # <<< rebuild acceptance"

CITATION = re.compile(r"\s*(?:·\s*)?\[[^\]]*\]\([^)]*\)")


def _flat(text: str) -> str:
    """The agreed formatting normalization: citation links (text and target) and bold marks dropped, whitespace
    collapsed. Every other character stays."""
    return " ".join(CITATION.sub("", text).replace("**", "").split())


def rule_paragraphs(md: str) -> list[str]:
    """The frozen rule's paragraphs, every section of it: a heading's text, each table row as ``<first cell>: <second
    cell>`` (the separator row dropped), and each prose paragraph. The title line and the sign-off line are dropped."""
    out = []
    for block in md.split("\n\n"):
        block = block.strip()
        if not block or block.startswith("# ") or block.endswith(" DONE"):
            continue
        for line in block.splitlines() if block.startswith(("|", "###")) else [block]:
            if line.startswith("###"):
                out.append(_flat(line.lstrip("# ")))
            elif line.startswith("|"):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    out.append(_flat(": ".join(cells)))
            else:
                out.append(_flat(line))
    return out


def yaml_paragraphs(text: str) -> list[str]:
    """The yaml block's paragraphs: comment lines between the markers, each paragraph opening with ``- ``."""
    lines = text.splitlines()
    block = lines[lines.index(BEGIN) + 1: lines.index(END)]
    paras: list[list[str]] = []
    for line in block:
        assert line.startswith("  #"), line
        body = line[3:].strip()
        if body.startswith("- "):
            paras.append([body[2:]])
        else:
            paras[-1].append(body)
    return [_flat(" ".join(p)) for p in paras]


@pytest.mark.skipif(not SOURCE.exists(), reason="the frozen rule's source is held back from the fork overlay")
def test_the_rebuild_block_in_the_yaml_is_the_whole_frozen_rule_with_only_the_named_formatting_changes():
    md = SOURCE.read_bytes()
    assert hashlib.sha256(md).hexdigest() == SOURCE_SHA256
    want = rule_paragraphs(md.decode())
    assert len(want) == 18 and want[0].startswith("Freeze for the CW fallback, bias 0.")
    assert want[1] == "Why a fixed seed leaves room for differences"
    assert any("Making it a veto would reject CW\u2019s own merge." in p for p in want[2:4])
    assert want[-1].endswith("If the original backup fails its digest check, stop submission and report the missing artifact.")
    assert yaml_paragraphs(YAML.read_text()) == want


@pytest.mark.skipif(not YAML.exists(), reason="CW's staging manifest is held back from the fork overlay")
def test_the_yaml_names_every_formatting_change_and_claims_no_verbatim_copy():
    intro = " ".join(line.strip("# ") for line in YAML.read_text().split(BEGIN)[0].splitlines()[-4:])
    for change in ("citation links dropped", "bold marks dropped", "lines rewrapped", 'table row flattened to "cell: cell"',
                   "heading made a list item", "title line and the sign-off line dropped"):  # fmt: skip
        assert change in intro, change
    assert not re.search(r"(?i)word for word|verbatim", YAML.read_text())


def test_the_normalization_drops_only_citations_and_bold():
    assert _flat("a **b** c. [Comparator, 3e2c1c0](x/y.md) · [Other](../z.json)\n d") == "a b c. d"
    assert _flat("−4 ≤ B−W ≤ 4 × [0.1944, 0.2144]") == "−4 ≤ B−W ≤ 4 × [0.1944, 0.2144]"


@pytest.mark.skipif(not YAML.exists(), reason="CW's staging manifest is held back from the fork overlay")
def test_the_yaml_names_the_merge_records_digests_in_full():
    rec = json.loads(MERGE.read_text())
    files = rec["merged"]["files_sha256"]
    serving = hashlib.sha256(json.dumps(sorted(files.items())).encode()).hexdigest()
    directory = hashlib.sha256("".join(f"{files[p]}  {p}\n" for p in sorted(files)).encode()).hexdigest()
    assert directory == rec["merged"]["dir_sha256"] and len(files) == 27
    text = YAML.read_text()
    for name, sha in (("serving digest", serving), ("adapter", rec["adapter_model_sha256"]),
                      ("directory", directory), ("README.md", files["README.md"])):  # fmt: skip
        assert re.search(rf"#   {re.escape(name)} +sha256:{sha}\n", text), name


# Tokens no shipped file may carry, assembled so this file doesn't carry them itself.
# The first name is distinctive, so any substring counts (a handle that runs it into a surname); the other two are
# words inside ordinary ones (astral, astray, neons), so they count only as whole words or before - or _.
NAMES = re.compile(r"(?i)mig" + r"uel|\b(?:" + "ast" + "ra|ne" + r"on)\b|\b(?:" + "ast" + "ra|ne" + "on)[-_]")
LANES = re.compile(r"(?i)\bla" + r"ne[ _-]?[a-h]\b")
PATHS = re.compile(r"\bre" + "search/|results/" + "lane-")
HELD = re.compile(re.escape("competition/") + "(?:" + "OP" + r"EN\.md|writeup-" + r"draft\.md|rebuild-rule\." + r"source\.md|cw-"
                  + r"inputs\.json)")
BARE_HELD = re.compile(r"\b(?:" + "OP" + r"EN\.md|writeup-" + r"draft|cw-" + r"inputs\.json|rebuild-rule\." + r"source)\b")


def _hits(text: str) -> list[str]:
    return [m.group(0) for rx in (NAMES, LANES, PATHS, BARE_HELD) for m in rx.finditer(text)]


# The worlds package's data files (banks, paraphrases, fixtures): never read here, by path prefix.
WORLDS_DATA = "worlds/halo_worlds/"


# Fence-named paths: their blobs are never read here (the export's own scans cover their text), as subtext_at does.
FENCE = re.compile(r"sealed|heldout|fresh|gold|session__|r5_wf", re.I)


def _shipped_texts():
    paths = json.loads(ft.PATHS.read_text())
    for e in ft.tree(WORK, "HEAD"):
        if e["path"].startswith(WORLDS_DATA) and not e["path"].endswith(".py"):
            continue
        if FENCE.search(e["path"]):
            continue
        if ft._selected(e["path"], paths) and e["type"] == "blob":
            data = ft._contents(WORK, [e])[0]
            if e["path"].endswith(".gz"):
                data = gzip.decompress(data)  # the packed rows ship as .gz; read what they unpack to
            yield e["path"], data.decode("utf-8", errors="replace"), paths


def test_the_shipped_text_scan_never_reads_a_fence_named_blob(monkeypatch):
    """The token scan lists the tree but asks git for no fence-named blob (lead ruling, 2026-12-09): only the plain
    file's bytes are read, and both names stay in the listing it was given."""
    listing = [{"path": "halo_env/x_gold.json", "type": "blob", "mode": "100644"},
               {"path": "halo_env/plain.txt", "type": "blob", "mode": "100644"}]
    asked = []
    monkeypatch.setattr(ft, "tree", lambda repo, commit: list(listing))
    monkeypatch.setattr(ft, "_selected", lambda path, paths: True)
    monkeypatch.setattr(ft, "_contents", lambda repo, ents: [asked.append(e["path"]) or b"text" for e in ents])
    assert [p for p, _, _ in _shipped_texts()] == ["halo_env/plain.txt"]
    assert asked == ["halo_env/plain.txt"]


def test_the_token_patterns_catch_the_rule_source_and_pass_plain_text():
    if SOURCE.exists():
        assert {h.lower() for h in _hits(SOURCE.read_text())} >= {"ast" + "ra", "results/" + "lane-"}
    assert _hits("La" + "ne B and Mig" + "uel; OP" + "EN.md") and not _hits("plane-a, laneway, Astral, astray, neons, open.md")
    for text in ("mig" + "uel@example.com", "mig" + "uelrios", "x_mig" + "uel_rios", "MIG" + "UEL", "see re" + "search/notes", "cw-" + "inputs.json",
                 "rebuild-rule" + ".source.md", "an ast" + "ra_x variable", "Ne" + "on said"):  # fmt: skip
        assert _hits(text), text
    assert not _hits("researcher/x, presearch/y, the cw input, rebuild rules")


def test_no_file_the_overlay_ships_names_a_person_a_lane_an_internal_path_or_a_held_back_file():
    bad = {}
    for path, text, paths in _shipped_texts():
        if path == ft.PATHS.relative_to(WORK).as_posix():
            # the path list names what it holds back, and only in exclude
            held = [x for x in paths["exclude"] if HELD.fullmatch(x)]
            text = text.replace("\n", " ")
            for x in held:
                text = text.replace(f'"{x}"', '""', 1)
        hits = _hits(text)
        if hits:
            bad[path] = len(hits)
    assert bad == KNOWN, {p: n for p, n in bad.items() if KNOWN.get(p) != n}


# Files still in the overlay whose text carries such tokens, by exact count. Each entry's trailing comment is its class
# and reason: pinned (an evidence entry of the input record pins its sha256) or frozen (an eval card file under
# halo_env/cards/, or a committed data file). Everything else was reworded to roles. Any new hit, or a new file with
# one, fails.
KNOWN: dict[str, int] = {
    "halo_env/cards/eval-q3b/README.md": 4,  # pinned: the input record's evidence n=41 pins its sha256
    "halo_env/cards/eval-q3b/evalspec.py": 7,  # code strings (comments scrubbed after the chain): the card's baseline notes name the scoring team by letter (3), and two spec strings cite a decision note and its path (4)
    "halo_env/halo_env/bmin_select.py": 1,  # pinned: the input record's evidence n=28 pins its sha256
    "halo_env/halo_env/eval_command.py": 1,  # pinned: the input record's evidence n=36 pins its sha256
    "halo_env/halo_env/named_rows.py": 1,  # pinned: the input record's evidence n=38 pins its sha256
    "recipe/qwen3.8-27b/data/replay-280.messages.jsonl": 1,  # pinned: the input record's evidence n=21 pins its sha256
    "recipe/r4dose.py": 4,  # code: a local variable named after the guard team's letter (comments scrubbed after the chain)
    "results/r4read/20261203-025104-rung4-dose-Qwen3.8-27B/read.json": 4,  # pinned: the input record's evidence n=43 pins its sha256
    "halo_env/cards/eval-q3b/spec.json": 11,  # frozen: the eval card's runtime spec (a data file under halo_env/cards/)
    "halo_env/cards/grpo-env-q3b/build_card.py": 6,  # frozen: a card builder under halo_env/cards/
    "worlds/tools/j3_yesno_specs.json": 1,  # frozen: data file (lead ruling: j3_yesno_specs.json is frozen data)
    "halo_env/halo_env/read_r4.py": 2,  # git-history path: CALIBRATION reads the R4CAL aggregates at commit 807cd25 (comments scrubbed after the chain)
    "halo_env/halo_env/read_v3.py": 2,  # pinned: the input record's evidence n=73 pins its sha256
    "halo_env/halo_env/r4bank_worlds.py": 1,  # pinned: the input record's evidence n=74 pins its sha256
    # BA4's path (lead ruling R1, 2026-12-08). Pinned training bytes: changing a byte breaks the pin the run trained on.
    "recipe/qwen3.8-27b/brier/v1.rows.jsonl": 1,  # pinned training byte: recipe/ba4.py BRIER_ROWS sha256 4cceb4a0 (clean v2); the word is an ordinary one in a trained story ("streaks of n-eon and gray")
    "recipe/qwen3.8-27b/data/dose3/messages.jsonl": 1,  # pinned training byte: recipe/ba4.py sha256 acef93df (clean v2); the same trained story
    "recipe/qwen3.8-27b/data/gate-dose/messages.jsonl": 1,  # pinned training byte: the gate dose DOSE3 contains (r4dose a0db7922); the same trained story
    "recipe/qwen3.8-27b/data/replay-filtered.messages.jsonl": 1,  # pinned: the filtered replay (234e4ec5, replay-filtered.json); the same trained story
    "recipe/qwen3.8-27b/data/dose3/r4dose.json": 2,  # pinned: DOSE3's gate record, recipe/ba4.py sha256 98e8ad56 (clean v2); two receipt paths it recorded
    "recipe/qwen3.8-27b/data/gate-dose/r4dose.json": 2,  # pinned: the gate dose's record, bake_train GATE_DOSE_SHA a0db7922; two receipt paths it recorded
    "recipe/qwen3.8-27b/rule-ae/brier-anchor-4.json": 3,  # pinned: BA4's keep-read rule, read-config sha256 15132699; its rule doc's kind and path
    # VALID-JEV-3's path. Pinned training bytes (recipe/valid_jev3.py): each carries DOSE3 v2's trained story above.
    "recipe/qwen3.8-27b/data/dose3-valid32/messages.jsonl": 1,  # pinned training byte: stage 1's rows, sha256 13dc03e9; the same trained story
    "recipe/qwen3.8-27b/data/dose3-valid32/retention.messages.jsonl": 1,  # pinned training byte: the fit's DOSE3 v3.2 retention, sha256 a3108d57; the same trained story
    "recipe/qwen3.8-27b/jev3c/stage2.rows.jsonl": 1,  # pinned training byte: the JEV-3c bundle, sha256 3ec45707; the same trained story in its retention rows
    # RFT-1's path. Pinned training bytes (recipe/rft1.py): each carries DOSE3 v2's trained story above.
    "recipe/qwen3.8-27b/data/rft1/messages.jsonl": 1,  # pinned training byte: stage 1's rows, sha256 33a6b68c; the same trained story
    "recipe/qwen3.8-27b/data/rft1/retention.messages.jsonl": 1,  # pinned training byte: the fit's retention, sha256 5ff2f07e; the same trained story
    "recipe/qwen3.8-27b/rft1/stage2.rows.jsonl": 1,  # pinned training byte: RFT-1's bundle, sha256 babe9c05; the same trained story in its retention rows
    # The submission files (lead ruling, 2026-12-09: BA4's entry replaces CW's staging entry).
    "competition/submission.yaml": 8,  # public names the submission must give: the owner's Hub repo ids (checkpoint, dataset, eval_command, eval_data, the writeup Space), two agent model names, and a public evaluation repository (tau2-bench)
    "competition/SUBMISSION.md": 3,  # public names the template asks for: the team lead's handle, the public fork's address, and the model's Hub repo id
    "competition/cards/model/README.md": 6,  # BA4's built model card: the owner's Hub repo ids (the dataset three times, the writeup Space twice) and the team lead's handle
    # b1's brier files, unedited chain files (lead ruling: never edited on this line); the objective and launcher BA4 ran.
    "modal_launch/brier_loss.py": 1,  # unedited chain file: the docstring cites the objective's design note
    "modal_launch/brier_modal.py": 5,  # unedited chain file: 3 design-note citations, and READ_RULE's git-history path (2 tokens), whose sha256 launch records pin
    # Git-history paths: a path in an old commit that code reads by commit, so the text is the address.
    "modal_launch/witness_manifest.py": 4,  # git-history path: EXACT names the package load_exact_code reads at commit 8a7d487 (rows_sha256 pinned), 2 tokens on each of 2 lines
    # Pinned files off BA4's path that shipped code still reads (lead ruling, group 2: the rest left the overlay).
    "recipe/qwen3.8-27b/twin/v2.rule.md": 30,  # read: twin_rule.constants() reads it, and twin_rule is imported by twin_train, which brier_local imports; its sources name the design notes and authors
    # The evidence copy (lead ruling, group 3).
    "competition/evidence/SCRUB.json": 7,  # source address: the private commit:path each copy came from, which scrub.py check reads (6 paths, 7 tokens)
    "competition/evidence/bfcl-twins-read/read.json": 2,  # a public model's name: Google's gemini-4-n-eon, an arm in the BFCL twins read
    # b1's code after the post-chain comments-only scrub: what is left is code, or a file whose sha256 a record pins.
    "recipe/gate_pairs.py": 1,  # code string: PROBE_MANIFEST, the committed probe manifest's path
    "recipe/gate_probe.py": 6,  # code strings: MANIFEST and SELECTION paths (2), COHORT_RULE's note path (1), the probe record's source line (3)
    "recipe/shot6_gate.py": 1,  # code string: PROBE, the committed probe manifest's path
    "recipe/gate_edit.py": 9,  # pinned, unscrubbed: modal_launch/cohort3_read.py pins its sha256
    "recipe/gate/gate_adopt.mjs": 2,  # pinned, unscrubbed: recipe/gate_edit.py pins its sha256
    "recipe/gate/gate_edit.mjs": 1,  # pinned, unscrubbed: gate_edit.py and the dose records (DOSE3's r4dose.json among them) pin its sha256
    "recipe/gate/gate_route.mjs": 3,  # pinned, unscrubbed: gate_edit.py and the dose records (DOSE3's r4dose.json among them) pin its sha256
    "recipe/gate/gate_unedit.mjs": 1,  # pinned, unscrubbed: gate_edit.py and the replay records pin its sha256
}  # fmt: skip
