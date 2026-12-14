"""The CW fallback's input record against the checkout: every integrated input file has
the sha256 the record names, the CW digests are the backup receipt's, and the Halo base commit is the same in the
record, the manifest and the recipe pins; and the fork overlay ships the evidence the manifest cites and writes over
only the two reviewed templates. The record itself is held back from the overlay (its evidence is commit:path in this
repo, which a fork doesn't carry), so in a fork tree these checks skip."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

WORK = Path(__file__).resolve().parents[2]
RECORD = WORK / ("competition/cw-" + "inputs.json")  # the name is assembled so it ships nowhere
pytestmark = pytest.mark.skipif(not RECORD.exists(), reason="the input record is not in the fork overlay")


# CW's rung-4 SFT record: cited by CW's manifest, held back from the overlay (it names an internal code path; lead
# ruling, 2026-12-09).
HELD_BACK = {"results/bakeoff/Qwen-Qwen3.8-27B/rung4-dose/sft_r4__20261203-025104-rung4-dose-Qwen3.8-27B.json"}


def _rec() -> dict:
    return json.loads(RECORD.read_text())


def _sha(path: str) -> str:
    return hashlib.sha256((WORK / path).read_bytes()).hexdigest()


def test_every_integrated_input_file_has_the_recorded_bytes():
    rec = _rec()
    assert [i["owner"] for i in rec["inputs"]] == ["G", "F", "A", "E"]
    edited = rec["edited_on_branch"]
    for i in rec["inputs"]:
        assert re.fullmatch(r"[0-9a-f]{40}", i["commit"]) and i["files"], i["role"]
        for path, sha in i["files"].items():
            assert (_sha(path) != sha) if path in edited else (_sha(path) == sha), path
    assert set(edited) <= {p for i in rec["inputs"] for p in i["files"]}


def _shipped(path: str) -> bool:
    from halo_env import fork_tree as ft

    return ft._selected(path, json.loads(ft.PATHS.read_text()))


def test_the_evidence_marked_on_the_branch_has_its_bytes_and_the_rest_says_why():
    rec = _rec()
    for e in rec["evidence"]:
        if e["same_bytes_on_branch"]:
            if not (WORK / e["path"]).exists() and not _shipped(e["path"]):
                continue  # a fork tree: the overlay leaves this file out
            assert _sha(e["path"]) == e["sha256"], e["n"]
        elif e["repo"] == "work":
            assert str(e["n"]) in rec["differs_on_branch"], e["n"]


def test_cw_digests_are_the_receipts_and_the_rows_are_the_pinned_file():
    rec = _rec()
    cw = rec["cw"]
    receipt = json.loads((WORK / cw["receipt"]).read_text())
    assert receipt["verdict"] == "PASS" and not receipt["problems"]
    got = receipt["got"]
    assert (got["serving_digest"], got["adapter_model_sha256"], got["dir_sha256"], got["merged_files"]) == (
        cw["serving_digest"], cw["adapter_model_sha256"], cw["dir_sha256"], cw["merged_files"])
    pins = json.loads((WORK / "recipe/qwen3.8-27b/inputs.json").read_text())
    assert cw["rows_sha256"] == pins["r4_dose_data"]["sha256"] == _sha(pins["r4_dose_data"]["path"])
    assert _sha(cw["receipt"]) in {s for i in rec["inputs"] for s in i["files"].values()}


def test_one_halo_base_and_one_model_revision_everywhere():
    rec = _rec()
    pins = json.loads((WORK / "recipe/qwen3.8-27b/inputs.json").read_text())
    manifest = (WORK / "competition/submission.cw-staging.yaml").read_text()  # CW's manifest, renamed when BA4's took its place
    base = re.search(r'^base_commit: "([0-9a-f]{40})"', manifest, re.M).group(1)
    assert rec["halo_base"]["commit"] == pins["halo"]["commit"] == base
    assert rec["base_model"] == {"repo": pins["model"], "revision": pins["model_revision"]}
    assert f'{pins["model"]}@{pins["model_revision"]}' in manifest


def test_the_record_names_no_machine_path_or_volume():
    text = RECORD.read_text()
    assert not re.search(r"/h[o]me/|/dev/s[h]m|/t[m]p/|/s[r]v/|hal[o]-comp-|m[o]dal volume", text, re.I)


def test_the_overlay_ships_the_cited_evidence_and_replaces_only_the_reviewed_templates():
    from halo_env import fork_tree as ft

    rec = _rec()
    paths = json.loads(ft.PATHS.read_text())
    manifest = (WORK / "competition/submission.cw-staging.yaml").read_text()  # CW's manifest, renamed when BA4's took its place
    block = re.search(r"^artifacts:.*\n((?:  - .*\n)+)", manifest, re.M).group(1)
    cited = re.findall(r'^  - "([^"]+)"', block, re.M)
    evidence = {e["path"] for e in rec["evidence"] if e["repo"] == "work" and e["same_bytes_on_branch"]}
    assert cited and all(ft._selected(p, paths) for p in cited if p not in HELD_BACK)
    assert not any(ft._selected(p, paths) for p in HELD_BACK) and HELD_BACK <= set(cited)
    assert set(cited) <= evidence and not ft._selected(RECORD.relative_to(WORK).as_posix(), paths)
    assert "competition/" in paths["include"]
    assert {p for p in paths["include"] if p.startswith("results")} == {
        p for p in cited if p.startswith("results/") and p not in HELD_BACK}
    templates = rec["halo_base"]["templates"]
    # the two filled templates, then the Halo files the overlay vendors from Halo's later competition branch (each with
    # the sha256 of Halo's own file at the base commit it replaces), as the record lists them
    vendored = rec["halo_base"]["vendored_replacements"]
    assert [(r["path"], r["base_sha256"]) for r in paths["replace"]] == [
        (p, templates[p]) for p in ("competition/submission.yaml", "competition/SUBMISSION.md")] + list(vendored.items())
    assert all(r["reason"] for r in paths["replace"])
