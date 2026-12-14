"""The overlap loader on DOSE3's training file (recipe/qwen3.8-27b/data/dose3/messages.jsonl, sha256 acef93df, the clean rebuild after the v2 replay filter), the
retention block of every BRIER rows file: 201 self-replay rows and 76 b-min gated script rows, none with a family_id.
The gated script rows (source ``bmin-self-gated``) take family and prompt seed from their ids, as the CW file's
``bmin-self`` rows do. The training bytes are only read; no eval item is used."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from halo_env import contamination as c

WORK = Path(__file__).resolve().parents[2]
DOSE3 = WORK / "recipe/qwen3.8-27b/data/dose3/messages.jsonl"
DOSE3_SHA = "acef93dfdb79106b63522f54235bc737df90ab01212b0c6bf65bf82380eb93a0"


def test_the_row_kinds_name_dose3s_gated_script_rows():
    assert c.ROW_KINDS == {"bmin-self": "script", "bmin-self-gated": "script", "self-replay": "replay"}


def test_every_dose3_row_is_read_by_kind_and_the_bytes_are_unchanged():
    assert hashlib.sha256(DOSE3.read_bytes()).hexdigest() == DOSE3_SHA
    raw = [json.loads(x) for x in DOSE3.read_text(encoding="utf-8").split("\n") if x.strip()]
    rows = c.sft_rows(DOSE3)
    assert hashlib.sha256(DOSE3.read_bytes()).hexdigest() == DOSE3_SHA
    assert len(rows) == 277 and [r["id"] for r in rows] == [r["id"] for r in raw]
    assert sum(r["kind"] == "replay" for r in rows) == 201 and sum(r["kind"] == "script" for r in rows) == 76
    for r, src in zip(rows, raw):
        assert r["kind"] == {"self-replay": "replay", "bmin-self-gated": "script"}[src["source"]]
        if r["kind"] == "script":
            fam, rest = src["id"].removeprefix("bmin/").rsplit("/", 1)
            assert r["family_id"] == fam and r["prompt_seeds"] == [int(rest.split("#")[0])]
        else:
            assert r["family_id"] is None and r["prompt_seeds"] == []
    rep = c.overlap(rows, [], {})
    assert rep["rows"] == 277 and rep["row_kinds"] == {"replay": 201, "script": 76}
