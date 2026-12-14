"""REPLAY-280's provenance for the licence notices: where each of the 280 replay prompts came from, without its text.

    PYTHONPATH=halo_env python3 recipe/replay280_provenance.py build --out recipe/replay280_provenance.json   # needs the page cache
    PYTHONPATH=halo_env python3 recipe/replay280_provenance.py build --check                                # byte-equal rebuild

The 280 prompts (``recipe/qwen3.8-27b/data/replay-prompts.jsonl``) are replay320 as finally built: its declared fallback removed the 40 math rows. replay320
(``results/replay320/build_replay320.py``, record ``results/replay320/manifest.json`` at commit 0cd38f357, prompts sha256 00b8dfde) picked them
from 100-row pages that ``halo_env.general_pool.fetch_rows`` read through the Hugging Face datasets-server viewer. That
API serves a dataset's default branch and returns no revision, so no commit sha was recorded; ``pages.json`` holds each
page's offset, row count and sha256. This file joins each prompt to its cached source row (the gitignored page cache
``halo_env/data/replay320/pages``, every page checked against ``pages.json`` first) and copies that row's own fields:
Nemotron's ``uuid``, ``license``, ``generator``, ``version`` and ``category``. A SmolTalk row carries no such fields.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import subprocess
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
PROMPTS = {"path": "recipe/qwen3.8-27b/data/replay-prompts.jsonl",
           "sha256": "00b8dfde2cca78c523e85f1be9c77725e3049cfec6f52994d237fdd5b82dfeec"}
SELECTION = {"commit": "0cd38f357", "manifest": "results/replay320/manifest.json", "pages": "results/replay320/pages.json",
             "builder": "results/replay320/build_replay320.py"}
CACHE = WORK / "halo_env" / "data" / "replay320" / "pages"
OUT = WORK / "recipe" / "replay280_provenance.json"
ROW_FIELDS = ("uuid", "license", "generator", "version", "category")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git_show(spec: str) -> bytes:
    return subprocess.run(["git", "-C", str(WORK), "show", spec], capture_output=True, check=True).stdout


def build(cache: Path = CACHE) -> str:
    raw = (WORK / PROMPTS["path"]).read_bytes()
    if sha(raw) != PROMPTS["sha256"]:
        raise SystemExit(f"{PROMPTS['path']} is not sha256 {PROMPTS['sha256']}")
    prompts = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    manifest_raw = git_show(f"{SELECTION['commit']}:{SELECTION['manifest']}")
    manifest = json.loads(manifest_raw)
    pages_raw = git_show(f"{SELECTION['commit']}:{SELECTION['pages']}")
    pages = json.loads(pages_raw)
    rows_by = {}
    for category, entries in pages["pages"].items():
        for e in entries:
            data = (cache / category / f"{e['page']:03d}-{e['offset']}.json").read_bytes()
            if sha(data) != e["sha256"]:
                raise SystemExit(f"cached page {category}/{e['page']} is not the sha256 pages.json records")
            for row in json.loads(data):
                rows_by[(category, row["_row_idx"])] = row
    picked = {r["id"]: r for r in manifest["rows"]}
    out_rows, dropped = [], sorted(set(picked) - {p["id"] for p in prompts})
    for p in prompts:
        prov = p["provenance"]
        src = rows_by[(p["category"], prov["row_idx"])]
        assert p["id"] in picked and picked[p["id"]]["source_id"] == p["source_id"], p["id"]
        assert prov.get("uuid") in (None, src.get("uuid")), p["id"]
        out_rows.append({"id": p["id"], "stratum": p["stratum"], "dataset": prov["dataset"], "config": prov["config"],
                         "split": prov["split"], "row_idx": prov["row_idx"], "our_license": p["license"],
                         "prompt_sha256": sha(json.dumps(p["messages"], ensure_ascii=False, sort_keys=True).encode()),
                         "source_row": {k: src.get(k) for k in ROW_FIELDS if k in src}})
    by_split = collections.Counter(f"{r['dataset']} {r['config']}/{r['split']}" for r in out_rows)
    gen = collections.Counter(f"{r['dataset']} {r['split']}: {r['source_row'].get('generator')}" for r in out_rows)
    doc = {
        "what": "REPLAY-280: each replay prompt's source dataset, config, split and row, and the source row's own fields; no prompt text",
        "prompts": {**PROMPTS, "rows": len(out_rows)},
        "selection": {**SELECTION, "manifest_sha256": sha(manifest_raw), "pages_sha256": sha(pages_raw),
                      "prompts_sha256": manifest["prompts_sha256"], "rows": len(picked),
                      "not_in_replay280": {"rows": len(dropped), "strata": dict(collections.Counter(picked[i]["id"].split("/")[1] for i in dropped))}},
        "revisions": {"HuggingFaceTB/smoltalk": None, "nvidia/Nemotron-Post-Training-Dataset-v1": None,
                      "why": "read through the datasets-server viewer API (halo_env.general_pool.fetch_rows), which serves the default "
                             "branch and returns no revision; the pages' sha256s are in pages.json, and every cached page still matches"},
        "notes": "source_row holds the source row's own fields as the dataset publishes them. Nemotron's generator names "
                 "the model that wrote that row's assistant reply; REPLAY-280 keeps only the row's first user message, and "
                 "its replies are stock Qwen3.8-27B's (recipe/qwen3.8-27b/data/replay-280.json). A SmolTalk row has no such fields.",
        "strata": {"instruction_following": "HuggingFaceTB/smoltalk smol-constraints/train",
                   "tool_use": "nvidia/Nemotron-Post-Training-Dataset-v1 default/tool_calling",
                   "knowledge": "nvidia/Nemotron-Post-Training-Dataset-v1 default/stem"},
        "counts": {"by_split": dict(sorted(by_split.items())), "by_generator": dict(sorted(gen.items())),
                   "by_source_license": dict(sorted(collections.Counter(f"{r['dataset']}: {r['source_row'].get('license')}" for r in out_rows).items()))},
        "rows": out_rows,
    }
    return json.dumps(doc, indent=1, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("build",))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--cache", type=Path, default=CACHE, help="the page cache (default: this tree's halo_env/data/replay320/pages)")
    a = ap.parse_args(argv)
    text = build(a.cache)
    if a.check:
        same = a.out.read_text() == text
        print("byte-equal" if same else "DIFFERS")
        return 0 if same else 1
    a.out.write_text(text)
    print(json.dumps(json.loads(text)["counts"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
