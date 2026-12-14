"""recipe/bmin_attempts.py: the b-min verify attempts file that bmin_select and gate_select read, rebuilt from a
harvest's committed shard files (results/r4harvest/<harvest>/verify.shard<i>of<n>.jsonl, in index order)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

RECIPE = Path(__file__).resolve().parents[1]
WORK = RECIPE.parent
HARVEST = WORK / "results/r4harvest/bmin-harvest-clean"
SELECTION = WORK / "results/r4harvest/bmin-harvest-select-clean/selection.json"

_spec = importlib.util.spec_from_file_location("bmin_attempts", RECIPE / "bmin_attempts.py")
ba = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ba)


def test_the_shards_join_in_index_order_not_name_order(tmp_path):
    for i in range(12):
        (tmp_path / f"verify.shard{i}of12.jsonl").write_text(f'{{"i": {i}}}\n')
    out = tmp_path / "out.jsonl"
    assert ba.main(["--harvest", str(tmp_path), "--shards", "12", "--out", str(out)]) == 0
    assert [json.loads(x)["i"] for x in out.read_text().splitlines()] == list(range(12))


def test_a_missing_shard_or_a_wrong_sha_refuses_and_writes_nothing(tmp_path):
    (tmp_path / "verify.shard0of2.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="verify.shard1of2.jsonl"):
        ba.main(["--harvest", str(tmp_path), "--shards", "2", "--out", str(tmp_path / "o")])
    (tmp_path / "verify.shard1of2.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="is not sha256 0000"):
        ba.main(["--harvest", str(tmp_path), "--shards", "2", "--out", str(tmp_path / "o"), "--sha256", "0" * 64])
    assert not (tmp_path / "o").exists()


@pytest.mark.skipif(not HARVEST.is_dir(), reason="the clean harvest is not in this tree (the fork)")
def test_the_clean_harvest_gives_the_attempts_its_selection_read(tmp_path):
    want = json.loads(SELECTION.read_text())["attempts_sha256"]
    out = tmp_path / "attempts.jsonl"
    assert ba.main(["--harvest", str(HARVEST), "--shards", "32", "--out", str(out), "--sha256", want]) == 0
    assert hashlib.sha256(out.read_bytes()).hexdigest() == want and want.startswith("0a80b982")
