"""Item identity (lead 08:5xZ): an eval is read only on the item set spec.json names for it, by item count and ids
hash, in both executors. A curated launch on a 9-family default once ran 69 items instead of 150; such an eval is
refused by check_eval, pair and cells, and the launch gate (prompt_parity.item_ids) hashes ids the same way."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from test_evalspec import BASE_WEIGHTS, Q, WORK, _card, needs_results
from test_executors import _set_wf_bar, _wf_meta
from test_pair_v2 import _spec

PARITY = Path(__file__).resolve().parents[1] / "cards" / "eval-q3b" / "prompt_parity.py"


def _parity():
    spec = importlib.util.spec_from_file_location("prompt_parity", PARITY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_ids_hash_is_the_sorted_ids_joined_by_newlines():
    card = _card()
    want = hashlib.sha256(b"a/1\nb/2\nc/3").hexdigest()
    assert card.ids_sha256(["b/2", "c/3", "a/1"]) == want == _parity().ids_sha256(iter(["c/3", "a/1", "b/2"]))
    assert card.ids_sha256({"a/1": 0, "b/2": 0, "c/3": 0}) == want  # an eval's episodes by id


@pytest.mark.parametrize("name", ["curated", "dev", "heldout", "curated_wf", "dev400_wf", "heldout_wf"])
def test_spec_records_count_and_ids_hash_and_the_launch_gate_renders_the_same(name):
    card, parity = _card(), _parity()
    ev = json.loads(card.SPEC.read_text())["evals"][name]
    assert ev["n_items"] == len(ev["items"]) == {"curated": 150, "dev": 80, "heldout": 111}[card.base_of(name)]
    assert ev["ids_sha256"] == card.ids_sha256(i["id"] for i in ev["items"])
    ids = parity.item_ids(ev["argv"])  # no compiler, no core: runs on the host before serving
    assert len(ids) == ev["n_items"] and parity.ids_sha256(ids) == ev["ids_sha256"]
    nine = ["--families", ",".join(sorted({i["family_id"] for i in ev["items"]})[:9])]
    if name.startswith("curated"):  # the 9-family launch: fewer items, another hash
        assert len(parity.item_ids([*ev["argv"], *nine])) < ev["n_items"]


def _short_eval(tmp_path, name, n=69, **meta_over):
    """The baseline curated eval cut to its first ``n`` items (by id), meta changed as ``_copy_eval`` does."""
    src = WORK / Q
    j = json.loads(Path(f"{src}.json").read_text())
    keep = set(sorted(r["id"] for r in j["episodes"])[:n])
    j["episodes"] = [r for r in j["episodes"] if r["id"] in keep]
    j["meta"] = {k: v for k, v in {**j["meta"], **meta_over}.items() if v is not None}
    stem = tmp_path / name
    Path(f"{stem}.json").write_text(json.dumps(j))
    lines = [ln for ln in Path(f"{src}.trajectories.jsonl").read_text().splitlines()
             if "id" not in (e := json.loads(ln)) or e["id"] in keep]  # the meta line, then the kept items
    Path(f"{stem}.trajectories.jsonl").write_text("\n".join(lines) + "\n")
    return str(stem)


@needs_results
@pytest.mark.parametrize("executor", ["code", "workflow"])
def test_a_69_item_eval_is_refused_by_check_eval_pair_and_cells(tmp_path, monkeypatch, capsys, executor):
    """Fail-first: the 69-item curated launch. check_eval names the count and hash against the spec eval; pair and
    cells say it matches no spec eval and list the executor's evals; its items are never read past the ids."""
    from halo_env import backends

    card = _card()
    spec, facts = _spec(tmp_path, monkeypatch, card, t=10)
    _set_wf_bar(card)
    spec = json.loads(card.SPEC.read_text())
    over = _wf_meta(card) if executor == "workflow" else {}
    name = "curated_wf" if executor == "workflow" else "curated"
    short = _short_eval(tmp_path, "short69", sampling_seed=0, serving={**facts, "weights": BASE_WEIGHTS},
                        serving_reported={}, **over)  # fmt: skip
    full = _short_eval(tmp_path, "full150", n=150, sampling_seed=0, serving={**facts, "weights": BASE_WEIGHTS},
                       serving_reported={}, **over)  # fmt: skip
    worlds = backends.load_worlds("halo_worlds")

    ok, line, _data = card.check_eval(spec, name, short, worlds, check_serving=False)
    assert not ok
    assert f"item ids DIFFER: 69 ids (" in line and f"spec {name} has 150 ({spec['evals'][name]['ids_sha256'][:12]})" in line
    ok, line, _data = card.check_eval(spec, name, full, worlds, check_serving=False)
    assert "item ids DIFFER" not in line  # the full set passes the ids check
    want = spec["evals"][name]  # both hashes, labelled; the sorted one is the spec's ids_sha256 for this eval
    assert (f"items sha (ordered) {want['items_sha256'][:12]}, ids_sha256 (sorted, spec) {want['ids_sha256'][:12]};"
            in line)  # fmt: skip

    real = card.stored_items

    def stored_items(eps, traj, worlds):
        if len(eps) != 150:
            pytest.fail("read the items of an eval on the wrong item set")
        return real(eps, traj, worlds)

    monkeypatch.setattr(card, "stored_items", stored_items)
    _eps = {r["id"]: r for r in json.loads(Path(f"{short}.json").read_text())["episodes"]}
    assert card.which_eval(spec, _eps, {}, worlds, json.loads(Path(f"{short}.json").read_text())["meta"]) is None
    evs = "curated_wf 150" if executor == "workflow" else "curated 150"
    with pytest.raises(SystemExit, match=rf"NOT COMPARABLE: .*short69: .*match no spec eval: 69 item ids \(.*{evs}"):
        card.main(["pair", full, short])
    with pytest.raises(SystemExit, match=r"NOT COMPARABLE: .*short69: .*match no spec eval: 69 item ids"):
        card.main(["pair", short, full])
    assert card.main(["cells", short]) == 2
    out = capsys.readouterr().out
    assert "short69: NOT COMPARABLE: matches no spec eval: 69 item ids (" in out and f"the {executor} executor's spec evals: " in out
