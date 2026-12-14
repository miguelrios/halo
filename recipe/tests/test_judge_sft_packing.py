"""PACKCHECK: judge_sft's packed rows keep each row to itself, through Halo's own data path (recipe/verify/packcheck.py).

Needs HALO_ROOT, an interpreter with Halo's CPU dependencies (transformers, trl, datasets: the halo CPU venv, not a
bare system python, where the check dies on the transformers import) and the pinned revision's tokenizer and config
files (the HF cache, or the Hub); no GPU, no weights."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

WORK = Path(__file__).resolve().parents[2]
CHECK = WORK / "recipe" / "verify" / "packcheck.py"
HALO_ROOT = os.environ.get("HALO_ROOT")
REVISION = json.loads((WORK / "recipe" / "qwen3.8-27b" / "inputs.json").read_text())["model_revision"]

# TRL's own collator without padding-free: one padded row per batch, positions counted straight through the pack.
SWAP_COLLATOR = """
import sys, runpy
sys.path.insert(0, sys.argv[1])
import halo.data.collators.factory as factory
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
factory.select_data_collator = lambda tokenizer, **kw: DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id)
sys.argv = [sys.argv[2]]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def tokenizer_files() -> bool:
    try:
        from huggingface_hub import hf_hub_download

        for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
            hf_hub_download("Qwen/Qwen3.8-27B", name, revision=REVISION)
        return True
    except Exception:  # noqa: BLE001  (offline, no cache)
        return False


pytestmark = pytest.mark.skipif(not HALO_ROOT, reason="set HALO_ROOT to a Halo checkout at the pinned commit")


@pytest.fixture(scope="module")
def files():
    if not tokenizer_files():
        pytest.skip(f"Qwen/Qwen3.8-27B@{REVISION} tokenizer and config files are not reachable")


# datasets' multi-process map starts a multiprocess Manager, which binds an AF_UNIX socket at
# $TMPDIR/pymp-<8>/listener-<8>; Linux caps that path at 107 bytes. pytest's tmp_path for these test names is longer
# than that ("OSError: AF_UNIX path too long", seen through Halo's consensus store as an EOFError), so TMPDIR is a
# short directory of its own and only the datasets cache lives under tmp_path.
SOCKET_TAIL = len("/pymp-xxxxxxxx/listener-xxxxxxxx")
SUN_PATH_MAX = 107


def short_tmpdir() -> str:
    base = tempfile.gettempdir()
    if len(base) + len("/pk-xxxxxxxx") + SOCKET_TAIL > SUN_PATH_MAX:
        base = "/tmp"
    return tempfile.mkdtemp(prefix="pk-", dir=base)


def test_the_socket_path_under_the_check_tmpdir_fits_af_unix():
    d = short_tmpdir()
    try:
        assert len(d) + SOCKET_TAIL <= SUN_PATH_MAX, d
    finally:
        os.rmdir(d)


def packcheck(*argv, tmp_path) -> tuple[int, dict]:
    tmp = short_tmpdir()
    env = {**os.environ, "HF_DATASETS_CACHE": str(tmp_path / "hf"), "TMPDIR": tmp}
    try:
        done = subprocess.run([sys.executable, *argv], capture_output=True, text=True, env=env, cwd=tmp_path,
                              timeout=900)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    lines = [l for l in done.stdout.splitlines() if l.startswith("{")]
    assert lines, done.stderr[-3000:]
    return done.returncode, json.loads(lines[-1])


def test_each_packed_row_attends_only_to_itself_under_halos_collator(files, tmp_path):
    rc, got = packcheck(str(CHECK), tmp_path=tmp_path)
    assert (rc, got["problems"]) == (0, [])
    assert got["collator"] == "DataCollatorForCompletionOnlyLMWithPacking"  # Halo's own, not TRL's
    assert got["batches_mixing_replay_and_judge"] >= 1 and got["rows"] == 19  # 20 rows, one split off for eval
    assert got["stubbed"] and all(m.split(".")[0] == "gram_newton_schulz" for m in got["stubbed"])


def test_the_check_fails_when_a_collator_lets_rows_see_each_other(files, tmp_path):
    rc, got = packcheck("-c", SWAP_COLLATOR, HALO_ROOT, str(CHECK), tmp_path=tmp_path)
    assert rc == 1
    assert any("not DataCollatorForCompletionOnlyLMWithPacking" in p for p in got["problems"])
    assert any("position_ids don't restart" in p for p in got["problems"])
    assert any("cu_seq_lens_q doesn't mark" in p for p in got["problems"])
