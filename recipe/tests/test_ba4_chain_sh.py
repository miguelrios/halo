"""recipe/ba4_chain.sh, the submission's run.command, on a stand-in docker: what it runs, in what order, how it stops
and how a rerun resumes."""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

WORK = Path(__file__).resolve().parents[2]
CHAIN = WORK / "recipe" / "ba4_chain.sh"

# A docker that records its argv and fails on the call whose argv contains $FAIL_ON.
FAKE_DOCKER = """#!/bin/sh
echo "$*" >> "$DOCKER_LOG"
case "$*" in *"$FAIL_ON"*) [ -n "$FAIL_ON" ] && { echo "stand-in failure"; exit 7; } ;; esac
echo '{"ok": true}'
"""


@pytest.fixture
def chain(tmp_path):
    root = tmp_path / "root"
    (root / "recipe" / "qwen3.8-27b").mkdir(parents=True)
    shutil.copyfile(CHAIN, root / "recipe" / "ba4_chain.sh")
    shutil.copyfile(WORK / "recipe" / "qwen3.8-27b" / "compose.env", root / "recipe" / "qwen3.8-27b" / "compose.env")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(FAKE_DOCKER)
    (bin_dir / "docker").chmod(0o755)
    scratch = tmp_path / "scratch"
    log = tmp_path / "docker.log"

    def run(fail_on="", **env):
        e = {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "HALO_SCRATCH": str(scratch),
             "DOCKER_LOG": str(log), "FAIL_ON": fail_on, "HOME": str(tmp_path), **env}
        # bash by name: the rerun calls scripts through an interpreter, so the file's mode is never relied on
        return subprocess.run(["bash", "recipe/ba4_chain.sh"], cwd=root, env=e, capture_output=True, text=True)

    def calls():
        return log.read_text().splitlines() if log.exists() else []

    return run, calls, scratch, root


def order_ba4():
    spec = importlib.util.spec_from_file_location("run_stage_for_chain", WORK / "recipe" / "run_stage.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(WORK / "recipe"))
    spec.loader.exec_module(mod)
    return [line.removeprefix("dc ") for line in mod.order_commands("ba4")]


DC = "compose -f docker-compose.vllm.yml "
VERIFY = "run --rm --no-deps training python3 recipe/ba4.py verify --receipt"
STAGES = ["run --rm --no-deps training python3 recipe/run_stage.py dose3_sft",
          "run --rm --no-deps training python3 recipe/run_stage.py merge --of dose3_sft",
          "run --rm --no-deps training python3 recipe/run_stage.py brier_fit",
          "run --rm --no-deps training python3 recipe/run_stage.py merge --of brier_fit"]


def test_the_stages_are_run_stages_ba4_order():
    try:
        got = order_ba4()
    except ModuleNotFoundError as e:  # run_stage imports ba4.py's pins; fine in a fork checkout and the work tree
        pytest.skip(f"run_stage.py not importable here: {e}")
    assert got == STAGES


def test_it_verifies_then_runs_the_four_stages_in_order(chain):
    run, calls, scratch, _ = chain
    p = run()
    assert p.returncode == 0, p.stderr
    got = calls()
    assert got[0].startswith(DC + VERIFY) and got[0].endswith(str(scratch / "ba4-chain" / "ba4-verify.json"))
    assert got[1:] == [DC + s for s in STAGES]
    assert sorted(f.name for f in (scratch / "ba4-chain").glob("*.done")) == [
        "1-dose3_sft.done", "2-merge_dose3_sft.done", "3-brier_fit.done", "4-merge_brier_fit.done"]
    assert "ba4_chain: ok" in p.stdout


def test_a_failing_stage_stops_the_chain_with_its_reason_and_a_rerun_resumes_there(chain):
    run, calls, scratch, _ = chain
    p = run(fail_on="brier_fit")
    assert p.returncode == 1
    assert "ba4_chain: FAIL: 3 brier_fit exited 7" in p.stderr
    assert [c.removeprefix(DC) for c in calls()[1:]] == STAGES[:3]  # nothing after the failed stage
    assert not (scratch / "ba4-chain" / "3-brier_fit.done").exists()
    before = len(calls())
    p = run()
    assert p.returncode == 0, p.stderr
    rerun = calls()[before:]
    assert rerun[0].startswith(DC + VERIFY) and [c.removeprefix(DC) for c in rerun[1:]] == STAGES[2:]
    assert "1 dose3_sft: done at" in p.stdout and "2 merge_dose3_sft: done at" in p.stdout


def test_a_failing_verify_runs_no_stage(chain):
    run, calls, _, _ = chain
    p = run(fail_on="ba4.py verify")
    assert p.returncode == 1 and "ba4_chain: FAIL: 0 verify exited 7" in p.stderr
    assert len(calls()) == 1


def test_stamps_from_another_commit_refuse_the_run(chain):
    run, calls, scratch, _ = chain
    (scratch / "ba4-chain").mkdir(parents=True)
    (scratch / "ba4-chain" / "1-dose3_sft.done").write_text("commit 0123456789abcdef\n{}\n")
    p = run()
    assert p.returncode == 1 and "was written at 0123456789abcdef" in p.stderr and "remove" in p.stderr
    assert calls() == []


def test_it_needs_halo_scratch(chain):
    run, calls, _, root = chain
    env = {k: v for k, v in os.environ.items() if k != "HALO_SCRATCH"}
    p = subprocess.run(["bash", "recipe/ba4_chain.sh"], cwd=root, env=env, capture_output=True, text=True)
    assert p.returncode != 0 and "set HALO_SCRATCH" in p.stderr


# Inside the Halo image: no docker anywhere on PATH, and python3 is the image's (this stand-in answers `-c "import
# halo"` with $HALO_IMPORT_RC and records every other call with the environment the compose service would have set).
FAKE_PYTHON = """#!/bin/sh
if [ "$1" = "-c" ]; then exit "${HALO_IMPORT_RC:-0}"; fi
echo "$* | CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES HALO_DATA_ROOT=$HALO_DATA_ROOT TMPDIR=$TMPDIR \
NCCL_IB_DISABLE=$NCCL_IB_DISABLE NCCL_NET=$NCCL_NET" >> "$DOCKER_LOG"
case "$*" in *"$FAIL_ON"*) [ -n "$FAIL_ON" ] && { echo "stand-in failure"; exit 7; } ;; esac
echo '{"ok": true}'
"""
TOOLS = ("bash", "dirname", "mkdir", "head", "tail", "tee", "mv", "env", "git")


@pytest.fixture
def in_image(tmp_path):
    root = tmp_path / "root"
    (root / "recipe" / "qwen3.8-27b").mkdir(parents=True)
    shutil.copyfile(CHAIN, root / "recipe" / "ba4_chain.sh")
    shutil.copyfile(WORK / "recipe" / "qwen3.8-27b" / "compose.env", root / "recipe" / "qwen3.8-27b" / "compose.env")
    bin_dir = tmp_path / "image-bin"  # the only PATH entry: the tools the script uses, python3, and no docker
    bin_dir.mkdir()
    for tool in TOOLS:
        found = shutil.which(tool)
        assert found, tool
        (bin_dir / tool).symlink_to(found)
    (bin_dir / "python3").write_text(FAKE_PYTHON)
    (bin_dir / "python3").chmod(0o755)
    scratch = tmp_path / "scratch"
    log = tmp_path / "python.log"

    def run(fail_on="", **env):
        e = {"PATH": str(bin_dir), "HALO_SCRATCH": str(scratch), "DOCKER_LOG": str(log), "FAIL_ON": fail_on,
             "HOME": str(tmp_path), **env}
        return subprocess.run([str(bin_dir / "bash"), "recipe/ba4_chain.sh"], cwd=root, env=e, capture_output=True,
                              text=True)

    def calls():
        return log.read_text().splitlines() if log.exists() else []

    return run, calls, scratch


IMAGE_STAGES = [s.removeprefix("run --rm --no-deps training ") for s in STAGES]


def test_inside_the_image_it_runs_the_same_commands_directly_with_the_services_environment(in_image):
    run, calls, scratch = in_image
    p = run()
    assert p.returncode == 0, p.stderr
    assert "ba4_chain: mode image;" in p.stdout
    got = [c.split(" | ") for c in calls()]
    assert got[0][0] == "recipe/ba4.py verify --receipt " + str(scratch / "ba4-chain" / "ba4-verify.json")
    assert ["python3 " + c[0] for c in got[1:]] == IMAGE_STAGES
    env = (f"CUDA_VISIBLE_DEVICES=0,1 HALO_DATA_ROOT={scratch} TMPDIR={scratch}/tmp "
           "NCCL_IB_DISABLE=1 NCCL_NET=Socket")
    assert {c[1] for c in got} == {env}  # docker-compose.vllm.yml's training service, with compose.env's GPUs
    assert len(list((scratch / "ba4-chain").glob("*.done"))) == 4 and "ba4_chain: ok" in p.stdout


def test_inside_the_image_a_failing_stage_stops_and_a_rerun_resumes(in_image):
    run, calls, scratch = in_image
    p = run(fail_on="merge --of dose3_sft")
    assert p.returncode == 1 and "ba4_chain: FAIL: 2 merge_dose3_sft exited 7" in p.stderr
    assert len(calls()) == 3
    p = run()
    assert p.returncode == 0, p.stderr
    assert ["python3 " + c.split(" | ")[0] for c in calls()[4:]] == IMAGE_STAGES[1:]


def test_with_neither_docker_nor_an_importable_halo_it_refuses_before_any_command(in_image):
    run, calls, _ = in_image
    p = run(HALO_IMPORT_RC="1")
    assert p.returncode == 1 and "no docker on PATH and `import halo` fails" in p.stderr
    assert calls() == []


def test_the_mode_override_wins_over_detection(in_image):
    run, calls, _ = in_image
    p = run(BA4_CHAIN_MODE="host")  # no docker here, so the host path fails at its first command
    assert p.returncode == 1 and "ba4_chain: mode host;" in p.stdout and "FAIL: 0 verify" in p.stderr
    assert calls() == []
