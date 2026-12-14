"""Structural checks on the Qwen3.8-27B retrain recipe: the configs are what bake_train builds, they parse under Halo's
own config loader at the pinned commit, and every path and sha they or inputs.json name exists and matches.

    HALO_ROOT=<Halo checkout at the pinned commit> python -m pytest -q recipe/tests

Needs a Python with Halo's dependencies (the one halo_env's suite runs on). No GPU, no network.
"""

from __future__ import annotations

import hashlib
import json
import re
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

RECIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe_load  # noqa: E402  (recipe's judge_rows bound while a recipe module imports)
WORK = RECIPE.parent
OUT = RECIPE / "qwen3.8-27b"
INPUTS = json.loads((OUT / "inputs.json").read_text())
HALO_ROOT = os.environ.get("HALO_ROOT")

pytestmark = pytest.mark.skipif(not HALO_ROOT, reason="set HALO_ROOT to a Halo checkout at the pinned commit")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name: str, path: Path):
    return recipe_load.load(name, path)


def resolve(rel: str) -> Path:
    """A checkout-relative path: our tree first, then Halo's (the fork holds both at one root)."""
    for root in (WORK, Path(HALO_ROOT)):
        if (root / rel).exists():
            return root / rel
    raise AssertionError(f"{rel} is in neither {WORK} nor {HALO_ROOT}")


def test_halo_root_is_the_pinned_commit():
    head = subprocess.run(["git", "-C", HALO_ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head == INPUTS["halo"]["commit"]


def _halo(tmp_path, *commits):
    """A git repo whose commits write ``{path: text}`` in turn; returns (repo, [shas])."""
    repo, shas = tmp_path / "halo", []
    repo.mkdir(parents=True)
    git = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a],  # noqa: E731
                                    capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
    git("init", "-q")
    for files in commits:
        for rel, text in files.items():
            (repo / rel).write_text(text)
        git("add", "-A")
        git("commit", "-q", "-m", "c")
        shas.append(git("rev-parse", "HEAD"))
    return repo, shas


def test_halo_root_takes_the_pinned_commit_or_a_fork_that_only_adds_files(configs, tmp_path, monkeypatch):
    repo, (base, fork, edit) = _halo(tmp_path, {"halo.py": "x\n"}, {"recipe.py": "y\n"}, {"halo.py": "z\n"})
    monkeypatch.setattr(configs, "HALO_COMMIT", base)
    monkeypatch.setenv("HALO_ROOT", str(repo))
    for sha in (base, fork):
        subprocess.run(["git", "-C", str(repo), "checkout", "-q", sha], check=True)
        assert configs.halo_root() == repo
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", edit], check=True)
    with pytest.raises(SystemExit, match="changes Halo's halo.py"):
        configs.halo_root()
    other, _ = _halo(tmp_path / "o", {"halo.py": "w\n"})  # not x: same content in the same second is the same sha
    monkeypatch.setenv("HALO_ROOT", str(other))
    with pytest.raises(SystemExit, match="the recipe pins"):
        configs.halo_root()


def test_halo_root_defaults_to_the_fork_itself_and_is_put_on_sys_path(configs, tmp_path, monkeypatch):
    repo, (base,) = _halo(tmp_path, {"halo.py": "x\n"})
    (repo / "halo").mkdir()
    monkeypatch.setattr(configs, "WORK", repo)
    monkeypatch.setattr(configs, "HALO_COMMIT", base)
    monkeypatch.delenv("HALO_ROOT", raising=False)
    assert configs.halo_root() == repo
    (repo / "halo").rmdir()
    with pytest.raises(SystemExit, match="set HALO_ROOT"):
        configs.halo_root()
    p = subprocess.run([sys.executable, "-c", "import sys, runpy; sys.argv = ['m', '--check']; "
                        f"runpy.run_path({str(RECIPE / 'make_configs.py')!r}, run_name='__main__')"],
                       capture_output=True, text=True, timeout=300,
                       env={k: v for k, v in {**os.environ, "HALO_ROOT": HALO_ROOT}.items() if k != "PYTHONPATH"})  # fmt: skip
    assert p.returncode == 0, p.stdout + p.stderr  # Halo's package found with no PYTHONPATH


def test_committed_files_are_what_bake_train_builds():
    p = subprocess.run([sys.executable, str(RECIPE / "make_configs.py"), "--check"], capture_output=True, text=True,
                       env={**os.environ, "HALO_ROOT": HALO_ROOT}, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr


@pytest.fixture(scope="module")
def check_configs():
    return load("check_configs", WORK / "halo_env" / "scripts" / "check_configs.py")


def test_sft_config_parses_under_halo(check_configs):
    assert check_configs.check_sft(OUT / "sft.yaml").startswith("sft model=Qwen/Qwen3.8-27B lora_r=64")


def test_env_grpo_config_parses_and_builds_its_environment(check_configs):
    assert check_configs.check_grpo(OUT / "env_grpo.yaml").startswith("grpo env=agentrun_compile")


def test_the_chained_run_override_reaches_the_model_arguments():
    """README's chained command passes the rung-1 merge as --model_name_or_path; Halo's loader applies it."""
    sys.path.insert(0, HALO_ROOT)
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments

    merged = "/scratch/qwen3.8-27b/merged"
    values = HaloArgumentParser((ModelArguments,)).load_values([str(OUT / "env_grpo.yaml"), f"--model_name_or_path={merged}"])
    assert values["model_name_or_path"] == merged
    assert values["model_revision"] == INPUTS["model_revision"]


def test_the_chained_run_requests_the_name_the_server_answers_to(stage):
    """The server serves the merge as the hub id (run_stage.served_check refuses anything else); rollout requests must
    name that id, not the merge's path that Halo would fill an unset model_name from (smoke 2: 404, preflight refused)."""
    sys.path.insert(0, HALO_ROOT)
    from halo.configs.grpo_environmental import AsyncRolloutConfig
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments

    merged = "/scratch/qwen3.8-27b/merged"
    values = HaloArgumentParser((ModelArguments, AsyncRolloutConfig)).load_values(
        [str(OUT / "env_grpo.yaml"), f"--model_name_or_path={merged}"])
    assert values["model_name"] == stage.MODEL == INPUTS["model"]


def test_every_path_the_configs_name_exists():
    sft = yaml.safe_load((OUT / "sft.yaml").read_text())
    grpo = yaml.safe_load((OUT / "env_grpo.yaml").read_text())
    for rel in (sft["chat_template"], grpo["chat_template"]):
        assert rel in INPUTS["templates"], rel
        resolve(rel)
    assert sft["dataset"] == [INPUTS["sft_rows"]["path"]]
    assert grpo["dataset"] == [INPUTS["grpo_data"]["path"]]
    assert sft["model_revision"] == grpo["model_revision"] == INPUTS["model_revision"]
    assert grpo["model_name_or_path"] == sft["model_name_or_path"] == INPUTS["model"]


def test_templates_pin_and_cards_match_their_shas():
    for rel, want in INPUTS["templates"].items():
        assert sha256(resolve(rel)) == want, rel
    assert sha256(WORK / INPUTS["agentrun"]["host"]) == INPUTS["agentrun"]["host_sha256"]
    assert sha256(WORK / INPUTS["runtime_patch"]["lock"]) == INPUTS["runtime_patch"]["lock_sha256"]
    assert INPUTS["sft_rows"]["sha256"] in (WORK / INPUTS["sft_rows"]["card"]).read_text()
    grpo_card = json.loads((WORK / INPUTS["grpo_data"]["card"]).read_text())[INPUTS["grpo_data"]["card_entry"]]
    assert grpo_card["files_sha256"] == INPUTS["grpo_data"]["files_sha256"]


def test_local_datasets_match_their_cards():
    """The data is not in git; where it is on disk, it must be the carded bytes."""
    rows = WORK / INPUTS["sft_rows"]["path"]
    grpo = WORK / INPUTS["grpo_data"]["path"]
    if not rows.exists() and not grpo.exists():
        pytest.skip("no local copy of either dataset (recipe/README.md, Data)")
    if rows.exists():
        assert sha256(rows) == INPUTS["sft_rows"]["sha256"]
    if grpo.exists():
        want = INPUTS["grpo_data"]["files_sha256"]
        got = {str(f.relative_to(grpo)): sha256(f) for f in sorted(grpo.rglob("*")) if f.is_file()}
        assert got == want


# --- runtime patch ---------------------------------------------------------------------------------------------------

LOCK = json.loads((RECIPE / "runtime_lock.json").read_text())


@pytest.fixture(scope="module")
def patch():
    return load("runtime_patch", RECIPE / "runtime_patch.py")


def test_lock_pins_the_three_wheels_and_holds_the_rest():
    names = [w["name"] for w in LOCK["wheels"]]
    assert names == ["tilelang", "cloudpickle", "z3-solver"]
    assert {w["name"]: w["version"] for w in LOCK["wheels"]} == {"tilelang": "0.1.16", "cloudpickle": "3.1.3",
                                                                  "z3-solver": "4.15.4.0"}
    for w in LOCK["wheels"]:
        assert w["name"] not in LOCK["held"]
        assert len(w["sha256"]) == 64 and int(w["sha256"], 16) >= 0
        assert w["file"].replace("_", "-").startswith(f"{w['name']}-{w['version']}-")
        assert w["url"].startswith("https://files.pythonhosted.org/") and w["url"].endswith("/" + w["file"])
    # The stack the patch must not move (fla #640's fix is tilelang under exactly these).
    for name, version in {"torch": "2.11.0+cu130", "triton": "3.6.0+git5d72932fc5.nv26.3", "fla-core": "0.6.0",
                          "flash-linear-attention": "0.6.0", "nvidia-nccl-cu13": "2.31.2", "nvidia-cublas": "13.8.0.4",
                          "transformers": "5.24.1", "halo": "1.3.0"}.items():
        assert LOCK["held"][name] == version
    # tilelang 0.1.16's requirements other than the two wheels are already in the image.
    for dep in ("apache-tvm-ffi", "torch-c-dlpack-ext", "ml-dtypes", "numpy", "psutil", "torch", "tqdm", "typing-extensions"):
        assert dep in LOCK["held"], dep
    assert LOCK["image"] == INPUTS["halo"]["train_image"]


def test_held_check_names_a_moved_missing_or_extra_distribution(patch):
    have = dict(LOCK["held"])
    patch.check_held(LOCK, have, "before")  # the image as locked
    patch.check_held(LOCK, {**have, **{w["name"]: w["version"] for w in LOCK["wheels"]}}, "after")
    moved = {**have, "nvidia-nccl-cu13": "2.28.9"}
    with pytest.raises(SystemExit, match=r"moved \['nvidia-nccl-cu13 2.31.2 -> 2.28.9'\]"):
        patch.check_held(LOCK, moved, "after")
    missing = {k: v for k, v in have.items() if k != "triton"}
    with pytest.raises(SystemExit, match=r"missing \['triton'\]"):
        patch.check_held(LOCK, missing, "after")
    with pytest.raises(SystemExit, match=r"not in the image lock \['nvidia-cublas-cu12'\]"):
        patch.check_held(LOCK, {**have, "nvidia-cublas-cu12": "12.9.1.4"}, "after")


def test_patch_state_refuses_a_wrong_version(patch):
    assert patch.patched_state(LOCK, {}) == "none"
    assert patch.patched_state(LOCK, {"cloudpickle": "3.1.3"}) == "partial"
    assert patch.patched_state(LOCK, {w["name"]: w["version"] for w in LOCK["wheels"]}) == "all"
    with pytest.raises(SystemExit, match="tilelang is installed at 0.1.15"):
        patch.patched_state(LOCK, {"tilelang": "0.1.15"})


def test_supplied_wheels_are_checked_by_sha256(patch, tmp_path):
    for w in LOCK["wheels"]:
        (tmp_path / w["file"]).write_bytes(b"not the wheel")
    with pytest.raises(SystemExit, match=r"tilelang-0\.1\.16-.*sha256 .* the lock pins 26c190bb"):
        patch.fetch(LOCK, tmp_path)
    with pytest.raises(SystemExit, match="--wheel-dir has no"):
        patch.fetch(LOCK, tmp_path / "empty")


# The versions a Modal-built container on hopper-1.3.0 reported for packages Modal's client install moves. The first
# lock was read in such a container, and the stock image (the grader's) refused it on all 16 (Lambda, 2026-12-02).
MODAL_BUILT = {"aiohappyeyeballs": "2.6.1", "aiohttp": "3.12.7", "aiosignal": "1.3.2", "attrs": "25.3.0", "cbor2": "5.7.0",
               "certifi": "2026.10.19", "frozenlist": "1.6.0", "grpclib": "0.4.8", "h2": "4.2.0", "hpack": "4.1.0",
               "idna": "3.10", "multidict": "6.4.4", "propcache": "0.3.1", "protobuf": "6.31.1",
               "typing-extensions": "4.13.2", "yarl": "1.20.0"}


def test_the_held_set_is_the_stock_image_not_a_modal_built_container():
    assert {n: LOCK["held"][n] for n in MODAL_BUILT if LOCK["held"][n] == MODAL_BUILT[n]} == {}
    assert LOCK["held"]["protobuf"] == "6.33.6" and LOCK["held"]["aiohttp"] == "3.14.5"
    digest = "sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
    assert LOCK["image_digest"] == INPUTS["halo"]["train_image_digest"] == digest
    env = (OUT / "compose.env").read_text()
    assert f"TRAIN_IMAGE={LOCK['image']}@{digest}\n" in env
    assert f"VLLM_IMAGE={INPUTS['halo']['vllm_image']}@{INPUTS['halo']['vllm_image_digest']}\n" in env


def test_a_held_mismatch_names_the_image_digest(patch):
    with pytest.raises(SystemExit, match=r"read on public\.ecr\.aws/whitecircle/halo:hopper-1\.3\.0@sha256:aaeab65b"):
        patch.check_held(LOCK, {**LOCK["held"], **MODAL_BUILT}, "before")


# --- host prerequisites (recipe/prereq.py) ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def prereq():
    return load("prereq", RECIPE / "prereq.py")


def fake_run(replies: dict):
    """A `run` for prereq: the first reply whose key is in the command line, else rc 0 and no output."""
    calls = []

    def run(cmd):
        calls.append(cmd)
        line = " ".join(cmd)
        for key, (rc, out) in replies.items():
            if key in line:
                return subprocess.CompletedProcess(cmd, rc, out, "")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    run.calls = calls
    return run


REF = f"{LOCK['image']}@{LOCK['image_digest']}"
OTHER = "sha256:" + "0" * 64


def test_prereq_image_check_names_the_digest_not_a_package(prereq):
    ok = fake_run({"image inspect": (0, f'["{LOCK["image"].split(":")[0]}@{LOCK["image_digest"]}"]')})
    assert prereq.check_image(REF, LOCK, ok) == {"train_image": REF, "digest_ok": True, "pulled": False}
    with pytest.raises(SystemExit, match=rf"resolves to \['{OTHER}'\]; runtime_lock\.json was read on {LOCK['image_digest']}"):
        prereq.check_image(REF, LOCK, fake_run({"image inspect": (0, f'["x@{OTHER}"]')}))
    with pytest.raises(SystemExit, match=rf"pins {OTHER}; runtime_lock\.json was read on .*@{LOCK['image_digest']}"):
        prereq.check_image(f"{LOCK['image']}@{OTHER}", LOCK, ok)
    with pytest.raises(SystemExit, match="pins no digest"):
        prereq.check_image(LOCK["image"], LOCK, ok)


def test_prereq_cuda_802_fails_fast_with_the_fabricmanager_state(prereq):
    run = fake_run({"docker run": (0, "CUINIT 802\n"), "systemctl is-active nvidia-fabricmanager": (3, "inactive\n")})
    with pytest.raises(SystemExit, match=r"^prereq: FAIL: CUDA 802: nvidia-fabricmanager is inactive; on NVSwitch "
                                         r"\(SXM\) boxes it must be active$"):
        prereq.check_gpus(REF, run)
    assert not any("start" in c for c in run.calls)  # the recipe never starts a system service
    four = "CUINIT 0\nCUDEVICES 4\n" + "".join(f"GPU {i} ok\n" for i in range(4))
    assert prereq.check_gpus(REF, fake_run({"docker run": (0, four)})) == {"gpus_ok": 4}
    with pytest.raises(SystemExit, match="cuInit returned 100"):
        prereq.check_gpus(REF, fake_run({"docker run": (0, "CUINIT 100\n")}))
    with pytest.raises(SystemExit, match="GPU 1 failed"):
        prereq.check_gpus(REF, fake_run({"docker run": (0, "CUINIT 0\nGPU 0 ok\nGPU 1 FAIL RuntimeError('x')\nGPU 2 ok\n")}))
    with pytest.raises(SystemExit, match="2 GPU"):
        prereq.check_gpus(REF, fake_run({"docker run": (0, "CUINIT 0\nGPU 0 ok\nGPU 1 ok\n")}))
    probe = fake_run({"docker run": (0, four)})
    prereq.check_gpus(REF, probe)
    assert probe.calls[0][:6] == ["docker", "run", "--rm", "--gpus", "all", REF]  # the image's own entrypoint
    assert "--entrypoint" not in probe.calls[0]


# --- stage runner ----------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def stage():
    return load("run_stage", RECIPE / "run_stage.py")


def training_container_env(host_scratch: str) -> dict:
    """The environment the stock compose file gives the training service, for a host HALO_SCRATCH: read from the pinned
    Halo checkout's docker-compose.vllm.yml, ${HALO_SCRATCH...} interpolated, other variables dropped."""
    import yaml

    svc = yaml.safe_load((Path(HALO_ROOT) / "docker-compose.vllm.yml").read_text())["services"]["training"]
    env = {}
    for item in svc["environment"]:
        if "=" in item:
            k, v = item.split("=", 1)
            if "${" in v.replace("${HALO_SCRATCH:?", ""):
                continue
            env[k] = re.sub(r"\$\{HALO_SCRATCH:\?[^}]*\}", host_scratch, v)
    return env


def test_stages_find_the_scratch_volume_inside_the_stock_training_container(stage, monkeypatch):
    """Lambda rehearsal 847cf49a: merge failed "HALO_SCRATCH is not set" inside `dc run training`. The compose file
    mounts HALO_SCRATCH but passes it in as HALO_DATA_ROOT, so the stages must read that."""
    env = training_container_env("/scratch")
    assert "HALO_SCRATCH" not in env and env["HALO_DATA_ROOT"] == "/scratch"
    monkeypatch.delenv("HALO_SCRATCH", raising=False)
    monkeypatch.delenv("HALO_DATA_ROOT", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    merge = stage.plan("merge")
    assert merge[1][merge[1].index("--output_dir") + 1] == "/scratch/qwen3.8-27b/merged"
    assert stage.plan("env_grpo")[-1][-1] == "--model_name_or_path=/scratch/qwen3.8-27b/merged"
    assert stage.stage_env()["AGENTRUN_NODE_CACHE"] == "/scratch/agentrun-node"
    monkeypatch.delenv("HALO_DATA_ROOT")
    with pytest.raises(SystemExit, match="HALO_DATA_ROOT"):
        stage.plan("merge")


def test_env_grpo_runs_halo_entry_without_gap_dump_unless_asked(stage, monkeypatch):
    monkeypatch.setenv("HALO_SCRATCH", "/scratch")
    chained = stage.plan("env_grpo")
    trainer = chained[-1]
    assert trainer[:3] == ["torchrun", "--nproc_per_node=2", "halo_env/scripts/train_compile_grpo.py"]
    assert trainer[3:] == ["recipe/qwen3.8-27b/env_grpo.yaml", "--model_name_or_path=/scratch/qwen3.8-27b/merged"]
    assert not any("gap_dump" in part for cmd in chained for part in cmd)
    assert stage.plan("env_grpo", init="base")[-1][3:] == ["recipe/qwen3.8-27b/env_grpo.yaml"]
    assert "modal_launch/gap_dump.py" in stage.plan("env_grpo", gap_dump=True)[-1]
    assert chained[0][1:] == ["recipe/runtime_patch.py"]


def test_sft_and_merge_commands_use_the_committed_config_and_halo_scripts(stage, monkeypatch):
    monkeypatch.setenv("HALO_SCRATCH", "/scratch")
    assert stage.plan("sft")[-1] == ["halo", "launch", "sft", "recipe/qwen3.8-27b/sft.yaml", "-n", "2"]
    merge = stage.plan("merge")
    for cmd in merge[1:]:
        script = Path(cmd[1])
        assert (WORK / script).is_file() or (Path(HALO_ROOT) / script).is_file(), script
    assert [c[2] for c in merge[2:5]] == ["identity", "weights", "logits"] and merge[5][1] == "recipe/fold_check.py"
    assert merge[3][merge[3].index("--base") + 1] == "<base snapshot>"


@pytest.mark.parametrize("fails", ["", "logits", "fold_check", "identity", "weights"])
def test_merge_exit_status_ignores_the_recorded_steps(stage, monkeypatch, tmp_path, capsys, fails):
    """The logit comparison and the fold measurement are recorded and never gate (lead, merge gate (A)); a gate's
    failure still fails the stage."""
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path))
    monkeypatch.setattr(stage, "check_code", lambda roots: [])
    monkeypatch.setattr(stage, "check_data", lambda root, which=None: [])
    monkeypatch.setattr(stage, "last_adapter", lambda explicit, source="sft": tmp_path / "ck")
    monkeypatch.setattr(stage, "pinned_adapter", lambda adapter, dest, parent=None: dest)
    ran = []

    def fake_run(cmd, *a, **k):
        ran.append(cmd)
        if cmd[:2] == [sys.executable, "-c"]:  # the base snapshot lookup
            return subprocess.CompletedProcess(cmd, 0, stdout="/hf/snap\n", stderr="")
        return subprocess.CompletedProcess(cmd, 1 if fails and any(fails in c for c in cmd) else 0)

    monkeypatch.setattr(stage.subprocess, "run", fake_run)
    if fails in ("identity", "weights"):
        with pytest.raises(stage.StageError, match=fails):
            stage.main(["merge"])
        return
    assert stage.main(["merge"]) == 0
    done = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert done["ok"] is True
    assert done["recorded_exit"] == {"logits": int(fails == "logits"), "fold": int(fails == "fold_check")}
    assert any("/hf/snap" in cmd for cmd in ran if "recipe/fold_check.py" in cmd)


def test_data_stage_builds_with_the_card_command(stage):
    cmd = stage.plan("data")[0]
    assert cmd[:3] == ["cd", "halo_env", "&&"]
    assert " ".join(cmd[4:]) == INPUTS["grpo_data"]["build"]["argv"].split(" ", 1)[1]


def test_stage_checks_pass_on_this_tree_and_name_a_changed_file(stage, tmp_path):
    assert stage.check_code([WORK, Path(HALO_ROOT)]) == []
    if (WORK / INPUTS["sft_rows"]["path"]).exists() and (WORK / INPUTS["grpo_data"]["path"]).exists():
        assert stage.check_data(WORK) == []
    (tmp_path / INPUTS["sft_rows"]["path"]).parent.mkdir(parents=True)
    (tmp_path / INPUTS["sft_rows"]["path"]).write_text("{}\n")
    bad = stage.check_data(tmp_path)
    assert bad[0].startswith(INPUTS["sft_rows"]["path"] + ": sha256 ")
    assert bad[1].startswith(INPUTS["grpo_data"]["path"] + ": differs from its card")


def test_the_packed_rows_unpack_to_the_pin_and_a_plain_file_is_never_overwritten(stage, tmp_path):
    import gzip

    packed = WORK / INPUTS["sft_rows"]["packed"]
    if not packed.is_file():
        pytest.skip("CW's rung-1 SFT rows are held back from the fork overlay")
    assert INPUTS["sft_rows"]["packed"] == INPUTS["sft_rows"]["path"] + ".gz"
    assert hashlib.sha256(gzip.decompress(packed.read_bytes())).hexdigest() == INPUTS["sft_rows"]["sha256"]
    dst = tmp_path / INPUTS["sft_rows"]["packed"]
    dst.parent.mkdir(parents=True)
    dst.write_bytes(packed.read_bytes())
    assert stage.check_data(tmp_path, ("sft_rows",)) == []  # unpacked on the check, then checked by sha
    assert sha256(tmp_path / INPUTS["sft_rows"]["path"]) == INPUTS["sft_rows"]["sha256"]
    assert sorted(p.name for p in dst.parent.iterdir()) == ["messages.jsonl", "messages.jsonl.gz"]
    (tmp_path / INPUTS["sft_rows"]["path"]).write_text("{}\n")  # a plain file present wins, and is checked as is
    assert stage.check_data(tmp_path, ("sft_rows",))[0].startswith(INPUTS["sft_rows"]["path"] + ": sha256 ")
    dst.write_bytes(gzip.compress(b"{}\n", mtime=0))  # a packed file of other rows fails the same pin
    (tmp_path / INPUTS["sft_rows"]["path"]).unlink()
    assert stage.check_data(tmp_path, ("sft_rows",))[0].startswith(INPUTS["sft_rows"]["path"] + ": sha256 ")


def test_pinned_adapter_names_the_hub_base_and_refuses_another_revision(stage, tmp_path):
    adapter = tmp_path / "checkpoint-3"
    adapter.mkdir()
    snap = f"/root/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/{INPUTS['model_revision']}"
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": snap, "r": 64}))
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    (adapter / "optimizer.pt").write_bytes(b"o")
    out = stage.pinned_adapter(adapter, tmp_path / "pinned")
    cfg = json.loads((out / "adapter_config.json").read_text())
    assert cfg == {"base_model_name_or_path": "Qwen/Qwen3.8-27B", "r": 64, "revision": INPUTS["model_revision"]}
    assert sorted(p.name for p in out.iterdir()) == ["adapter_config.json", "adapter_model.safetensors"]
    other = snap.replace(INPUTS["model_revision"], "0" * 40)
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": other}))
    with pytest.raises(SystemExit, match="trained on revision 0000"):
        stage.pinned_adapter(adapter, tmp_path / "pinned2")


def test_env_grpo_config_defaults_to_env_grpo_yaml_and_takes_a_sibling(stage, monkeypatch, tmp_path):
    monkeypatch.setenv("HALO_SCRATCH", "/scratch")
    default = stage.plan("env_grpo")
    assert stage.ENV_GRPO_CONFIG == "recipe/qwen3.8-27b/env_grpo.yaml" and default[-1][3] == stage.ENV_GRPO_CONFIG
    assert stage.plan("env_grpo", config=stage.ENV_GRPO_CONFIG) == default
    assert stage.plan("env_grpo", config="recipe/qwen3.8-27b/env_grpo_codemode.yaml")[-1][3] == "recipe/qwen3.8-27b/env_grpo_codemode.yaml"
    # a tree whose two configs differ, so the preflight and the trainer must both read the one named
    recipe = tmp_path / "recipe" / "qwen3.8-27b"
    recipe.mkdir(parents=True)
    for name, fmt in (("env_grpo", "js"), ("alt", "py")):
        (recipe / f"{name}.yaml").write_text(yaml.safe_dump({"environment_kwargs": {"runner_kwargs": {"n": name}, "format": fmt}}))
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "x.yaml").write_text((recipe / "alt.yaml").read_text())
    monkeypatch.setattr(stage, "ROOT", tmp_path)
    monkeypatch.setattr(stage, "RECIPE", recipe)
    base = stage.plan("env_grpo", init="base")
    assert base[1][-2:] == [json.dumps({"n": "env_grpo"}), "js"] and base[-1][3:] == ["recipe/qwen3.8-27b/env_grpo.yaml"]
    alt = stage.plan("env_grpo", init="base", config="recipe/qwen3.8-27b/alt.yaml", sets=["max_steps=2"])
    assert alt[1][-2:] == [json.dumps({"n": "alt"}), "py"] and alt[-1][3:] == ["recipe/qwen3.8-27b/alt.yaml", "--max_steps=2"]
    for bad in ("recipe/qwen3.8-27b/missing.yaml", "other/x.yaml", "recipe/qwen3.8-27b/../../other/x.yaml"):
        with pytest.raises(SystemExit, match="--config"):
            stage.plan("env_grpo", config=bad)
    (recipe / "inputs.json").write_text("{}")
    with pytest.raises(SystemExit, match="--config"):
        stage.plan("env_grpo", config="recipe/qwen3.8-27b/inputs.json")
    with pytest.raises(SystemExit, match="--config applies to env_grpo"):
        stage.plan("sft", config="recipe/qwen3.8-27b/alt.yaml")


def test_field_overrides_follow_the_committed_config_and_only_where_halo_reads_them(stage, monkeypatch):
    monkeypatch.setenv("HALO_SCRATCH", "/scratch")
    sft = stage.plan("sft", sets=["max_steps=4", "save_strategy=steps"])[-1]
    assert sft[3:] == ["recipe/qwen3.8-27b/sft.yaml", "-n", "2", "--max_steps=4", "--save_strategy=steps"]
    grpo = stage.plan("env_grpo", sets=["max_steps=2"])[-1]
    assert grpo[-2:] == ["--model_name_or_path=/scratch/qwen3.8-27b/merged", "--max_steps=2"]
    r4 = stage.plan("r4_sft", sets=["max_steps=2"])[-1]
    assert r4 == ["halo", "launch", "sft", "recipe/qwen3.8-27b/r4_sft.yaml", "-n", "2", "--max_steps=2"]
    with pytest.raises(SystemExit, match="--set applies to sft, env_grpo, judge_sft, r4_sft, dose3_sft, vj3_sft and rft1_sft, not merge"):
        stage.plan("merge", sets=["max_steps=2"])
    with pytest.raises(SystemExit, match="key=value"):
        stage.plan("sft", sets=["--max_steps 4"])


def test_install_diff_must_be_exactly_the_three_wheels(patch):
    want = {w["name"]: w["version"] for w in LOCK["wheels"]}
    held = dict(LOCK["held"])
    change = patch.diff(held, {**held, **want})
    assert change == {"added": want, "removed": {}, "changed": {}}
    patch.check_added(LOCK, change, "none")
    with pytest.raises(SystemExit, match="changed more than the three wheels"):
        patch.check_added(LOCK, patch.diff(held, {**held, "tilelang": "0.1.16"}), "none")
    with pytest.raises(SystemExit, match="changed more than"):
        patch.check_added(LOCK, patch.diff(held, {**held, **want, "nvidia-nccl-cu13": "2.28.9"}), "none")
    patch.check_added(LOCK, patch.diff({**held, "cloudpickle": "3.1.3"}, {**held, **want}), "partial")


# --- final-recipe guard ----------------------------------------------------------------------------------------------

def test_rung2_saves_an_adapter():
    """Halo's env GRPO saves nothing after train(): with save_strategy 'no' a retrain leaves no adapter."""
    grpo = yaml.safe_load((OUT / "env_grpo.yaml").read_text())
    assert grpo["save_strategy"] == "steps" and grpo["save_steps"] > 0


@pytest.fixture(scope="module")
def configs():
    return load("make_configs", RECIPE / "make_configs.py")


def test_final_refuses_drafts_shakedown_rows_and_a_missing_ladder(configs):
    built = {"sft": yaml.safe_load((OUT / "sft.yaml").read_text()), "env_grpo": yaml.safe_load((OUT / "env_grpo.yaml").read_text())}
    problems = configs.final_problems(built)
    if configs.DRAFT:
        assert any("is a draft" in p for p in problems)
    if INPUTS["sft_rows"]["sha256"] in configs.SHAKEDOWN_ONLY_SFT:
        assert any("shakedown-only" in p for p in problems)
    assert INPUTS["status"] == {k: f"draft: {v}" for k, v in configs.DRAFT.items()}
    # A final-ready set passes: no draft, re-sourced rows, the accuracy ladder, an adapter saved.
    env = {k: v for k, v in built["env_grpo"]["environment_kwargs"].items() if k not in configs.FINAL_LADDER}
    final = {**built, "env_grpo": {**built["env_grpo"], "environment_kwargs": {**env, "ladder": dict(configs.FINAL_LADDER)}}}
    # The ladder written flat into environment_kwargs (the env's unknown-argument crash) must not pass as final.
    flat = {**built, "env_grpo": {**built["env_grpo"], "environment_kwargs": {**env, **configs.FINAL_LADDER}}}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(configs, "DRAFT", {})
        mp.setattr(configs, "SFT_ROWS_SHA256", "f" * 64)
        assert configs.final_problems(final) == []
        assert "saves no adapter" in " ".join(configs.final_problems({**final, "env_grpo": {**final["env_grpo"], "save_strategy": "no"}}))
        assert any("environment_kwargs.ladder" in p for p in configs.final_problems(flat))
        both = {**final, "env_grpo": {**final["env_grpo"], "environment_kwargs": {**final["env_grpo"]["environment_kwargs"], "cost_weight": 0}}}
        assert any("environment_kwargs.ladder" in p for p in configs.final_problems(both))
    assert "45e652b8290ca6cbe04b1b8c3ed670bd6606f560b0f2377b35ac19664986da96" in configs.SHAKEDOWN_ONLY_SFT


SELECTS = {"load_best_model_at_end": True, "metric_for_best_model": "eval_loss", "greater_is_better": False,
           "early_stop_entropy_band": [0.1, 2.0], "early_stop_logratio_gap": 0.5, "early_stop_on_skipped_updates": True}


@pytest.mark.parametrize("kind", ["sft", "env_grpo"])
@pytest.mark.parametrize("key", sorted(SELECTS))
def test_final_refuses_a_checkpoint_an_eval_picks_or_an_early_stop_ends(configs, kind, key):
    """Each rung keeps its last checkpoint at its fixed step count: --final refuses any key that picks one by an eval
    metric or ends the run early, in either file."""
    assert set(SELECTS) == set(configs.FIXED_CHECKPOINT)
    built = {k: yaml.safe_load((OUT / f"{k}.yaml").read_text()) for k in ("sft", "env_grpo")}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(configs, "DRAFT", {})
        assert configs.final_problems(built) == []
        problems = configs.final_problems({**built, kind: {**built[kind], key: SELECTS[key]}})
    assert len(problems) == 1 and problems[0].startswith(f"{kind}.yaml sets {{'{key}'"), problems


def test_the_recipe_resolves_to_its_last_checkpoint_under_halos_parsers(configs):
    """--final reads only the keys the files set, so the defaults the files inherit must be off too: parse both files
    with the dataclasses Halo's sft and env GRPO scripts parse, and read each key back."""
    import dataclasses

    sys.path.insert(0, HALO_ROOT)
    from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.sft import SFTScriptArguments
    from trl import GRPOConfig, SFTConfig

    types = {"sft": (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments),
             "env_grpo": (EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig, GRPOConfig,
                          ModelArguments, ParallelismArguments)}
    for kind, classes in types.items():
        parser = HaloArgumentParser(classes)
        values = {**parser.load_values([str(OUT / f"{kind}.yaml")]), "use_cpu": True, "bf16": False}
        got = {f.name: getattr(obj, f.name) for obj in parser.parse_dict(values) for f in dataclasses.fields(obj)}
        hf = ("load_best_model_at_end", "metric_for_best_model", "greater_is_better")
        want = {k: v for k, v in configs.FIXED_CHECKPOINT.items() if kind == "env_grpo" or k in hf}
        assert {k: got.get(k, "missing") for k in want} == want, kind


def test_the_sft_rows_sha_is_one_constant_and_its_card_must_name_it(configs):
    card = json.loads((WORK / INPUTS["sft_rows"]["card"]).read_text())
    assert configs.card_entry(card, configs.SFT_ROWS_SHA256)["rows"] == INPUTS["sft_rows"]["rows"]
    with pytest.raises(SystemExit, match="no entry in the card records"):
        configs.card_entry(card, "0" * 64)


def test_env_grpo_carries_the_climb_ladder_and_refuses_a_different_builder_ladder(configs):
    grpo = yaml.safe_load((OUT / "env_grpo.yaml").read_text())
    assert grpo["environment_kwargs"]["ladder"] == configs.FINAL_LADDER
    assert not set(grpo["environment_kwargs"]) & set(configs.FINAL_LADDER)
    assert configs.with_ladder({"ladder": dict(configs.FINAL_LADDER)})["ladder"] == configs.FINAL_LADDER
    with pytest.raises(ValueError, match="bake_train writes the ladder"):
        configs.with_ladder({"ladder": {"cost_weight": 0.15, "repair_discount": 0.8}})


def test_check_final_reads_the_configs_as_written(configs, capsys):
    """--check --final judges the files the recipe ships (paths, ladder and model_name added), not bake_train's raw
    output: the committed set's only problems are its drafts and its unpinned rung-3 inputs (the ladder is there, the
    rows are re-sourced)."""
    rc = configs.main(["--check", "--final"])
    problems = [l for l in capsys.readouterr().err.splitlines() if l.startswith("not final:")]
    pending = [n for n, e in configs.PENDING.items() if e["sha256"] is None]
    assert rc == (1 if configs.DRAFT or pending else 0)
    assert len(problems) == len(configs.DRAFT) + len(pending), problems
    assert all("is a draft" in p or "is not pinned" in p for p in problems), problems
