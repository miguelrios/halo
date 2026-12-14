"""recipe/gated_backward_check.py: the BA4 stages' first command, which installs nothing."""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

WORK = Path(__file__).resolve().parents[2]


def load():
    spec = importlib.util.spec_from_file_location("gated_backward_check", WORK / "recipe" / "gated_backward_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_vendored_files_are_the_competition_tips_bytes():
    gbc = load()
    # whitecircle/halo d18283633's blobs: halo/kernels/gated_delta_backward.py 51f9237f, halo/kernels/fla_launch.py cf700a81
    assert gbc.VENDORED == {
        "halo/kernels/gated_delta_backward.py": "01d330aa2971bdf4aabf682d1d72d940ab110751164c1c4388f3ac834d085941",
        "halo/kernels/fla_launch.py": "b8bff6f406d06651d4e5eea5dbb76ad37022668b567837301ef132eee66ebf90",
    }
    assert gbc.vendored_problems() == []


def test_a_changed_or_missing_vendored_file_is_named(tmp_path):
    gbc = load()
    for rel in gbc.VENDORED:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(WORK / rel, tmp_path / rel)
    (tmp_path / "halo/kernels/fla_launch.py").write_text("# stock\n")
    assert gbc.vendored_problems(tmp_path) == ["halo/kernels/fla_launch.py is not the vendored bytes (sha256 b8bff6f406d0)"]
    (tmp_path / "halo/kernels/gated_delta_backward.py").unlink()
    assert gbc.vendored_problems(tmp_path)[0] == "halo/kernels/gated_delta_backward.py is missing"


def test_the_vendored_launch_options_register_the_torch_backward():
    text = (WORK / "halo/kernels/fla_launch.py").read_text()
    assert "from halo.kernels.gated_delta_backward import register_torch_gated_backward" in text
    body = text.split("def apply_fla_launch_options() -> None:", 1)[1]
    assert body.split('"""', 2)[2].lstrip().startswith("register_torch_gated_backward()")


def test_the_check_registers_the_backend_and_says_whether_tilelang_is_there(capsys):
    pytest.importorskip("fla")
    pytest.importorskip("halo.kernels.gated_delta_backward")  # a fork checkout: Halo's tree with the overlay
    gbc = load()
    assert gbc.main() == 0
    got = json.loads(capsys.readouterr().out)
    assert got["gated_backward_check"] == "ok" and set(got) == {"gated_backward_check", "triton", "torch_gated_backward",
                                                                 "tilelang_installed"}
    from fla import backends as fla_backends
    from fla.ops.common.backends.tilelang import CommonTileLangBackend

    order = [b.backend_type for b in fla_backends._get_operation_registry("common")._get_sorted_backends()]
    assert order.index(CommonTileLangBackend.backend_type) < order.index("halo_torch")  # tilelang first where installed


def test_the_check_refuses_when_flas_dispatch_is_off(monkeypatch):
    fla_backends = pytest.importorskip("fla.backends")
    pytest.importorskip("halo.kernels.gated_delta_backward")
    gbc = load()
    monkeypatch.setattr(fla_backends, "_DISPATCH_DISABLED", True)
    with pytest.raises(SystemExit, match="FLA_DISABLE_BACKEND_DISPATCH=1 bypasses the torch gated backward"):
        gbc.main()
