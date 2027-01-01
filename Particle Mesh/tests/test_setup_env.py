"""setup_env.py chooses the build of torch that fits the GPU. What it asks the system and what it starts are replaced."""
import importlib.util
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from conftest import PM_DIR

SCRIPT = os.path.join(os.path.dirname(PM_DIR), "setup_env.py")
NVIDIA = "NVIDIA GeForce RTX 5090\n"
ARC, IRIS = "Intel(R) Arc(TM) B390 Graphics\n", "Intel(R) Iris(R) Xe Graphics\n"


@pytest.fixture
def machine(monkeypatch):
    """machine(...): the module on a computer with these adapters, and the commands that it has started."""
    spec = importlib.util.spec_from_file_location("setup_env", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def make(adapters="", nvidia="", banner="", uv="uv"):
        def answer(cmd):
            if cmd[0] == "nvidia-smi":
                return nvidia if len(cmd) > 1 else banner
            assert cmd[0] in ("powershell", "lspci"), cmd
            return adapters if cmd[0] == "powershell" else "".join(
                f"00:02.0 VGA compatible controller: {name}\n" for name in adapters.splitlines())
        started = []
        monkeypatch.setattr(module, "_run", answer)
        monkeypatch.setattr(module, "shutil", SimpleNamespace(
            which={"nvidia-smi": "nvidia-smi" if nvidia else None, "uv": uv}.get))
        monkeypatch.setattr(module, "subprocess", SimpleNamespace(
            run=lambda cmd, **options: started.append(cmd) or subprocess.CompletedProcess(cmd, 0)))
        monkeypatch.delenv("UV", raising=False)
        return module, started
    return make


@pytest.mark.parametrize("computer,backend,says", [
    ({"nvidia": NVIDIA, "banner": "| Driver Version: 595.10  CUDA Version: 13.0 |"}, "cuda", "CUDA 13.0"),
    ({"nvidia": NVIDIA, "banner": "| CUDA Version: 14.2 |", "adapters": ARC}, "cuda", "RTX 5090"),
    ({"nvidia": NVIDIA, "banner": "| no version here |"}, "cuda", "RTX 5090"),
    ({"adapters": ARC}, "xpu", "Arc"),
    ({"adapters": IRIS + ARC}, "xpu", "Arc"),
    ({"adapters": IRIS}, "cpu", "Iris"),
    ({}, "cpu", "no NVIDIA")],
    ids=["new driver", "newer driver, and an Arc", "driver without a version", "Arc", "Arc and Iris", "Iris only", "no GPU"])
def test_the_choice(machine, computer, backend, says):
    module, _ = machine(**computer)
    found, reason = module.detect()
    assert found == backend and says in reason


def test_an_old_driver_is_refused(machine):
    """The build would be installed and then find no GPU."""
    module, _ = machine(nvidia=NVIDIA, banner="| CUDA Version: 12.8 |")
    with pytest.raises(SystemExit, match=r"only supports CUDA 12\.8.*update the NVIDIA driver"):
        module.detect()


def _main(module, monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["setup_env.py", *arguments])
    module.main()


def test_a_dry_run_starts_nothing(machine, monkeypatch, capsys):
    module, started = machine(adapters=ARC)
    _main(module, monkeypatch, "--dry-run")
    assert not started and "sync --extra xpu" in capsys.readouterr().out


def test_it_installs_what_it_says(machine, monkeypatch, capsys):
    module, started = machine(nvidia=NVIDIA, banner="CUDA Version: 13.0")
    _main(module, monkeypatch, "--backend", "cpu")
    assert started[0] == ["uv", "sync", "--extra", "cpu"] and "chosen with --backend" in capsys.readouterr().out


def test_without_uv(machine, monkeypatch):
    module, started = machine(uv=None)
    with pytest.raises(SystemExit, match="uv not found"):
        _main(module, monkeypatch)
    assert not started
