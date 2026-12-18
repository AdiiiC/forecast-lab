import os
import subprocess
import sys

import pytest

from forecast_lab import device
from forecast_lab.models import requires_torch


@pytest.mark.parametrize("os_name, isolated", [("macos", True), ("windows", False), ("linux", False)])
def test_torch_models_get_their_own_process_only_on_macos(monkeypatch, os_name, isolated):
    monkeypatch.delenv("FORECAST_LAB_ISOLATE", raising=False)
    assert device.isolate_torch_models(os_name) is isolated


def test_isolation_can_be_forced_either_way(monkeypatch):
    monkeypatch.setenv("FORECAST_LAB_ISOLATE", "1")
    assert device.isolate_torch_models("linux")
    monkeypatch.setenv("FORECAST_LAB_ISOLATE", "0")
    assert not device.isolate_torch_models("macos")


def test_mac_gives_pytorch_the_performance_cores(monkeypatch):
    cores = {"hw.perflevel0.physicalcpu": 8, "hw.physicalcpu": 12}
    monkeypatch.setattr(device, "_sysctl_int", cores.get)
    assert device.torch_cpu_threads("macos") == 8


def test_requires_torch_looks_inside_wrappers():
    assert requires_torch({"name": "conformal", "base": {"name": "nbeats"}})
    assert requires_torch({"name": "ensemble", "members": [{"name": "arima"}, {"name": "chronos"}]})
    assert not requires_torch({"name": "conformal", "base": {"name": "lightgbm"}})


def test_building_a_model_imports_only_its_own_libraries():
    # LightGBM's OpenMP runtime must not be loaded into a process that runs PyTorch.
    code = ("import sys, forecast_lab.models as m; "
            "m.build({'name': 'seasonal_naive'}, season_length=24); "
            "print(sorted(k for k in ('lightgbm', 'torch') if k in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_isolating_process_never_loads_pytorch():
    # With PyTorch isolated, the main process detects the device and seeds the
    # RNGs without importing PyTorch, because it may run LightGBM.
    code = ("import sys; from forecast_lab.device import system_profile; "
            "from forecast_lab.runner import set_seed; "
            "p = system_profile(); set_seed(0); print(p.isolate_torch, 'torch' in sys.modules)")
    env = {**os.environ, "FORECAST_LAB_ISOLATE": "1"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True, env=env)
    assert out.stdout.strip() == "True False"
