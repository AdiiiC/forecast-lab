"""Adaptive compute-device and host-profile helpers.

The YAML configs in this project were originally tuned for a Windows box with an
NVIDIA GPU (see the VRAM / core-count comments in ``configs/energy_cov.yaml``).
This module lets the same configs run unchanged on Apple-Silicon Macs, plain-CPU
hosts, or the original CUDA machine by resolving the device and worker settings
at runtime instead of hard-coding them.

Resolution order for the compute device is CUDA, then Apple MPS, then CPU. Set
the ``FORECAST_LAB_DEVICE`` environment variable to force a specific device.

Per-host settings chosen here:

* macOS: MPS GPU with CPU fallback for unsupported ops; PyTorch CPU threads =
  performance cores; PyTorch models run in a separate process (see
  :func:`isolate_torch_models`).
* Windows and Linux: CUDA when an NVIDIA GPU is present (cuDNN autotuning and
  TF32 matmuls), else CPU; PyTorch CPU threads = physical cores.
"""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass


def pick_device(prefer: str | None = None, in_subprocess: bool = False) -> str:
    """Return the best available torch device string.

    Order: explicit ``prefer`` / ``FORECAST_LAB_DEVICE`` env, then ``cuda``,
    then Apple ``mps``, then ``cpu``. With ``in_subprocess``, PyTorch is
    imported in a short-lived child process instead of this one.
    """
    override = prefer or os.environ.get("FORECAST_LAB_DEVICE")
    if override:
        return override
    if in_subprocess:
        return _probe_torch_in_subprocess()["device"]
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


_TORCH_PROBE = """
import json, torch
d = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
name, mem = "", 0.0
if d == "cuda":
    p = torch.cuda.get_device_properties(0)
    name, mem = p.name, round(p.total_memory / 1e9, 1)
print(json.dumps({"device": d, "gpu_name": name, "gpu_memory_gb": mem}))
"""


def _probe_torch_in_subprocess() -> dict:
    """Detect the PyTorch device without loading PyTorch into this process."""
    import json

    fallback = {"device": "cpu", "gpu_name": "", "gpu_memory_gb": 0.0}
    try:
        out = subprocess.run([sys.executable, "-c", _TORCH_PROBE],
                             capture_output=True, text=True, timeout=300)
        lines = out.stdout.strip().splitlines()
        return json.loads(lines[-1]) if out.returncode == 0 and lines else fallback
    except (OSError, subprocess.SubprocessError, ValueError):
        return fallback


def host_os() -> str:
    """Return ``"macos"``, ``"windows"`` or ``"linux"``."""
    if sys.platform == "darwin":
        return "macos"
    if sys.platform.startswith("win"):
        return "windows"
    return "linux"


def _sysctl_int(key: str) -> int | None:
    try:
        out = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        return int(out.stdout.strip()) if out.returncode == 0 else None
    except ValueError:
        return None


def torch_cpu_threads(os_name: str | None = None) -> int:
    """CPU threads for PyTorch: performance cores on Apple Silicon, else physical cores.

    PyTorch splits parallel loops evenly across its threads, so a hyper-thread or
    an Apple efficiency core holds every chunk back to its slower pace.
    """
    if (os_name or host_os()) == "macos":
        cores = _sysctl_int("hw.perflevel0.physicalcpu") or _sysctl_int("hw.physicalcpu")
        if cores:
            return cores
    try:
        import psutil

        cores = psutil.cpu_count(logical=False)
        if cores:
            return cores
    except Exception:
        pass
    return os.cpu_count() or 1


def isolate_torch_models(os_name: str | None = None) -> bool:
    """Whether PyTorch models should run in their own process.

    On macOS, PyTorch bundles its own ``libomp`` while LightGBM links Homebrew's.
    With both loaded in one process, PyTorch's first parallel op can segfault
    (reproduced on GitHub's macOS runners; the same probe passed on Windows).
    A fresh process for each PyTorch model loads only PyTorch's runtime.
    Set ``FORECAST_LAB_ISOLATE=1`` or ``0`` to force the choice.
    """
    override = os.environ.get("FORECAST_LAB_ISOLATE")
    if override is not None:
        return override.strip().lower() not in {"0", "false", "no", "off", ""}
    return (os_name or host_os()) == "macos"


def configure_torch(device: str, threads: int) -> None:
    """Apply per-host PyTorch settings in the process that runs the models."""
    if device == "mps":
        # Let ops that MPS doesn't implement fall back to CPU instead of raising.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    try:
        import torch
    except ImportError:
        return

    torch.set_num_threads(max(1, threads))
    if device == "cuda":
        torch.backends.cudnn.benchmark = True        # autotune conv kernels per shape
        torch.set_float32_matmul_precision("high")   # TF32 matmuls on Ampere and newer


@dataclass
class SystemProfile:
    device: str
    cpu_count: int
    total_ram_gb: float
    gpu_name: str
    gpu_memory_gb: float
    os_name: str = "linux"
    torch_threads: int = 1
    isolate_torch: bool = False

    @property
    def is_cuda(self) -> bool:
        return self.device == "cuda"

    @property
    def is_mps(self) -> bool:
        return self.device == "mps"


def _total_ram_gb() -> float:
    """Return total physical RAM in GB, cross-platform (Linux/macOS/Windows)."""
    try:
        import psutil

        return round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        pass
    try:
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(stat.ullTotalPhys / 1e9, 1)
    except Exception:
        pass
    return 0.0


def system_profile() -> SystemProfile:
    """Detect the host's compute device, CPU count, RAM, and GPU details.

    When PyTorch models are isolated, PyTorch is probed in a child process so
    this one (which may run LightGBM) never loads PyTorch's OpenMP runtime.
    """
    os_name = host_os()
    isolate = isolate_torch_models(os_name)
    cpu_count = os.cpu_count() or 4
    gpu_name = ""
    gpu_memory_gb = 0.0
    if isolate:
        override = os.environ.get("FORECAST_LAB_DEVICE")
        probe = {"device": override} if override else _probe_torch_in_subprocess()
        device = probe["device"]
        gpu_name = probe.get("gpu_name", "")
        gpu_memory_gb = probe.get("gpu_memory_gb", 0.0)
    else:
        device = pick_device()
        try:
            import torch

            if device == "cuda":
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory_gb = round(
                    torch.cuda.get_device_properties(0).total_memory / 1e9, 1
                )
        except Exception:
            pass
    if device == "mps":
        gpu_name = "Apple MPS"
        # Apple silicon shares unified memory with the CPU.
        gpu_memory_gb = _total_ram_gb()
    return SystemProfile(
        device=device,
        cpu_count=cpu_count,
        total_ram_gb=_total_ram_gb(),
        gpu_name=gpu_name,
        gpu_memory_gb=gpu_memory_gb,
        os_name=os_name,
        torch_threads=torch_cpu_threads(os_name),
        isolate_torch=isolate,
    )


def adapt_config(cfg: dict) -> SystemProfile:
    """Adapt a loaded config dict in-place to the current host.

    Adjusts parallel worker counts and per-model CPU-thread caps to the host's
    core count, and enables the MPS op fallback so models that use ops not yet
    implemented on Apple GPUs degrade to CPU for those ops instead of crashing.
    Returns the detected :class:`SystemProfile`.
    """
    profile = system_profile()

    if profile.is_mps:
        # Let unsupported ops fall back to CPU instead of raising.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    par = cfg.get("parallel")
    if isinstance(par, dict) and par.get("enabled"):
        requested = par.get("n_workers")
        # Leave one core for the OS / main process; never exceed cores available.
        ceiling = max(1, profile.cpu_count - 1)
        par["n_workers"] = min(requested, ceiling) if requested else ceiling

    thread_cap = max(1, profile.cpu_count)
    for spec in _iter_model_specs(cfg):
        if "cpu_threads" in spec:
            spec["cpu_threads"] = min(int(spec["cpu_threads"]), thread_cap)

    return profile


def _iter_model_specs(cfg: dict):
    """Yield every model spec dict in a config, including nested ``base`` models."""
    specs = list(cfg.get("models", []))
    base = cfg.get("base_model")
    if isinstance(base, dict):
        specs.append(base)
    while specs:
        spec = specs.pop()
        if not isinstance(spec, dict):
            continue
        yield spec
        nested = spec.get("base")
        if isinstance(nested, dict):
            specs.append(nested)