"""Run one model's walk-forward backtest, in this process or in a fresh one.

On hosts where PyTorch's OpenMP runtime conflicts with LightGBM's (macOS, see
:func:`forecast_lab.device.isolate_torch_models`), PyTorch models run in a fresh
"spawn" process. That process imports only its own model's libraries, and if it
crashes, the run reports the model as failed instead of dying with it.
"""
from __future__ import annotations

import multiprocessing as mp
import pickle
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
from rich.console import Console


class ModelProcessError(RuntimeError):
    """A model's isolated process exited without returning results."""

    def __init__(self, name: str, exitcode: int | None):
        super().__init__(f"{name}: model process exited with code {exitcode}")
        self.name = name
        self.exitcode = exitcode


def set_seed(s: int):
    random.seed(s)
    np.random.seed(s)
    seed_torch(s)


def seed_torch(s: int) -> None:
    # Seed PyTorch only if this process already uses it: importing it here would
    # put its OpenMP runtime next to LightGBM's (see device.isolate_torch_models).
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)


def safe_streams() -> None:
    """Print characters the console can't encode as '?' instead of crashing.

    Windows consoles and pipes often use cp1252, which has no '→' or '✗'.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def run_model(spec: dict, y, cov, *, season: int, bt: dict, iv: dict, par: dict,
              search: dict | None = None, tune: bool = False, seed: int = 0,
              cache_dir=None, no_cache: bool = False, only=None,
              mlflow_run=None, console: Console | None = None):
    """Backtest one model spec. Returns ``(model_name, fold_results, spec_used)``."""
    from .backtest import backtest
    from .models import build

    console = console or Console()
    if tune and search:
        from .tuning import tune as run_tune
        console.print(f"[yellow]HPO[/] {spec['name']} ({search.get('n_trials', 25)} trials)")
        spec = run_tune(spec, y, season, bt, iv["alpha"], search["space"],
                        n_trials=search.get("n_trials", 25), seed=seed,
                        mlflow_run=mlflow_run)

    model = build(spec, season_length=season)
    # Auto-wrap point-only models with split conformal if requested
    if iv.get("conformal") and not model.produces_intervals:
        from .conformal import ConformalWrapper
        model = ConformalWrapper(model, calibration_size=iv["calibration_size"],
                                 horizon=bt["horizon"])

    cache_file = Path(cache_dir) / f"{model.name}.pkl" if cache_dir else None
    if (cache_file is not None and cache_file.exists() and not no_cache
            and (only is None or model.name not in only)):
        console.print(f"[bold green]→[/] [cyan]{model.name}[/] [dim](loaded from cache)[/]")
        with open(cache_file, "rb") as fh:
            return model.name, pickle.load(fh), spec

    console.print(f"[bold green]→[/] running [cyan]{model.name}[/]")
    common = dict(cov=cov, horizon=bt["horizon"], n_folds=bt["n_folds"],
                  min_train_size=bt["min_train_size"], stride=bt["stride"],
                  mode=bt["mode"], alpha=iv["alpha"], desc=model.name)
    if par.get("enabled", False):
        from .parallel import parallel_backtest
        results = parallel_backtest(model, y, backend=par.get("backend", "process"),
                                    n_workers=par.get("n_workers"), **common)
    else:
        results = backtest(model, y, **common)

    # Checkpoint this model's folds so a re-run can skip it
    if cache_file is not None:
        with open(cache_file, "wb") as fh:
            pickle.dump(results, fh)
    return model.name, results, spec


def _isolated_entry(job: dict, device: str, threads: int, out_path: str) -> None:
    from .device import configure_torch

    safe_streams()
    configure_torch(device, threads)
    set_seed(job.get("seed", 0))
    result = run_model(**job)
    with open(out_path, "wb") as fh:
        pickle.dump(result, fh)


def run_model_isolated(job: dict, *, device: str, threads: int):
    """Run :func:`run_model` in a fresh spawned process and return its result.

    Raises :class:`ModelProcessError` if the process crashes or exits early.
    """
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "result.pkl"
        proc = ctx.Process(target=_isolated_entry, args=(job, device, threads, str(out)))
        proc.start()
        proc.join()
        if proc.exitcode != 0 or not out.exists():
            raise ModelProcessError(job["spec"].get("name", "?"), proc.exitcode)
        with open(out, "rb") as fh:
            return pickle.load(fh)
