"""Model registry and recursive builder.

YAML can address wrappers as first-class:
  - {name: conformal, base: {name: lightgbm, ...}}
  - {name: aci,       base: {name: arima,    ...}, gamma: 0.01}
  - {name: enbpi,     base: {name: prophet,  ...}, B: 20, block_size: 24}

Model modules are imported on first use, so a process only loads the libraries
its own models need. A process that runs PyTorch models never loads LightGBM,
whose OpenMP runtime crashes PyTorch's on macOS.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from importlib import import_module

# name -> (module in forecast_lab.models, class)
_MODELS = {
    "seasonal_naive": ("naive", "SeasonalNaive"),
    "arima":          ("arima", "ARIMAModel"),
    "prophet":        ("prophet_model", "ProphetModel"),
    "lightgbm":       ("lgbm", "LightGBMModel"),
    "nbeats":         ("nbeats", "NBeatsModel"),
    "deepar":         ("deepar", "DeepARModel"),
    "tft":            ("tft", "TFTModel"),
    "patchtst":       ("patchtst", "PatchTSTModel"),
    "tide":           ("tide", "TiDEModel"),
    "chronos":        ("chronos", "ChronosModel"),
    "croston":        ("croston", "CrostonModel"),
    "tsb":            ("croston", "TSBModel"),
    "adida":          ("croston", "ADIDAModel"),
    "ensemble":       ("ensemble", "EnsembleModel"),
    "stacking":       ("stacking", "StackingModel"),
    "best_of_n":      ("best_of_n", "BestOfN"),
}

# Models that train or run inference with PyTorch.
TORCH_MODELS = frozenset({"nbeats", "deepar", "tft", "patchtst", "tide", "chronos"})

_WRAPPERS = {"aci", "enbpi", "conformal", "ensemble", "stacking", "best_of_n"}


def model_class(name: str):
    """Import and return the model class registered under ``name``."""
    module, cls = _MODELS[name]
    return getattr(import_module(f".{module}", __name__), cls)


class _Registry(Mapping):
    """``REGISTRY[name]`` returns the model class, importing its module on demand."""

    def __getitem__(self, name: str):
        return model_class(name)

    def __iter__(self) -> Iterator[str]:
        return iter(_MODELS)

    def __len__(self) -> int:
        return len(_MODELS)


REGISTRY = _Registry()


def requires_torch(spec: dict) -> bool:
    """True if ``spec``, or any model it wraps, runs on PyTorch."""
    if spec.get("name") in TORCH_MODELS:
        return True
    nested = [spec.get("base"), *spec.get("members", [])]
    return any(isinstance(s, dict) and requires_torch(s) for s in nested)


def build(spec: dict, season_length: int):
    """Recursively build a (possibly wrapped) model from a YAML spec.

    Wrapper specs look like:
        {name: aci|enbpi|conformal, base: {...inner spec...}, ...params}
    """
    spec = dict(spec)
    name = spec.pop("name")

    if name in _WRAPPERS:
        if name in ("ensemble", "stacking", "best_of_n"):
            # Pool wrappers expect a list of sub-specs under "members"
            members = [build(s, season_length=season_length) for s in spec.pop("members", [])]
            return model_class(name)(members, **spec)

        inner = build(spec.pop("base"), season_length=season_length)
        if name == "aci":
            from ..conformal_adaptive import ACIWrapper
            return ACIWrapper(inner, **spec)
        if name == "enbpi":
            from ..conformal_adaptive import EnbPIWrapper
            return EnbPIWrapper(inner, **spec)
        from ..conformal import ConformalWrapper
        return ConformalWrapper(
            inner,
            calibration_size=spec.get("calibration_size", 336),
            horizon=spec.get("horizon", 24),
        )

    cls = model_class(name)
    if name == "seasonal_naive":
        return cls(season_length=season_length)
    return cls(**spec)
