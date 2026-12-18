import numpy as np
import pandas as pd
import pytest

from forecast_lab.covariates import Covariates
from forecast_lab.runner import ModelProcessError, run_model, run_model_isolated


def _job(spec):
    idx = pd.date_range("2024-01-01", periods=600, freq="h")
    y = pd.Series(10 + np.sin(np.arange(600) * 2 * np.pi / 24), index=idx)
    return dict(spec=spec, y=y, cov=Covariates(), season=24,
                bt={"horizon": 24, "n_folds": 2, "stride": 48, "min_train_size": 400,
                    "mode": "rolling"},
                iv={"alpha": 0.1, "conformal": False}, par={})


def test_isolated_run_returns_the_same_folds_as_in_process():
    name, folds, _ = run_model(**_job({"name": "seasonal_naive"}))
    iso_name, iso_folds, _ = run_model_isolated(_job({"name": "seasonal_naive"}),
                                                device="cpu", threads=1)
    assert iso_name == name == "seasonal_naive"
    assert len(iso_folds) == len(folds) == 2
    for a, b in zip(folds, iso_folds):
        np.testing.assert_array_equal(a.y_pred, b.y_pred)


def test_a_failing_model_process_is_reported_instead_of_ending_the_run():
    with pytest.raises(ModelProcessError):
        run_model_isolated(_job({"name": "no_such_model"}), device="cpu", threads=1)
