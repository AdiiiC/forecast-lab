import numpy as np
import pandas as pd

from forecast_lab.backtest import FoldResult
from forecast_lab.report import aggregate
from forecast_lab.stats_tests import diebold_mariano


def _folds(errors, n_folds, horizon):
    folds = []
    for i in range(n_folds):
        y = np.full(horizon, 10.0)
        folds.append(FoldResult(fold=i, train_end=pd.Timestamp("2024-01-01"), y_true=y,
                                y_pred=y + errors[i * horizon:(i + 1) * horizon],
                                lo=y - 5, hi=y + 5, train_tail=np.linspace(0, 1, 100)))
    return folds


def test_dm_in_report_accounts_for_errors_sharing_a_forecast_origin():
    # The model is 0.05 better on average, but each fold's 24 errors share one
    # shock: that is 30 independent observations, not 720.
    rng = np.random.default_rng(0)
    n_folds, horizon = 30, 24
    shocks = rng.normal(size=n_folds)
    shocks = (shocks - shocks.mean()) / shocks.std() * 0.3
    naive_err = 1.0 + rng.normal(0, 0.05, n_folds * horizon)
    model_err = naive_err - 0.05 + np.repeat(shocks, horizon)
    results = {"seasonal_naive": _folds(naive_err, n_folds, horizon),
               "model": _folds(model_err, n_folds, horizon)}

    report = aggregate(results, season=24, alpha=0.1)

    y = np.concatenate([f.y_true for f in results["model"]])
    p_iid = diebold_mariano(y, np.concatenate([f.y_pred for f in results["model"]]),
                            np.concatenate([f.y_pred for f in results["seasonal_naive"]]),
                            h=1).p_value
    assert p_iid < 0.001
    assert report.loc["model", "DM_p_vs_naive"] > 0.05
