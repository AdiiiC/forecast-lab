import numpy as np
import pandas as pd
import pytest

from forecast_lab.data import load_series


def test_csv_loader_reads_the_named_columns(tmp_path):
    csv = tmp_path / "series.csv"
    pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=48, freq="h").astype(str),
        "other": 0.0,
        "OT": np.arange(48.0),
    }).to_csv(csv, index=False)

    y, cov = load_series({"name": "demo", "url": csv.as_uri(),
                          "time_col": "date", "target_col": "OT", "freq": "h"})

    assert len(y) == 48
    assert y.iloc[-1] == 47.0
    assert not cov.has_any


def test_unreadable_url_raises_instead_of_returning_synthetic_data(tmp_path):
    with pytest.raises(OSError):
        load_series({"name": "demo", "url": (tmp_path / "missing.csv").as_uri()})


def test_unknown_dataset_without_url_raises():
    with pytest.raises(ValueError):
        load_series({"name": "demo"})
