import pandas as pd

from forecast_lab.calendars import calendar_known_future


def test_calendar_features_depend_on_timestamp_not_position():
    # Recursive forecasters build features one timestamp at a time; they must
    # match the features the model was trained on for that same timestamp.
    idx = pd.date_range("2024-03-01", periods=500, freq="h")
    full = calendar_known_future(idx)
    one = calendar_known_future(idx[[321]])
    pd.testing.assert_frame_equal(one, full.iloc[[321]], check_freq=False)
