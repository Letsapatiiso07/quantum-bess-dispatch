import numpy as np
import pandas as pd

from qbess.data import block_prices, daily_matrix


def test_block_prices_average():
    p = np.arange(48, dtype=float)
    b = block_prices(p)
    assert b.shape == (12,) and b[0] == 1.5 and b[-1] == 45.5


def test_daily_matrix_fills_zero_volume_and_drops_short_days():
    start = pd.Timestamp("2025-06-01", tz="Europe/London")
    times = pd.date_range(start, periods=96, freq="30min").tz_convert("UTC")
    df = pd.DataFrame({"price": np.arange(96, dtype=float) + 1, "volume": 1.0}, index=times)
    df.loc[df.index[5], ["price", "volume"]] = [0.0, 0.0]
    df = df.drop(df.index[60])  # second day now has 47 periods
    df["local"] = df.index.tz_convert("Europe/London")
    df["date"] = df["local"].dt.date
    dates, mat, rep = daily_matrix(df, 2025)
    assert len(dates) == 1 and rep["days_dropped"] == ["2025-06-02"]
    assert rep["zero_volume_filled"] == 1 and mat[0, 5] == 6.0
