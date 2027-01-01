import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def raw() -> pd.DataFrame:
    """Zwei Standorte, 70 Tage, mit Ausfall, eingefrorenem Zähler und Nullserie."""
    idx = pd.date_range("2016-12-01", periods=24 * 70, freq="h", name="timestamp")
    rng = np.random.default_rng(0)
    base = 100 + 20 * np.sin(2 * np.pi * idx.hour.to_numpy() / 24) - 15 * (idx.day_of_week >= 5)
    df = pd.DataFrame({f"{s}_office_{i}": base * (i + 1) + rng.normal(0, 1, len(idx))
                       for s in ["Bull", "Fox"] for i in range(3)}, index=idx)
    df.loc["2017-01-12 10:00":"2017-01-13 08:00", df.columns[:3]] = 0.0
    df.loc["2017-01-13 01:00", df.columns[0]] = 2500.0
    df.loc["2017-01-24 12:00":"2017-01-27 06:00", df.columns[3]] = 88.0
    df.loc["2017-01-25 15:00":"2017-01-28 10:00", df.columns[4]] = 0.0
    df.iloc[900:905, 5] = np.nan
    return df
