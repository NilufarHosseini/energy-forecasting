"""Prüft jede Bereinigungsregel an kleinen Beispielen und die Leakage-Freiheit."""
import numpy as np
import pandas as pd
import pytest

from check_data import outlier_limit
from clean_data import find_reasons, reasons_asof, to_long

START = "2017-01-02"


def make(site="Bull", days=10, buildings=12, start=START) -> pd.DataFrame:
    """Gebäude mit Tagesgang und leichtem Rauschen, ohne Störungen."""
    idx = pd.date_range(start, periods=24 * days, freq="h", name="timestamp")
    rng = np.random.default_rng(0)
    base = 100 + 20 * np.sin(2 * np.pi * idx.hour.to_numpy() / 24)
    return pd.DataFrame({f"{site}_office_{i:02d}": base + rng.normal(0, 1, len(idx))
                         for i in range(buildings)}, index=idx)


def add_outage(df, start, end):
    df.loc[start:end] = 0.0
    return df


@pytest.fixture
def limit():
    return outlier_limit(make())


def test_saubere_daten_bleiben_unmarkiert(limit):
    assert find_reasons(make(), limit).isna().all().all()


def test_standortausfall_und_einzelne_null(limit):
    df = add_outage(make(), "2017-01-05 10:00", "2017-01-05 14:00")
    df.iloc[5, 0] = 0.0  # einzelne Null eines Gebäudes ist erlaubt
    r = find_reasons(df, limit)
    assert (r.loc["2017-01-05 10:00":"2017-01-05 14:00"] == "standortausfall").all().all()
    assert r.notna().sum().sum() == 5 * df.shape[1]


def test_echter_wert_waehrend_ausfall_bleibt(limit):
    df = make()
    df.loc["2017-01-05 10:00":"2017-01-05 14:00", df.columns[1:]] = 0.0
    assert find_reasons(df, limit)[df.columns[0]].isna().all()


def test_tagessumme_um_ein_uhr(limit):
    df = add_outage(make(), "2017-01-05 10:00", "2017-01-06 08:00")
    df.loc["2017-01-06 01:00"] = np.nan
    df.loc["2017-01-06 01:00", df.columns[0]] = 900.0  # unter der Ausreißergrenze
    r = find_reasons(df, limit)
    assert r.loc["2017-01-06 01:00", df.columns[0]] == "tagessumme"
    assert r.loc["2017-01-06 01:00", df.columns[1:]].isna().all()  # fehlt, nicht markiert


def test_nachmeldung_nur_erster_hoher_wert(limit):
    df = add_outage(make(), "2017-01-05 10:00", "2017-01-05 14:00")
    a, b, c = df.columns[:3]
    df.loc["2017-01-05 15:00", a] = 500.0
    df.loc["2017-01-05 15:00", b] = np.nan
    df.loc["2017-01-05 16:00", b] = 500.0
    df.loc["2017-01-05 16:00", c] = 500.0  # zweiter Wert, keine Nachmeldung
    r = find_reasons(df, limit).loc["2017-01-05 15:00":]
    assert r.loc["2017-01-05 15:00", a] == "nachmeldung"
    assert r.loc["2017-01-05 16:00", b] == "nachmeldung"
    assert r.notna().sum().sum() == 2


def test_ausreisser_grenze_nur_aus_uebergebenen_trainingsdaten(limit):
    df = make()
    df.iloc[100, 0] = 5000.0
    r = find_reasons(df, limit)
    assert r.iloc[100, 0] == "ausreisser"
    assert r.notna().sum().sum() == 1


@pytest.mark.parametrize("value, name", [(77.0, "eingefroren"), (0.0, "nullserie")])
def test_serie_erst_ab_24_stunden(limit, value, name):
    df = make()
    df.iloc[10:34, 0] = value  # 24 h
    df.iloc[60:83, 0] = value  # 23 h
    r = find_reasons(df, limit).iloc[:, 0]
    assert (r.iloc[10:34] == name).all()
    assert r.notna().sum() == 24


def test_panther_vor_start():
    df = make("Panther", start="2016-05-30")
    r = find_reasons(df, outlier_limit(df))
    assert (r.loc[:"2016-05-31 23:00"] == "vor_start").all().all()
    assert r.loc["2016-06-01":].isna().all().all()


def test_asof_kennt_die_zukunft_nicht(limit):
    """Kern gegen Leakage: geänderte Zukunft darf die Sicht zum Prognosestart nicht ändern."""
    origin = pd.Timestamp("2017-01-08")
    a = make()
    a.loc["2017-01-07 12:00":"2017-01-08 20:00", a.columns[0]] = 77.0  # friert vor origin ein
    b = a.copy()
    b.loc[origin:] = np.random.default_rng(1).uniform(0, 9999, b.loc[origin:].shape)
    ra, rb = reasons_asof(a, limit, origin, 5), reasons_asof(b, limit, origin, 5)
    pd.testing.assert_frame_equal(ra, rb)
    assert ra.index.max() < origin
    # Erst 12 gleiche Stunden bekannt: noch nicht eingefroren. Rückblickend schon.
    assert ra[a.columns[0]].isna().all()
    assert find_reasons(a, limit).loc["2017-01-07 12:00", a.columns[0]] == "eingefroren"


def test_asof_entspricht_abgeschnittener_reihe(limit):
    origin = pd.Timestamp("2017-01-10")
    df = add_outage(make(), "2017-01-04 20:00", "2017-01-05 03:00")
    df.iloc[40:150, 1] = 55.0  # Serie beginnt vor dem Fenster
    expected = find_reasons(df.loc[:origin - pd.Timedelta(hours=1)], limit)
    got = reasons_asof(df, limit, origin, 5)
    pd.testing.assert_frame_equal(got, expected.loc[got.index], check_freq=False)


def test_to_long_enthaelt_grund_und_messwert(limit):
    df = make()
    df.iloc[100, 0] = 5000.0
    long = to_long(df, find_reasons(df, limit))
    assert long[["building_id", "grund", "messwert"]].values.tolist() == [
        [df.columns[0], "ausreisser", 5000.0]]
