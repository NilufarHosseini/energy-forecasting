"""Leakage-Tests für History, Baselines und alle Feature-Gruppen."""
import numpy as np
import pandas as pd
import pytest

from baselines import BASELINES
from check_data import outlier_limit
from clean_data import reasons_asof
from features import GROUPS, Context, build, free_day_effect, free_days
from history import History, LeakageError

H = np.arange(1, 169)
# Starts mitten in laufenden Serien und Ausfällen sowie danach
ORIGINS = ["2017-01-13", "2017-01-25", "2017-01-26", "2017-01-29"]


@pytest.fixture
def limit(raw):
    return outlier_limit(raw.iloc[:600])


@pytest.fixture
def temp(raw):
    rng = np.random.default_rng(3)
    t = pd.DataFrame(rng.normal(20, 5, (len(raw), 2)), index=raw.index, columns=["Bull", "Fox"])
    t.iloc[1000:1003] = np.nan
    t.loc["2017-01-25 22:00":"2017-01-26 03:00"] = np.nan  # Lücke über einen Prognosestart
    return t


@pytest.fixture
def meta(raw):
    return pd.DataFrame({"building_id": raw.columns, "sqm": 1000.0, "primaryspaceusage": "Office"})


def everything(raw, limit, temp, meta, origin, cutoff=None):
    """Alle Features und Baselines für einen Prognosestart."""
    hist = History(raw, limit)
    ctx = Context(raw.index, raw.columns, meta, temp)
    o = np.full(168, hist.pos([origin])[0])
    f, level = build(hist, ctx, o, H, o[0] if cutoff is None else cutoff, GROUPS)
    out = {**f, "niveau": level}
    for name, fn in BASELINES.items():
        out[name] = fn(hist, o + H - 1, o, H)
    return out


@pytest.mark.parametrize("origin", ORIGINS)
def test_zukunft_aendert_kein_feature(raw, limit, temp, meta, origin):
    """Strom und Wetter ab dem Prognosestart werden ersetzt. Jedes Feature muss gleich bleiben."""
    rng = np.random.default_rng(1)
    future = raw.index >= origin
    raw2, temp2 = raw.copy(), temp.copy()
    raw2.loc[future] = rng.uniform(0, 9999, raw2.loc[future].shape)
    temp2.loc[future] = rng.uniform(-50, 50, temp2.loc[future].shape)
    a, b = everything(raw, limit, temp, meta, origin), everything(raw2, limit, temp2, meta, origin)
    for name in a:
        np.testing.assert_array_equal(a[name], b[name], err_msg=f"Leakage in {name}")


def test_vergangenheit_aendert_features(raw, limit, temp, meta):
    """Gegenprobe: Der Leakage-Test wäre wertlos, wenn die Features gar nicht reagieren."""
    origin = "2017-01-20"
    raw2, temp2 = raw.copy(), temp.copy()
    past = raw.index < origin
    raw2.loc[past] *= np.random.default_rng(2).uniform(0.7, 1.3, raw2.loc[past].shape)
    temp2.loc[past] += np.random.default_rng(2).uniform(1, 9, temp2.loc[past].shape)
    a, b = everything(raw, limit, temp, meta, origin), everything(raw2, limit, temp2, meta, origin)
    static = {"horizont", "standort", "stunde", "wochentag", "feiertag", "brueckentag", "log_flaeche",
              "nutzung", "gebaeude", "anteil_gueltig_7_tage"}
    for name in a:
        if name not in static and not name.startswith("feiertag_"):
            assert not np.array_equal(a[name], b[name], equal_nan=True), name


def test_zugriff_auf_zukunft_bricht_ab(raw, limit, temp, meta):
    hist = History(raw, limit)
    ctx = Context(raw.index, raw.columns, meta, temp)
    for call in [lambda: hist.lookup(np.array([700]), np.array([700])),
                 lambda: hist.lookup_raw(np.array([701]), np.array([700])),
                 lambda: ctx.weather("temp", np.array([700]), np.array([700]))]:
        with pytest.raises(LeakageError):
            call()


@pytest.mark.parametrize("origin", ORIGINS)
def test_lookup_entspricht_bereinigung_zum_prognosestart(raw, limit, origin):
    hist = History(raw, limit)
    reasons = reasons_asof(raw, limit, origin, 20)
    expected = raw.loc[reasons.index].mask(reasons.notna()).to_numpy("float32")
    got = hist.lookup(hist.pos(reasons.index), hist.pos([origin]))
    np.testing.assert_array_equal(got.astype("float32"), expected)


def test_profil_nutzt_nur_werte_vor_cutoff(raw, limit, temp, meta):
    """Im Prüfzeitraum darf das Profil nur aus dem Trainingszeitraum des Folds stammen."""
    cutoff = raw.index.get_loc(pd.Timestamp("2017-01-10"))
    raw2 = raw.copy()
    raw2.iloc[cutoff:] *= 1.7
    a = everything(raw, limit, temp, meta, "2017-01-29", cutoff)["profil"]
    b = everything(raw2, limit, temp, meta, "2017-01-29", cutoff)["profil"]
    np.testing.assert_array_equal(a, b)


def test_werte_von_hand(raw, limit, temp, meta):
    """Feature-Werte gegen direkt aus der Tabelle gelesene Werte."""
    origin = pd.Timestamp("2017-01-20")
    f = everything(raw, limit, temp, meta, origin)
    col, h = raw.columns[5], 50  # Zielstunde 2017-01-22 01:00
    target = origin + pd.Timedelta(hours=h - 1)
    level = raw.loc[origin - pd.Timedelta(days=28):origin - pd.Timedelta(hours=1), col].mean()
    assert f["niveau"][h - 1, 5] == pytest.approx(level, rel=1e-5)
    assert f["lag_168"][h - 1, 5] == pytest.approx(raw.loc[target - pd.Timedelta(days=7), col] / level, rel=1e-5)
    assert f["lag_letzter_tag"][h - 1, 5] == pytest.approx(raw.loc["2017-01-19 01:00", col] / level, rel=1e-5)
    past = raw.loc[:"2017-01-18 23:00", col]
    same = past[(past.index.hour == 1) & (past.index.day_of_week == 6)]
    assert f["profil"][h - 1, 5] == pytest.approx(same.mean() / past.mean(), rel=1e-5)
    assert f["temp_24h"][0, 5] == pytest.approx(temp.loc["2017-01-19", "Fox"].mean(), rel=1e-5)


def test_feiertag_am_lag_tag(raw, limit, temp, meta):
    """Martin Luther King Day: Montag, 2017-01-16."""
    f = everything(raw, limit, temp, meta, "2017-01-17")
    monday = slice(144, 168)  # Ziel 2017-01-23, Vorwoche war Feiertag
    assert f["feiertag_lag_168"][monday].all() and not f["feiertag"][monday].any()
    assert not f["feiertag_lag_336"][monday].any()
    assert f["feiertag_lag_letzter_tag"].all()  # letzter bekannter Tag ist der 16. Januar


def test_niveau_nur_mit_eigener_historie(raw, limit):
    """Ohne eigene Historie gibt es ein Ersatzniveau, aber kein Trainingsziel."""
    raw = raw.copy()
    raw.iloc[:1000, 2] = np.nan
    hist = History(raw, limit)
    assert hist.has_level(np.array([984])).tolist() == [[True, True, False, True, True, True]]
    assert hist.has_level(np.array([1080])).all()
    level = hist.level(np.array([984]))
    assert level[0, 2] == pytest.approx(np.median(level[0, :2]))


def test_effekt_freier_tage_von_hand(raw, limit, temp, meta):
    """MLK Day (Montag, 2017-01-16) halbiert den Verbrauch. Der Effekt gilt erst ab dem 18."""
    raw = raw.copy()
    raw.loc["2017-01-16"] *= 0.5
    hist, ctx = History(raw, limit), Context(raw.index, raw.columns, meta, temp)
    before, after = free_day_effect(hist, ctx, hist.pos(["2017-01-17", "2017-01-18"]))
    assert (after < before - 0.03).all()
    first = hist.pos(["2016-12-20"])
    np.testing.assert_array_equal(free_day_effect(hist, ctx, first), np.ones((1, 6)))


def test_freie_tage_kalender():
    idx = pd.date_range("2016-01-01", "2017-12-31 23:00", freq="h")
    free = set(idx[free_days(idx)].normalize().strftime("%Y-%m-%d"))
    assert {"2016-11-11", "2016-11-24", "2016-11-25", "2016-12-28", "2017-01-02", "2017-07-04"} <= free
    assert not {"2016-10-10", "2016-02-15", "2016-11-23", "2017-01-03"} & free
