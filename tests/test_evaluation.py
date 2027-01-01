"""Zeit-Folds, Metriken und MLflow-Anbindung."""
import mlflow
import numpy as np
import pandas as pd
import pytest

import tracking
from metrics import Evaluator, scores
from splits import FOLDS, eval_origins, get_split, train_origins


def test_test_ist_gesperrt():
    with pytest.raises(PermissionError):
        get_split("test")
    assert get_split("test", allow_test=True).start == pd.Timestamp("2017-11-01")


@pytest.mark.parametrize("name", [*FOLDS, "val"])
@pytest.mark.parametrize("horizon", [24, 168])
def test_ziele_bleiben_in_ihrem_abschnitt(name, horizon):
    s = get_split(name)
    last_hour = pd.Timedelta(hours=horizon - 1)
    assert (train_origins(s, pd.Timestamp("2016-01-01"), horizon) + last_hour).max() < s.start
    o = eval_origins(s)
    assert o.min() == s.start and o.max() + pd.Timedelta(hours=168) == s.end


def test_metriken_von_hand():
    y = np.array([[10., 100.], [30., 100.]])
    p = np.array([[20., 100.], [30., 80.]])
    r = scores(y, p, np.ones_like(y, bool))
    assert r["wape"] == pytest.approx(100 * 30 / 240)
    assert r["median_wape"] == pytest.approx(100 * (10 / 40 + 20 / 200) / 2)
    assert r["rmsle"] == pytest.approx(np.sqrt((np.log(21 / 11) ** 2 + np.log(81 / 101) ** 2) / 4))


def test_gebaeude_mit_summe_null_wird_gezaehlt():
    y = np.array([[0., 10.]])
    r = scores(y, np.array([[5., 10.]]), np.ones_like(y, bool))
    assert r["wape"] == pytest.approx(50) and r["median_wape"] == 0 and r["gebaeude_ohne_wape"] == 1


def test_varianten_und_fehlende_prognosen(raw):
    ev = Evaluator(raw)
    t = raw.index.get_indexer(pd.date_range("2017-01-12", periods=48, freq="h"))
    h = np.arange(1, 49)
    pred = np.nan_to_num(ev.raw[t], nan=1.0)
    pred[ev.flagged[t]] += 50  # Fehler nur auf markierten Werten
    r = ev.evaluate(pred, t, h).set_index(["variante", "horizont", "standort"])["wape"]
    assert r["ohne_messfehler", "alle", "gesamt"] == 0 and r["alle_werte", "alle", "gesamt"] > 0
    assert r["alle_werte", "alle", "Fox"] == 0
    assert ev.excluded(np.r_[t, t])["standortausfall"] == ev.excluded(t)["standortausfall"] > 0
    pred[0, 0] = np.nan
    with pytest.raises(ValueError, match="1 Prognosen fehlen"):
        ev.evaluate(pred, t, h)


def test_probelauf_landet_in_mlflow(raw, tmp_path):
    before = mlflow.get_tracking_uri()
    try:
        tracking.setup("probe", root=tmp_path)
        ev = Evaluator(raw)
        t = np.arange(600, 648)
        s = ev.evaluate(np.nan_to_num(ev.raw[t], nan=1.0) * 1.1, t, np.arange(1, 49))
        s = pd.concat([s.assign(fold="fold1"), s.assign(fold="fold2")])
        with mlflow.start_run() as run:
            tracking.log_context({"modell": "probe"}, {"sha256_x": "abc"})
            tracking.log_scores(s)
        got = mlflow.get_run(run.info.run_id)
        assert got.data.params["modell"] == "probe" and got.data.tags["git_commit"]
        assert got.data.metrics["cv_mean/ohne_messfehler/alle/gesamt/wape"] == pytest.approx(10, abs=0.01)
        assert [a.path for a in mlflow.artifacts.list_artifacts(run_id=run.info.run_id)] == ["metriken.csv"]
    finally:
        mlflow.set_tracking_uri(before)
