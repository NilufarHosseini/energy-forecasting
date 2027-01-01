"""Zielgrößen und Modelle auf kleinen künstlichen Daten."""
import numpy as np
import pytest

from models import TARGETS, fit, predict


@pytest.mark.parametrize("name", TARGETS)
def test_zielgroesse_hin_und_zurueck(name):
    y, level = np.array([0., 3., 500.]), np.array([2., 10., 400.])
    t = TARGETS[name]
    np.testing.assert_allclose(t.decode(t.encode(y, level), level), y, atol=1e-9)


@pytest.mark.parametrize("algo", ["lightgbm", "xgboost"])
@pytest.mark.parametrize("name", TARGETS)
def test_modell_lernt_und_bleibt_positiv(algo, name):
    rng = np.random.default_rng(0)
    level = rng.uniform(50, 500, 6000)
    x = np.c_[rng.uniform(0.5, 1.5, 6000), np.log1p(level), rng.integers(0, 3, 6000)].astype("float32")
    y = x[:, 0] * level
    m = fit(algo, TARGETS[name], x, y, level, ["lag_168", "log_niveau", "standort"], 100)
    p = predict(m, TARGETS[name], x, level, 100)
    assert p.min() >= 0
    assert np.abs(p - y).sum() / y.sum() < 0.5 * np.abs(level - y).sum() / y.sum()
