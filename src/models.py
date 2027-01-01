"""Zielgrößen und Modelle (PLAN.md, Schritt 5).

Modelle sagen eine umgerechnete Zielgröße voraus. Target rechnet hin und zurück, mit dem
Niveau des Gebäudes vor dem Prognosestart.
"""
from collections.abc import Callable
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import xgboost as xgb

from features import CATEGORICAL


@dataclass(frozen=True)
class Target:
    loss: str  # "l1" oder "l2"
    encode: Callable[[np.ndarray, np.ndarray], np.ndarray]  # (kWh, Niveau) -> Ziel
    decode: Callable[[np.ndarray, np.ndarray], np.ndarray]  # (Ziel, Niveau) -> kWh
    weighted: bool = False  # Gewicht = Niveau, Fehler zählen dann in kWh wie bei der WAPE


def _ratio(y, level):
    return y / level


def _times(p, level):
    return p * level


TARGETS = {
    "log1p_l2": Target("l2", lambda y, n: np.log1p(y), lambda p, n: np.expm1(p)),
    "log1p_niveau_l2": Target("l2", lambda y, n: np.log1p(y) - np.log1p(n),
                              lambda p, n: np.expm1(p + np.log1p(n))),
    "niveau_l1": Target("l1", _ratio, _times),
    "niveau_l1_gewichtet": Target("l1", _ratio, _times, weighted=True),
}

# Möglichst gleiche Einstellungen: gleiche Blattzahl, Lernrate und Stichproben
LGB_PARAMS = {"learning_rate": 0.1, "num_leaves": 63, "min_data_in_leaf": 200, "feature_fraction": 0.8,
              "bagging_fraction": 0.8, "bagging_freq": 1, "deterministic": True,
              "force_row_wise": True, "verbose": -1}
XGB_PARAMS = {"learning_rate": 0.1, "max_leaves": 63, "max_depth": 0, "grow_policy": "lossguide",
              "min_child_weight": 200, "colsample_bytree": 0.8, "subsample": 0.8,
              "tree_method": "hist", "max_bin": 255, "verbosity": 0}


def fit(algo: str, target: Target, x, y_kwh, level, names: list[str], rounds: int,
        seed: int = 0, threads: int = 4, params: dict | None = None):
    y = target.encode(y_kwh, level)
    weight = level / level.mean() if target.weighted else None
    if algo == "lightgbm":
        data = lgb.Dataset(x, y, weight=weight, feature_name=names,
                           categorical_feature=[n for n in CATEGORICAL if n in names])
        return lgb.train({"objective": target.loss, **LGB_PARAMS, **(params or {}), "seed": seed,
                          "num_threads": threads}, data, rounds)
    if algo == "xgboost":
        objective = {"l1": "reg:absoluteerror", "l2": "reg:squarederror"}[target.loss]
        return xgb.train({"objective": objective, **XGB_PARAMS, **(params or {}), "seed": seed,
                          "nthread": threads}, _dmatrix(x, names, y, weight, threads), rounds)
    raise ValueError(algo)


def predict(model, target: Target, x, level: np.ndarray, rounds: int, threads: int = 4) -> np.ndarray:
    """Prognose in kWh, Form wie level, nie negativ."""
    if isinstance(model, lgb.Booster):
        raw = model.predict(x, num_iteration=rounds, num_threads=threads)
    else:
        raw = model.predict(_dmatrix(x, model.feature_names, None, None, threads), iteration_range=(0, rounds))
    return np.clip(target.decode(raw.reshape(level.shape).astype("float64"), level), 0, None)


def _dmatrix(x, names, y, weight, threads):
    types = ["c" if n in CATEGORICAL else "q" for n in names]
    return xgb.DMatrix(x, y, weight=weight, feature_names=names, feature_types=types,
                       enable_categorical=True, nthread=threads)
