"""Gemeinsames Gerüst für alle Läufe auf den Zeit-Folds."""
import numpy as np
import pandas as pd

from check_data import RAW, SITES, load_electricity, outlier_limit
from features import Context
from history import History
from splits import MAX_HORIZON, Split, eval_origins


def load_context(raw: pd.DataFrame) -> Context:
    weather = pd.read_csv(RAW / "weather.csv", parse_dates=["timestamp"],
                          usecols=["timestamp", "site_id", "airTemperature"])
    temp = weather[weather["site_id"].isin(SITES)].pivot(
        index="timestamp", columns="site_id", values="airTemperature")
    return Context(raw.index, raw.columns, pd.read_csv(RAW / "metadata.csv"), temp)


def load_raw() -> pd.DataFrame:
    return load_electricity()


def fold_history(raw: pd.DataFrame, split: Split) -> History:
    """Ausreißergrenzen nur aus der Zeit vor dem Prüfzeitraum."""
    return History(raw, outlier_limit(raw[raw.index < split.start]))


def pairs(origins: np.ndarray, horizons=range(1, MAX_HORIZON + 1)) -> tuple[np.ndarray, np.ndarray]:
    """Alle Kombinationen aus Prognosestart und Horizont."""
    h = np.asarray(horizons)
    return np.repeat(origins, len(h)), np.tile(h, len(origins))


def eval_pairs(hist: History, split: Split, horizons=range(1, MAX_HORIZON + 1), every: int = 1):
    return pairs(hist.pos(eval_origins(split))[::every], horizons)


def predictions_frame(hist: History, fold: str, o, h, pred) -> pd.DataFrame:
    df = pd.DataFrame(pred.astype("float32"), columns=hist.columns)
    df.insert(0, "horizont", h.astype("int16"))
    df.insert(0, "prognosestart", hist.index[o])
    df.insert(0, "fold", fold)
    return df
