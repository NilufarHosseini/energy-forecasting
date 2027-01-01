"""Zeitliche Aufteilung nach PLAN.md. Prognosestart ist täglich um 00:00.

Horizont h = 1..168: Zielstunde = Prognosestart + (h - 1) Stunden. h = 1 ist also 00:00,
die erste noch unbekannte Stunde.
"""
from dataclasses import dataclass

import pandas as pd

MAX_HORIZON = 168
DAY1 = range(1, 25)
DAY2_7 = range(25, MAX_HORIZON + 1)
MIN_HISTORY_DAYS = 28


@dataclass(frozen=True)
class Split:
    name: str
    start: pd.Timestamp  # erste Stunde des Prüfzeitraums, Training endet davor
    end: pd.Timestamp    # erste Stunde nach dem Prüfzeitraum


_PERIODS = {
    "fold1": ("2016-11-01", "2017-01-01"),
    "fold2": ("2017-03-01", "2017-05-01"),
    "fold3": ("2017-05-01", "2017-07-01"),
    "fold4": ("2017-07-01", "2017-09-01"),
    "val": ("2017-09-01", "2017-11-01"),
    "test": ("2017-11-01", "2018-01-01"),
}
FOLDS = ["fold1", "fold2", "fold3", "fold4"]


def get_split(name: str, allow_test: bool = False) -> Split:
    if name == "test" and not allow_test:
        raise PermissionError("Der Testzeitraum ist gesperrt. Nur einmal in Schritt 7 mit "
                              "allow_test=True verwenden.")
    start, end = _PERIODS[name]
    return Split(name, pd.Timestamp(start), pd.Timestamp(end))


def eval_origins(split: Split) -> pd.DatetimeIndex:
    """Alle Starts, deren 168 Zielstunden vollständig im Prüfzeitraum liegen."""
    return pd.date_range(split.start, split.end - pd.Timedelta(hours=MAX_HORIZON), freq="D")


def train_origins(split: Split, data_start: pd.Timestamp, max_horizon: int) -> pd.DatetimeIndex:
    """Alle Starts, deren letzte Zielstunde vor dem Prüfzeitraum liegt."""
    return pd.date_range(data_start + pd.Timedelta(days=MIN_HISTORY_DAYS),
                         split.start - pd.Timedelta(hours=max_horizon), freq="D")
