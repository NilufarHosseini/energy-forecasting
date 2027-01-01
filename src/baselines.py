"""Baselines nach PLAN.md, Schritt 3. Nur Werte, die beim Prognosestart bekannt sind."""
import numpy as np

from history import History

WEEKS = (168, 336, 504, 672)


def last_day_lag(h: np.ndarray) -> np.ndarray:
    """Kleinster Abstand in ganzen Tagen, der für Horizont h schon bekannt ist."""
    return 24 * np.ceil(np.asarray(h) / 24).astype(int)


def mean_valid(x: np.ndarray) -> np.ndarray:
    """Mittel über die erste Achse ohne fehlende Werte, NaN wenn alle fehlen."""
    count = np.isfinite(x).sum(axis=0)
    return np.where(count > 0, np.nansum(x, axis=0) / np.maximum(count, 1), np.nan)


def _fill(pred: np.ndarray, hist: History, t, o, h) -> np.ndarray:
    """Lücken: ältere Wochen, dann letzter bekannter Tag, dann Niveau des Gebäudes."""
    for lag in [*WEEKS, last_day_lag(h)]:
        pred = np.where(np.isfinite(pred), pred, hist.lookup(t - lag, o))
    origins, row = np.unique(o, return_inverse=True)
    return np.where(np.isfinite(pred), pred, hist.level(origins)[row])


def naive_raw(hist: History, t, o, h) -> np.ndarray:
    """Unbereinigter Wert vor 168 h, nur als Referenz."""
    return _fill(hist.lookup_raw(t - 168, o), hist, t, o, h)


def lag168(hist: History, t, o, h) -> np.ndarray:
    return _fill(hist.lookup(t - 168, o), hist, t, o, h)


def mean4weeks(hist: History, t, o, h) -> np.ndarray:
    lags = np.stack([hist.lookup(t - lag, o) for lag in WEEKS])
    return _fill(mean_valid(lags), hist, t, o, h)


BASELINES = {"wert_vor_168h": lag168, "mittel_4_wochen": mean4weeks, "wert_vor_168h_roh": naive_raw}
