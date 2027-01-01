"""Zugriff auf Messwerte mit dem Wissensstand beim Prognosestart.

Alle Features und Baselines lesen Messwerte nur über History. Zugriffe auf Stunden ab dem
Prognosestart führen zu einem Fehler statt zu Leakage.
"""
import numpy as np
import pandas as pd

from check_data import FROZEN_HOURS
from clean_data import find_reasons, site_of


MIN_LEVEL_HOURS = 48
MIN_LEVEL_KWH = 0.1


class LeakageError(ValueError):
    pass


def require_past(t: np.ndarray, known_until: np.ndarray) -> None:
    if np.any(np.asarray(t) >= np.asarray(known_until)):
        raise LeakageError("Zugriff auf einen Wert, der beim Prognosestart unbekannt ist.")


class History:
    """Zeiten sind ganzzahlige Positionen im Stundenindex (pos() rechnet um).

    limit: Ausreißergrenze je Gebäude, nur aus dem Trainingszeitraum des Folds.
    """

    def __init__(self, raw: pd.DataFrame, limit: pd.Series):
        self.index, self.columns = raw.index, raw.columns
        self.sites = site_of(raw.columns).to_numpy()
        reasons = find_reasons(raw, limit)
        self.raw = raw.to_numpy("float32")
        self.clean = raw.mask(reasons.notna()).to_numpy("float32")
        # Einzige Regel mit Blick in die Zukunft: Eine Serie gilt erst nach 24 h als Störung.
        self._serial = reasons.isin(["eingefroren", "nullserie"]).to_numpy()
        new_run = raw.ne(raw.shift()).to_numpy()
        rows = np.arange(len(raw))[:, None]
        self._run_start = np.maximum.accumulate(np.where(new_run, rows, 0), axis=0)

        filled = np.nan_to_num(self.clean).astype("float64")
        valid = np.isfinite(self.clean)
        zero = np.zeros((1, raw.shape[1]))
        self._sum = np.vstack([zero, filled.cumsum(axis=0)])
        self._count = np.vstack([zero, valid.cumsum(axis=0)])
        self._week_sum = _cumsum_by_week(filled)
        self._week_count = _cumsum_by_week(valid.astype("float64"))

    def pos(self, times) -> np.ndarray:
        return self.index.get_indexer(pd.DatetimeIndex(times))

    def lookup(self, t, origin) -> np.ndarray:
        """Bereinigte Werte zu t, wie sie vor `origin` bekannt sind. Form: len(t) x Gebäude."""
        t, origin = np.broadcast_arrays(np.asarray(t), np.asarray(origin))
        require_past(t, origin)
        safe = np.maximum(t, 0)
        undecided = self._serial[safe] & (self._run_start[safe] > origin[..., None] - FROZEN_HOURS)
        values = np.where(undecided, self.raw[safe], self.clean[safe])
        return np.where((t < 0)[..., None], np.nan, values)

    def lookup_raw(self, t, origin) -> np.ndarray:
        """Unbereinigte Werte, nur für die naive Baseline."""
        t, origin = np.broadcast_arrays(np.asarray(t), np.asarray(origin))
        require_past(t, origin)
        return np.where((t < 0)[..., None], np.nan, self.raw[np.maximum(t, 0)])

    def window(self, origin: np.ndarray, hours: int) -> tuple[np.ndarray, np.ndarray]:
        """Mittel und Zahl gültiger Werte der letzten `hours` (>= 24) Stunden vor origin."""
        origin = np.asarray(origin)
        recent = self.lookup(origin[:, None] - np.arange(24, 0, -1), origin[:, None])
        a, b = np.maximum(origin - hours, 0), np.maximum(origin - 24, 0)
        total = self._sum[b] - self._sum[a] + np.nansum(recent, axis=1)
        count = self._count[b] - self._count[a] + np.isfinite(recent).sum(axis=1)
        return _ratio(total, count), count

    def mean_before(self, cutoff: np.ndarray) -> np.ndarray:
        """Mittel aller Werte bis einen Tag vor cutoff. Dort ist jede Markierung entschieden."""
        c = np.maximum(np.asarray(cutoff) - 24, 0)
        return _ratio(self._sum[c], self._count[c])

    def profile(self, t: np.ndarray, cutoff: np.ndarray) -> np.ndarray:
        """Typischer Verbrauch für Stunde und Wochentag von t, relativ zum Gebäudemittel.

        Nutzt nur Werte bis einen Tag vor cutoff.
        """
        t, c = np.asarray(t), np.asarray(cutoff) - 24
        last = t - 168 * np.ceil((t - c + 1) / 168).clip(min=0).astype(int)
        require_past(last, c)
        safe = np.maximum(last, 0)
        slot = _ratio(self._week_sum[safe], np.where(self._week_count[safe] >= 2, self._week_count[safe], 0))
        result = _ratio(slot, self.mean_before(cutoff))
        return np.where((last < 0)[:, None], np.nan, result)

    def has_level(self, origin: np.ndarray) -> np.ndarray:
        """Ob das Niveau aus genug eigenen Werten der letzten 28 Tage stammt.

        Nur solche Zeilen eignen sich als skaliertes Trainingsziel. Ein Ersatzniveau kann um
        Größenordnungen danebenliegen und erzeugt dann riesige Zielwerte.
        """
        mean, count = self.window(origin, 28 * 24)
        return (count >= MIN_LEVEL_HOURS) & (np.nan_to_num(mean) >= MIN_LEVEL_KWH)

    def level(self, origin: np.ndarray) -> np.ndarray:
        """Niveau je Gebäude: Mittel der letzten 28 Tage, sonst aller früheren Werte,
        sonst Median des Standorts. Immer > 0."""
        mean, count = self.window(origin, 28 * 24)
        level = np.where(count >= MIN_LEVEL_HOURS, mean, np.nan)
        level = np.where(np.isfinite(level), level, self.mean_before(origin))
        for site in np.unique(self.sites):
            cols = self.sites == site
            part = pd.DataFrame(level[:, cols])
            level[:, cols] = part.T.fillna(part.median(axis=1)).T.to_numpy()
        return np.maximum(np.nan_to_num(level, nan=0.01), 0.01)


def _ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / b, np.nan)


def _cumsum_by_week(x: np.ndarray) -> np.ndarray:
    """out[i] = x[i] + x[i-168] + x[i-336] + ..."""
    weeks = -(-len(x) // 168)
    padded = np.zeros((weeks * 168, x.shape[1]))
    padded[:len(x)] = x
    return padded.reshape(weeks, 168, -1).cumsum(axis=0).reshape(weeks * 168, -1)[:len(x)]
