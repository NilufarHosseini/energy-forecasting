"""Features nach PLAN.md, Schritt 4.

Messwerte kommen nur über History (bricht bei Zugriff auf die Zukunft ab). Verbrauchswerte
werden durch das Niveau des Gebäudes geteilt, damit ein Modell für alle Gebäude passt.
"""
import holidays
import numpy as np
import pandas as pd

from baselines import WEEKS, last_day_lag, mean_valid
from clean_data import site_of
from history import History, require_past

STATE = {"Fox": "AZ", "Panther": "FL", "Bull": "TX"}  # Bundesstaaten passend zu den Zeitzonen
GROUPS = ["kalender", "lags", "feiertag_lag", "niveau", "profil", "gebaeudedaten", "wetter_vergangen",
          "freie_tage"]
# Tage, an denen US-Hochschulen und Büros üblicherweise geschlossen sind
CLOSED = ("New Year", "Martin Luther King", "Memorial Day", "Independence Day", "Labor Day",
          "Veterans Day", "Thanksgiving", "Christmas")
CATEGORICAL = ["standort", "gebaeude", "nutzung"]


class Context:
    """Daten außer dem Stromverbrauch: Kalender, Gebäudedaten, Wetter."""

    def __init__(self, index: pd.DatetimeIndex, columns: pd.Index, meta: pd.DataFrame, temp: pd.DataFrame):
        self.hour, self.weekday = index.hour.to_numpy(), index.day_of_week.to_numpy()
        site_names = site_of(columns)
        sites = sorted(site_names.unique())
        self.site = site_names.map({s: i for i, s in enumerate(sites)}).to_numpy()

        days = index.normalize()
        self.holiday = np.zeros((len(index), len(columns)), "float32")
        self.bridge = np.zeros_like(self.holiday)
        years = range(index[0].year - 1, index[-1].year + 2)
        for i, s in enumerate(sites):
            free = pd.DatetimeIndex(list(holidays.US(subdiv=STATE[s], years=years)))
            day = pd.Timedelta(days=1)
            bridge = ((index.day_of_week == 4) & (days - day).isin(free)
                      | (index.day_of_week == 0) & (days + day).isin(free))
            self.holiday[:, self.site == i] = days.isin(free)[:, None]
            self.bridge[:, self.site == i] = bridge[:, None]

        self.free = free_days(index)
        self.free_starts = np.flatnonzero(self.free & (self.hour == 0) & (self.weekday < 5))

        m = meta.set_index("building_id").loc[columns]
        self.log_area = np.log1p(m["sqm"].to_numpy("float32"))
        self.usage = m["primaryspaceusage"].fillna("unbekannt").astype("category").cat.codes.to_numpy()

        # Lücken nur mit älteren Werten füllen. Interpolation würde in die Zukunft sehen.
        t = temp.reindex(index=index, columns=sites).ffill(limit=6)
        self._temp = t.to_numpy("float32")
        self._temp24 = t.rolling(24, min_periods=12).mean().to_numpy("float32")
        self._temp168 = t.rolling(168, min_periods=84).mean().to_numpy("float32")

    def weather(self, name: str, t: np.ndarray, o: np.ndarray) -> np.ndarray:
        require_past(t, o)
        data = {"temp": self._temp, "temp24": self._temp24, "temp168": self._temp168}[name]
        return np.where((t < 0)[:, None], np.nan, data[np.maximum(t, 0)])[:, self.site]


def free_days(index: pd.DatetimeIndex) -> np.ndarray:
    """Übliche Schließtage, Freitag nach Thanksgiving und 24.12. bis 1.1. Vorab bekannt."""
    days = index.normalize()
    us = holidays.US(years=range(index[0].year - 1, index[-1].year + 2))
    closed = pd.DatetimeIndex([d for d, name in us.items() if name.startswith(CLOSED)])
    thanksgiving = pd.DatetimeIndex([d for d, name in us.items() if name.startswith("Thanksgiving")])
    break_ = (index.month == 12) & (index.day >= 24) | (index.month == 1) & (index.day == 1)
    return days.isin(closed) | days.isin(thanksgiving + pd.Timedelta(days=1)) | break_


def free_day_effect(hist: History, ctx: Context, origins: np.ndarray) -> np.ndarray:
    """Verbrauch an freien Werktagen relativ zum selben Wochentag der zwei Vorwochen.

    Mittel aller freien Werktage, die mindestens einen Tag vor dem Prognosestart enden.
    Wenige Beobachtungen werden zum Median des Standorts gezogen. Ohne Beobachtung: 1.
    """
    def day_mean(start):
        x = hist.clean[start:start + 24] if start >= 0 else np.empty((0, len(hist.columns)))
        return np.where(np.isfinite(x).sum(axis=0) >= 12, mean_valid(x), np.nan)

    starts = ctx.free_starts[ctx.free_starts + 48 <= origins.max()]
    effects = np.full((len(starts), len(hist.columns)), np.nan)
    for i, s in enumerate(starts):
        normal = [day_mean(s - lag) for lag in (168, 336) if s >= lag and not ctx.free[s - lag]]
        if normal:
            base = mean_valid(np.stack(normal))
            effects[i] = np.where(base > 0.1, day_mean(s) / np.maximum(base, 0.1), np.nan).clip(0, 2)

    out = np.ones((len(origins), len(hist.columns)))
    for row, o in enumerate(origins):
        known = effects[starts + 48 <= o]
        if not len(known):
            continue
        count, mean = np.isfinite(known).sum(axis=0), mean_valid(known)
        for site in np.unique(ctx.site):
            c = ctx.site == site
            if count[c].any():
                prior = np.nanmedian(mean[c])
                out[row, c] = (np.nan_to_num(mean[c]) * count[c] + 2 * prior) / (count[c] + 2)
    return out


def build(hist: History, ctx: Context, o: np.ndarray, h: np.ndarray, cutoff: int,
          groups: list[str]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Features je Paar (Prognosestart o, Horizont h) und Gebäude sowie das Niveau.

    cutoff: Beginn des Prüfzeitraums. Gebäudeprofile nutzen nur Werte davor und vor o.
    """
    unknown = set(groups) - set(GROUPS)
    if unknown:
        raise ValueError(f"Unbekannte Gruppen: {unknown}")
    o, h = np.asarray(o), np.asarray(h)
    t = o + h - 1
    origins, row = np.unique(o, return_inverse=True)
    level_o = hist.level(origins)
    level = level_o[row]
    shape = level.shape

    def per_row(x):
        return np.broadcast_to(np.asarray(x)[:, None], shape)

    f = {"horizont": per_row(h), "log_niveau": np.log1p(level), "standort": np.broadcast_to(ctx.site, shape)}
    if "kalender" in groups:
        f |= {"stunde": per_row(ctx.hour[t]), "wochentag": per_row(ctx.weekday[t]),
              "feiertag": ctx.holiday[t], "brueckentag": ctx.bridge[t]}
    recent = last_day_lag(h)
    if "lags" in groups:
        weekly = [hist.lookup(t - lag, o) / level for lag in WEEKS]
        f |= {f"lag_{lag}": x for lag, x in zip(WEEKS, weekly)}
        f["lag_mittel"] = mean_valid(np.stack(weekly))
        f["lag_letzter_tag"] = hist.lookup(t - recent, o) / level
        f["lag_vorletzter_tag"] = hist.lookup(t - recent - 24, o) / level
    if "feiertag_lag" in groups:
        for name, lag in [*((f"lag_{x}", x) for x in WEEKS), ("lag_letzter_tag", recent)]:
            f[f"feiertag_{name}"] = ctx.holiday[np.maximum(t - lag, 0)]
    if "niveau" in groups:
        day, _ = hist.window(origins, 24)
        week, count = hist.window(origins, 168)
        two_weeks, _ = hist.window(origins, 336)
        f |= {"niveau_1_tag": (day / level_o)[row], "niveau_7_tage": (week / level_o)[row],
              "trend_woche": (week / np.maximum(two_weeks, 0.01))[row],
              "anteil_gueltig_7_tage": (count / 168)[row],
              "letzter_wert": (hist.lookup(origins - 1, origins) / level_o)[row]}
    if "profil" in groups:
        f["profil"] = hist.profile(t, np.minimum(o, cutoff))
    if "gebaeudedaten" in groups:
        f |= {"log_flaeche": np.broadcast_to(ctx.log_area, shape),
              "nutzung": np.broadcast_to(ctx.usage, shape),
              "gebaeude": np.broadcast_to(np.arange(shape[1]), shape)}
    if "wetter_vergangen" in groups:
        day, week = ctx.weather("temp24", o - 1, o), ctx.weather("temp168", o - 1, o)
        f |= {"temp_24h": day, "temp_7_tage": week, "temp_aenderung": day - week,
              "temp_vor_168h": ctx.weather("temp", t - 168, o),
              "temp_letzter_tag": ctx.weather("temp", t - recent, o)}
    if "freie_tage" in groups:
        weekly = np.stack([hist.lookup(t - lag, o) / level for lag in WEEKS])
        normal = np.stack([~ctx.free[np.maximum(t - lag, 0)] for lag in WEEKS])[..., None]
        usual = mean_valid(np.where(normal, weekly, np.nan))
        usual = np.where(np.isfinite(usual), usual, mean_valid(weekly))
        effect = free_day_effect(hist, ctx, origins)[row]
        free_workday = (ctx.free[t] & (ctx.weekday[t] < 5))[:, None]
        f |= {"feiertag_frei": per_row(ctx.free[t]), "frei_effekt": effect, "lag_mittel_normal": usual,
              "frei_erwartet": np.where(free_workday, usual * effect, usual),
              "feiertag_frei_vor_168h": per_row(ctx.free[np.maximum(t - 168, 0)]),
              "feiertag_frei_letzter_tag": per_row(ctx.free[np.maximum(t - recent, 0)])}
    return f, level


def to_matrix(f: dict[str, np.ndarray]) -> np.ndarray:
    """Zeilenweise Matrix (Paar, Gebäude) x Feature für LightGBM."""
    first = next(iter(f.values()))
    out = np.empty((first.size, len(f)), "float32")
    for i, x in enumerate(f.values()):
        out[:, i] = x.reshape(-1)
    return out
