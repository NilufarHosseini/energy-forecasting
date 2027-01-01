"""Eine Bewertung für alle Modelle und Baselines. Regeln: PLAN.md."""
import numpy as np
import pandas as pd

from clean_data import REASONS, find_reasons, site_of
from check_data import SPLITS, outlier_limit

VARIANTS = ["ohne_messfehler", "alle_werte"]  # erste = entscheidend


class Evaluator:
    """Die Markierungen sind für alle Läufe gleich (Grenzen aus Training bis 2017-08-31)."""

    def __init__(self, raw: pd.DataFrame):
        self.index, self.columns = raw.index, raw.columns
        self.sites = site_of(raw.columns).to_numpy()
        self.raw = raw.to_numpy("float64")
        reasons = find_reasons(raw, outlier_limit(raw.loc[slice(*SPLITS["train"])]))
        self.reasons = reasons
        self.flagged = reasons.notna().to_numpy()

    def evaluate(self, pred: np.ndarray, t: np.ndarray, h: np.ndarray) -> pd.DataFrame:
        """pred: Zeile = (Zielstunde t, Horizont h), Spalte = Gebäude."""
        actual = self.raw[t]
        measured = np.isfinite(actual)
        missing = int((measured & ~np.isfinite(pred)).sum())
        if missing:
            raise ValueError(f"{missing} Prognosen fehlen. Lücken würden den Vergleich verfälschen.")
        h = np.asarray(h)
        groups = {"tag1": h <= 24, "tag2_7": h > 24, "alle": h > 0}
        rows = []
        for variant in VARIANTS:
            use = measured & ~self.flagged[t] if variant == "ohne_messfehler" else measured
            for group, rows_used in groups.items():
                if not rows_used.any():
                    continue
                y, p, m = actual[rows_used], pred[rows_used], use[rows_used]
                for site in ["gesamt", *pd.unique(self.sites)]:
                    c = slice(None) if site == "gesamt" else self.sites == site
                    rows.append({"variante": variant, "horizont": group, "standort": site,
                                 **scores(y[:, c], p[:, c], m[:, c])})
        return pd.DataFrame(rows)

    def excluded(self, t: np.ndarray) -> dict[str, int]:
        """Markierte Stundenwerte je Grund, jede Zielstunde einmal gezählt."""
        counts = self.reasons.iloc[np.unique(t)].stack().value_counts()
        return {r: int(counts.get(r, 0)) for r in REASONS}


def scores(y: np.ndarray, p: np.ndarray, use: np.ndarray) -> dict[str, float]:
    if not use.any():
        return {"wape": np.nan, "median_wape": np.nan, "rmsle": np.nan, "n": 0, "gebaeude_ohne_wape": 0}
    y0, err = np.where(use, y, 0), np.where(use, np.abs(y - p), 0)
    total, error = y0.sum(axis=0), err.sum(axis=0)
    ok = total > 0
    log_err = np.log1p(np.clip(p[use], 0, None)) - np.log1p(y[use])
    return {
        "wape": 100 * error.sum() / total.sum() if total.sum() > 0 else np.nan,
        "median_wape": 100 * float(np.median(error[ok] / total[ok])) if ok.any() else np.nan,
        "rmsle": float(np.sqrt(np.mean(log_err ** 2))),
        "n": int(use.sum()),
        "gebaeude_ohne_wape": int((use.any(axis=0) & ~ok).sum()),
    }
