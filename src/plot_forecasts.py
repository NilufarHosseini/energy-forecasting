"""Prognose gegen Messung als Diagramme, aus gespeicherten Prognosen in MLflow.

Aufruf im Projektordner: python src/plot_forecasts.py [fold] [beginn] [ende]
Es wird nichts neu gerechnet. Testprognosen gibt es erst, nachdem Schritt 7 gelaufen ist.
"""
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import tracking  # noqa: E402
from check_data import REPORTS, SITES  # noqa: E402
from experiment import load_raw  # noqa: E402
from metrics import Evaluator  # noqa: E402

RUNS = {"test": "test_final"}  # sonst die Folds aus Schritt 5
DEFAULT_RUN = "sieger_alle_starts"
ACTUAL, FORECAST, INK = "#257de0", "#f47230", "#666666"
BLUES = LinearSegmentedColormap.from_list("blau", ["#cce3fd", "#338ced", "#0e3d7e"])


def load_predictions(fold: str) -> pd.DataFrame:
    """Zeile = (Zielstunde, Prognosetag 1..7), Spalte = Gebäude."""
    tracking.setup("energieprognose")
    name = RUNS.get(fold, DEFAULT_RUN)
    run = tracking.mlflow.search_runs(filter_string=f"attributes.run_name = '{name}'",
                                      order_by=["attributes.start_time DESC"], max_results=1)
    if run.empty:
        raise LookupError(f"Keine gespeicherten Prognosen für {fold} (MLflow-Lauf {name} fehlt).")
    path = tracking.mlflow.artifacts.download_artifacts(run_id=run["run_id"][0], artifact_path="prognosen.parquet")
    return by_target_hour(pd.read_parquet(path, filters=[("fold", "==", fold)]))


def by_target_hour(p: pd.DataFrame) -> pd.DataFrame:
    hour = p["prognosestart"] + pd.to_timedelta(p["horizont"] - 1, unit="h")
    day = ((p["horizont"] - 1) // 24 + 1).rename("tag")
    return p.drop(columns=["fold", "prognosestart", "horizont"]).set_index([hour.rename("zeit"), day])


def clean_actual(raw: pd.DataFrame, ev: Evaluator) -> pd.DataFrame:
    return raw.mask(ev.reasons.notna())


def wape_per_building(actual: pd.DataFrame, pred: pd.DataFrame) -> pd.Series:
    y = actual.reindex(pred.index.get_level_values("zeit")).set_axis(pred.index)
    return 100 * (y - pred).abs().sum() / y.sum().where(lambda s: s > 0)


def plot_time(actual, pred, wape, start, end, path) -> None:
    """Leichtes, typisches und schweres Gebäude, je für Prognosetag 1 und 7."""
    ranked = wape.dropna().sort_values()
    rows = {f"{label}": ranked.index[round(q * (len(ranked) - 1))]
            for label, q in [("leicht", 0.1), ("typisch", 0.5), ("schwer", 0.9)]}
    fig, axes = plt.subplots(3, 2, figsize=(14, 8.5), sharex=True, sharey="row", dpi=120)
    for line, (label, b) in zip(axes, rows.items()):
        for ax, day in zip(line, [1, 7]):
            p = pred.xs(day, level="tag")[b].loc[start:end]
            y = actual[b].reindex(p.index)
            ax.plot(y, color=ACTUAL, lw=1.6, label="gemessen")
            ax.plot(p, color=FORECAST, lw=1.3, label="Prognose")
            err = 100 * (y - p).abs().sum() / y.sum()
            ax.set_title(f"{b} ({label}), Tag {day} voraus: WAPE {err:.1f} %", loc="left", fontsize=10)
            ax.set_ylim(0)
            _style(ax)
        line[0].set_ylabel("kWh je Stunde", color=INK)
    axes[0, 0].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("Mo %d.%m."))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=2, frameon=False, loc="upper right")
    fig.suptitle("Prognose gegen Messung", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_scatter(actual, pred, path) -> None:
    """Alle Gebäude und Stunden. Auf der Diagonale ist die Prognose perfekt."""
    y = actual.reindex(pred.index.get_level_values("zeit")).to_numpy()
    p = pred.to_numpy()
    site = pred.columns.str.split("_").str[0]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharex=True, sharey=True, dpi=120)
    for ax, s in zip(axes, SITES):
        a, b = y[:, site == s].ravel(), p[:, site == s].ravel()
        ok = (a > 0.1) & (b > 0.1)
        hexes = ax.hexbin(a[ok], b[ok], gridsize=70, xscale="log", yscale="log", bins="log", mincnt=1, cmap=BLUES,
                          extent=(-1, 4, -1, 4), linewidths=0)
        ax.plot([0.1, 1e4], [0.1, 1e4], color="#191919", lw=1)
        ax.set_title(s, loc="left", fontweight="bold")
        ax.set_xlabel("gemessen in kWh", color=INK)
        ax.set_aspect("equal")
        _style(ax)
    axes[0].set_ylabel("Prognose in kWh", color=INK)
    fig.colorbar(hexes, ax=axes, label="Anzahl Stundenwerte", shrink=0.8)
    fig.suptitle("Alle Gebäude und Stunden, Tag 1 bis 7 (Linie = perfekte Prognose)", x=0.01, ha="left", fontweight="bold")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK)


def main(fold: str = "fold1", start: str = "2016-11-07", end: str = "2016-11-27 23:00") -> None:
    raw = load_raw()
    draw(fold, clean_actual(raw, Evaluator(raw)), load_predictions(fold), start, end)


def draw(fold: str, actual: pd.DataFrame, pred: pd.DataFrame, start: str, end: str) -> None:
    wape = wape_per_building(actual, pred)
    plot_time(actual, pred, wape, start, end, REPORTS / f"prognose_verlauf_{fold}.png")
    plot_scatter(actual, pred, REPORTS / f"prognose_streuung_{fold}.png")
    total = np.nanpercentile(wape, [10, 50, 90]).round(1)
    print(f"WAPE je Gebäude, {fold}: 10 % = {total[0]}, Median = {total[1]}, 90 % = {total[2]}")


if __name__ == "__main__":
    main(*sys.argv[1:])
