"""Prüft die Stromdaten von Fox, Panther und Bull. Rohdaten werden nur gelesen.

Aufruf im Projektordner: python src/check_data.py
Ergebnis: reports/datenpruefung.md und reports/datenpruefung_gebaeude.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"

SITES = ["Fox", "Panther", "Bull"]
HOURS = pd.date_range("2016-01-01 00:00", "2017-12-31 23:00", freq="h")
SPLITS = {
    "train": ("2016-01-01 00:00", "2017-08-31 23:00"),
    "val": ("2017-09-01 00:00", "2017-10-31 23:00"),
    "test": ("2017-11-01 00:00", "2017-12-31 23:00"),
}
OUTLIER_FACTOR = 10  # Vielfaches des 99. Perzentils der positiven Trainingswerte
FROZEN_HOURS = 24


def load_electricity() -> pd.DataFrame:
    prefixes = tuple(f"{s}_" for s in SITES)
    return pd.read_csv(
        RAW / "electricity.csv",
        usecols=lambda c: c == "timestamp" or c.startswith(prefixes),
        parse_dates=["timestamp"],
        index_col="timestamp",
    )


def run_lengths(mask: pd.DataFrame, new_run: pd.DataFrame) -> pd.DataFrame:
    """Länge des Laufs, zu dem jede Zelle gehört; 0 außerhalb von mask."""
    result = {}
    for col in mask:
        run_id = new_run[col].cumsum()
        result[col] = mask[col].groupby(run_id).transform("size").where(mask[col], 0)
    return pd.DataFrame(result, index=mask.index)


def frozen_mask(df: pd.DataFrame, hours: int = FROZEN_HOURS) -> pd.DataFrame:
    """Markiert Werte in Läufen von mindestens `hours` gleichen Werten (inkl. Nullen)."""
    return run_lengths(df.notna(), df.ne(df.shift())) >= hours


def longest_gap(df: pd.DataFrame) -> pd.Series:
    missing = df.isna()
    return run_lengths(missing, missing.ne(missing.shift())).max()


def outlier_limit(train: pd.DataFrame) -> pd.Series:
    """Grenze je Gebäude, nur aus Trainingsdaten. Ohne positive Werte: NaN."""
    return OUTLIER_FACTOR * train.where(train > 0).quantile(0.99)


def check_buildings(df: pd.DataFrame) -> pd.DataFrame:
    train = df.loc[slice(*SPLITS["train"])]
    limit = outlier_limit(train)
    frozen = frozen_mask(df)
    flags = {
        "fehlend": df.isna(),
        "null": df.eq(0),
        "negativ": df.lt(0),
        "ausreisser": df.gt(limit),
        "eingefroren": frozen & df.ne(0),
        "nullserie": frozen & df.eq(0),
    }
    out = pd.DataFrame({
        "site_id": df.columns.str.split("_").str[0],
        "erster_wert": df.apply(pd.Series.first_valid_index),
        "letzter_wert": df.apply(pd.Series.last_valid_index),
        "laengste_luecke_h": longest_gap(df),
        "median_train": train.where(train > 0).median(),
        "grenze_train": limit,
        "max_train": train.max(),
    }, index=df.columns)
    # Hoher Wert trotz 0 Ausreißern: Die Grenze selbst könnte verzerrt sein.
    out["grenze_zu_median"] = out["grenze_train"] / out["median_train"]
    for name, flag in flags.items():
        out[f"{name}_n"] = flag.sum()
        for split, (start, end) in SPLITS.items():
            out[f"{name}_n_{split}"] = flag.loc[start:end].sum()
    return out.rename_axis("building_id")


def table(df: pd.DataFrame) -> str:
    """Kleine Markdown-Tabelle, ohne Zusatzpaket."""
    df = df.reset_index()
    rows = [list(map(str, df.columns)), ["---"] * df.shape[1]]
    rows += [["" if pd.isna(v) else f"{v:.2f}" if isinstance(v, (float, np.floating))
              else str(v) for v in row] for row in df.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def build_report(df: pd.DataFrame, meta: pd.DataFrame, b: pd.DataFrame) -> str:
    sites = b.groupby("site_id")
    cells = sites.size() * len(df)
    meta = meta[meta["site_id"].isin(SITES)]
    with_meter = meta[meta["electricity"].eq("Yes")]

    buildings = pd.DataFrame({
        "Gebäude in metadata": meta.groupby("site_id").size(),
        "davon mit Stromzähler": with_meter.groupby("site_id").size(),
        "Spalten in electricity": sites.size(),
    }).loc[SITES]
    mismatch = sorted(set(with_meter["building_id"]) ^ set(df.columns))

    kinds = ["fehlend", "null", "negativ", "ausreisser", "eingefroren", "nullserie"]
    share = pd.DataFrame({f"{k} %": 100 * sites[f"{k}_n"].sum() / cells for k in kinds}).loc[SITES]
    affected = pd.DataFrame({k: b[f"{k}_n"].gt(0).groupby(b["site_id"]).sum() for k in kinds}).loc[SITES]
    by_split = pd.DataFrame({
        f"{k} {s}": sites[f"{k}_n_{s}"].sum()
        for k in ["negativ", "ausreisser"] for s in SPLITS
    }).loc[SITES]

    site_of = df.columns.str.split("_").str[0]
    month = df.index.to_period("M")
    zeros = df.eq(0).T.groupby(site_of).sum().T.groupby(month).sum()
    valid = df.notna().T.groupby(site_of).sum().T.groupby(month).sum()
    zero_month = (100 * zeros / valid)[SITES].rename_axis("Monat")

    def top(col: str, *extra: str) -> str:
        part = b[b[col] > 0].nlargest(10, col)
        return table(part[[col, *extra]]) if len(part) else "Keine."

    suspicious = b.nlargest(10, "grenze_zu_median")[
        ["grenze_zu_median", "median_train", "grenze_train", "max_train", "ausreisser_n"]]

    return f"""# Datenprüfung Strom: Fox, Panther, Bull

Erzeugt mit `python src/check_data.py`. Es wurde nichts bereinigt, nur gezählt.

## Zeitraum

- Beginn {df.index.min()}, Ende {df.index.max()}, {len(df)} Zeilen (erwartet {len(HOURS)})
- Fehlende Stunden: {len(HOURS.difference(df.index))}, doppelte Stunden: {df.index.duplicated().sum()}

## Gebäude

{table(buildings)}

Abweichungen zwischen metadata (Stromzähler = Yes) und electricity: {", ".join(mismatch) or "keine"}

## Anteil aller Stundenwerte in Prozent

{table(share)}

## Zahl der betroffenen Gebäude

{table(affected)}

## Negative Werte und Ausreißer je Zeitabschnitt (Anzahl Stunden)

{table(by_split)}

## Nullen je Monat (Prozent der vorhandenen Werte)

{table(zero_month)}

## Gebäude mit den meisten Ausreißern

{top("ausreisser_n", "median_train", "grenze_train", "max_train")}

## Gebäude mit den meisten fehlenden Werten

{top("fehlend_n", "laengste_luecke_h")}

## Gebäude mit den meisten eingefrorenen Stunden (ohne Nullen)

{top("eingefroren_n", "median_train")}

## Gebäude mit verdächtig hoher Grenze

Liegt die Grenze sehr weit über dem Median, können Ausreißer das 99. Perzentil
selbst verzerrt haben. Die Regel übersieht sie dann.

{table(suspicious)}

## Definitionen

- **Ausreißer:** mehr als {OUTLIER_FACTOR}-mal das 99. Perzentil der positiven Werte des Gebäudes,
  berechnet nur auf Training (bis 2017-08-31).
- **eingefroren:** mindestens {FROZEN_HOURS} Stunden derselbe Wert ungleich 0.
- **nullserie:** mindestens {FROZEN_HOURS} Stunden durchgehend 0.
"""


def main() -> None:
    df = load_electricity()
    meta = pd.read_csv(RAW / "metadata.csv")
    buildings = check_buildings(df)
    REPORTS.mkdir(exist_ok=True)
    buildings.to_csv(REPORTS / "datenpruefung_gebaeude.csv", float_format="%.3f")
    (REPORTS / "datenpruefung.md").write_text(
        build_report(df, meta, buildings), encoding="utf-8")
    print("geschrieben: reports/datenpruefung.md, reports/datenpruefung_gebaeude.csv")


if __name__ == "__main__":
    main()
