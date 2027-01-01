"""Markiert Messfehler in den Stromdaten und setzt sie auf fehlend (PLAN.md, Schritt 1).

Aufruf im Projektordner: python src/clean_data.py
Ergebnis:
  data/processed/electricity_clean.parquet   bereinigte Werte, Zeile = Stunde, Spalte = Gebäude
  data/processed/electricity_flags.parquet   eine Zeile je markiertem Wert, mit Grund und Messwert
  reports/bereinigung.md                     Übersicht
"""
import pandas as pd

from check_data import (OUTLIER_FACTOR, REPORTS, ROOT, SITES, SPLITS, frozen_mask,
                        load_electricity, outlier_limit, table)

PROCESSED = ROOT / "data" / "processed"

SITE_START = {"Panther": pd.Timestamp("2016-06-01")}
OUTAGE_SHARE = 0.9
CATCH_UP_HOURS = 3
CATCH_UP_FACTOR = 2  # Vielfaches des 99. Perzentils der positiven Trainingswerte

# Reihenfolge = Vorrang, falls mehrere Gründe zutreffen
REASONS = ["vor_start", "standortausfall", "tagessumme", "nachmeldung",
           "ausreisser", "eingefroren", "nullserie"]


def site_of(columns: pd.Index) -> pd.Series:
    return pd.Series(columns.str.split("_").str[0], index=columns)


def find_reasons(df: pd.DataFrame, limit: pd.Series) -> pd.DataFrame:
    """Grund je Wert, leer (NaN) wenn unauffällig. Nutzt die ganze Zeitreihe.

    limit: Ausreißergrenze je Gebäude aus outlier_limit(), nur aus Trainingsdaten.
    Für Features reasons_asof() verwenden, sonst entsteht Leakage.
    """
    parts = []
    for site, cols in df.columns.groupby(site_of(df.columns)).items():
        x = df[cols]
        outage = x.eq(0).mean(axis=1) > OUTAGE_SHARE
        before = outage.shift(1, fill_value=False)
        after = outage.shift(-1, fill_value=False)
        single_hour = ~outage & before & after & (x.index.hour == 1)
        # Ein Ausfall läuft über den Einzelwert um 01:00 hinweg
        down = outage | single_hour
        recent = (down.astype(int).rolling(CATCH_UP_HOURS, min_periods=1).max()
                  .shift(1, fill_value=0).astype(bool) & ~down)
        since = down.cumsum()  # konstant zwischen zwei Ausfällen
        first_value = x.notna() & x.notna().where(~down, False).groupby(since).cumsum().eq(1)

        flags = {
            "vor_start": _rows(x, x.index < SITE_START.get(site, x.index[0])),
            "standortausfall": x.eq(0) & _rows(x, outage),
            "tagessumme": x.gt(0) & _rows(x, single_hour),
            "nachmeldung": (first_value & _rows(x, recent)
                            & x.gt(limit[cols] / OUTLIER_FACTOR * CATCH_UP_FACTOR)),
            "ausreisser": x.gt(limit[cols]),
        }
        frozen = frozen_mask(x)
        flags["eingefroren"] = frozen & x.ne(0)
        flags["nullserie"] = frozen & x.eq(0)

        reason = pd.DataFrame(pd.NA, index=x.index, columns=cols, dtype="string")
        for name in reversed(REASONS):  # wichtigster Grund zuletzt, er überschreibt
            reason = reason.mask(flags[name] & x.notna(), name)
        parts.append(reason)
    return pd.concat(parts, axis=1)[df.columns]


def _rows(x: pd.DataFrame, condition) -> pd.DataFrame:
    """Bedingung je Stunde auf alle Gebäude übertragen."""
    return pd.DataFrame({c: pd.Series(condition, index=x.index) for c in x}, index=x.index)


def reasons_asof(df: pd.DataFrame, limit: pd.Series, origin: pd.Timestamp,
                 days: int = 35) -> pd.DataFrame:
    """Gründe für die letzten `days` Tage, wie sie beim Prognosestart bekannt sind.

    Werte ab `origin` werden nie gelesen. Zwei Tage Vorlauf, damit Serien am Rand
    des Fensters vollständig erkannt werden.
    """
    origin = pd.Timestamp(origin)
    start = origin - pd.Timedelta(days=days)
    known = df[(df.index >= start - pd.Timedelta(days=2)) & (df.index < origin)]
    return find_reasons(known, limit).loc[start:]


def to_long(df: pd.DataFrame, reasons: pd.DataFrame) -> pd.DataFrame:
    long = reasons.rename_axis(columns="building_id").stack().dropna().rename("grund").reset_index()
    values = df.rename_axis(columns="building_id").stack().rename("messwert").reset_index()
    return long.merge(values, on=["timestamp", "building_id"], validate="one_to_one")


def build_report(df: pd.DataFrame, reasons: pd.DataFrame, flags: pd.DataFrame) -> str:
    flags = flags.assign(site_id=flags["building_id"].str.split("_").str[0])
    sites = site_of(df.columns)
    measured = df.notna().sum().groupby(sites).sum()

    share = (flags.groupby(["site_id", "grund"]).size().unstack(fill_value=0)
             .reindex(index=SITES, columns=REASONS, fill_value=0))
    share = share.mul(100 / measured[SITES], axis=0)
    share["gesamt"] = share.sum(axis=1)

    rows = {}
    for split, (start, end) in SPLITS.items():
        part = flags[flags["timestamp"].between(start, end)]
        valid = df.loc[start:end].notna().sum().groupby(sites).sum()
        for site in SITES:
            counts = part[part["site_id"] == site]["grund"].value_counts().reindex(REASONS, fill_value=0)
            rows[f"{split} {site}"] = {**counts, "gesamt %": 100 * counts.sum() / valid[site]}
    by_split = pd.DataFrame(rows).T.rename_axis("Abschnitt")
    by_split[REASONS] = by_split[REASONS].astype(int)

    zero = flags[flags["grund"] == "nullserie"]
    top_zero = pd.DataFrame({
        f"{s} h": zero[zero["timestamp"].between(*SPLITS[s])].groupby("building_id").size()
        for s in SPLITS}).fillna(0).astype(int)
    top_zero["gesamt h"] = top_zero.sum(axis=1)
    top_zero = top_zero.nlargest(10, "gesamt h")

    usable = pd.DataFrame({
        f"{s} %": 100 * (df.notna() & reasons.isna()).loc[start:end].mean()
        for s, (start, end) in SPLITS.items()}).rename_axis("building_id")
    low = usable[usable.lt(50).any(axis=1)].sort_values("train %")

    return f"""# Bereinigung der Stromdaten

Erzeugt mit `python src/clean_data.py`. Regeln und Bewertungsvorgaben: siehe PLAN.md.
Markierte Werte sind in den bereinigten Daten fehlend. Nichts wurde aufgefüllt.

## Anteil markierter Werte je Standort (Prozent der Messwerte)

{table(share.rename_axis("site_id"))}

## Markierte Stunden je Zeitabschnitt

{table(by_split)}

## Längste Nullserien (können auch echter Leerstand sein)

{table(top_zero)}

## Gebäude mit weniger als 50 % nutzbaren Stunden in einem Abschnitt

{table(low)}
"""


def main() -> None:
    df = load_electricity()
    limit = outlier_limit(df.loc[slice(*SPLITS["train"])])
    reasons = find_reasons(df, limit)
    clean = df.mask(reasons.notna())
    flags = to_long(df, reasons)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(PROCESSED / "electricity_clean.parquet")
    flags.to_parquet(PROCESSED / "electricity_flags.parquet", index=False)
    (REPORTS / "bereinigung.md").write_text(build_report(df, reasons, flags), encoding="utf-8")
    print(f"{len(flags)} von {int(df.notna().sum().sum())} Messwerten markiert")


if __name__ == "__main__":
    main()
