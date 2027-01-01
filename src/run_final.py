"""Schritt 7: Finalisten auf der Validierung, dann einmal Test und Registrierung.

Aufruf im Projektordner:
  python src/run_final.py val    wählt je Modell zwischen Standardwerten und Tuning
  python src/run_final.py test   genau einmal: neu trainieren, testen, registrieren
"""
import json
import sys

import numpy as np
import pandas as pd

import tracking
from baselines import BASELINES
from check_data import REPORTS, SITES, outlier_limit, table
from experiment import fold_history, load_context, load_raw, predictions_frame
from metrics import Evaluator
from models import LGB_PARAMS, TARGETS, fit, predict
from plot_forecasts import by_target_hour, clean_actual, draw
from run_features import MODELS, TRAIN_PAIRS, prepare
from run_models import CHECK, FEATURES, columns
from splits import MAX_HORIZON, get_split

THREADS = 16
CHOICE = REPORTS / "finale_einstellungen.json"
TEST_RUN = "test_final"


def step5_config(horizon: str) -> dict:
    return {"horizont": horizon, "gruppen": FEATURES[horizon], "ziel": "niveau_l1", "parameter": {},
            "runden": 400, "trainingspaare": TRAIN_PAIRS}


def train_and_predict(raw, ctx, split, config: dict):
    horizon = config["horizont"]
    d = prepare(raw, ctx, split, every=1, train_pairs=config["trainingspaare"], models=(horizon,))[horizon]
    cols, names = columns(d, config["gruppen"])
    target = TARGETS[config["ziel"]]
    model = fit("lightgbm", target, d.x[:, cols], d.y * d.level_train, d.level_train, names,
                config["runden"], threads=THREADS, params=config["parameter"])
    return model, predict(model, target, d.x_eval[:, cols], d.level, config["runden"], THREADS), d.t, d.h


def log_config(config: dict) -> dict:
    h = config["horizont"]
    return {f"{h}_{k}": json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in config.items() if k != "horizont"}


def validate() -> None:
    raw = load_raw()
    ctx, ev, split = load_context(raw), Evaluator(raw), get_split("val")
    hist = fold_history(raw, split)
    rows, choice = [], {}
    for horizon in MODELS:
        tuned = json.loads((REPORTS / f"tuning_{horizon}.json").read_text(encoding="utf-8"))
        # Gruppen stehen nach Schritt 6 fest. Hier geht es nur um die Einstellungen.
        simple = {**step5_config(horizon), "gruppen": tuned["gruppen"]}
        finalists = {"standard": simple, "getunt": tuned}
        best = {}
        for name, config in finalists.items():
            _, pred, t, h = train_and_predict(raw, ctx, split, config)
            s = ev.evaluate(pred, t, h)
            rows.append(s[s["horizont"] == horizon].assign(lauf=name))
            best[name] = main_wape(rows[-1])
        for b in CHECK:
            s = ev.evaluate(BASELINES[b](hist, t, t - h + 1, h), t, h)
            rows.append(s[s["horizont"] == horizon].assign(lauf=b))
        winner = min(best, key=best.get)
        choice[horizon] = {**finalists[winner], "finalist": winner}
        print(horizon, {k: round(v, 3) for k, v in best.items()}, "->", winner, flush=True)
    scores = pd.concat(rows)
    CHOICE.write_text(json.dumps(choice, indent=2), encoding="utf-8")
    parts = ["# Validierung: September und Oktober 2017", "",
             "Erzeugt mit `python src/run_final.py val`. Alle Prognosestarts. Trainiert bis 2017-08-31. "
             "Je Modell gewinnt der Finalist mit der kleineren WAPE ohne Messfehler.", ""]
    for v in ["ohne_messfehler", "alle_werte"]:
        parts += [f"## {v}", "", summary(scores[scores["variante"] == v], "lauf"), ""]
    parts += ["Gewählt: " + ", ".join(f"{h} {c['finalist']}" for h, c in choice.items()), ""]
    (REPORTS / "validierung.md").write_text("\n".join(parts), encoding="utf-8")
    tracking.setup("energieprognose")
    with tracking.mlflow.start_run(run_name="validierung"):
        tracking.log_context({"schritt": "7_validierung", **{k: v for c in choice.values() for k, v in log_config(c).items()}},
                             tracking.data_checksums())
        for (lauf, h), g in scores[scores["variante"] == "ohne_messfehler"].groupby(["lauf", "horizont"]):
            tracking.mlflow.log_metric(f"val/{lauf}/{h}/wape", main_wape(g))
        tracking.log_table(scores, "metriken.csv")
        for path in [CHOICE, REPORTS / "validierung.md"]:
            tracking.mlflow.log_artifact(str(path))


def main_wape(s: pd.DataFrame) -> float:
    return s.loc[(s["variante"] == "ohne_messfehler") & (s["standort"] == "gesamt"), "wape"].iloc[0]


def summary(s: pd.DataFrame, key: str) -> str:
    g = s[s["standort"] == "gesamt"].set_index(["horizont", key])[["wape", "median_wape", "rmsle"]]
    return table(g.reset_index(key))


def test() -> None:
    tracking.setup("energieprognose")
    if not tracking.mlflow.search_runs(filter_string=f"attributes.run_name = '{TEST_RUN}' and attributes.status = 'FINISHED'").empty:
        raise PermissionError("Der Test wurde schon ausgewertet. Ein zweiter Lauf ist nicht vorgesehen.")
    choice = json.loads(CHOICE.read_text(encoding="utf-8"))
    raw = load_raw()
    ctx, ev, split = load_context(raw), Evaluator(raw), get_split("test", allow_test=True)
    hist = fold_history(raw, split)

    models, parts = {}, []
    for horizon, config in choice.items():
        model, pred, t, h = train_and_predict(raw, ctx, split, config)
        models[horizon] = model
        parts.append((t, h, pred))
        print(f"{horizon} trainiert", flush=True)
    t, h = (np.concatenate([p[i] for p in parts]) for i in (0, 1))
    o = t - h + 1
    preds = {"modell": np.vstack([p[2] for p in parts]), **{b: BASELINES[b](hist, t, o, h) for b in CHECK}}
    scores = pd.concat([ev.evaluate(p, t, h).assign(lauf=n) for n, p in preds.items()])

    y = np.where(ev.flagged[t], np.nan, ev.raw[t])
    def wape_where(rows):
        return {n: 100 * np.nansum(np.abs(y - p)[rows]) / np.nansum(y[rows]) for n, p in preds.items()}
    free = ctx.free[t]
    days = pd.DataFrame([{"tage": "freie Tage", **wape_where(free)}, {"tage": "übrige Tage", **wape_where(~free)},
                         *({"tage": f"Prognosetag {d}", **wape_where((h - 1) // 24 + 1 == d)} for d in range(1, 8))])

    main_ = scores[(scores["variante"] == "ohne_messfehler") & (scores["standort"] == "gesamt")]
    w = main_.pivot(index="horizont", columns="lauf", values="wape")
    champion = bool((w["modell"] < w[CHECK].min(axis=1)).all())
    excluded = pd.DataFrame([ev.excluded(t)], index=pd.Index(["Stundenwerte"], name="test"))
    frame = predictions_frame(hist, "test", o, h, preds["modell"])
    draw("test", clean_actual(raw, ev), by_target_hour(frame), "2017-11-13", "2017-12-03 23:00")
    (REPORTS / "test.md").write_text(test_report(scores, days, excluded, champion), encoding="utf-8")

    with tracking.mlflow.start_run(run_name=TEST_RUN):
        tracking.log_context({"schritt": "7_test", **{k: v for c in choice.values() for k, v in log_config(c).items()}},
                             tracking.data_checksums())
        for r in scores.to_dict("records"):
            for m in tracking.METRICS:
                if pd.notna(r[m]):
                    tracking.mlflow.log_metric("/".join(["test", r["lauf"], r["variante"], r["horizont"], r["standort"], m]), r[m])
        tracking.log_table(scores, "metriken.csv")
        tracking.log_table(frame, "prognosen.parquet")
        limit = outlier_limit(raw[raw.index < split.start]).rename_axis("building_id").reset_index(name="grenze")
        tracking.log_table(limit, "ausreissergrenzen.csv")
        for name in [CHOICE.name, "test.md", "prognose_verlauf_test.png", "prognose_streuung_test.png"]:
            tracking.mlflow.log_artifact(str(REPORTS / name))
        client = tracking.mlflow.MlflowClient()
        for horizon, model in models.items():
            name = f"energieprognose_{horizon}"
            info = tracking.mlflow.lightgbm.log_model(model, name=f"modell_{horizon}", registered_model_name=name,
                                                      pip_requirements=["lightgbm"])
            version = str(info.registered_model_version)
            for k, v in {**log_config(choice[horizon]), **LGB_PARAMS, "trainiert_bis": str(split.start)}.items():
                client.set_model_version_tag(name, version, k, str(v))
            if champion:
                client.set_registered_model_alias(name, "champion", version)
            print(f"registriert: {name} Version {version}, champion: {champion}", flush=True)


def test_report(scores, days, excluded, champion) -> str:
    parts = ["# Testergebnis: November und Dezember 2017", "",
             "Einmalig erzeugt mit `python src/run_final.py test`. Trainiert auf allen Daten vor 2017-11-01. "
             f"Alle Prognosestarts, {MAX_HORIZON} Stunden. Nach diesem Ergebnis wird nichts mehr optimiert.", ""]
    for v in ["ohne_messfehler", "alle_werte"]:
        parts += [f"## {v}", "", summary(scores[scores["variante"] == v], "lauf"), ""]
    for v in ["ohne_messfehler", "alle_werte"]:
        s = scores[scores["variante"] == v]
        parts += [f"## WAPE je Standort, {v}", "",
                  table(s.pivot(index=["horizont", "lauf"], columns="standort", values="wape")[["gesamt", *SITES]].reset_index("lauf")), ""]
    parts += ["## WAPE nach Tagen (ohne Messfehler)", "", table(days.set_index("tage")), "",
              "## Ausgeschlossene Stundenwerte je Grund", "", table(excluded), "",
              f"Champion (besser als beide Baselines bei Tag 1, Tag 2 bis 7 und gesamt): {'ja' if champion else 'nein'}", "",
              "![Verlauf](prognose_verlauf_test.png)", "", "![Streuung](prognose_streuung_test.png)", ""]
    return "\n".join(parts)


if __name__ == "__main__":
    {"val": validate, "test": test}[sys.argv[1]]()
