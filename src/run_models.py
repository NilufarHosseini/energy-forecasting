"""Schritt 5: Zielgrößen mit LightGBM vergleichen, dann XGBoost gegen den Sieger.

Aufruf im Projektordner: python src/run_models.py
Nur auf den Zeit-Folds. Validierung und Test bleiben unberührt.
"""
from concurrent.futures import ThreadPoolExecutor

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import tracking  # noqa: E402
from baselines import BASELINES  # noqa: E402
from check_data import REPORTS, SITES, table  # noqa: E402
from experiment import fold_history, load_context, load_raw, predictions_frame  # noqa: E402
from features import GROUPS  # noqa: E402
from metrics import Evaluator  # noqa: E402
from models import LGB_PARAMS, TARGETS, XGB_PARAMS, fit, predict  # noqa: E402
from run_features import MODELS, TRAIN_PAIRS, prepare, wape  # noqa: E402
from splits import FOLDS, get_split  # noqa: E402

# Ergebnis von Schritt 4 (reports/features.md)
FEATURES = {"tag1": ["kalender", "lags", "niveau", "profil", "gebaeudedaten"],
            "tag2_7": ["kalender", "lags", "feiertag_lag", "niveau", "profil"]}
ROUNDS = [100, 200, 400]
THREADS = 4
CHECK = ["wert_vor_168h", "mittel_4_wochen"]


def columns(d, groups) -> tuple[list[int], list[str]]:
    order = [n for g in ["basis", *GROUPS] for n in d.names[g]]
    use = [n for g in ["basis", *groups] for n in d.names[g]]
    return [order.index(n) for n in use], use


def train(d, horizon: str, algo: str, target: str, threads: int = THREADS, rounds: int = ROUNDS[-1]):
    cols, names = columns(d, FEATURES[horizon])
    return fit(algo, TARGETS[target], d.x[:, cols], d.y * d.level_train, d.level_train, names,
               rounds, threads=threads)


def compare(a: pd.Series, b: pd.Series) -> dict:
    """a gegen b je Fold. Klar besser: in >= 3 Folds und Abstand größer als dessen Streuung."""
    diff = a - b
    return {"aenderung": diff.mean(), "streuung": diff.std(), "folds_besser": int((diff < 0).sum()),
            "klar_besser": "ja" if (diff < 0).sum() >= 3 and -diff.mean() > diff.std() else "nein"}


def main() -> None:
    raw = load_raw()
    ctx, ev = load_context(raw), Evaluator(raw)
    tracking.setup("energieprognose")
    checksums = tracking.data_checksums()

    with ThreadPoolExecutor(len(FOLDS)) as pool:
        data = dict(zip(FOLDS, pool.map(lambda f: prepare(raw, ctx, f), FOLDS)))

        def run(horizon: str, algo: str, target: str) -> dict:
            def one(fold):
                d = data[fold][horizon]
                cols, _ = columns(d, FEATURES[horizon])
                model = train(d, horizon, algo, target)
                out = []
                for r in ROUNDS:
                    p = predict(model, TARGETS[target], d.x_eval[:, cols], d.level, r, THREADS)
                    s = ev.evaluate(p, d.t, d.h)
                    out.append(s[s["horizont"] == horizon].assign(fold=fold, runden=r))
                return pd.concat(out)
            scores = pd.concat(pool.map(one, FOLDS))
            curve = {r: wape(s).mean() for r, s in scores.groupby("runden")}
            best = min(curve, key=curve.get)
            chosen = scores[scores["runden"] == best].drop(columns="runden")
            with tracking.mlflow.start_run(run_name=f"modell_{horizon}_{algo}_{target}", nested=True):
                params = LGB_PARAMS if algo == "lightgbm" else XGB_PARAMS
                tracking.log_context({"schritt": "5_modelle", "horizont": horizon, "modell": algo, "ziel": target,
                                      "gruppen": ",".join(FEATURES[horizon]), "runden": best,
                                      "trainingspaare": TRAIN_PAIRS, **params}, checksums)
                for r, v in curve.items():
                    tracking.mlflow.log_metric("cv_wape_nach_runden", v, step=r)
                tracking.log_scores(chosen)
            print(f"{horizon} {algo} {target}: {wape(chosen).round(3).tolist()} "
                  f"Kurve { {r: round(v, 3) for r, v in curve.items()} }", flush=True)
            return {"horizont": horizon, "modell": algo, "ziel": target, "runden": best, "scores": chosen}

        with tracking.mlflow.start_run(run_name="modellvergleich"):
            tracking.log_context({"schritt": "5_modelle"}, checksums)
            runs, winners, duels = [], {}, []
            for horizon in MODELS:
                lgbs = sorted([run(horizon, "lightgbm", t) for t in TARGETS], key=lambda r: wape(r["scores"]).mean())
                rival = run(horizon, "xgboost", lgbs[0]["ziel"])
                verdict = compare(wape(rival["scores"]), wape(lgbs[0]["scores"]))
                duels.append({"horizont": horizon, **verdict})
                winners[horizon] = rival if verdict["klar_besser"] == "ja" else lgbs[0]
                runs += [*lgbs, rival]
            final_scores, by_day = final(raw, ctx, ev, data, winners, checksums)
            report = build_report(runs, winners, duels, final_scores)
            (REPORTS / "modelle.md").write_text(report, encoding="utf-8")
            plot_by_day(by_day)
            for name in ["modelle.md", "modelle_horizont.png"]:
                tracking.mlflow.log_artifact(str(REPORTS / name))
    print("geschrieben: reports/modelle.md")


def final(raw, ctx, ev, data, winners, checksums):
    """Sieger und Baselines auf allen Prognosestarts. Nacheinander, um Speicher zu sparen."""
    scores, by_day, preds, models = [], [], [], {}
    for fold in FOLDS:
        hist = fold_history(raw, get_split(fold))
        full = prepare(raw, ctx, fold, every=1)
        parts = []
        for horizon, w in winners.items():
            d = full[horizon]
            cols, _ = columns(d, FEATURES[horizon])
            model = train(d, horizon, w["modell"], w["ziel"], threads=4 * THREADS, rounds=w["runden"])
            models[horizon] = (model, w)
            parts.append((d.t, d.h, predict(model, TARGETS[w["ziel"]], d.x_eval[:, cols], d.level, w["runden"], 4 * THREADS)))
        del full
        t, h = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        o = t - h + 1
        all_preds = {"modell": np.vstack([p[2] for p in parts]), **{b: BASELINES[b](hist, t, o, h) for b in CHECK}}
        for name, p in all_preds.items():
            scores.append(ev.evaluate(p, t, h).assign(fold=fold, modell=name))
            y = np.where(ev.flagged[t] | np.isnan(ev.raw[t]), np.nan, ev.raw[t])
            for day in range(1, 8):
                m = (h - 1) // 24 + 1 == day
                by_day.append({"fold": fold, "modell": name, "tag": day,
                               "wape": 100 * np.nansum(np.abs(y[m] - p[m])) / np.nansum(y[m])})
        preds.append(predictions_frame(hist, fold, o, h, all_preds["modell"]))
    scores = pd.concat(scores)
    with tracking.mlflow.start_run(run_name="sieger_alle_starts", nested=True):
        tracking.log_context({"schritt": "5_modelle", **{f"{k}_{x}": w[x] for k, w in winners.items()
                                                         for x in ["modell", "ziel", "runden"]}}, checksums)
        tracking.log_scores(scores[scores["modell"] == "modell"].drop(columns="modell"))
        tracking.log_table(pd.concat(preds, ignore_index=True), "prognosen.parquet")
        for horizon, (model, w) in models.items():  # Modelle aus Fold 4, also mit den meisten Daten
            flavor = getattr(tracking.mlflow, w["modell"])
            flavor.log_model(model, name=f"modell_{horizon}", pip_requirements=[w["modell"]])
    return scores, pd.DataFrame(by_day)


def plot_by_day(by_day: pd.DataFrame) -> None:
    mean = by_day.groupby(["tag", "modell"])["wape"].mean().unstack()
    styles = {"modell": ("#257de0", "Modell"), "mittel_4_wochen": ("#f47230", "Mittel 4 Wochen"),
              "wert_vor_168h": ("#00b894", "Wert vor 168 h")}
    fig, ax = plt.subplots(figsize=(8, 4), dpi=130)
    for name, (color, label) in styles.items():
        ax.plot(mean[name], color=color, lw=2, marker="o", ms=5, label=label)
    ax.set_ylim(0)
    ax.set_xlabel("Prognosetag")
    ax.set_ylabel("WAPE in %")
    ax.set_title("Fehler je Prognosetag (Mittel über vier Folds, ohne Messfehler)", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#ececec")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(REPORTS / "modelle_horizont.png")
    plt.close(fig)


def build_report(runs, winners, duels, final_scores) -> str:
    rows = []
    for r in runs:
        s = r["scores"][r["scores"]["standort"] == "gesamt"]
        main_, every = (s[s["variante"] == v] for v in ["ohne_messfehler", "alle_werte"])
        rows.append({"horizont": r["horizont"], "modell": r["modell"], "ziel": r["ziel"], "runden": r["runden"],
                     **{f: wape(r["scores"])[f] for f in FOLDS}, "wape": main_["wape"].mean(),
                     "median_wape": main_["median_wape"].mean(), "rmsle": main_["rmsle"].mean(),
                     "wape alle_werte": every["wape"].mean(), "rmsle alle_werte": every["rmsle"].mean()})
    parts = ["# Zielgrößen und Modelle auf den Zeit-Folds", "",
             "Erzeugt mit `python src/run_models.py`. WAPE in Prozent ohne Messfehler, jeder 3. Prognosestart. "
             f"Baumzahl je Zeile aus {ROUNDS} nach der mittleren WAPE.", ""]
    for horizon in MODELS:
        d = pd.DataFrame([r for r in rows if r["horizont"] == horizon]).drop(columns="horizont").set_index("modell")
        w = winners[horizon]
        parts += [f"## {horizon}", "", table(d), "", f"Gewählt: **{w['modell']}, {w['ziel']}, {w['runden']} Runden**", ""]
    parts += ["## XGBoost gegen LightGBM", "",
              "Negativ heißt: XGBoost ist besser. Gewechselt wird nur, wenn es in mindestens 3 Folds besser ist "
              "und der mittlere Abstand größer ist als die Streuung des Abstands.", "",
              table(pd.DataFrame(duels).set_index("horizont")), ""]
    s = final_scores
    total = s[s["standort"] == "gesamt"].groupby(["variante", "horizont", "modell"])[["wape", "median_wape", "rmsle"]].mean()
    parts += ["# Gewählte Modelle auf allen Prognosestarts", ""]
    for v in ["ohne_messfehler", "alle_werte"]:
        parts += [f"## {v}", "", table(total.loc[v].reset_index("horizont")), ""]
    m = s[(s["variante"] == "ohne_messfehler")]
    parts += ["## WAPE je Standort (ohne Messfehler)", "",
              table(m.groupby(["horizont", "modell", "standort"])["wape"].mean().unstack()[["gesamt", *SITES]].reset_index("horizont")), "",
              "## WAPE je Fold (ohne Messfehler, gesamt)", "",
              table(m[m["standort"] == "gesamt"].pivot(index=["horizont", "modell"], columns="fold", values="wape").reset_index("horizont")),
              "", "![Fehler je Prognosetag](modelle_horizont.png)", ""]
    return "\n".join(parts)


if __name__ == "__main__":
    main()
