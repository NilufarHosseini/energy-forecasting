"""Schritt 6: Feiertags-Features, mehr Trainingsdaten und Optuna, nur auf den Zeit-Folds.

Aufruf im Projektordner: python src/run_tuning.py tag1   (und: tag2_7)
Ergebnis: reports/tuning_<modell>.json (Einstellungen) und .md (Bericht)
"""
import json
import sys

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

import tracking
from check_data import REPORTS, table
from experiment import load_context, load_raw
from features import CATEGORICAL
from metrics import Evaluator
from models import LGB_PARAMS, TARGETS, predict
from run_features import TRAIN_PAIRS, prepare, wape
from run_models import FEATURES, columns, compare
from splits import FOLDS

TARGET = "niveau_l1"
THREADS = 5  # zwei Läufe parallel; mehr Threads bremsen sich gegenseitig aus
TRIALS = 30
MAX_ROUNDS = {"suche": 800, "voll": 1000}
MORE_PAIRS = 4000
SAMPLE = {"train": 1 / 3, "eval": 1 / 4}  # Anteil der Zeilen in der Suche


def datasets(d, ev, groups, sample: bool, seed: int = 0):
    """Trainings- und Prüfdaten. Mit Gewicht = Niveau ist der L1-Fehler genau die WAPE."""
    cols, names = columns(d, groups)
    rng = np.random.default_rng(seed)
    y_eval = np.where(ev.flagged[d.t], np.nan, ev.raw[d.t]) / d.level
    ok = np.isfinite(y_eval).reshape(-1)
    train = np.ones(len(d.y), bool)
    if sample:
        train = rng.random(len(d.y)) < SAMPLE["train"]
        ok &= rng.random(len(ok)) < SAMPLE["eval"]
    level, y_eval = d.level.reshape(-1)[ok], y_eval.reshape(-1)[ok]
    scale = 100 * level.sum() / (y_eval * level).sum()
    cat = [n for n in CATEGORICAL if n in names]
    fixed = {"feature_pre_filter": False, "verbose": -1}
    a = lgb.Dataset(d.x[train][:, cols], d.y[train], feature_name=names, categorical_feature=cat, params=fixed)
    b = lgb.Dataset(d.x_eval[ok][:, cols], y_eval, weight=level, reference=a, params=fixed)
    return a, b, scale


def train_curve(data, params, rounds: int):
    """Modell und WAPE nach jeder Runde."""
    a, b, scale = data
    log = {}
    full = {**LGB_PARAMS, **params, "objective": "l1", "metric": "l1", "feature_pre_filter": False,
            "num_threads": THREADS, "seed": 0}
    model = lgb.train(full, a, rounds, valid_sets=[b], valid_names=["p"], callbacks=[lgb.record_evaluation(log)])
    return model, np.array(log["p"]["l1"]) * scale


def evaluate(data, ev, horizon, groups, params, rounds=None):
    """Alle Folds vollständig. Ohne rounds: Baumzahl mit der kleinsten mittleren WAPE."""
    results = []
    for f in FOLDS:
        results.append(train_curve(datasets(data[f], ev, groups, False), params, rounds or MAX_ROUNDS["voll"]))
    best = rounds or int(np.mean([c for _, c in results], axis=0).argmin()) + 1
    scores, free = [], []
    for f, (model, _) in zip(FOLDS, results):
        d = data[f]
        cols, _ = columns(d, groups)
        p = predict(model, TARGETS[TARGET], d.x_eval[:, cols], d.level, best, THREADS)
        s = ev.evaluate(p, d.t, d.h)
        scores.append(s[s["horizont"] == horizon].assign(fold=f))
        y = np.where(ev.flagged[d.t], np.nan, ev.raw[d.t])
        day = FREE[d.t]
        if day.any():
            free.append({"fold": f, "wape_freie_tage": 100 * np.nansum(np.abs(y - p)[day]) / np.nansum(y[day])})
    return pd.concat(scores), best, pd.DataFrame(free).set_index("fold")["wape_freie_tage"]


def main(horizon: str) -> None:
    global FREE
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    raw = load_raw()
    ctx, ev = load_context(raw), Evaluator(raw)
    FREE = ctx.free
    tracking.setup("energieprognose")
    checksums = tracking.data_checksums()
    base_groups, rows, free_rows = FEATURES[horizon], [], []

    def log_run(label, groups, params, pairs, scores, rounds, free):
        with tracking.mlflow.start_run(run_name=f"tuning_{horizon}_{label}", nested=True):
            tracking.log_context({"schritt": "6_tuning", "horizont": horizon, "modell": "lightgbm", "ziel": TARGET,
                                  "gruppen": ",".join(groups), "runden": rounds, "trainingspaare": pairs,
                                  **LGB_PARAMS, **params}, checksums)
            tracking.log_scores(scores)
            tracking.mlflow.log_metric("cv_mean/wape_freie_tage", free.mean())
        rows.append({"lauf": label, "runden": rounds, **wape(scores).to_dict(), "mittel": wape(scores).mean()})
        free_rows.append({"lauf": label, **free.to_dict()})
        print(f"{horizon} {label}: {wape(scores).round(3).tolist()} Runden {rounds}, freie Tage {free.round(2).to_dict()}", flush=True)

    with tracking.mlflow.start_run(run_name=f"tuning_{horizon}"):
        tracking.log_context({"schritt": "6_tuning", "horizont": horizon}, checksums)
        data = {f: prepare(raw, ctx, f, models=(horizon,))[horizon] for f in FOLDS}

        # 1. Feiertags-Features
        start = evaluate(data, ev, horizon, base_groups, {}, 400)
        log_run("schritt5", base_groups, {}, TRAIN_PAIRS, *start)
        groups = [*base_groups, "freie_tage"]
        best = evaluate(data, ev, horizon, groups, {}, 400)
        log_run("plus_freie_tage", groups, {}, TRAIN_PAIRS, *best)
        better = (wape(best[0]) < wape(start[0])).sum() >= 3 and wape(best[0]).mean() < wape(start[0]).mean()
        if not better:
            groups, best = base_groups, start

        # 2. Optuna auf einer Stichprobe
        small = {f: datasets(data[f], ev, groups, True) for f in FOLDS}

        def objective(trial):
            params = {
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
                "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 1000, log=True),
                "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
                "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
                "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 10, log=True),
                "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30, log=True),
            }
            curves = []
            for i, f in enumerate(FOLDS):
                curves.append(train_curve(small[f], params, MAX_ROUNDS["suche"])[1])
                trial.report(np.mean(curves, axis=0).min(), i)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            mean = np.mean(curves, axis=0)
            with tracking.mlflow.start_run(run_name=f"optuna_{horizon}_{trial.number}", nested=True):
                tracking.mlflow.log_params({"schritt": "6_optuna", "horizont": horizon, **params, "runden": int(mean.argmin()) + 1})
                tracking.mlflow.log_metric("cv_wape_stichprobe", mean.min())
            return mean.min()

        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=8),
                                    pruner=optuna.pruners.MedianPruner(n_startup_trials=6))
        study.enqueue_trial({k: LGB_PARAMS.get(k, 1e-3) for k in
                             ["learning_rate", "num_leaves", "min_data_in_leaf", "feature_fraction",
                              "bagging_fraction", "lambda_l1", "lambda_l2"]})
        study.optimize(objective, n_trials=TRIALS)
        trials = study.trials_dataframe(attrs=("number", "value", "params", "state"))
        tracking.log_table(trials, "optuna.csv")
        print(f"{horizon} Optuna: Standard {study.trials[0].value:.3f}, bester {study.best_value:.3f}", flush=True)
        del small

        # 3. Mehr Trainingsdaten, dann die besten drei vollständig
        data = {f: prepare(raw, ctx, f, train_pairs=MORE_PAIRS, models=(horizon,))[horizon] for f in FOLDS}
        default = evaluate(data, ev, horizon, groups, {})
        log_run("mehr_daten", groups, {}, MORE_PAIRS, *default)
        complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.number > 0]
        candidates = []
        for t in sorted(complete, key=lambda t: t.value)[:3]:
            r = evaluate(data, ev, horizon, groups, t.params)
            log_run(f"optuna_{t.number}", groups, t.params, MORE_PAIRS, *r)
            candidates.append((t.params, r))
        params, tuned = min(candidates, key=lambda c: wape(c[1][0]).mean())
        verdict = compare(wape(tuned[0]), wape(default[0]))
        if verdict["klar_besser"] != "ja":
            params, tuned = {}, default

        config = {"horizont": horizon, "gruppen": groups, "ziel": TARGET, "parameter": params,
                  "runden": int(tuned[1]), "trainingspaare": MORE_PAIRS}
        (REPORTS / f"tuning_{horizon}.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        (REPORTS / f"tuning_{horizon}.md").write_text(
            build_report(horizon, rows, free_rows, verdict, better, config,
                         compare(wape(tuned[0]), wape(start[0])), trials), encoding="utf-8")
        for ext in ["json", "md"]:
            tracking.mlflow.log_artifact(str(REPORTS / f"tuning_{horizon}.{ext}"))
    print(f"geschrieben: reports/tuning_{horizon}.md")


def build_report(horizon, rows, free_rows, verdict, better, config, total, trials) -> str:
    states = trials["state"].value_counts()
    return "\n".join([
        f"# Tuning {horizon}", "",
        f"Erzeugt mit `python src/run_tuning.py {horizon}`. WAPE in Prozent ohne Messfehler, jeder 3. Prognosestart.", "",
        table(pd.DataFrame(rows).set_index("lauf")), "",
        f"- `schritt5` und `plus_freie_tage`: {TRAIN_PAIRS} Trainingspaare, 400 Bäume. Alle anderen: {MORE_PAIRS} Paare, "
        "Baumzahl nach kleinster mittlerer WAPE.",
        f"- Feature-Gruppe `freie_tage` behalten: {'ja' if better else 'nein'} (Regel: besser in mindestens 3 Folds).",
        f"- Optuna: {states.get('COMPLETE', 0)} vollständige und {states.get('PRUNED', 0)} abgebrochene Versuche.",
        f"- Bestes Tuning gegen Standardwerte: {verdict['aenderung']:+.3f} (Streuung {verdict['streuung']:.3f}, "
        f"besser in {verdict['folds_besser']} Folds), klar besser: {verdict['klar_besser']}.",
        f"- Gewählt gegen Schritt 5: {total['aenderung']:+.3f}, besser in {total['folds_besser']} Folds.", "",
        "## WAPE nur an freien Tagen", "", table(pd.DataFrame(free_rows).set_index("lauf")), "",
        "## Gewählte Einstellungen", "", "```json", json.dumps(config, indent=2), "```", ""])


if __name__ == "__main__":
    main(sys.argv[1])
