"""Schritt 4: Feature-Gruppen nacheinander auf den Zeit-Folds prüfen.

Aufruf im Projektordner: python src/run_features.py
Eine Gruppe bleibt, wenn die WAPE in mindestens 3 von 4 Folds sinkt. Das Modell ist ein
LightGBM mit festen Standardwerten, nur als Messgerät. Modellwahl und Tuning folgen später.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

import tracking
from baselines import BASELINES
from check_data import REPORTS, SITES, table
from experiment import eval_pairs, fold_history, load_context, load_raw, pairs
from features import CATEGORICAL, GROUPS, build, to_matrix
from metrics import Evaluator
from splits import DAY1, DAY2_7, FOLDS, Split, get_split, train_origins

MODELS = {"tag1": DAY1, "tag2_7": DAY2_7}
STEP4_GROUPS = [g for g in GROUPS if g != "freie_tage"]  # kam erst in Schritt 6 dazu
EVERY = 3            # jeder dritte Prognosestart, damit alle Wochentage vorkommen
TRAIN_PAIRS = 1500   # zufällige Paare (Start, Horizont), je Paar alle Gebäude
MIN_FOLDS = 3
SEED = 0
PARAMS = {"objective": "l1", "learning_rate": 0.1, "num_leaves": 63, "min_data_in_leaf": 200,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
          "num_threads": 4, "deterministic": True, "force_row_wise": True, "verbose": -1}
ROUNDS = 200


@dataclass
class FoldData:
    names: dict[str, list[str]]  # Gruppe -> Feature-Namen, "basis" immer dabei
    x: np.ndarray
    y: np.ndarray            # kWh / Niveau
    level_train: np.ndarray
    x_eval: np.ndarray
    level: np.ndarray
    t: np.ndarray
    h: np.ndarray


def prepare(raw, ctx, fold: str, every: int = EVERY, train_pairs: int = TRAIN_PAIRS,
            models: tuple = ("tag1", "tag2_7")) -> dict[str, FoldData]:
    split = fold if isinstance(fold, Split) else get_split(fold)
    hist = fold_history(raw, split)
    cutoff = int(hist.pos([split.start])[0])
    result = {}
    for model in models:
        horizons = MODELS[model]
        rng = np.random.default_rng(SEED)
        o, h = pairs(hist.pos(train_origins(split, raw.index[0], max(horizons))), horizons)
        pick = np.sort(rng.choice(len(o), min(train_pairs, len(o)), replace=False))
        o, h = o[pick], h[pick]
        f, level = build(hist, ctx, o, h, cutoff, GROUPS)
        # Zielwerte mit dem Wissensstand zu Beginn des Prüfzeitraums
        y = (hist.lookup(o + h - 1, cutoff) / level).reshape(-1)
        ok = np.isfinite(y) & hist.has_level(o).reshape(-1)
        if y[ok].max() > 1000:
            raise ValueError(f"Unplausibles Trainingsziel: {y[ok].max():.0f}-faches Niveau")
        x = to_matrix(f)[ok]

        oe, he = eval_pairs(hist, split, horizons, every)
        fe, level_e = build(hist, ctx, oe, he, cutoff, GROUPS)
        result[model] = FoldData(group_names(hist, ctx, o[:1], h[:1], cutoff), x, y[ok].astype("float32"),
                                 level.reshape(-1)[ok], to_matrix(fe), level_e, oe + he - 1, he)
    return result


def group_names(hist, ctx, o, h, cutoff) -> dict[str, list[str]]:
    base = list(build(hist, ctx, o, h, cutoff, [])[0])
    names = {"basis": base}
    for g in GROUPS:
        names[g] = [n for n in build(hist, ctx, o, h, cutoff, [g])[0] if n not in base]
    return names


def fit_predict(d: FoldData, groups: list[str], seed: int = SEED):
    order = [n for g in ["basis", *GROUPS] for n in d.names[g]]
    use = [n for g in ["basis", *groups] for n in d.names[g]]
    cols = [order.index(n) for n in use]
    data = lgb.Dataset(d.x[:, cols], d.y, feature_name=use,
                       categorical_feature=[c for c in CATEGORICAL if c in use])
    booster = lgb.train({**PARAMS, "seed": seed}, data, ROUNDS)
    pred = booster.predict(d.x_eval[:, cols], num_threads=PARAMS["num_threads"])
    gain = pd.Series(booster.feature_importance("gain"), index=use)
    return np.clip(pred.reshape(d.level.shape) * d.level, 0, None), gain / gain.sum()


def main() -> None:
    raw = load_raw()
    ctx, evaluator = load_context(raw), Evaluator(raw)
    tracking.setup("energieprognose")
    checksums = tracking.data_checksums()

    with ThreadPoolExecutor(len(FOLDS)) as pool:
        data = dict(zip(FOLDS, pool.map(lambda f: prepare(raw, ctx, f), FOLDS)))

        def run(model: str, groups: list[str], label: str, seed: int = SEED):
            def one(fold):
                d = data[fold][model]
                pred, gain = fit_predict(d, groups, seed)
                return evaluator.evaluate(pred, d.t, d.h).assign(fold=fold), gain
            results = list(pool.map(one, FOLDS))
            scores = pd.concat([r[0] for r in results])
            scores = scores[scores["horizont"] == model]
            gain = pd.concat([r[1] for r in results], axis=1).mean(axis=1).sort_values(ascending=False)
            with tracking.mlflow.start_run(run_name=f"features_{model}_{label}", nested=True):
                tracking.log_context({"modell": "lightgbm_standard", "schritt": "4_features", "horizont": model,
                                      "gruppen": ",".join(groups), "ziel": "kwh_durch_niveau_l1",
                                      "runden": ROUNDS, "trainingspaare": TRAIN_PAIRS,
                                      "jeder_n_te_start": EVERY, **PARAMS, "seed": seed}, checksums)
                tracking.log_scores(scores)
                tracking.log_table(gain.rename_axis("feature").reset_index(name="anteil_gain"), "wichtigkeit.csv")
            print(f"{model} {label}: {wape(scores).round(3).tolist()}", flush=True)
            return scores, gain

        steps, kept, final, gains, noise = [], {}, [], {}, {}
        with tracking.mlflow.start_run(run_name="features_auswahl"):
            tracking.log_context({"schritt": "4_features", "regel": f"besser in >= {MIN_FOLDS} Folds"}, checksums)
            for model in MODELS:
                chosen = ["kalender"]
                best, gains[model] = run(model, chosen, "kalender")
                steps.append(step_row(model, "kalender", None, best, True))
                for group in STEP4_GROUPS[1:]:
                    scores, gain = run(model, [*chosen, group], f"plus_{group}")
                    keep = bool((wape(scores) < wape(best)).sum() >= MIN_FOLDS
                                and wape(scores).mean() < wape(best).mean())
                    steps.append(step_row(model, group, best, scores, keep))
                    if keep:
                        chosen, best, gains[model] = [*chosen, group], scores, gain
                kept[model] = chosen
                final.append(best.assign(modell="lightgbm_standard"))
                seeds = [wape(run(model, chosen, f"seed{s}", s)[0]) for s in (1, 2)]
                noise[model] = pd.concat([wape(best), *seeds], axis=1).std(axis=1).mean()
                final.append(baseline_scores(raw, evaluator, data, model))
            tracking.mlflow.log_params({f"gruppen_{m}": ",".join(g) for m, g in kept.items()})
            steps, final = pd.DataFrame(steps), pd.concat(final)
            tracking.log_table(steps, "auswahl.csv")
            report = build_report(steps, kept, final, gains, noise)
            (REPORTS / "features.md").write_text(report, encoding="utf-8")
            tracking.mlflow.log_artifact(str(REPORTS / "features.md"))
    steps.to_csv(REPORTS / "features_auswahl.csv", index=False, float_format="%.4f")
    print("geschrieben: reports/features.md")


def wape(scores: pd.DataFrame) -> pd.Series:
    s = scores[(scores["variante"] == "ohne_messfehler") & (scores["standort"] == "gesamt")]
    return s.set_index("fold")["wape"]


def step_row(model, group, before, after, keep) -> dict:
    row = {"modell": model, "gruppe": group, **{f: wape(after)[f] for f in FOLDS}, "mittel": wape(after).mean()}
    if before is not None:
        row |= {"aenderung": wape(after).mean() - wape(before).mean(),
                "folds_besser": int((wape(after) < wape(before)).sum())}
    return row | {"behalten": "ja" if keep else "nein"}


def baseline_scores(raw, evaluator, data, model) -> pd.DataFrame:
    """Baselines auf genau denselben Starts und Stunden."""
    rows = []
    for fold in FOLDS:
        split, d = get_split(fold), data[fold][model]
        hist = fold_history(raw, split)
        for name in ["wert_vor_168h", "mittel_4_wochen"]:
            s = evaluator.evaluate(BASELINES[name](hist, d.t, d.t - d.h + 1, d.h), d.t, d.h)
            rows.append(s[s["horizont"] == model].assign(fold=fold, modell=name))
    return pd.concat(rows)


def build_report(steps, kept, final, gains, noise) -> str:
    parts = ["# Feature-Gruppen auf den Zeit-Folds", "",
             f"Erzeugt mit `python src/run_features.py`. WAPE in Prozent ohne Messfehler, jeder {EVERY}. "
             "Prognosestart. Die Gruppen kommen nacheinander dazu. Verworfene Gruppen fehlen in den "
             f"folgenden Zeilen. Regel: besser in mindestens {MIN_FOLDS} von {len(FOLDS)} Folds und im Mittel.", ""]
    for model in MODELS:
        s = steps[steps["modell"] == model].drop(columns="modell").set_index("gruppe")
        s["folds_besser"] = s["folds_besser"].map(lambda v: "" if pd.isna(v) else str(int(v)))
        parts += [f"## Modell {model}", "", table(s), "", f"Behalten: {', '.join(kept[model])}. "
                  f"Streuung allein durch den Zufallsstart: {noise[model]:.3f} Prozentpunkte.", "",
                  "Wichtigste Features (Anteil am Gain): "
                  + ", ".join(f"{n} {v:.0%}" for n, v in gains[model].head(8).items()), ""]
    f = final[final["standort"] == "gesamt"]
    summary = f.groupby(["variante", "horizont", "modell"])[["wape", "median_wape", "rmsle"]].mean()
    for variant in ["ohne_messfehler", "alle_werte"]:
        parts += [f"## Vergleich mit den Baselines, {variant}", "", table(summary.loc[variant].reset_index("horizont")), ""]
    main_ = final[final["variante"] == "ohne_messfehler"]
    parts += ["## WAPE je Standort (ohne Messfehler)", "",
              table(main_.groupby(["horizont", "modell", "standort"])["wape"].mean().unstack()[["gesamt", *SITES]]
                    .reset_index("horizont")), "",
              "## WAPE je Fold (ohne Messfehler, gesamt)", "",
              table(main_[main_["standort"] == "gesamt"].pivot(index=["horizont", "modell"], columns="fold", values="wape")
                    .reset_index("horizont")), ""]
    return "\n".join(parts)


if __name__ == "__main__":
    main()
