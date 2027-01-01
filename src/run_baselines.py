"""Schritt 3: Baselines auf den Zeit-Folds bewerten und in MLflow ablegen.

Aufruf im Projektordner: python src/run_baselines.py
"""
import pandas as pd

import tracking
from baselines import BASELINES
from check_data import REPORTS, SITES, table
from experiment import eval_pairs, fold_history, load_raw, predictions_frame
from metrics import Evaluator
from splits import FOLDS, get_split


def main() -> None:
    raw = load_raw()
    evaluator = Evaluator(raw)
    scores, preds, excluded = {b: [] for b in BASELINES}, {b: [] for b in BASELINES}, {}
    for fold in FOLDS:
        split = get_split(fold)
        hist = fold_history(raw, split)
        o, h = eval_pairs(hist, split)
        t = o + h - 1
        excluded[fold] = evaluator.excluded(t)
        for name, predict in BASELINES.items():
            pred = predict(hist, t, o, h)
            scores[name].append(evaluator.evaluate(pred, t, h).assign(fold=fold))
            preds[name].append(predictions_frame(hist, fold, o, h, pred))

    excluded = pd.DataFrame(excluded).T.rename_axis("fold")
    tracking.setup("energieprognose")
    checksums = tracking.data_checksums()
    for name in BASELINES:
        with tracking.mlflow.start_run(run_name=f"baseline_{name}"):
            tracking.log_context({"modell": name, "schritt": "3_baselines", "folds": ",".join(FOLDS)}, checksums)
            tracking.log_scores(pd.concat(scores[name]))
            tracking.log_table(excluded.reset_index(), "ausgeschlossen.csv")
            tracking.log_table(pd.concat(preds[name], ignore_index=True), "prognosen.parquet")

    result = pd.concat([pd.concat(s).assign(modell=n) for n, s in scores.items()])
    result.to_csv(REPORTS / "baselines.csv", index=False, float_format="%.4f")
    (REPORTS / "baselines.md").write_text(build_report(result, excluded), encoding="utf-8")
    print("geschrieben: reports/baselines.md")


def build_report(r: pd.DataFrame, excluded: pd.DataFrame) -> str:
    metrics = ["wape", "median_wape", "rmsle"]
    total = r[r["standort"] == "gesamt"]
    parts = ["# Baselines auf den Zeit-Folds", "",
             "Erzeugt mit `python src/run_baselines.py`. WAPE in Prozent, kleiner ist besser. "
             "Mittel über vier Folds. Entscheidend ist `ohne_messfehler`.", ""]
    for variant in ["ohne_messfehler", "alle_werte"]:
        v = total[total["variante"] == variant]
        parts += [f"## Gesamt, {variant}", "",
                  table(v.groupby(["modell", "horizont"])[metrics].mean().unstack("horizont")
                        .swaplevel(axis=1).sort_index(axis=1).pipe(_flat)), ""]
    main_ = r[(r["variante"] == "ohne_messfehler") & (r["horizont"] == "alle")]
    parts += ["## WAPE je Fold (ohne Messfehler, alle Horizonte)", "",
              table(main_[main_["standort"] == "gesamt"].pivot(index="modell", columns="fold", values="wape")), "",
              "## WAPE je Standort (ohne Messfehler, alle Horizonte)", "",
              table(main_.groupby(["modell", "standort"])["wape"].mean().unstack()[["gesamt", *SITES]]), "",
              "## Ausgeschlossene Stundenwerte je Grund", "", table(excluded), ""]
    return "\n".join(parts)


def _flat(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [" ".join(c) for c in df.columns]
    return df


if __name__ == "__main__":
    main()
