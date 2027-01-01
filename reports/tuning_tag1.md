# Tuning tag1

WAPE in Prozent ohne Messfehler, jeder 3. Prognosestart. Skript: `python src/run_tuning.py tag1`.
Die Suche wurde vorzeitig beendet, weil der Gewinn klein war. Die geplante Prüfung der besten drei
Einstellungen auf den vollständigen Folds entfällt. Stattdessen entscheidet die Validierung.

## Feiertags-Features (400 Bäume, vollständige Folds)

| lauf | fold1 | fold2 | fold3 | fold4 | mittel |
| --- | --- | --- | --- | --- | --- |
| schritt5 | 5.64 | 5.19 | 4.76 | 4.74 | 5.08 |
| plus_freie_tage | 5.82 | 5.16 | 4.73 | 4.68 | 5.10 |

Nur freie Tage:

| lauf | fold1 | fold3 | fold4 |
| --- | --- | --- | --- |
| schritt5 | 6.62 |  | 9.12 |
| plus_freie_tage | 8.27 |  | 7.10 |

Behalten: nein (Regel: besser in mindestens 3 Folds und im Mittel).

## Optuna auf einer Stichprobe

25 vollständige Versuche. Standardwerte 5.220, bester 5.086, Median 5.120, schlechtester 5.339.

| versuch | wape | runden |
| --- | --- | --- |
| optuna_tag1_21 | 5.09 | 793 |
| optuna_tag1_29 | 5.09 | 799 |
| optuna_tag1_22 | 5.09 | 800 |
| optuna_tag1_24 | 5.09 | 787 |
| optuna_tag1_16 | 5.09 | 799 |

## Beste Einstellung

```json
{
  "horizont": "tag1",
  "gruppen": [
    "kalender",
    "lags",
    "niveau",
    "profil",
    "gebaeudedaten"
  ],
  "ziel": "niveau_l1",
  "parameter": {
    "learning_rate": 0.03134257506736044,
    "num_leaves": 230,
    "min_data_in_leaf": 36,
    "feature_fraction": 0.5977173342603321,
    "bagging_fraction": 0.7254041545004999,
    "lambda_l1": 0.8538113680608137,
    "lambda_l2": 0.021061414447786
  },
  "runden": 793,
  "trainingspaare": 1500
}
```
