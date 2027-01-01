# Tuning tag2_7

WAPE in Prozent ohne Messfehler, jeder 3. Prognosestart. Skript: `python src/run_tuning.py tag2_7`.
Die Suche wurde vorzeitig beendet, weil der Gewinn klein war. Die geplante Prüfung der besten drei
Einstellungen auf den vollständigen Folds entfällt. Stattdessen entscheidet die Validierung.

## Feiertags-Features (400 Bäume, vollständige Folds)

| lauf | fold1 | fold2 | fold3 | fold4 | mittel |
| --- | --- | --- | --- | --- | --- |
| schritt5 | 9.06 | 6.83 | 6.86 | 6.11 | 7.22 |
| plus_freie_tage | 8.63 | 6.81 | 6.84 | 6.12 | 7.10 |

Nur freie Tage:

| lauf | fold1 | fold3 | fold4 |
| --- | --- | --- | --- |
| schritt5 | 14.71 | 10.08 | 12.33 |
| plus_freie_tage | 11.54 | 9.72 | 9.70 |

Behalten: ja (Regel: besser in mindestens 3 Folds und im Mittel).

## Optuna auf einer Stichprobe

26 vollständige Versuche. Standardwerte 7.148, bester 7.075, Median 7.101, schlechtester 7.192.

| versuch | wape | runden |
| --- | --- | --- |
| optuna_tag2_7_29 | 7.07 | 785 |
| optuna_tag2_7_27 | 7.08 | 800 |
| optuna_tag2_7_24 | 7.08 | 798 |
| optuna_tag2_7_17 | 7.08 | 757 |
| optuna_tag2_7_28 | 7.08 | 782 |

## Beste Einstellung

```json
{
  "horizont": "tag2_7",
  "gruppen": [
    "kalender",
    "lags",
    "feiertag_lag",
    "niveau",
    "profil",
    "freie_tage"
  ],
  "ziel": "niveau_l1",
  "parameter": {
    "learning_rate": 0.028100231254820293,
    "num_leaves": 209,
    "min_data_in_leaf": 42,
    "feature_fraction": 0.5892898283898929,
    "bagging_fraction": 0.6230894749309462,
    "lambda_l1": 0.03770826900078186,
    "lambda_l2": 12.08626569271424
  },
  "runden": 785,
  "trainingspaare": 1500
}
```
