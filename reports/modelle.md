# Zielgrößen und Modelle auf den Zeit-Folds

Erzeugt mit `python src/run_models.py`. WAPE in Prozent ohne Messfehler, jeder 3. Prognosestart. Baumzahl je Zeile aus [100, 200, 400] nach der mittleren WAPE.

## tag1

| modell | ziel | runden | fold1 | fold2 | fold3 | fold4 | wape | median_wape | rmsle | wape alle_werte | rmsle alle_werte |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm | niveau_l1 | 400 | 5.64 | 5.19 | 4.76 | 4.74 | 5.08 | 6.19 | 0.19 | 5.45 | 0.33 |
| lightgbm | niveau_l1_gewichtet | 400 | 5.67 | 5.23 | 4.75 | 4.86 | 5.13 | 6.29 | 0.19 | 5.53 | 0.33 |
| lightgbm | log1p_niveau_l2 | 100 | 5.98 | 5.48 | 5.02 | 5.49 | 5.49 | 6.57 | 0.19 | 5.78 | 0.31 |
| lightgbm | log1p_l2 | 400 | 7.28 | 6.61 | 6.09 | 7.21 | 6.80 | 7.43 | 0.20 | 7.11 | 0.31 |
| xgboost | niveau_l1 | 400 | 5.64 | 5.21 | 4.78 | 4.72 | 5.09 | 6.18 | 0.19 | 5.44 | 0.32 |

Gewählt: **lightgbm, niveau_l1, 400 Runden**

## tag2_7

| modell | ziel | runden | fold1 | fold2 | fold3 | fold4 | wape | median_wape | rmsle | wape alle_werte | rmsle alle_werte |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm | niveau_l1 | 400 | 9.06 | 6.83 | 6.86 | 6.11 | 7.22 | 8.65 | 0.23 | 7.66 | 0.36 |
| lightgbm | niveau_l1_gewichtet | 400 | 9.08 | 6.84 | 6.85 | 6.14 | 7.23 | 8.73 | 0.23 | 7.72 | 0.37 |
| lightgbm | log1p_niveau_l2 | 100 | 9.36 | 7.38 | 7.23 | 7.11 | 7.77 | 9.17 | 0.23 | 8.55 | 0.39 |
| lightgbm | log1p_l2 | 200 | 10.61 | 8.58 | 8.48 | 8.90 | 9.14 | 9.71 | 0.24 | 9.80 | 0.39 |
| xgboost | niveau_l1 | 400 | 9.07 | 6.83 | 6.87 | 6.13 | 7.22 | 8.66 | 0.23 | 7.68 | 0.36 |

Gewählt: **lightgbm, niveau_l1, 400 Runden**

## XGBoost gegen LightGBM

Negativ heißt: XGBoost ist besser. Gewechselt wird nur, wenn es in mindestens 3 Folds besser ist und der mittlere Abstand größer ist als die Streuung des Abstands.

| horizont | aenderung | streuung | folds_besser | klar_besser |
| --- | --- | --- | --- | --- |
| tag1 | 0.00 | 0.02 | 2 | nein |
| tag2_7 | 0.01 | 0.01 | 1 | nein |

# Gewählte Modelle auf allen Prognosestarts

## ohne_messfehler

| modell | horizont | wape | median_wape | rmsle |
| --- | --- | --- | --- | --- |
| mittel_4_wochen | alle | 8.42 | 10.09 | 0.25 |
| modell | alle | 6.91 | 8.37 | 0.23 |
| wert_vor_168h | alle | 8.58 | 10.28 | 0.29 |
| mittel_4_wochen | tag1 | 8.22 | 9.85 | 0.25 |
| modell | tag1 | 5.13 | 6.31 | 0.19 |
| wert_vor_168h | tag1 | 8.49 | 10.25 | 0.28 |
| mittel_4_wochen | tag2_7 | 8.46 | 10.13 | 0.25 |
| modell | tag2_7 | 7.21 | 8.73 | 0.23 |
| wert_vor_168h | tag2_7 | 8.60 | 10.29 | 0.29 |

## alle_werte

| modell | horizont | wape | median_wape | rmsle |
| --- | --- | --- | --- | --- |
| mittel_4_wochen | alle | 8.84 | 10.14 | 0.37 |
| modell | alle | 7.35 | 8.41 | 0.36 |
| wert_vor_168h | alle | 8.98 | 10.30 | 0.39 |
| mittel_4_wochen | tag1 | 8.62 | 9.88 | 0.37 |
| modell | tag1 | 5.53 | 6.32 | 0.33 |
| wert_vor_168h | tag1 | 8.86 | 10.25 | 0.39 |
| mittel_4_wochen | tag2_7 | 8.88 | 10.17 | 0.37 |
| modell | tag2_7 | 7.65 | 8.77 | 0.36 |
| wert_vor_168h | tag2_7 | 9.00 | 10.30 | 0.39 |

## WAPE je Standort (ohne Messfehler)

| modell | horizont | gesamt | Fox | Panther | Bull |
| --- | --- | --- | --- | --- | --- |
| mittel_4_wochen | alle | 8.42 | 8.67 | 9.75 | 7.53 |
| modell | alle | 6.91 | 6.96 | 8.20 | 6.23 |
| wert_vor_168h | alle | 8.58 | 8.43 | 10.35 | 7.84 |
| mittel_4_wochen | tag1 | 8.22 | 8.50 | 9.63 | 7.26 |
| modell | tag1 | 5.13 | 5.20 | 6.10 | 4.58 |
| wert_vor_168h | tag1 | 8.49 | 8.40 | 10.34 | 7.64 |
| mittel_4_wochen | tag2_7 | 8.46 | 8.70 | 9.77 | 7.58 |
| modell | tag2_7 | 7.21 | 7.25 | 8.55 | 6.50 |
| wert_vor_168h | tag2_7 | 8.60 | 8.43 | 10.35 | 7.87 |

## WAPE je Fold (ohne Messfehler, gesamt)

| modell | horizont | fold1 | fold2 | fold3 | fold4 |
| --- | --- | --- | --- | --- | --- |
| mittel_4_wochen | alle | 10.40 | 7.46 | 8.45 | 7.39 |
| modell | alle | 8.57 | 6.59 | 6.61 | 5.89 |
| wert_vor_168h | alle | 10.53 | 8.34 | 8.16 | 7.30 |
| mittel_4_wochen | tag1 | 9.66 | 7.50 | 8.38 | 7.35 |
| modell | tag1 | 5.95 | 5.07 | 4.87 | 4.64 |
| wert_vor_168h | tag1 | 10.07 | 8.44 | 8.11 | 7.34 |
| mittel_4_wochen | tag2_7 | 10.53 | 7.45 | 8.46 | 7.39 |
| modell | tag2_7 | 9.01 | 6.85 | 6.90 | 6.09 |
| wert_vor_168h | tag2_7 | 10.61 | 8.33 | 8.16 | 7.29 |

![Fehler je Prognosetag](modelle_horizont.png)
