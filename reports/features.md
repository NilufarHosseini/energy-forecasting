# Feature-Gruppen auf den Zeit-Folds

Erzeugt mit `python src/run_features.py`. WAPE in Prozent ohne Messfehler, jeder 3. Prognosestart. Die Gruppen kommen nacheinander dazu. Verworfene Gruppen fehlen in den folgenden Zeilen. Regel: besser in mindestens 3 von 4 Folds und im Mittel.

## Modell tag1

| gruppe | fold1 | fold2 | fold3 | fold4 | mittel | behalten | aenderung | folds_besser |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kalender | 12.88 | 11.84 | 11.68 | 11.54 | 11.98 | ja |  |  |
| lags | 6.08 | 5.72 | 5.23 | 5.04 | 5.52 | ja | -6.47 | 4 |
| feiertag_lag | 6.35 | 5.75 | 5.20 | 5.06 | 5.59 | nein | 0.07 | 1 |
| niveau | 5.80 | 5.39 | 4.90 | 4.84 | 5.23 | ja | -0.28 | 4 |
| profil | 5.75 | 5.34 | 4.85 | 4.78 | 5.18 | ja | -0.05 | 4 |
| gebaeudedaten | 5.69 | 5.24 | 4.79 | 4.76 | 5.12 | ja | -0.06 | 4 |
| wetter_vergangen | 5.83 | 5.30 | 4.82 | 4.84 | 5.20 | nein | 0.08 | 0 |

Behalten: kalender, lags, niveau, profil, gebaeudedaten. Streuung allein durch den Zufallsstart: 0.011 Prozentpunkte.

Wichtigste Features (Anteil am Gain): lag_letzter_tag 42%, lag_168 18%, gebaeude 12%, lag_mittel 7%, profil 5%, letzter_wert 4%, wochentag 3%, niveau_1_tag 2%

## Modell tag2_7

| gruppe | fold1 | fold2 | fold3 | fold4 | mittel | behalten | aenderung | folds_besser |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kalender | 14.07 | 11.97 | 12.34 | 12.01 | 12.60 | ja |  |  |
| lags | 9.23 | 7.02 | 7.09 | 6.28 | 7.40 | ja | -5.20 | 4 |
| feiertag_lag | 9.17 | 7.05 | 7.05 | 6.28 | 7.39 | ja | -0.02 | 3 |
| niveau | 9.07 | 6.93 | 6.92 | 6.19 | 7.28 | ja | -0.11 | 4 |
| profil | 9.07 | 6.87 | 6.89 | 6.12 | 7.24 | ja | -0.04 | 4 |
| gebaeudedaten | 9.16 | 6.84 | 6.85 | 6.14 | 7.25 | nein | 0.01 | 2 |
| wetter_vergangen | 9.24 | 7.00 | 7.00 | 6.13 | 7.34 | nein | 0.11 | 0 |

Behalten: kalender, lags, feiertag_lag, niveau, profil. Streuung allein durch den Zufallsstart: 0.008 Prozentpunkte.

Wichtigste Features (Anteil am Gain): lag_168 59%, lag_mittel 10%, profil 8%, lag_letzter_tag 4%, lag_336 3%, lag_vorletzter_tag 2%, letzter_wert 2%, niveau_7_tage 1%

## Vergleich mit den Baselines, ohne_messfehler

| modell | horizont | wape | median_wape | rmsle |
| --- | --- | --- | --- | --- |
| lightgbm_standard | tag1 | 5.12 | 6.24 | 0.19 |
| mittel_4_wochen | tag1 | 8.21 | 9.94 | 0.25 |
| wert_vor_168h | tag1 | 8.49 | 10.10 | 0.29 |
| lightgbm_standard | tag2_7 | 7.24 | 8.71 | 0.23 |
| mittel_4_wochen | tag2_7 | 8.45 | 10.13 | 0.25 |
| wert_vor_168h | tag2_7 | 8.58 | 10.21 | 0.29 |

## Vergleich mit den Baselines, alle_werte

| modell | horizont | wape | median_wape | rmsle |
| --- | --- | --- | --- | --- |
| lightgbm_standard | tag1 | 5.49 | 6.25 | 0.33 |
| mittel_4_wochen | tag1 | 8.58 | 9.95 | 0.36 |
| wert_vor_168h | tag1 | 8.83 | 10.09 | 0.38 |
| lightgbm_standard | tag2_7 | 7.66 | 8.74 | 0.36 |
| mittel_4_wochen | tag2_7 | 8.87 | 10.19 | 0.37 |
| wert_vor_168h | tag2_7 | 8.98 | 10.25 | 0.39 |

## WAPE je Standort (ohne Messfehler)

| modell | horizont | gesamt | Fox | Panther | Bull |
| --- | --- | --- | --- | --- | --- |
| lightgbm_standard | tag1 | 5.12 | 5.25 | 6.09 | 4.52 |
| mittel_4_wochen | tag1 | 8.21 | 8.57 | 9.60 | 7.18 |
| wert_vor_168h | tag1 | 8.49 | 8.46 | 10.27 | 7.62 |
| lightgbm_standard | tag2_7 | 7.24 | 7.25 | 8.58 | 6.55 |
| mittel_4_wochen | tag2_7 | 8.45 | 8.66 | 9.77 | 7.58 |
| wert_vor_168h | tag2_7 | 8.58 | 8.40 | 10.34 | 7.85 |

## WAPE je Fold (ohne Messfehler, gesamt)

| modell | horizont | fold1 | fold2 | fold3 | fold4 |
| --- | --- | --- | --- | --- | --- |
| lightgbm_standard | tag1 | 5.69 | 5.24 | 4.79 | 4.76 |
| mittel_4_wochen | tag1 | 9.48 | 7.64 | 8.19 | 7.53 |
| wert_vor_168h | tag1 | 10.13 | 8.54 | 7.74 | 7.55 |
| lightgbm_standard | tag2_7 | 9.07 | 6.87 | 6.89 | 6.12 |
| mittel_4_wochen | tag2_7 | 10.59 | 7.42 | 8.40 | 7.38 |
| wert_vor_168h | tag2_7 | 10.59 | 8.29 | 8.13 | 7.28 |
