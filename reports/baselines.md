# Baselines auf den Zeit-Folds

Erzeugt mit `python src/run_baselines.py`. WAPE in Prozent, kleiner ist besser. Mittel über vier Folds. Entscheidend ist `ohne_messfehler`.

## Gesamt, ohne_messfehler

| modell | alle median_wape | alle rmsle | alle wape | tag1 median_wape | tag1 rmsle | tag1 wape | tag2_7 median_wape | tag2_7 rmsle | tag2_7 wape |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mittel_4_wochen | 10.09 | 0.25 | 8.42 | 9.85 | 0.25 | 8.22 | 10.13 | 0.25 | 8.46 |
| wert_vor_168h | 10.28 | 0.29 | 8.58 | 10.25 | 0.28 | 8.49 | 10.29 | 0.29 | 8.60 |
| wert_vor_168h_roh | 10.30 | 0.30 | 8.65 | 10.28 | 0.30 | 8.55 | 10.30 | 0.31 | 8.66 |

## Gesamt, alle_werte

| modell | alle median_wape | alle rmsle | alle wape | tag1 median_wape | tag1 rmsle | tag1 wape | tag2_7 median_wape | tag2_7 rmsle | tag2_7 wape |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mittel_4_wochen | 10.14 | 0.37 | 8.84 | 9.88 | 0.37 | 8.62 | 10.17 | 0.37 | 8.88 |
| wert_vor_168h | 10.30 | 0.39 | 8.98 | 10.25 | 0.39 | 8.86 | 10.30 | 0.39 | 9.00 |
| wert_vor_168h_roh | 10.30 | 0.32 | 8.73 | 10.23 | 0.32 | 8.62 | 10.30 | 0.33 | 8.75 |

## WAPE je Fold (ohne Messfehler, alle Horizonte)

| modell | fold1 | fold2 | fold3 | fold4 |
| --- | --- | --- | --- | --- |
| mittel_4_wochen | 10.40 | 7.46 | 8.45 | 7.39 |
| wert_vor_168h | 10.53 | 8.34 | 8.16 | 7.30 |
| wert_vor_168h_roh | 10.59 | 8.36 | 8.17 | 7.47 |

## WAPE je Standort (ohne Messfehler, alle Horizonte)

| modell | gesamt | Fox | Panther | Bull |
| --- | --- | --- | --- | --- |
| mittel_4_wochen | 8.42 | 8.67 | 9.75 | 7.53 |
| wert_vor_168h | 8.58 | 8.43 | 10.35 | 7.84 |
| wert_vor_168h_roh | 8.65 | 8.48 | 10.35 | 7.95 |

## Ausgeschlossene Stundenwerte je Grund

| fold | vor_start | standortausfall | tagessumme | nachmeldung | ausreisser | eingefroren | nullserie |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fold1 | 0 | 0 | 0 | 0 | 4 | 3751 | 1693 |
| fold2 | 0 | 118 | 0 | 0 | 0 | 60 | 1955 |
| fold3 | 0 | 0 | 0 | 0 | 1 | 1151 | 3686 |
| fold4 | 0 | 123 | 0 | 45 | 3 | 1841 | 5930 |
