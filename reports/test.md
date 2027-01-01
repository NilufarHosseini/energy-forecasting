# Testergebnis: November und Dezember 2017

Einmalig erzeugt mit `python src/run_final.py test`. Trainiert auf allen Daten vor 2017-11-01. Alle Prognosestarts, 168 Stunden. Nach diesem Ergebnis wird nichts mehr optimiert.

## ohne_messfehler

| horizont | lauf | wape | median_wape | rmsle |
| --- | --- | --- | --- | --- |
| tag1 | modell | 5.94 | 7.52 | 0.20 |
| tag2_7 | modell | 8.31 | 10.59 | 0.26 |
| alle | modell | 7.97 | 10.22 | 0.25 |
| tag1 | wert_vor_168h | 10.55 | 13.22 | 0.33 |
| tag2_7 | wert_vor_168h | 11.10 | 14.20 | 0.34 |
| alle | wert_vor_168h | 11.02 | 14.12 | 0.34 |
| tag1 | mittel_4_wochen | 9.60 | 11.80 | 0.28 |
| tag2_7 | mittel_4_wochen | 10.45 | 13.35 | 0.30 |
| alle | mittel_4_wochen | 10.33 | 13.12 | 0.30 |

## alle_werte

| horizont | lauf | wape | median_wape | rmsle |
| --- | --- | --- | --- | --- |
| tag1 | modell | 9.13 | 9.87 | 0.72 |
| tag2_7 | modell | 11.59 | 13.46 | 0.74 |
| alle | modell | 11.24 | 13.02 | 0.74 |
| tag1 | wert_vor_168h | 13.84 | 16.35 | 0.77 |
| tag2_7 | wert_vor_168h | 14.42 | 16.97 | 0.78 |
| alle | wert_vor_168h | 14.34 | 16.88 | 0.77 |
| tag1 | mittel_4_wochen | 12.90 | 15.26 | 0.75 |
| tag2_7 | mittel_4_wochen | 13.78 | 16.39 | 0.76 |
| alle | mittel_4_wochen | 13.65 | 16.33 | 0.76 |

## WAPE je Standort, ohne_messfehler

| horizont | lauf | gesamt | Fox | Panther | Bull |
| --- | --- | --- | --- | --- | --- |
| alle | mittel_4_wochen | 10.33 | 10.08 | 11.03 | 10.19 |
| alle | modell | 7.97 | 7.37 | 9.09 | 7.93 |
| alle | wert_vor_168h | 11.02 | 9.57 | 12.60 | 11.56 |
| tag1 | mittel_4_wochen | 9.60 | 9.56 | 10.30 | 9.25 |
| tag1 | modell | 5.94 | 5.59 | 6.54 | 5.94 |
| tag1 | wert_vor_168h | 10.55 | 9.22 | 12.12 | 10.96 |
| tag2_7 | mittel_4_wochen | 10.45 | 10.17 | 11.15 | 10.35 |
| tag2_7 | modell | 8.31 | 7.67 | 9.52 | 8.27 |
| tag2_7 | wert_vor_168h | 11.10 | 9.63 | 12.68 | 11.66 |

## WAPE je Standort, alle_werte

| horizont | lauf | gesamt | Fox | Panther | Bull |
| --- | --- | --- | --- | --- | --- |
| alle | mittel_4_wochen | 13.65 | 10.22 | 11.07 | 18.24 |
| alle | modell | 11.24 | 7.50 | 9.12 | 15.86 |
| alle | wert_vor_168h | 14.34 | 9.70 | 12.64 | 19.58 |
| tag1 | mittel_4_wochen | 12.90 | 9.65 | 10.34 | 17.31 |
| tag1 | modell | 9.13 | 5.67 | 6.57 | 13.73 |
| tag1 | wert_vor_168h | 13.84 | 9.31 | 12.15 | 18.97 |
| tag2_7 | mittel_4_wochen | 13.78 | 10.31 | 11.19 | 18.39 |
| tag2_7 | modell | 11.59 | 7.81 | 9.55 | 16.22 |
| tag2_7 | wert_vor_168h | 14.42 | 9.77 | 12.72 | 19.68 |

## WAPE nach Tagen (ohne Messfehler)

| tage | modell | wert_vor_168h | mittel_4_wochen |
| --- | --- | --- | --- |
| freie Tage | 11.37 | 16.94 | 18.72 |
| übrige Tage | 7.37 | 9.98 | 8.85 |
| Prognosetag 1 | 5.94 | 10.55 | 9.60 |
| Prognosetag 2 | 7.30 | 10.79 | 9.91 |
| Prognosetag 3 | 7.84 | 10.96 | 10.17 |
| Prognosetag 4 | 8.26 | 11.14 | 10.46 |
| Prognosetag 5 | 8.55 | 11.21 | 10.61 |
| Prognosetag 6 | 8.85 | 11.24 | 10.72 |
| Prognosetag 7 | 9.05 | 11.27 | 10.85 |

## Ausgeschlossene Stundenwerte je Grund

| test | vor_start | standortausfall | tagessumme | nachmeldung | ausreisser | eingefroren | nullserie |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Stundenwerte | 0 | 9701 | 61 | 147 | 0 | 76 | 3301 |

Champion (besser als beide Baselines bei Tag 1, Tag 2 bis 7 und gesamt): ja

![Verlauf](prognose_verlauf_test.png)

![Streuung](prognose_streuung_test.png)
