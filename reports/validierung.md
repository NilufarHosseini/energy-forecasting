# Validierung: September und Oktober 2017

Erzeugt mit `python src/run_final.py val`. Alle Prognosestarts. Trainiert bis 2017-08-31. Je Modell gewinnt der Finalist mit der kleineren WAPE ohne Messfehler.

## ohne_messfehler

| horizont | lauf | wape | median_wape | rmsle |
| --- | --- | --- | --- | --- |
| tag1 | standard | 5.06 | 5.89 | 0.22 |
| tag1 | getunt | 4.93 | 5.76 | 0.21 |
| tag1 | wert_vor_168h | 7.88 | 8.31 | 0.33 |
| tag1 | mittel_4_wochen | 7.86 | 8.14 | 0.27 |
| tag2_7 | standard | 6.51 | 7.06 | 0.26 |
| tag2_7 | getunt | 6.45 | 6.98 | 0.26 |
| tag2_7 | wert_vor_168h | 7.86 | 8.27 | 0.33 |
| tag2_7 | mittel_4_wochen | 7.77 | 8.36 | 0.27 |

## alle_werte

| horizont | lauf | wape | median_wape | rmsle |
| --- | --- | --- | --- | --- |
| tag1 | standard | 5.92 | 5.93 | 0.37 |
| tag1 | getunt | 5.78 | 5.85 | 0.37 |
| tag1 | wert_vor_168h | 8.73 | 8.40 | 0.43 |
| tag1 | mittel_4_wochen | 8.77 | 8.36 | 0.41 |
| tag2_7 | standard | 7.21 | 7.14 | 0.39 |
| tag2_7 | getunt | 7.16 | 7.09 | 0.39 |
| tag2_7 | wert_vor_168h | 8.51 | 8.34 | 0.42 |
| tag2_7 | mittel_4_wochen | 8.47 | 8.37 | 0.39 |

Gewählt: tag1 getunt, tag2_7 getunt
