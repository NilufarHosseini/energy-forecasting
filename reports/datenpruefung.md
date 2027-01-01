# Datenprüfung Strom: Fox, Panther, Bull

Erzeugt mit `python src/check_data.py`. Es wurde nichts bereinigt, nur gezählt.

## Zeitraum

- Beginn 2016-01-01 00:00:00, Ende 2017-12-31 23:00:00, 17544 Zeilen (erwartet 17544)
- Fehlende Stunden: 0, doppelte Stunden: 0

## Gebäude

| site_id | Gebäude in metadata | davon mit Stromzähler | Spalten in electricity |
| --- | --- | --- | --- |
| Fox | 137 | 137 | 137 |
| Panther | 136 | 105 | 105 |
| Bull | 124 | 123 | 123 |

Abweichungen zwischen metadata (Stromzähler = Yes) und electricity: keine

## Anteil aller Stundenwerte in Prozent

| site_id | fehlend % | null % | negativ % | ausreisser % | eingefroren % | nullserie % |
| --- | --- | --- | --- | --- | --- | --- |
| Fox | 0.84 | 0.87 | 0.00 | 0.00 | 0.99 | 0.52 |
| Panther | 0.91 | 18.90 | 0.00 | 0.00 | 0.00 | 18.26 |
| Bull | 0.21 | 3.34 | 0.00 | 0.01 | 0.01 | 1.54 |

## Zahl der betroffenen Gebäude

| site_id | fehlend | null | negativ | ausreisser | eingefroren | nullserie |
| --- | --- | --- | --- | --- | --- | --- |
| Fox | 136 | 133 | 0 | 0 | 13 | 22 |
| Panther | 105 | 105 | 0 | 0 | 1 | 105 |
| Bull | 123 | 123 | 0 | 19 | 2 | 90 |

## Negative Werte und Ausreißer je Zeitabschnitt (Anzahl Stunden)

| site_id | negativ train | negativ val | negativ test | ausreisser train | ausreisser val | ausreisser test |
| --- | --- | --- | --- | --- | --- | --- |
| Fox | 0 | 0 | 0 | 0 | 0 | 0 |
| Panther | 0 | 0 | 0 | 0 | 0 | 0 |
| Bull | 0 | 0 | 0 | 132 | 2 | 54 |

## Nullen je Monat (Prozent der vorhandenen Werte)

| Monat | Fox | Panther | Bull |
| --- | --- | --- | --- |
| 2016-01 | 0.02 | 98.42 | 9.29 |
| 2016-02 | 0.39 | 98.46 | 6.84 |
| 2016-03 | 1.02 | 99.48 | 2.79 |
| 2016-04 | 1.17 | 99.53 | 1.66 |
| 2016-05 | 1.09 | 63.91 | 2.81 |
| 2016-06 | 1.50 | 1.28 | 2.36 |
| 2016-07 | 0.40 | 0.17 | 12.79 |
| 2016-08 | 0.51 | 0.08 | 1.95 |
| 2016-09 | 1.12 | 0.04 | 1.18 |
| 2016-10 | 1.66 | 0.07 | 7.63 |
| 2016-11 | 1.44 | 0.18 | 0.08 |
| 2016-12 | 1.04 | 0.19 | 0.80 |
| 2017-01 | 1.48 | 0.10 | 1.35 |
| 2017-02 | 0.46 | 0.10 | 0.83 |
| 2017-03 | 0.57 | 0.11 | 0.83 |
| 2017-04 | 0.76 | 0.50 | 1.20 |
| 2017-05 | 0.72 | 0.43 | 1.20 |
| 2017-06 | 1.00 | 0.00 | 2.06 |
| 2017-07 | 1.22 | 0.02 | 3.42 |
| 2017-08 | 0.98 | 0.02 | 1.77 |
| 2017-09 | 0.39 | 0.02 | 1.88 |
| 2017-10 | 0.41 | 0.06 | 2.03 |
| 2017-11 | 0.44 | 0.06 | 10.35 |
| 2017-12 | 1.15 | 0.91 | 3.04 |

## Gebäude mit den meisten Ausreißern

| building_id | ausreisser_n | median_train | grenze_train | max_train |
| --- | --- | --- | --- | --- |
| Bull_education_Dottie | 24 | 1388.00 | 16590.00 | 164693.00 |
| Bull_education_Jeffery | 16 | 537.00 | 6020.00 | 30268.00 |
| Bull_education_Bernice | 16 | 309.00 | 3685.60 | 7900.44 |
| Bull_assembly_Maren | 16 | 310.00 | 4250.00 | 10295.00 |
| Bull_assembly_Lance | 15 | 447.00 | 5420.00 | 10725.00 |
| Bull_office_Ella | 14 | 72.00 | 970.00 | 1842.00 |
| Bull_office_Sally | 13 | 91.00 | 1530.00 | 3958.00 |
| Bull_education_Annette | 13 | 93.00 | 2120.00 | 8032.00 |
| Bull_lodging_Danielle | 11 | 28.00 | 410.00 | 785.00 |
| Bull_education_Delia | 10 | 803.00 | 9820.00 | 41552.00 |

## Gebäude mit den meisten fehlenden Werten

| building_id | fehlend_n | laengste_luecke_h |
| --- | --- | --- |
| Fox_education_Maureen | 8784 | 8784 |
| Fox_education_Vernon | 8761 | 8760 |
| Panther_office_Otto | 7110 | 4031 |
| Panther_education_Quintin | 4985 | 2612 |
| Panther_other_Tyrone | 1425 | 1412 |
| Fox_assembly_Jerrod | 892 | 7 |
| Panther_office_Brent | 492 | 278 |
| Bull_assembly_Daryl | 489 | 20 |
| Panther_education_Genevieve | 387 | 376 |
| Panther_assembly_David | 367 | 355 |

## Gebäude mit den meisten eingefrorenen Stunden (ohne Nullen)

| building_id | eingefroren_n | median_train |
| --- | --- | --- |
| Fox_public_Belle | 8883 | 85.44 |
| Fox_education_Maris | 6929 | 19.29 |
| Fox_lodging_Warren | 2961 | 36.13 |
| Fox_education_Claire | 1074 | 66.43 |
| Fox_office_Bernard | 907 | 135.60 |
| Fox_education_Marlana | 752 | 175.02 |
| Fox_education_Lilly | 671 | 178.28 |
| Fox_education_Melvin | 671 | 56.47 |
| Fox_education_John | 288 | 51.63 |
| Fox_education_Stacia | 249 | 77.02 |

## Gebäude mit verdächtig hoher Grenze

Liegt die Grenze sehr weit über dem Median, können Ausreißer das 99. Perzentil
selbst verzerrt haben. Die Regel übersieht sie dann.

| building_id | grenze_zu_median | median_train | grenze_train | max_train | ausreisser_n |
| --- | --- | --- | --- | --- | --- |
| Fox_warehouse_Lorretta | 154.47 | 9.64 | 1489.11 | 237.12 | 0 |
| Fox_assembly_Jerrod | 147.92 | 1.32 | 195.26 | 54.10 | 0 |
| Fox_utility_Marian | 85.16 | 200.37 | 17062.11 | 2183.59 | 0 |
| Fox_education_Marcelina | 83.55 | 3.10 | 259.02 | 36.00 | 0 |
| Fox_education_Shawanda | 70.39 | 6.63 | 466.69 | 60.89 | 0 |
| Panther_assembly_Pamella | 69.84 | 40.81 | 2850.17 | 350.47 | 0 |
| Bull_assembly_Daryl | 66.62 | 32.00 | 2131.70 | 330.00 | 0 |
| Fox_education_Henrietta | 57.91 | 18.56 | 1074.77 | 124.28 | 0 |
| Fox_education_Virginia | 53.56 | 8.12 | 434.94 | 67.30 | 0 |
| Bull_assembly_Katia | 53.08 | 114.00 | 6051.40 | 1741.00 | 0 |

## Definitionen

- **Ausreißer:** mehr als 10-mal das 99. Perzentil der positiven Werte des Gebäudes,
  berechnet nur auf Training (bis 2017-08-31).
- **eingefroren:** mindestens 24 Stunden derselbe Wert ungleich 0.
- **nullserie:** mindestens 24 Stunden durchgehend 0.
