# Bereinigung der Stromdaten

Erzeugt mit `python src/clean_data.py`. Regeln und Bewertungsvorgaben: siehe PLAN.md.
Markierte Werte sind in den bereinigten Daten fehlend. Nichts wurde aufgefüllt.

## Anteil markierter Werte je Standort (Prozent der Messwerte)

| site_id | vor_start | standortausfall | tagessumme | nachmeldung | ausreisser | eingefroren | nullserie | gesamt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fox | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.52 | 1.52 |
| Panther | 20.57 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.11 | 20.69 |
| Bull | 0.00 | 1.55 | 0.01 | 0.02 | 0.00 | 0.01 | 1.52 | 3.11 |

## Markierte Stunden je Zeitabschnitt

| Abschnitt | vor_start | standortausfall | tagessumme | nachmeldung | ausreisser | eingefroren | nullserie | gesamt % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train Fox | 0 | 0 | 0 | 0 | 0 | 23172 | 11593 | 1.75 |
| train Panther | 375546 | 0 | 0 | 0 | 0 | 67 | 1344 | 24.82 |
| train Bull | 0 | 23717 | 168 | 304 | 29 | 37 | 27974 | 2.91 |
| val Fox | 0 | 0 | 0 | 0 | 0 | 586 | 68 | 0.33 |
| val Panther | 0 | 0 | 0 | 0 | 0 | 24 | 0 | 0.02 |
| val Bull | 0 | 0 | 0 | 0 | 2 | 0 | 2781 | 1.55 |
| test Fox | 0 | 0 | 0 | 0 | 0 | 0 | 794 | 0.40 |
| test Panther | 0 | 0 | 0 | 0 | 0 | 0 | 635 | 0.42 |
| test Bull | 0 | 9701 | 61 | 147 | 0 | 76 | 1872 | 6.61 |

## Längste Nullserien (können auch echter Leerstand sein)

| building_id | train h | val h | test h | gesamt h |
| --- | --- | --- | --- | --- |
| Bull_office_Mai | 4046 | 1464 | 1385 | 6895 |
| Bull_education_Delia | 5152 | 0 | 0 | 5152 |
| Bull_office_Trevor | 4127 | 0 | 77 | 4204 |
| Bull_education_Annette | 3391 | 0 | 0 | 3391 |
| Fox_education_Elizabeth | 2315 | 0 | 0 | 2315 |
| Fox_education_Shaun | 2280 | 0 | 0 | 2280 |
| Fox_education_Maris | 1962 | 0 | 0 | 1962 |
| Bull_lodging_Anibal | 1584 | 0 | 0 | 1584 |
| Fox_education_Vernon | 1336 | 0 | 0 | 1336 |
| Bull_education_Matilda | 1233 | 0 | 0 | 1233 |

## Gebäude mit weniger als 50 % nutzbaren Stunden in einem Abschnitt

| building_id | train % | val % | test % |
| --- | --- | --- | --- |
| Fox_education_Maris | 39.15 | 100.00 | 100.00 |
| Fox_public_Belle | 39.21 | 100.00 | 100.00 |
| Fox_education_Maureen | 39.90 | 100.00 | 100.00 |
| Panther_office_Otto | 41.04 | 100.00 | 100.00 |
| Fox_education_Vernon | 50.95 | 0.00 | 0.00 |
| Bull_office_Mai | 70.87 | 0.00 | 0.00 |
| Bull_education_Bernice | 98.34 | 44.13 | 94.06 |
