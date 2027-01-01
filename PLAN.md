# Projektplan

Jeder Schritt endet mit einer Entscheidung. Erst danach beginnt der nächste.

| # | Schritt | Entscheidung am Ende | Status |
|---|---|---|---|
| 1 | Bereinigung mit Tests | Sind die Markierungen plausibel? | erledigt |
| 2 | MLflow, Metriken, Zeit-Folds | Läuft die Bewertung nachvollziehbar? | erledigt |
| 3 | Zwei Baselines als erste MLflow-Runs | Welchen Wert muss jedes Modell schlagen? | erledigt |
| 4 | Feature Engineering mit Leakage-Tests | Welche Feature-Gruppen helfen? | erledigt |
| 5 | LightGBM mit Standardwerten, zwei Zielgrößen, Vergleich mit XGBoost | Welche Zielgröße und welches Verfahren? | erledigt |
| 6 | Tuning mit Optuna (30 bis 50 Versuche) | Ist der Gewinn größer als die Schwankung zwischen den Folds? | erledigt |
| 7 | Validierung, einmal Test, Registrierung | Wird das Modell `champion`? | erledigt |
| 8 | Prognose und Monitoring | Wann wird neu trainiert? | offen |

## Feste Regeln für die Bewertung

Festgelegt vor jedem Blick auf Testergebnisse. Danach nicht mehr ändern.

- **Hauptvariante „ohne Messfehler“:** Zielstunden, die in Schritt 1 markiert wurden, zählen
  nicht mit. Grund: Eine Null bei einem Ausfall ist kein Verbrauch, den ein Modell treffen soll.
- **Zweite Variante „alle Werte“:** alle vorhandenen Messwerte, auch markierte.
- **Immer beide Varianten berichten**, dazu die Zahl der ausgeschlossenen Stunden je Grund.
  Entscheidungen fallen nach der Hauptvariante.
- Fehlende Messwerte zählen in keiner Variante, weil es keinen Vergleichswert gibt.
- Lange Nullserien können echt sein (z. B. Leerstand). Sie gelten als markiert, werden aber
  immer einzeln ausgewiesen.
- Alle Modelle und Baselines werden auf denselben Gebäuden und Stunden verglichen.

**Metriken**

- Hauptmetrik: WAPE über alle Gebäude.
- Zusätzlich: Median-WAPE je Gebäude (WAPE pro Gebäude, davon der Median) und RMSLE.
  Die WAPE wird von großen Gebäuden bestimmt, der Median zeigt das typische Gebäude.
- Gebäude mit Verbrauchssumme 0 haben keine WAPE. Sie fehlen im Median und werden gezählt.
- Immer getrennt nach Tag 1 und Tag 2 bis 7 sowie je Standort.

## Zeitliche Aufteilung

| Fold | Training bis | Geprüft auf |
|---|---|---|
| 1 | 2016-10-31 | Nov bis Dez 2016 (gleiche Jahreszeit wie der Test) |
| 2 | 2017-02-28 | Mär bis Apr 2017 |
| 3 | 2017-04-30 | Mai bis Jun 2017 |
| 4 | 2017-06-30 | Jul bis Aug 2017 |

- Folds: für Features, Zielgröße und Tuning.
- Validierung (Sep bis Okt 2017): Wahl zwischen wenigen Finalisten.
- Test (Nov bis Dez 2017): genau einmal.
- Der Zielzeitraum jeder Trainingsprognose endet vor dem Beginn des Prüfzeitraums.
- Alles Gelernte (Ausreißergrenzen, Profile, Skalierung, Encodings) wird je Fold nur aus
  dessen Trainingszeitraum berechnet.

## Schritt 1: Bereinigung

`python src/clean_data.py` markiert Störungen und setzt sie auf fehlend. Nichts wird aufgefüllt.

| Grund | Regel |
|---|---|
| `vor_start` | Panther vor dem 2016-06-01 |
| `standortausfall` | Wert 0, während über 90 % der Gebäude des Standorts 0 melden |
| `tagessumme` | Wert > 0 um 01:00 mitten in einem Standortausfall |
| `nachmeldung` | erster Wert bis 3 h nach einem Standortausfall, über dem 2-Fachen des 99. Perzentils |
| `ausreisser` | über dem 10-Fachen des 99. Perzentils der positiven Trainingswerte |
| `eingefroren` | mindestens 24 h derselbe Wert ungleich 0 |
| `nullserie` | mindestens 24 h durchgehend 0 |

Bei mehreren Gründen gilt der oberste. Es gibt zwei Sichten:

- **Rückblickend** (`find_reasons`): für Zielwerte und Bewertung, nutzt die ganze Zeitreihe.
- **Zum Prognosestart** (`reasons_asof`): für Features, nutzt nur Werte vor dem Prognosestart.
  Sonst würde ein Feature verraten, dass ein Zähler später eingefroren bleibt.

## Schritt 2: MLflow und Bewertung

- Lokale SQLite-Datenbank, Artefakte lokal, beides nicht in Git. Start über `python -m mlflow`.
- **Parameter:** Modell, Features, Zielgröße, Zeiträume, Git-Commit, Checksummen der Daten.
- **Metriken:** alle oben, je Fold, in beiden Varianten, dazu der Abstand zu den Baselines.
- **Artefakte:** Modell, Feature-Liste, Prognosen, Fehlerdiagramme, Feature-Wichtigkeit, Bericht.

## Schritt 3: Baselines

1. Gleicher Wert vor 168 Stunden.
2. Mittel derselben Stunde am selben Wochentag aus den letzten 4 Wochen (168, 336, 504, 672 h).

Beide nutzen nur bereinigte Werte, die beim Prognosestart bekannt sind. Lücken füllen ältere
Wochen, dann der letzte bekannte Tag, dann das Niveau. Jedes Modell muss beide schlagen.
Als Referenz läuft Baseline 1 zusätzlich mit unbereinigten Werten. Ergebnis: `reports/baselines.md`.

## Schritt 4: Features

Gruppenweise hinzufügen und nur behalten, was in den meisten Folds hilft.

1. **Kalender:** Stunde, Wochentag, Feiertag, Horizont.
2. **Lags:** Werte von vor 7, 14, 21, 28 Tagen und ihr Mittel. Für Tag 1 auch frischere Werte.
3. **Feiertag am Lag-Tag:** Kennzeichen je Lag. Ein Feiertag vor einer Woche ist ein
   schlechtes Vorbild für einen normalen Tag.
4. **Niveau:** Mittel und Trend der letzten Tage vor dem Prognosestart.
5. **Gebäudeprofil:** typischer Verbrauch je Stunde und Wochentag, pro Fold nur aus
   Trainingsdaten. Für Trainingszeilen nur aus Daten vor ihrem Prognosestart, sonst steckt
   der eigene Zielwert im Feature.
6. **Gebäudedaten:** Fläche, Nutzung, Standort.
7. **Vergangenes Wetter:** nur bis 23:00 vor dem Prognosestart, normales Feature.

Zukünftiges Wetter nur im separaten Experiment „perfekte Wettervorhersage“.

**Ergebnis** (`reports/features.md`): Regel war eine kleinere WAPE in mindestens 3 von 4 Folds.

| Gruppe | Tag 1 | Tag 2 bis 7 |
|---|---|---|
| Kalender, Lags, Niveau, Profil | ja | ja |
| Feiertag am Lag-Tag | nein | ja (kleiner Gewinn) |
| Gebäudedaten | ja | nein |
| Vergangenes Wetter | nein | nein |

**Leakage-Schutz:** Messwerte werden nur über `History` gelesen. Zugriffe ab dem Prognosestart
brechen ab. `tests/test_features.py` verändert die Zukunft und prüft, dass kein Feature reagiert.

## Schritt 5: LightGBM

- Ein gemeinsames Modell für alle Gebäude, getrennt für Tag 1 und Tag 2 bis 7.
- Zwei Zielgrößen auf denselben Folds vergleichen:
  - **A:** `log1p(kWh)` mit L2-Fehler, passt zu RMSLE.
  - **B:** kWh geteilt durch das Niveau des Gebäudes mit L1-Fehler, passt eher zu WAPE.
    Das Niveau stammt nur aus Werten vor dem Prognosestart. Trainiert wird nur auf Zeilen mit
    eigener Historie, sonst entstehen riesige Zielwerte.
- **XGBoost als Vergleich:** gleiche Features, Folds und ähnlicher Aufwand. Wechsel nur, wenn es
  in den meisten Folds besser ist und der Abstand größer ist als die Schwankung.

**Ergebnis** (`reports/modelle.md`): LightGBM mit Zielgröße B und 400 Bäumen für beide Modelle.
A ist auf den Folds schlechter, auch relativ zum Niveau. Eine Gewichtung nach Gebäudegröße hilft
nicht. XGBoost ist gleichauf, deshalb kein Wechsel.

## Schritt 6: Tuning

`num_leaves`, `min_data_in_leaf`, `learning_rate`, `feature_fraction`, `lambda_l1`, `lambda_l2`.
Baumzahl über Early Stopping. Jeder Versuch ist ein MLflow-Run.

**Ergebnis** (`reports/tuning_*.md`): Feiertags-Features helfen bei Tag 2 bis 7, bei Tag 1 nicht.
Tuning bringt nur rund 0,1 Punkte. Die Suche wurde nach 25 und 26 vollständigen Versuchen beendet.
Die geplante Prüfung der besten drei auf den vollständigen Folds entfiel, die Validierung entschied.

## Schritt 7: Finale

1. Finalisten auf der Validierung vergleichen, Einstellungen festlegen.
2. Auf Training plus Validierung neu trainieren.
3. Einmal testen, Bericht mit beiden Varianten in MLflow ablegen.
4. Modell registrieren. Alias `champion` nur, wenn es beide Baselines schlägt.

Nach dem Testergebnis wird nichts mehr optimiert.

**Ergebnis** (`reports/validierung.md`, `reports/test.md`): WAPE im Test 7,97 % ohne Messfehler und
11,24 % mit allen Werten. Die bessere Baseline liegt bei 10,33 % und 13,65 %. Beide Modelle sind in
MLflow als `energieprognose_tag1` und `energieprognose_tag2_7` mit Alias `champion` registriert.

## Schritt 8: Prognose und Monitoring

- Das Prognoseskript lädt das Modell über den Alias `champion`.
- Die Daten enden 2017, deshalb wird der Betrieb tageweise nachgespielt.
- Beobachtet werden WAPE gegen Baseline, Anteil der Störungen und veränderte Verteilungen.
- Startregel: neu trainieren, wenn das Modell zwei Wochen in Folge schlechter ist als die Baseline.
