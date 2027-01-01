# Energieprognose für Gebäude (BDG2)

## Ziel
Stündlichen Stromverbrauch (kWh) je Gebäude für die nächsten 1 bis 168 Stunden vorhersagen.
Standorte: Fox, Panther, Bull. Nur Strom.

## Plan
- Schritte, Entscheidungen und Bewertungsregeln stehen in `PLAN.md`. Vor jedem Schritt lesen,
  danach den Status dort aktualisieren.

## Zusammenarbeit
- Ich will lernen: erkläre auf Deutsch kurz, was du tust und warum.
- Immer nur einen Schritt. Erst Plan zeigen, auf mein OK warten, dann umsetzen.
- Die Gewinnerlösungen des ASHRAE-Wettbewerbs erst ansehen, wenn ich es sage.

## Daten
- `python src/download_data.py` lädt alles nach `data/raw/`. Rohdaten nie verändern, nie committen.
- `electricity.csv`: Zeile = Stunde (lokale Zeit), Spalte = Gebäude. 2016-01-01 bis 2017-12-31.
- `metadata.csv`: ein Gebäude je Zeile, Schlüssel `building_id`.
- `weather.csv`: Schlüssel `site_id` + `timestamp` (lokale Zeit), es fehlen einzelne Stunden.
- Bekannte Probleme: Panther fast nur Nullen bis Mitte Mai 2016; Bull mit extremen
  Ausreißern (z. B. Bull_education_Dottie); eingefrorene Zähler (gleicher Wert >= 24 h).

## Prognose-Setup
- Prognosestart täglich um 00:00. Bekannt ist alles bis 23:00 des Vortags.
- Train bis 2017-08-31, Validierung 2017-09 bis 2017-10, Test 2017-11 bis 2017-12.
- Der Zielzeitraum jeder Prognose liegt vollständig in seinem Abschnitt.
- Test nur einmal am Ende verwenden.
- Metriken: WAPE (Hauptmetrik), Median-WAPE je Gebäude und RMSLE, getrennt für Tag 1 und
  Tag 2 bis 7 sowie je Standort.
- Immer zwei Varianten berichten: ohne markierte Messfehler (entscheidend) und alle Werte.
- Baselines: gleicher Wert vor 168 Stunden; Mittel derselben Stunde der letzten 4 Wochen.
  Jedes Modell muss beide schlagen.

## Kein Data Leakage
- Features dürfen nur Werte verwenden, die beim Prognosestart bekannt sind.
  Ein Lag relativ zur Zielstunde muss mindestens so groß sein wie der Horizont.
- Kein zufälliger Split, nur nach Zeit.
- Bereinigungsregeln, Encodings und Statistiken nur auf Trainingsdaten festlegen.
- Vergangenes Wetter bis zum Prognosestart ist erlaubt.
- Zukünftiges Wetter ist real unbekannt. Zuerst ohne, danach als separates Experiment
  "perfekte Wettervorhersage" und so benennen.
- Auffällige Messwerte im Testzeitraum markieren und dokumentieren, nicht still löschen.

## Code
- Wiederverwendbarer Code in `src/`, Exploration in `notebooks/`, Ergebnisse in `reports/`.
- Für Lag-Features Tests schreiben, die Leakage prüfen.
