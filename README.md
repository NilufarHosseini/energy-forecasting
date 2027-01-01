# Energieprognose für Gebäude

Stündliche Stromprognose für 1 bis 7 Tage an drei Standorten (Fox, Panther, Bull).

## Start

Umgebung anlegen und aktivieren:

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate

Pakete und Daten laden (ca. 194 MB):

    pip install -r requirements.txt
    python src/download_data.py

Auswertungen und Tests:

    python src/clean_data.py         # Bereinigung
    python src/run_baselines.py      # Baselines
    python src/run_features.py       # Feature-Gruppen, einige Minuten
    python src/run_models.py         # Modellvergleich, knapp 30 Minuten
    python src/run_tuning.py tag1    # Tuning, auch für tag2_7, dauert über eine Stunde
    python src/run_final.py val      # Finalisten auf der Validierung
    python src/plot_forecasts.py     # Diagramme Prognose gegen Messung
    python -m pytest

Ergebnisse in MLflow ansehen (dann http://127.0.0.1:5000 öffnen):

    python -m mlflow ui --backend-store-uri sqlite:///mlflow.db

## Fahrplan

Details und Regeln stehen in [PLAN.md](PLAN.md).

- [x] 1. Daten laden und prüfen
- [x] 2. Explorative Analyse
- [x] 3. Bereinigung
- [x] 4. Baseline (Wert vor 168 Stunden)
- [x] 5. Feature Engineering
- [x] 6. LightGBM trainieren und tunen
- [ ] 7. Fehleranalyse und Vergleich mit den Gewinnerlösungen

## Datenquelle

Building Data Genome Project 2, Miller et al. (2020), Scientific Data 7, 368,
https://doi.org/10.1038/s41597-020-00712-x. Daten:
https://github.com/buds-lab/building-data-genome-project-2 (CC BY-SA 4.0).
Die Daten sind nicht Teil dieses Repos.
