"""MLflow lokal: SQLite-Datenbank und Artefaktordner im Projekt, beides nicht in Git.

Oberfläche: python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import os
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

from check_data import RAW, ROOT  # noqa: E402
from download_data import FILES, sha256  # noqa: E402

METRICS = ["wape", "median_wape", "rmsle"]


def setup(experiment: str, root: Path = ROOT) -> None:
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(root / "mlartifacts" / experiment).as_uri())
    mlflow.set_experiment(experiment)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def data_checksums() -> dict[str, str]:
    return {f"sha256_{Path(f).stem}": sha256(RAW / Path(f).name) for f in FILES}


def log_context(params: dict, checksums: dict[str, str]) -> None:
    mlflow.log_params(params)
    mlflow.set_tags({"git_commit": _git("rev-parse", "HEAD"),
                     "git_uncommitted": str(bool(_git("status", "--porcelain"))), **checksums})


def log_scores(scores: pd.DataFrame) -> None:
    """scores braucht die Spalte fold. Loggt je Fold sowie Mittel und Streuung (cv_*)."""
    keys = ["variante", "horizont", "standort"]
    values = {}
    for row in scores.to_dict("records"):
        for m in METRICS:
            values["/".join([row["fold"], *(row[k] for k in keys), m])] = row[m]
    grouped = scores.groupby(keys)[METRICS]
    for stat in ["mean", "std"]:
        for key, row in grouped.agg(stat).iterrows():
            for m in METRICS:
                values["/".join([f"cv_{stat}", *key, m])] = row[m]
    mlflow.log_metrics({k: float(v) for k, v in values.items() if pd.notna(v)})
    log_table(scores, "metriken.csv")


def log_table(df: pd.DataFrame, name: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        df.to_parquet(path) if path.suffix == ".parquet" else df.to_csv(path, index=False)
        mlflow.log_artifact(str(path))
