"""Lädt die BDG2-Rohdaten nach data/raw und prüft die Checksummen.

Aufruf im Projektordner: python src/download_data.py
"""
import hashlib
from pathlib import Path

import requests

BASE = ("https://media.githubusercontent.com/media/buds-lab/"
        "building-data-genome-project-2/master/data/")
FILES = {
    "metadata/metadata.csv": "992d0b29f24f96ad4332bc4dbb534b7bdd7dd2689aad093f94e93068ecddca02",
    "weather/weather.csv": "a8189f1c6acdf3b9933a9e6354b8e7c1278cd56a7075929623a17565d44f04bd",
    "meters/raw/electricity.csv": "039d909d8981e2d69eaeb366144e6ab7e84fa5e7e216aee42bddd95384a66418",
}
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for remote, expected in FILES.items():
        target = RAW / Path(remote).name
        if target.exists() and sha256(target) == expected:
            print(f"vorhanden: {target.name}")
            continue
        print(f"lade {target.name} ...")
        part = target.with_name(target.name + ".part")
        with requests.get(BASE + remote, stream=True, timeout=60) as r:
            r.raise_for_status()
            with part.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        if sha256(part) != expected:
            part.unlink()
            raise SystemExit(f"Checksumme falsch: {target.name}. Bitte erneut starten.")
        part.replace(target)
        print(f"fertig: {target.name} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
