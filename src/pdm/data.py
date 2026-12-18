"""Téléchargement, chargement et labellisation des données NASA C-MAPSS."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .config import ALL_COLS, DATA_RAW, DATASET, RUL_CAP

# Sources officielles (NASA Prognostics Center of Excellence)
SOURCES = [
    "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
    "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip",
]
FILES = [f"train_{DATASET}.txt", f"test_{DATASET}.txt", f"RUL_{DATASET}.txt"]


def _extract_wanted(zf: zipfile.ZipFile, dest: Path) -> bool:
    """Extrait les fichiers voulus, y compris depuis un zip imbriqué."""
    found = False
    for name in zf.namelist():
        base = Path(name).name
        if base in FILES:
            (dest / base).write_bytes(zf.read(name))
            found = True
        elif name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(zf.read(name))) as inner:
                found = _extract_wanted(inner, dest) or found
    return found


def download(dest: Path = DATA_RAW) -> None:
    """Télécharge le jeu de données si absent."""
    dest.mkdir(parents=True, exist_ok=True)
    if all((dest / f).exists() for f in FILES):
        print("Données déjà présentes.")
        return
    for url in SOURCES:
        try:
            print(f"Téléchargement : {url}")
            with urllib.request.urlopen(url, timeout=120) as r:
                payload = r.read()
            with zipfile.ZipFile(io.BytesIO(payload)) as zf:
                if _extract_wanted(zf, dest):
                    print(f"OK -> {dest}")
                    return
        except Exception as exc:  # noqa: BLE001
            print(f"  échec ({exc})")
    raise RuntimeError(
        "Téléchargement impossible. Récupérez CMAPSSData.zip depuis "
        "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data "
        f"et placez {', '.join(FILES)} dans {dest}"
    )


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(ALL_COLS)]
    df.columns = ALL_COLS
    return df


def load(raw_dir: Path = DATA_RAW) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retourne (train, test) avec la colonne cible `rul` (plafonnée)."""
    train = _read(raw_dir / f"train_{DATASET}.txt")
    test = _read(raw_dir / f"test_{DATASET}.txt")
    rul_end = pd.read_csv(raw_dir / f"RUL_{DATASET}.txt", header=None).iloc[:, 0]

    # Train : les moteurs tournent jusqu'à la panne -> RUL = dernier cycle - cycle
    max_cycle = train.groupby("unit")["cycle"].transform("max")
    train["rul_true"] = max_cycle - train["cycle"]

    # Test : séries tronquées ; RUL_FD001 donne la RUL au dernier cycle observé
    last = test.groupby("unit")["cycle"].transform("max")
    rul_map = dict(zip(sorted(test["unit"].unique()), rul_end))
    test["rul_true"] = test["unit"].map(rul_map) + (last - test["cycle"])

    for df in (train, test):
        df["rul"] = df["rul_true"].clip(upper=RUL_CAP)
    return train, test
