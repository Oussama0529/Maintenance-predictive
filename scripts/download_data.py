"""Télécharge les données NASA C-MAPSS dans data/raw/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pdm.data import download  # noqa: E402

if __name__ == "__main__":
    download()
