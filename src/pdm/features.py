"""Feature engineering sur séries temporelles capteurs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ROLLING_WINDOWS, SENSOR_COLS


def informative_sensors(train: pd.DataFrame, min_std: float = 1e-3) -> list[str]:
    """Écarte les capteurs constants (aucune information sur la dégradation)."""
    stds = train[SENSOR_COLS].std()
    return [c for c in SENSOR_COLS if stds[c] > min_std]


def _slope(x: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    t = np.arange(len(x))
    return float(np.polyfit(t, x, 1)[0])


def build_features(df: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    """Ajoute moyennes, écarts-types et pentes glissants par moteur.

    Toutes les fenêtres regardent uniquement le passé (pas de fuite de données) :
    à chaque cycle, on n'utilise que ce qu'un système en production connaîtrait.
    """
    out = df.sort_values(["unit", "cycle"]).copy()
    g = out.groupby("unit")
    new_cols = {}
    for w in ROLLING_WINDOWS:
        roll = g[sensors].rolling(w, min_periods=1)
        mean = roll.mean().reset_index(level=0, drop=True)
        std = roll.std().reset_index(level=0, drop=True).fillna(0.0)
        for s in sensors:
            new_cols[f"{s}_mean{w}"] = mean[s]
            new_cols[f"{s}_std{w}"] = std[s]
    # Pente de régression linéaire glissante, en forme fermée (vectorisée) :
    # pente = cov(t, x) / var(t)
    w = max(ROLLING_WINDOWS)
    t = out["cycle"].astype(float)
    tmp = pd.DataFrame({"t": t, "t2": t * t}, index=out.index)
    for s in sensors:
        tmp[s] = out[s]
        tmp[f"tx_{s}"] = t * out[s]
    r = tmp.groupby(out["unit"]).rolling(w, min_periods=2).mean().reset_index(level=0, drop=True)
    var_t = (r["t2"] - r["t"] ** 2).replace(0, np.nan)
    for s in sensors:
        slope = (r[f"tx_{s}"] - r["t"] * r[s]) / var_t
        new_cols[f"{s}_slope{w}"] = slope.reindex(out.index).fillna(0.0)
    out = pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)
    return out


def feature_columns(sensors: list[str]) -> list[str]:
    cols = ["cycle", *sensors]
    for w in ROLLING_WINDOWS:
        cols += [f"{s}_mean{w}" for s in sensors] + [f"{s}_std{w}" for s in sensors]
    cols += [f"{s}_slope{max(ROLLING_WINDOWS)}" for s in sensors]
    return cols
