"""Détection d'anomalies non supervisée + niveaux d'alerte."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import ALERT_CRITICAL, ALERT_WARNING, RANDOM_STATE

HEALTHY_CYCLES = 30  # premiers cycles de chaque moteur = référence "état sain"


def fit_detector(train: pd.DataFrame, sensors: list[str]):
    """Apprend la signature d'un moteur sain, sans aucune étiquette de panne."""
    healthy = train[train["cycle"] <= HEALTHY_CYCLES][sensors]
    det = make_pipeline(
        StandardScaler(),
        IsolationForest(n_estimators=300, contamination=0.01, random_state=RANDOM_STATE),
    )
    det.fit(healthy)
    # Calibration : score 0 = typique d'un moteur sain, 1 = très atypique
    ref = -det.decision_function(healthy)
    det.ref_low_, det.ref_high_ = float(np.percentile(ref, 50)), float(np.percentile(ref, 99.5))
    return det


def anomaly_score(det, df: pd.DataFrame, sensors: list[str], smooth: int = 5) -> pd.Series:
    """Indice d'anomalie lissé par moteur.

    0 = comportement typique d'un moteur sain ; 1 = limite haute observée sur
    les moteurs sains (99,5e percentile) ; au-delà de 1 = hors de la normale.
    """
    raw = -det.decision_function(df[sensors])
    span = max(det.ref_high_ - det.ref_low_, 1e-9)
    score = pd.Series(np.clip((raw - det.ref_low_) / span, 0, None), index=df.index)
    return score.groupby(df["unit"]).transform(lambda s: s.rolling(smooth, min_periods=1).mean())


def alert_level(rul_pred: float) -> str:
    if rul_pred <= ALERT_CRITICAL:
        return "Critique"
    if rul_pred <= ALERT_WARNING:
        return "Surveillance"
    return "Normal"
