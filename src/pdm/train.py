"""Pipeline complet : données -> features -> modèles -> évaluation -> artefacts.

Usage : python -m pdm.train
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import anomaly, data, maintenance
from .config import (COST_PLANNED_MAINTENANCE, COST_UNPLANNED_FAILURE, MODELS_DIR,
                     RANDOM_STATE, REPORTS_DIR)
from .features import build_features, feature_columns, informative_sensors


def nasa_score(y_true, y_pred) -> float:
    """Score officiel du challenge PHM08 : pénalise plus les prédictions tardives
    (prédire trop de vie restante = risque de panne) que les prédictions précoces."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def candidates():
    return {
        "Ridge (baseline linéaire)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, min_samples_leaf=5, max_features=0.5, n_jobs=-1,
            random_state=RANDOM_STATE),
        "Gradient Boosting (HistGB)": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
            random_state=RANDOM_STATE),
    }


def metrics(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "nasa_score": nasa_score(y_true, y_pred),
    }


def main() -> None:
    t0 = time.time()
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    train_raw, test_raw = data.load()
    sensors = informative_sensors(train_raw)
    feats = feature_columns(sensors)
    train = build_features(train_raw, sensors)
    test = build_features(test_raw, sensors)
    X, y, groups = train[feats], train["rul"], train["unit"]
    print(f"{train['unit'].nunique()} moteurs d'entraînement, {len(train)} cycles, "
          f"{len(sensors)} capteurs utiles, {len(feats)} features")

    # 1) Validation croisée groupée par moteur (aucun moteur à la fois en train et en validation)
    gkf = GroupKFold(n_splits=5)
    cv_results, oof_preds = {}, {}
    for name, model in candidates().items():
        oof = np.zeros(len(train))
        for tr, va in gkf.split(X, y, groups):
            model.fit(X.iloc[tr], y.iloc[tr])
            oof[va] = model.predict(X.iloc[va])
        oof = np.clip(oof, 0, None)
        cv_results[name] = metrics(y, oof)
        oof_preds[name] = oof
        print(f"  CV {name:30s} RMSE={cv_results[name]['rmse']:.2f}")

    best_name = min(cv_results, key=lambda k: cv_results[k]["rmse"])
    print(f"Meilleur modèle : {best_name}")

    # 2) Ré-entraînement sur tout le train, évaluation sur le test officiel NASA
    test_results = {}
    fitted = {}
    last = test.groupby("unit").tail(1)
    for name, model in candidates().items():
        model.fit(X, y)
        fitted[name] = model
        pred_last = np.clip(model.predict(last[feats]), 0, None)
        test_results[name] = metrics(last["rul"], pred_last)
    best = fitted[best_name]

    # 3) Détection d'anomalies non supervisée
    det = anomaly.fit_detector(train_raw, sensors)

    # 4) Prédictions sur tout l'historique test (pour le dashboard "flotte")
    test["rul_pred"] = np.clip(best.predict(test[feats]), 0, None)
    test["anomaly"] = anomaly.anomaly_score(det, test, sensors)
    keep = ["unit", "cycle", *sensors, "rul", "rul_true", "rul_pred", "anomaly"]
    test[keep].to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    # 5) Prédictions hors-échantillon sur historiques complets -> simulation économique
    oof_df = train[["unit", "cycle", "rul", "rul_true"]].copy()
    oof_df["rul_pred"] = oof_preds[best_name]
    oof_df["anomaly"] = anomaly.anomaly_score(det, train, sensors)
    oof_df.to_csv(REPORTS_DIR / "oof_train.csv", index=False)

    thr = maintenance.best_threshold(oof_df, COST_UNPLANNED_FAILURE, COST_PLANNED_MAINTENANCE)
    business = maintenance.compare(oof_df, COST_UNPLANNED_FAILURE, COST_PLANNED_MAINTENANCE, thr)
    business.to_csv(REPORTS_DIR / "business_comparison.csv", index=False)

    # 6) Importance des variables (permutation, sur un échantillon pour la rapidité)
    sample = test.sample(min(2000, len(test)), random_state=RANDOM_STATE)
    imp = permutation_importance(best, sample[feats], sample["rul"], n_repeats=3,
                                 random_state=RANDOM_STATE, n_jobs=-1)
    importance = (pd.DataFrame({"feature": feats, "importance": imp.importances_mean})
                  .sort_values("importance", ascending=False))
    importance.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    joblib.dump({"model": best, "model_name": best_name, "sensors": sensors,
                 "features": feats, "detector": det}, MODELS_DIR / "model.joblib")

    react = business.iloc[0]["cout_par_1000_cycles"]
    prev = business.iloc[1]["cout_par_1000_cycles"]
    pred = business.iloc[2]["cout_par_1000_cycles"]
    summary = {
        "dataset": data.DATASET,
        "n_train_units": int(train["unit"].nunique()),
        "n_test_units": int(test["unit"].nunique()),
        "n_sensors_used": len(sensors),
        "n_features": len(feats),
        "best_model": best_name,
        "cv": cv_results,
        "test": test_results,
        "predictive_threshold": int(thr),
        "savings_vs_reactive_pct": float(100 * (1 - pred / react)),
        "savings_vs_preventive_pct": float(100 * (1 - pred / prev)),
        "failures_avoided_pct": float(100 * (1 - business.iloc[2]["pannes"] / business.iloc[0]["pannes"])),
        "runtime_s": round(time.time() - t0, 1),
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
