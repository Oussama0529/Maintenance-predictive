"""Simulation économique : réactif vs préventif vs prédictif.

On rejoue l'historique complet (jusqu'à la panne) de chaque moteur avec des
prédictions hors-échantillon (out-of-fold), puis on compare trois politiques.
Le coût est ramené à 1 000 cycles d'exploitation pour comparer à durée égale :
intervenir trop tôt gaspille de la durée de vie et multiplie les interventions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PolicyResult:
    politique: str
    pannes: int
    interventions_planifiees: int
    cycles_exploites: int
    cycles_gaspilles_moyens: float
    cout_total: float
    cout_par_1000_cycles: float


def _result(name, failures, planned, run_cycles, wasted, c_fail, c_plan):
    total = failures * c_fail + planned * c_plan
    return PolicyResult(
        name, int(failures), int(planned), int(run_cycles),
        float(np.mean(wasted)) if len(wasted) else 0.0,
        float(total), float(1000 * total / max(run_cycles, 1)),
    )


def lifetimes(oof: pd.DataFrame) -> pd.Series:
    """Durée de vie réelle (cycle de panne) par moteur."""
    return oof.groupby("unit")["cycle"].max()


def reactive(oof, c_fail, c_plan):
    life = lifetimes(oof)
    return _result("Réactive (on répare après la panne)", len(life), 0, life.sum(), [0] * len(life), c_fail, c_plan)


def preventive(oof, c_fail, c_plan, interval: int | None = None):
    """Intervalle fixe. Par défaut, le meilleur intervalle possible a posteriori
    (hypothèse favorable au préventif, donc comparaison honnête)."""
    life = lifetimes(oof).to_numpy()
    if interval is None:
        best = None
        for t in range(int(life.min()) - 50, int(np.median(life)) + 1):
            if t <= 0:
                continue
            fails = (life <= t).sum()
            run = np.minimum(life, t).sum()
            cost = (fails * c_fail + (len(life) - fails) * c_plan) / run
            if best is None or cost < best[0]:
                best = (cost, t)
        interval = best[1]
    fails = life <= interval
    run = np.minimum(life, interval)
    wasted = (life - interval)[~fails]
    res = _result(f"Préventive (tous les {interval} cycles)", fails.sum(), (~fails).sum(),
                  run.sum(), wasted, c_fail, c_plan)
    return res


def predictive(oof, c_fail, c_plan, threshold: int = 20, pred_col: str = "rul_pred"):
    """On intervient au premier cycle où la RUL prédite passe sous le seuil."""
    failures = planned = run_total = 0
    wasted = []
    for _, g in oof.sort_values("cycle").groupby("unit"):
        life = int(g["cycle"].max())
        trigger = g.loc[g[pred_col] <= threshold, "cycle"]
        if len(trigger) and int(trigger.iloc[0]) < life:
            stop = int(trigger.iloc[0])
            planned += 1
            wasted.append(life - stop)
            run_total += stop
        else:
            failures += 1
            run_total += life
    return _result(f"Prédictive (seuil RUL ≤ {threshold} cycles)", failures, planned,
                   run_total, wasted, c_fail, c_plan)


def compare(oof, c_fail, c_plan, threshold=20) -> pd.DataFrame:
    rows = [reactive(oof, c_fail, c_plan), preventive(oof, c_fail, c_plan),
            predictive(oof, c_fail, c_plan, threshold)]
    return pd.DataFrame([r.__dict__ for r in rows])


def best_threshold(oof, c_fail, c_plan, grid=range(5, 61, 5)) -> int:
    costs = {t: predictive(oof, c_fail, c_plan, t).cout_par_1000_cycles for t in grid}
    return min(costs, key=costs.get)
