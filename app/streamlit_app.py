"""Dashboard de maintenance prédictive — supervision de flotte et impact business.

Lancement : streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm import maintenance  # noqa: E402
from pdm.anomaly import alert_level  # noqa: E402
from pdm.config import (ALERT_CRITICAL, ALERT_WARNING, COST_PLANNED_MAINTENANCE,  # noqa: E402
                        COST_UNPLANNED_FAILURE, REPORTS_DIR, SENSOR_LABELS)

st.set_page_config(page_title="Maintenance prédictive", page_icon="⚙️", layout="wide")

COLORS = {"Critique": "#d62728", "Surveillance": "#ff9f1c", "Normal": "#2a9d8f"}


@st.cache_data
def load_reports():
    test = pd.read_csv(REPORTS_DIR / "test_predictions.csv")
    oof = pd.read_csv(REPORTS_DIR / "oof_train.csv")
    imp = pd.read_csv(REPORTS_DIR / "feature_importance.csv")
    metrics = json.loads((REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    return test, oof, imp, metrics


if not (REPORTS_DIR / "metrics.json").exists():
    st.error("Artefacts absents. Lancez d'abord : `make train`")
    st.stop()

test, oof, imp, metrics = load_reports()
sensors = [c for c in test.columns if c.startswith("s_")]

def label(s: str) -> str:
    return f"{s} — {SENSOR_LABELS.get(s, 'capteur')}"


st.sidebar.title("⚙️ Maintenance prédictive")
page = st.sidebar.radio(
    "Navigation",
    ["Supervision de la flotte", "Détail d'un équipement", "Impact business",
     "Performance du modèle", "Méthodologie"],
)
st.sidebar.markdown("---")
st.sidebar.caption(
    f"Données : NASA C-MAPSS {metrics['dataset']} · {metrics['n_test_units']} moteurs "
    f"supervisés · modèle : {metrics['best_model']}"
)
st.sidebar.caption("Projet portfolio — Oussama Najib")

# ---------------------------------------------------------------------------
if page == "Supervision de la flotte":
    st.title("Supervision de la flotte")
    st.caption("État de chaque équipement au dernier cycle observé. "
               f"Critique : RUL ≤ {ALERT_CRITICAL} cycles · Surveillance : ≤ {ALERT_WARNING}.")

    last = test.sort_values("cycle").groupby("unit").tail(1).copy()
    last["statut"] = last["rul_pred"].apply(alert_level)
    counts = last["statut"].value_counts()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Équipements supervisés", len(last))
    c2.metric("🔴 Critiques", int(counts.get("Critique", 0)))
    c3.metric("🟠 En surveillance", int(counts.get("Surveillance", 0)))
    c4.metric("🟢 Normaux", int(counts.get("Normal", 0)))

    fig = px.scatter(
        last, x="cycle", y="rul_pred", color="statut", color_discrete_map=COLORS,
        hover_data={"unit": True, "rul_pred": ":.0f", "anomaly": ":.2f"},
        labels={"cycle": "Cycles déjà effectués", "rul_pred": "Durée de vie restante prédite (cycles)"},
        title="Carte de risque : âge de l'équipement vs durée de vie restante",
    )
    fig.add_hline(y=ALERT_CRITICAL, line_dash="dash", line_color=COLORS["Critique"])
    fig.add_hline(y=ALERT_WARNING, line_dash="dot", line_color=COLORS["Surveillance"])
    fig.update_traces(marker=dict(size=11, line=dict(width=1, color="white")))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Plan d'intervention priorisé")
    table = (last.sort_values("rul_pred")
             [["unit", "statut", "cycle", "rul_pred", "anomaly"]]
             .rename(columns={"unit": "Équipement", "statut": "Statut", "cycle": "Cycles effectués",
                              "rul_pred": "RUL prédite", "anomaly": "Indice d'anomalie"}))
    table["RUL prédite"] = table["RUL prédite"].round(0).astype(int)
    table["Indice d'anomalie"] = table["Indice d'anomalie"].round(2)
    st.dataframe(table, hide_index=True, width="stretch", height=380)
    st.download_button("Exporter le plan (CSV)", table.to_csv(index=False).encode("utf-8"),
                       "plan_intervention.csv", "text/csv")

# ---------------------------------------------------------------------------
elif page == "Détail d'un équipement":
    st.title("Détail d'un équipement")
    units = sorted(test["unit"].unique())
    last_pred = test.sort_values("cycle").groupby("unit")["rul_pred"].last()
    default = int(last_pred.idxmin())
    unit = st.selectbox("Équipement", units, index=units.index(default),
                        format_func=lambda u: f"Moteur {u} — {alert_level(last_pred[u])}")
    d = test[test["unit"] == unit].sort_values("cycle")

    replay = st.toggle("▶️ Rejouer en temps réel (simulation de flux capteurs)")
    chosen = st.multiselect("Capteurs affichés", sensors, default=sensors[:4], format_func=label)

    def render(view: pd.DataFrame, slot):
        cur = view.iloc[-1]
        with slot.container():
            a, b, c, e = st.columns(4)
            a.metric("Cycle", int(cur["cycle"]))
            b.metric("RUL prédite", f"{cur['rul_pred']:.0f} cycles")
            c.metric("Statut", alert_level(cur["rul_pred"]))
            e.metric("Indice d'anomalie", f"{cur['anomaly']:.2f}")

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=view["cycle"], y=view["rul_pred"], name="RUL prédite",
                                     line=dict(width=3, color="#264653")))
            fig.add_trace(go.Scatter(x=view["cycle"], y=view["rul"], name="RUL réelle (plafonnée)",
                                     line=dict(dash="dash", color="#8d99ae")))
            fig.add_hrect(y0=0, y1=ALERT_CRITICAL, fillcolor=COLORS["Critique"], opacity=0.08, line_width=0)
            fig.update_layout(title="Durée de vie restante", xaxis_title="Cycle",
                              yaxis_title="Cycles restants", height=330, margin=dict(t=40, b=10))
            st.plotly_chart(fig, width="stretch")

            if chosen:
                long = view.melt(id_vars="cycle", value_vars=chosen, var_name="capteur", value_name="valeur")
                long["capteur"] = long["capteur"].map(label)
                fig2 = px.line(long, x="cycle", y="valeur", facet_row="capteur", height=170 * len(chosen))
                fig2.update_yaxes(matches=None, title="")
                fig2.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
                st.plotly_chart(fig2, width="stretch")

    slot = st.empty()
    if replay:
        speed = st.slider("Vitesse (cycles / seconde)", 2, 40, 15)
        for i in range(10, len(d) + 1, 2):
            render(d.iloc[:i], slot)
            time.sleep(2 / speed)
    else:
        render(d, slot)

# ---------------------------------------------------------------------------
elif page == "Impact business":
    st.title("Impact business : réactif vs préventif vs prédictif")
    st.markdown(
        "On rejoue l'historique complet de chaque moteur jusqu'à sa panne, avec des prédictions "
        "**hors échantillon** (le modèle n'a jamais vu le moteur qu'il évalue). Les coûts sont "
        "ramenés à 1 000 cycles d'exploitation : intervenir trop tôt gaspille de la durée de vie "
        "et multiplie les interventions. Ajustez les hypothèses :"
    )
    c1, c2, c3 = st.columns(3)
    c_fail = c1.number_input("Coût d'une panne non planifiée (€)", 10_000, 5_000_000,
                             COST_UNPLANNED_FAILURE, step=10_000)
    c_plan = c2.number_input("Coût d'une intervention planifiée (€)", 1_000, 1_000_000,
                             COST_PLANNED_MAINTENANCE, step=5_000)
    best_thr = maintenance.best_threshold(oof, c_fail, c_plan)
    thr = c3.slider("Seuil d'intervention prédictive (RUL ≤ … cycles)", 5, 60, int(best_thr), 5)

    res = maintenance.compare(oof, c_fail, c_plan, thr)
    react, prev, pred = res["cout_par_1000_cycles"]
    k1, k2, k3 = st.columns(3)
    k1.metric("Économie vs réactif", f"{100 * (1 - pred / react):.0f} %")
    k2.metric("Économie vs préventif optimal", f"{100 * (1 - pred / prev):.0f} %")
    k3.metric("Pannes évitées", f"{int(res['pannes'][0] - res['pannes'][2])} / {int(res['pannes'][0])}")

    fig = px.bar(res, x="politique", y="cout_par_1000_cycles", color="politique", text_auto=".3s",
                 color_discrete_sequence=["#d62728", "#8d99ae", "#2a9d8f"],
                 labels={"cout_par_1000_cycles": "Coût pour 1 000 cycles (€)", "politique": ""})
    fig.update_layout(showlegend=False, height=380)
    st.plotly_chart(fig, width="stretch")

    show = res.rename(columns={
        "politique": "Politique", "pannes": "Pannes", "interventions_planifiees": "Interventions planifiées",
        "cycles_exploites": "Cycles exploités", "cycles_gaspilles_moyens": "Vie gaspillée moy. (cycles)",
        "cout_total": "Coût total (€)", "cout_par_1000_cycles": "Coût / 1 000 cycles (€)"})
    st.dataframe(show.round(1), hide_index=True, width="stretch")
    st.caption(f"Seuil optimal pour ces coûts : {best_thr} cycles. Le préventif est évalué avec son "
               "meilleur intervalle possible a posteriori, hypothèse qui lui est favorable.")

# ---------------------------------------------------------------------------
elif page == "Performance du modèle":
    st.title("Performance du modèle")
    st.markdown("Évaluation sur le **jeu de test officiel NASA** (dernier cycle observé de chaque "
                "moteur), après sélection du modèle par validation croisée groupée par moteur.")
    rows = []
    for name in metrics["test"]:
        rows.append({"Modèle": name, "RMSE CV": metrics["cv"][name]["rmse"],
                     "RMSE test": metrics["test"][name]["rmse"], "MAE test": metrics["test"][name]["mae"],
                     "Score NASA test": metrics["test"][name]["nasa_score"]})
    st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, width="stretch")
    st.caption("Score NASA (challenge PHM08) : pénalise davantage les prédictions trop optimistes, "
               "plus dangereuses en exploitation. Plus bas = meilleur.")

    last = test.sort_values("cycle").groupby("unit").tail(1)
    c1, c2 = st.columns(2)
    fig = px.scatter(last, x="rul", y="rul_pred", hover_data=["unit"],
                     labels={"rul": "RUL réelle", "rul_pred": "RUL prédite"},
                     title="Prédit vs réel (jeu de test)")
    m = float(max(last["rul"].max(), last["rul_pred"].max()))
    fig.add_trace(go.Scatter(x=[0, m], y=[0, m], mode="lines", line=dict(dash="dash", color="grey"),
                             showlegend=False))
    c1.plotly_chart(fig, width="stretch")

    top = imp.head(12).iloc[::-1]
    fig2 = px.bar(top, x="importance", y="feature", orientation="h",
                  title="Variables les plus utiles (importance par permutation)")
    c2.plotly_chart(fig2, width="stretch")

# ---------------------------------------------------------------------------
else:
    st.title("Méthodologie")
    st.markdown(f"""
**Problème métier.** Une panne non planifiée coûte bien plus cher qu'une intervention planifiée.
Objectif : estimer pour chaque équipement sa **durée de vie restante (RUL)** afin d'intervenir
au bon moment, ni trop tôt (vie gaspillée), ni trop tard (panne).

**Données.** NASA C-MAPSS {metrics['dataset']} : séries temporelles de 21 capteurs sur des moteurs
simulés jusqu'à la panne. {metrics['n_sensors_used']} capteurs informatifs retenus.

**Pipeline.**
1. Nettoyage : suppression des capteurs constants ; cible RUL plafonnée à 125 cycles.
2. Features ({metrics['n_features']}) : moyennes, écarts-types et pentes glissants par moteur,
   calculés uniquement sur le passé (aucune fuite d'information).
3. Modèles comparés : Ridge (baseline), Random Forest, Gradient Boosting ; validation croisée
   groupée par moteur ; meilleur modèle : **{metrics['best_model']}**.
4. Détection d'anomalies non supervisée (Isolation Forest) apprise sur les cycles « sains ».
5. Simulation économique de trois politiques de maintenance.

**Limites.** Données simulées (pas d'usine réelle), une seule condition opératoire et un seul
mode de panne dans {metrics['dataset']} ; coûts d'hypothèse, ajustables.
""")
