# Maintenance prédictive industrielle — prédire les pannes avant qu'elles n'arrivent

> **Démo en ligne :** [maintenance-predictive-najib.streamlit.app](https://maintenance-predictive-najib.streamlit.app) · **Auteur :** Oussama Najib — Data & BI Analyst · [LinkedIn](https://www.linkedin.com/in/oussama-najib-6727691aa/)

Une panne non planifiée sur un équipement industriel coûte plusieurs fois le prix d'une intervention
planifiée : arrêt de production, réparation lourde, risques de sécurité. Ce projet estime, pour chaque
équipement d'une flotte, sa **durée de vie restante (RUL)** à partir de ses capteurs, déclenche des
alertes et chiffre l'**économie** d'une maintenance prédictive par rapport aux approches réactive et
préventiveS

Il prolonge mon stage de fin d'études chez **OCP** (supervision temps réel et détection d'anomalies sur
des équipements industriels), refait ici de bout en bout sur des données publiques.

## Résultats

<!-- RESULTS:START -->
- **−35 % de coûts de maintenance** par rapport au meilleur calendrier préventif fixe
- Durée de vie restante prédite à **±10.3 cycles** en moyenne (MAE) sur 100 moteurs jamais vus · RMSE 14.6
- Par rapport à une maintenance réactive : 100 % des pannes évitées et −83 % de coûts
- Meilleur modèle : Gradient Boosting (HistGB), choisi parmi 3 en validation croisée groupée par moteur

| Modèle | RMSE validation croisée | RMSE test | MAE test | Score NASA test |
| --- | --- | --- | --- | --- |
| Ridge (baseline linéaire) | 18.38 | 19.27 | 14.64 | 742 |
| Random Forest | 15.48 | 15.50 | 11.20 | 408 |
| Gradient Boosting (HistGB) | 15.39 | 14.64 | 10.32 | 366 |

*Hypothèses de coût : panne 250 000 €, intervention planifiée 40 000 € (ajustables dans le dashboard).*

**Limites :** données simulées par la NASA, plus régulières que celles d'une usine réelle ; le seuil d'alerte (RUL ≤ 10 cycles) est choisi sur les mêmes données que celles qui mesurent le gain, donc ces économies sont une estimation optimiste.
<!-- RESULTS:END -->

## Ce que fait le dashboard

| Page | Pour qui | Ce qu'on y voit |
| --- | --- | --- |
| Supervision de la flotte | Responsable maintenance | Carte de risque, statut de chaque équipement, plan d'intervention priorisé exportable |
| Détail d'un équipement | Technicien / ingénieur | RUL prédite vs réelle, capteurs, indice d'anomalie, **rejeu en temps réel** du flux capteurs |
| Impact business | Direction / finance | Coût réactif vs préventif vs prédictif, hypothèses de coûts ajustables |
| Performance du modèle | Data team | Comparaison des modèles, prédit vs réel, variables les plus importantes |

## Architecture

```mermaid
flowchart LR
    A[NASA C-MAPSS<br/>21 capteurs] --> B[Nettoyage<br/>capteurs constants, RUL plafonnée]
    B --> C[Features temporelles<br/>moyennes, écarts-types, pentes glissants]
    C --> D[Modèles RUL<br/>Ridge · Random Forest · Gradient Boosting]
    B --> E[Détection d'anomalies<br/>Isolation Forest non supervisé]
    D --> F[Simulation économique<br/>réactif / préventif / prédictif]
    D --> G[Dashboard Streamlit]
    E --> G
    F --> G
```

## Démarche

1. **Données** — [NASA C-MAPSS](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data), sous-ensemble FD001 :
   100 moteurs suivis jusqu'à la panne (entraînement), 100 moteurs interrompus avant la panne (test).
2. **Nettoyage** — suppression des capteurs sans variance ; cible RUL plafonnée à 125 cycles
   (en début de vie, l'usure n'est pas encore visible dans les capteurs).
3. **Feature engineering** — moyennes, écarts-types et pentes sur fenêtres glissantes de 5 et 15 cycles,
   calculés **uniquement sur le passé** de chaque moteur (testé automatiquement : aucune fuite de données).
4. **Modélisation** — trois modèles comparés en validation croisée **groupée par moteur**
   (un moteur n'est jamais à la fois en entraînement et en validation), puis évaluation sur le test officiel.
   Métriques : RMSE, MAE et score NASA, qui pénalise davantage les prédictions trop optimistes.
5. **Détection d'anomalies** — Isolation Forest appris sur les 30 premiers cycles « sains », sans étiquette de panne :
   utile quand l'historique de pannes est rare, comme souvent en usine.
6. **Valeur métier** — l'historique complet de chaque moteur est rejoué avec des prédictions hors échantillon ;
   on compare le coût pour 1 000 cycles d'exploitation de trois politiques de maintenance.

## Lancer le projet

**Windows (PowerShell)**

```powershell
git clone <url-du-repo>; cd maintenance-predictive
python -m venv .venv; .venv\Scripts\activate
.\run.ps1 install
.\run.ps1 data     # télécharge les données NASA
.\run.ps1 train    # entraîne, évalue, met à jour le README (~2 à 5 min)
.\run.ps1 app      # ouvre le dashboard sur http://localhost:8501
.\run.ps1 test     # tests automatisés
```

**Linux / macOS** : mêmes étapes avec `make install`, `make data`, `make train`, `make app`, `make test`.

## Structure

```
src/pdm/          pipeline (données, features, modèles, anomalies, simulation économique)
app/              dashboard Streamlit
scripts/          téléchargement des données, données synthétiques pour les tests, mise à jour du README
tests/            tests pytest (labels, absence de fuite de données, métriques, simulation)
reports/          artefacts lus par le dashboard (versionnés pour le déploiement)
```

## Limites et pistes

- Données simulées par la NASA, pas une usine réelle ; FD001 ne contient qu'une condition opératoire et un mode de panne.
  Extension naturelle : FD002 à FD004 (6 conditions, 2 modes de panne) avec normalisation par régime.
- Les coûts sont des hypothèses, ajustables dans le dashboard.
- Pistes : modèles séquentiels (LSTM), intervalles de confiance sur la RUL, ingestion en flux (Kafka) et
  supervision Grafana comme en production.

## Stack

Python · Pandas · NumPy · Scikit-learn · Streamlit · Plotly · Pytest · GitHub Actions
