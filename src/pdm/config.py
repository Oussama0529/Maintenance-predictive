"""Configuration centrale du projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

DATASET = "FD001"  # 100 moteurs, 1 condition opératoire, 1 mode de panne

# Colonnes du format NASA C-MAPSS
ID_COLS = ["unit", "cycle"]
SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"s_{i}" for i in range(1, 22)]
ALL_COLS = ID_COLS + SETTING_COLS + SENSOR_COLS

# Noms lisibles des capteurs (documentation NASA, Saxena et al. 2008)
SENSOR_LABELS = {
    "s_2": "Température sortie LPC (°R)",
    "s_3": "Température sortie HPC (°R)",
    "s_4": "Température sortie LPT (°R)",
    "s_7": "Pression sortie HPC (psia)",
    "s_8": "Vitesse physique soufflante (rpm)",
    "s_9": "Vitesse physique cœur (rpm)",
    "s_11": "Pression statique sortie HPC (psia)",
    "s_12": "Ratio débit carburant / Ps30",
    "s_13": "Vitesse corrigée soufflante (rpm)",
    "s_14": "Vitesse corrigée cœur (rpm)",
    "s_15": "Bypass ratio",
    "s_17": "Enthalpie de prélèvement",
    "s_20": "Débit d'air de refroidissement HPT",
    "s_21": "Débit d'air de refroidissement LPT",
}

# Plafond de RUL : en début de vie, la dégradation n'est pas observable.
# Plafonner la cible à 125 cycles est la pratique standard sur C-MAPSS.
RUL_CAP = 125

# Fenêtres pour les moyennes / écarts-types glissants
ROLLING_WINDOWS = (5, 15)

# Seuils d'alerte (en cycles restants) utilisés par le dashboard
ALERT_CRITICAL = 30
ALERT_WARNING = 60

# Hypothèses économiques par défaut (modifiables dans le dashboard)
COST_UNPLANNED_FAILURE = 250_000   # € : panne en service, immobilisation, réparation lourde
COST_PLANNED_MAINTENANCE = 40_000  # € : intervention planifiée
RANDOM_STATE = 42
