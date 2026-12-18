"""Insère les résultats de reports/metrics.json dans le README."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
metrics_path = ROOT / "reports" / "metrics.json"
raw = metrics_path.read_bytes()
try:
    content = raw.decode("utf-8")
except UnicodeDecodeError:  # fichier écrit avec l'encodage Windows par une ancienne version
    content = raw.decode("cp1252")
    metrics_path.write_text(content, encoding="utf-8")  # réenregistré en UTF-8
m = json.loads(content)
best = m["best_model"]
t = m["test"][best]

lines = [
    f"- **{m['failures_avoided_pct']:.0f} % des pannes évitées** et "
    f"**{m['savings_vs_reactive_pct']:.0f} % de coûts de maintenance en moins** que la maintenance réactive",
    f"- **{m['savings_vs_preventive_pct']:.0f} % d'économie** par rapport au meilleur calendrier préventif fixe",
    f"- Durée de vie restante prédite à **±{t['mae']:.1f} cycles** en moyenne (MAE) sur "
    f"{m['n_test_units']} moteurs jamais vus · RMSE {t['rmse']:.1f}",
    f"- Meilleur modèle : {best}, choisi parmi 3 en validation croisée groupée par moteur",
    "",
    "| Modèle | RMSE validation croisée | RMSE test | MAE test | Score NASA test |",
    "| --- | --- | --- | --- | --- |",
]
for name, r in m["test"].items():
    lines.append(f"| {name} | {m['cv'][name]['rmse']:.2f} | {r['rmse']:.2f} | {r['mae']:.2f} | {r['nasa_score']:.0f} |")
lines += ["", "*Hypothèses de coût : panne 250 000 €, intervention planifiée 40 000 € (ajustables dans le dashboard).*"]

readme = ROOT / "README.md"
text = readme.read_text(encoding="utf-8")
block = "<!-- RESULTS:START -->\n" + "\n".join(lines) + "\n<!-- RESULTS:END -->"
text = re.sub(r"<!-- RESULTS:START -->.*?<!-- RESULTS:END -->", lambda _: block, text, flags=re.S)
readme.write_text(text, encoding="utf-8")
print("README mis à jour.")
