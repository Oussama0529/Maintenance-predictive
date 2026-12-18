"""Génère un petit jeu de données SYNTHÉTIQUE au format C-MAPSS.

Sert uniquement aux tests automatisés et à la CI (pas besoin de télécharger
les vraies données). Les résultats publiés viennent des données NASA réelles.

Usage : python scripts/make_sample_data.py [dossier] [n_moteurs]
"""
import sys
from pathlib import Path

import numpy as np

# (valeur de base, bruit, dérive totale à la panne) — ordres de grandeur de FD001
SENSORS = {
    1: (518.67, 0, 0), 2: (642.5, 0.5, 1.8), 3: (1589.0, 6, 25), 4: (1406.0, 9, 35),
    5: (14.62, 0, 0), 6: (21.61, 0.001, 0), 7: (553.6, 0.9, -3.0), 8: (2388.05, 0.07, 0.25),
    9: (9060.0, 22, 60), 10: (1.3, 0, 0), 11: (47.3, 0.27, 1.2), 12: (521.6, 0.7, -2.8),
    13: (2388.05, 0.07, 0.25), 14: (8140.0, 19, 50), 15: (8.42, 0.037, 0.12), 16: (0.03, 0, 0),
    17: (392.0, 1.5, 4.5), 18: (2388, 0, 0), 19: (100.0, 0, 0), 20: (38.9, 0.18, -0.8),
    21: (23.33, 0.11, -0.5),
}


def engine(rng, life):
    t = np.arange(1, life + 1)
    deg = np.exp(3 * (t / life)) - 1
    deg /= deg[-1]
    rows = []
    for i, c in enumerate(t):
        row = [c, rng.normal(0, 0.002), rng.normal(0, 0.0003), 100.0]
        for k in range(1, 22):
            base, noise, drift = SENSORS[k]
            row.append(base + drift * deg[i] + rng.normal(0, noise))
        rows.append(row)
    return rows


def main(dest="data/raw", n=40, seed=0):
    rng = np.random.default_rng(seed)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    def dump(path, units):
        with open(path, "w") as f:
            for u, rows in units:
                for r in rows:
                    f.write(" ".join([str(u)] + [f"{v:.4f}" for v in r]) + "\n")

    dump(dest / "train_FD001.txt",
         [(u, engine(rng, int(rng.integers(128, 362)))) for u in range(1, n + 1)])
    test_units, ruls = [], []
    for u in range(1, n + 1):
        life = int(rng.integers(128, 362))
        cut = int(rng.integers(31, life - 7))
        test_units.append((u, engine(rng, life)[:cut]))
        ruls.append(life - cut)
    dump(dest / "test_FD001.txt", test_units)
    (dest / "RUL_FD001.txt").write_text("\n".join(map(str, ruls)) + "\n")
    print(f"Données synthétiques ({n} moteurs) écrites dans {dest}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw",
         int(sys.argv[2]) if len(sys.argv) > 2 else 40)
