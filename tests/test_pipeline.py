import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm import data, maintenance  # noqa: E402
from pdm.anomaly import alert_level  # noqa: E402
from pdm.features import _slope, build_features, feature_columns, informative_sensors  # noqa: E402
from pdm.train import nasa_score  # noqa: E402


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample_data.py"), str(d), "8"],
                   check=True, capture_output=True)
    return data.load(d)


def test_rul_labels(raw):
    train, test = raw
    # au dernier cycle d'un moteur d'entraînement, la RUL vaut 0
    assert (train.groupby("unit").tail(1)["rul_true"] == 0).all()
    assert train["rul"].max() <= 125
    assert (test["rul_true"] > 0).all()


def test_constant_sensors_removed(raw):
    sensors = informative_sensors(raw[0])
    assert "s_1" not in sensors and "s_4" in sensors


def test_features_no_future_leak(raw):
    train = raw[0]
    sensors = informative_sensors(train)
    full = build_features(train, sensors)
    # les features au cycle 20 ne doivent pas changer si on supprime les cycles suivants
    cut = build_features(train[train["cycle"] <= 20], sensors)
    cols = feature_columns(sensors)
    a = full[full["cycle"] == 20].set_index("unit")[cols]
    b = cut[cut["cycle"] == 20].set_index("unit")[cols]
    pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-6)


def test_vectorized_slope_matches_polyfit(raw):
    train = raw[0]
    sensors = informative_sensors(train)
    f = build_features(train[train["unit"] == 1], sensors)
    x = f["s_4"].to_numpy()
    ref = [_slope(x[max(0, i - 14): i + 1]) for i in range(len(x))]
    assert np.allclose(f["s_4_slope15"].to_numpy()[1:], ref[1:], atol=1e-6)


def test_nasa_score_penalises_late_predictions():
    assert nasa_score([50], [60]) > nasa_score([50], [40])  # trop optimiste = pire
    assert nasa_score([50], [50]) == 0


def test_alert_levels():
    assert alert_level(10) == "Critique"
    assert alert_level(45) == "Surveillance"
    assert alert_level(100) == "Normal"


def test_perfect_predictor_beats_reactive():
    rows = [{"unit": u, "cycle": c, "rul_pred": life - c}
            for u, life in [(1, 150), (2, 200), (3, 250)] for c in range(1, life + 1)]
    oof = pd.DataFrame(rows)
    res = maintenance.compare(oof, c_fail=100_000, c_plan=10_000, threshold=10)
    assert res.loc[2, "pannes"] == 0
    assert res.loc[2, "cout_par_1000_cycles"] < res.loc[0, "cout_par_1000_cycles"]
    assert res.loc[2, "cout_par_1000_cycles"] <= res.loc[1, "cout_par_1000_cycles"]
