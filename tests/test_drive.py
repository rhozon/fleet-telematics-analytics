import numpy as np
import pandas as pd
import pytest

from fleet.drive import fe_panel, two_way_within


def simulated_panel(seed=0, vehicles=60, trips=40):
    rng = np.random.default_rng(seed)
    rows = []
    for v in range(vehicles):
        alpha = rng.normal(10, 2)                     # vehicle level, correlated with behaviour below
        for k in range(trips):
            month = k % 6
            brake = rng.gamma(2, 10) + 5 * alpha        # rougher drivers in thirstier cars
            idle = rng.uniform(0, 0.4)
            y = alpha + 0.3 * month + 0.02 * brake + 3.0 * idle + rng.normal(0, 0.5)
            rows.append((v, f"m{month}", brake, idle, y))
    return pd.DataFrame(rows, columns=["veh_id", "month", "brake", "idle", "y"])


def test_within_transform_removes_both_effects():
    df = simulated_panel()
    w = two_way_within(df, ["y"], "veh_id", "month")
    assert w.groupby(df.veh_id)["y"].mean().abs().max() < 1e-8
    assert w.groupby(df.month)["y"].mean().abs().max() < 1e-8


def test_fixed_effects_recover_slopes_despite_confounding():
    df = simulated_panel()
    r = fe_panel(df, y="y", behaviours=("brake", "idle"), conditions=())
    assert r.coef["brake"] == pytest.approx(0.02, abs=0.004)
    assert r.coef["idle"] == pytest.approx(3.0, abs=0.2)
    assert (r.se > 0).all()
    # pooled OLS would be biased by the vehicle level that drives both brake and y
    X = np.column_stack([np.ones(len(df)), df.brake, df.idle])
    pooled = np.linalg.lstsq(X, df.y, rcond=None)[0]
    assert pooled[1] > 0.04
