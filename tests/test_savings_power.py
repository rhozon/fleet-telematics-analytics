import numpy as np
import pytest

from fleet import experiment as ex
from fleet import savings as sv

EFF = {"harsh_brake_per_100km": 0.0005, "harsh_accel_per_100km": 0.0003, "idle_share": 0.25, "overspeed_share": 0.4}
REF = {"harsh_brake_per_100km": 11.0, "harsh_accel_per_100km": 35.0, "idle_share": 0.19, "overspeed_share": 0.0}


def test_reference_profile_gives_base_consumption():
    assert sv.predicted_l100(35.0, EFF, REF, REF) == 35.0


def test_scenario_arithmetic():
    cur = dict(REF, idle_share=0.29)                     # 10 points more idling: +2.5%
    s = sv.scenario(35.0, EFF, REF, cur, REF, trucks=10, km_per_month=10000, price=7.0)
    assert s["l100_now"] == pytest.approx(35.0 * 1.025)
    assert s["cost_target"] == pytest.approx(10 * 10000 * 0.35 * 7.0)
    assert s["saving_pct"] == pytest.approx(0.025 / 1.025)


def test_floor_keeps_consumption_positive():
    absurd = dict(REF, idle_share=-10)
    assert sv.predicted_l100(30.0, EFF, REF, absurd) == 15.0


def test_power_formula_against_simulation():
    rng = np.random.default_rng(3)
    eff, k, m, w, cb, cw, icc = 0.04, 8, 10, 8, 0.1, 0.1, 0.1
    sims, rej = 4000, 0
    sd = np.sqrt(ex.branch_mean_var(cb, cw, icc, m, w))
    for _ in range(sims):
        # branch means in units of the control mean, drawn from the variance the formula assumes
        c = 1 + rng.normal(0, sd, k)
        t = 1 - eff + rng.normal(0, sd, k)
        z = (c.mean() - t.mean()) / np.sqrt(2 * sd ** 2 / k)
        rej += abs(z) > 1.959964
    assert ex.power(eff, k, m, w, cb, cw, icc) == pytest.approx(rej / sims, abs=0.03)


def test_branch_mean_variance_by_brute_force():
    rng = np.random.default_rng(4)
    cb, cw, icc, m, w = 0.12, 0.1, 0.2, 6, 5
    means = []
    for _ in range(20000):
        branch = rng.normal(0, cb * np.sqrt(icc))
        trucks = rng.normal(0, cb * np.sqrt(1 - icc), m)
        weeks = rng.normal(0, cw, (m, w))
        means.append(branch + (trucks[:, None] + weeks).mean())
    assert np.var(means) == pytest.approx(ex.branch_mean_var(cb, cw, icc, m, w), rel=0.04)


def test_sample_size_searches_are_monotone():
    k3 = ex.branches_needed(0.03, 10, 8, 0.1, 0.1, 0.1)
    k5 = ex.branches_needed(0.05, 10, 8, 0.1, 0.1, 0.1)
    assert k5 < k3
    assert ex.power(0.03, k3, 10, 8, 0.1, 0.1, 0.1) >= 0.8 > ex.power(0.03, k3 - 1, 10, 8, 0.1, 0.1, 0.1)
    w = ex.weeks_needed(0.05, 10, 10, 0.05, 0.15, 0.05)
    assert w is not None and ex.power(0.05, 10, 10, w, 0.05, 0.15, 0.05) >= 0.8
