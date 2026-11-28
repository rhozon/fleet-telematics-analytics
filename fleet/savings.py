"""Fuel cost of a fleet under a driving profile. Ported to JavaScript in the site app (sim.js);
tests/test_savings.py pins both to the same numbers through tests/data/savings_cases.json."""
from __future__ import annotations

BEHAVIOURS = ("harsh_brake_per_100km", "harsh_accel_per_100km", "idle_share", "overspeed_share")


def predicted_l100(base_l100: float, effects: dict, reference: dict, profile: dict) -> float:
    """base_l100 is consumption at the reference profile; effects are relative changes per unit of
    each behaviour (from the fixed-effects panel); the result is never below 50% of the base."""
    rel = sum(effects[b] * (profile[b] - reference[b]) for b in BEHAVIOURS)
    return base_l100 * max(0.5, 1.0 + rel)


def monthly_cost(l100: float, trucks: int, km_per_month: float, price: float) -> float:
    return trucks * km_per_month * l100 / 100.0 * price


def scenario(base_l100: float, effects: dict, reference: dict, current: dict, target: dict,
             trucks: int, km_per_month: float, price: float) -> dict:
    now = predicted_l100(base_l100, effects, reference, current)
    new = predicted_l100(base_l100, effects, reference, target)
    c_now, c_new = monthly_cost(now, trucks, km_per_month, price), monthly_cost(new, trucks, km_per_month, price)
    return {"l100_now": now, "l100_target": new, "cost_now": c_now, "cost_target": c_new,
            "saving_month": c_now - c_new, "saving_pct": (c_now - c_new) / c_now if c_now else 0.0}
