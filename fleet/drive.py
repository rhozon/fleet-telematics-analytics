"""Driving behaviour and fuel use on VED trips: fixed-effects panel, out-of-time gradient boosting, SHAP."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .savings import BEHAVIOURS

START = pd.Timestamp("2017-11-01")
SPLIT_DAY = 273                       # train on Nov 2017 to Jul 2018, test on Aug to Nov 2018
CONDITIONS = ("oat_day", "oat_day_sq", "share_highway", "share_arterial", "log_dist_km",
              "mean_speed_kmh", "stops_per_km")
BEHAVIOUR_EXTRA = ("speed_cv",)
STATIC = ("displacement_l", "weight_lb", "is_suv", "is_truck")


def clean_trips(trips: pd.DataFrame, vehicles: pd.DataFrame) -> pd.DataFrame:
    """Trips of at least 2 km and 3 minutes with fuel logged for 90% of the samples and a plausible
    consumption (3 to 40 L/100 km). Daily temperature is the fleet median of the day, filled across
    days without any car logging it by linear interpolation."""
    t = trips.copy()
    keep = ((t.dist_km >= 2) & (t.duration_min >= 3) & (t.fuel_coverage >= 0.9)
            & t.l_per_100km.between(3, 40))
    t = t[keep].copy()
    daily = (trips.groupby("day")["oat_day"].first().reindex(range(1, int(trips.day.max()) + 1))
             .interpolate(limit_direction="both"))
    t["oat_day"] = t["day"].map(daily)
    t["oat_day_sq"] = (t["oat_day"] - 18.0) ** 2           # heating below, air conditioning above ~18 C
    t["log_dist_km"] = np.log(t["dist_km"])
    t["date"] = START + pd.to_timedelta(t["day"] - 1, unit="D")
    t["month"] = t["date"].dt.to_period("M").astype(str)
    v = vehicles[["veh_id", "vehicle_class", "displacement_l", "weight_lb", "transmission"]].copy()
    v["is_suv"] = (v.vehicle_class == "SUV").astype(int)
    v["is_truck"] = (v.vehicle_class == "Pickup Truck").astype(int)
    t = t.merge(v, on="veh_id", how="left")
    for c in ("speed_cv", "stops_per_km", "overspeed_share", "harsh_brake_per_100km", "harsh_accel_per_100km"):
        t[c] = t[c].fillna(0.0)
    return t.reset_index(drop=True)


def demean(df: pd.DataFrame, cols: list[str], group: str) -> pd.DataFrame:
    return df[cols] - df.groupby(group)[cols].transform("mean")


def two_way_within(df: pd.DataFrame, cols: list[str], g1: str, g2: str, iters: int = 50) -> pd.DataFrame:
    """Alternating projections to sweep out vehicle and month fixed effects."""
    x = df[cols].astype(float).copy()
    for _ in range(iters):
        prev = x.copy()
        x = x - x.groupby(df[g1]).transform("mean")
        x = x - x.groupby(df[g2]).transform("mean")
        if float((x - prev).abs().to_numpy().max()) < 1e-10:
            break
    return x


@dataclass
class PanelResult:
    coef: pd.Series
    se: pd.Series
    n: int
    n_vehicles: int
    mean_y: float

    def table(self) -> pd.DataFrame:
        out = pd.DataFrame({"coef": self.coef, "se": self.se})
        out["t"] = out.coef / out.se
        out["relative_per_unit"] = out.coef / self.mean_y
        return out


def fe_panel(t: pd.DataFrame, y: str = "l_per_100km", group: str = "veh_id", time: str = "month",
             behaviours=BEHAVIOURS + BEHAVIOUR_EXTRA, conditions=CONDITIONS) -> PanelResult:
    """OLS with vehicle and month fixed effects, standard errors clustered by vehicle (CR1)."""
    cols = list(behaviours) + list(conditions)
    w = two_way_within(t, [y] + cols, group, time)
    X, Y = w[cols].to_numpy(), w[y].to_numpy()
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ Y
    u = Y - X @ beta
    g = t[group].to_numpy()
    meat = np.zeros((len(cols), len(cols)))
    for k in np.unique(g):
        s = X[g == k].T @ u[g == k]
        meat += np.outer(s, s)
    G, n, p = len(np.unique(g)), len(Y), len(cols)
    n_fe = G + t[time].nunique() - 1
    adj = G / (G - 1) * (n - 1) / (n - p - n_fe)
    vc = adj * xtx_inv @ meat @ xtx_inv
    return PanelResult(pd.Series(beta, cols), pd.Series(np.sqrt(np.diag(vc)), cols), n, G, float(t[y].mean()))


def split_out_of_time(t: pd.DataFrame, split_day: int = SPLIT_DAY) -> tuple[pd.DataFrame, pd.DataFrame]:
    return t[t.day <= split_day].copy(), t[t.day > split_day].copy()


def gbm_features() -> list[str]:
    return list(BEHAVIOURS) + list(BEHAVIOUR_EXTRA) + list(CONDITIONS) + list(STATIC) + ["rpm_moving"]


def mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def out_of_time(t: pd.DataFrame, seed: int = 0) -> dict:
    """Train before SPLIT_DAY, score after. Baselines: the vehicle's own mean consumption in the
    training months (fleet mean for vehicles first seen later) and the fixed-effects panel refitted on
    the training months. Model: LightGBM on behaviour, conditions and vehicle attributes."""
    import lightgbm as lgb

    tr, te = split_out_of_time(t)
    veh_mean = tr.groupby("veh_id").l_per_100km.mean()
    base = te.veh_id.map(veh_mean).fillna(tr.l_per_100km.mean())

    fe = fe_panel(tr)
    cols = list(fe.coef.index)
    alpha = (tr.l_per_100km - tr[cols].to_numpy() @ fe.coef.to_numpy()).groupby(tr.veh_id).mean()
    a_te = te.veh_id.map(alpha).fillna(float(alpha.mean()))
    fe_pred = a_te + te[cols].to_numpy() @ fe.coef.to_numpy()

    feats = gbm_features()
    model = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, objective="l1",
                              random_state=seed, verbose=-1)
    model.fit(tr[feats], tr.l_per_100km)
    gbm_pred = model.predict(te[feats])
    seen = te.veh_id.isin(veh_mean.index)
    return {
        "model": model, "features": feats, "train": tr, "test": te, "pred": gbm_pred,
        "metrics": {
            "n_train": int(len(tr)), "n_test": int(len(te)), "test_vehicles": int(te.veh_id.nunique()),
            "test_unseen_vehicles": int((~te.veh_id.drop_duplicates().isin(veh_mean.index)).sum()),
            "mae_vehicle_mean": mae(te.l_per_100km, base), "mae_fe_panel": mae(te.l_per_100km, fe_pred),
            "mae_gbm": mae(te.l_per_100km, gbm_pred),
            "mae_gbm_seen": mae(te.l_per_100km[seen], gbm_pred[seen.to_numpy()]),
            "mae_vehicle_mean_seen": mae(te.l_per_100km[seen], base[seen]),
            "mean_test": float(te.l_per_100km.mean()),
        },
    }


def shap_summary(model, X: pd.DataFrame, n: int = 3000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    import shap

    Xs = X.sample(min(n, len(X)), random_state=seed)
    sv = shap.TreeExplainer(model).shap_values(Xs)
    imp = pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(sv).mean(axis=0)}).sort_values(
        "mean_abs_shap", ascending=False)
    dep = pd.DataFrame(sv, columns=[f"shap_{c}" for c in X.columns], index=Xs.index).join(Xs)
    return imp.reset_index(drop=True), dep
