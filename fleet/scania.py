"""Imminent failure of Component X in Scania trucks (IDA 2024 Industrial Challenge data).

Classes by time to failure at a readout: 0 more than 48 time units, 1 48-24, 2 24-12, 3 12-6, 4 6-0.
Cost matrix of the challenge: a missed or late alarm costs 200-500, an early or needless one 7-10.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

COST = np.array([[0, 7, 8, 9, 10],
                 [200, 0, 7, 8, 9],
                 [300, 200, 0, 7, 8],
                 [400, 300, 200, 0, 7],
                 [500, 400, 300, 200, 0]], dtype=float)
WINDOWS = (48, 24, 12, 6)


def to_parquet(src: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    for name in ("train", "validation", "test"):
        con.execute(f"COPY (SELECT * FROM read_csv_auto('{(src / f'{name}_operational_readouts.csv').as_posix()}')) "
                    f"TO '{(out / f'{name}_readouts.parquet').as_posix()}' (FORMAT parquet)")


def class_from_tte(time_to_event: np.ndarray, repaired: np.ndarray) -> np.ndarray:
    """Label of a readout given time to the end of study; -1 when censored inside the last 48 units
    (the truck might still fail within the window, so the readout is left out of training)."""
    tte = np.asarray(time_to_event, dtype=float)
    rep = np.asarray(repaired).astype(bool)
    y = np.zeros(len(tte), dtype=int)
    y[rep & (tte <= 48)] = 1
    y[rep & (tte <= 24)] = 2
    y[rep & (tte <= 12)] = 3
    y[rep & (tte <= 6)] = 4
    y[~rep & (tte <= 48)] = -1
    return y


def add_features(r: pd.DataFrame) -> pd.DataFrame:
    """Counters and histograms are cumulative: keep the level, the level per unit of time in use, and
    the change per unit of time since the previous readout (recent usage)."""
    r = r.sort_values(["vehicle_id", "time_step"]).reset_index(drop=True)
    cols = [c for c in r.columns if c not in ("vehicle_id", "time_step")]
    ts = r["time_step"].clip(lower=1.0)
    per_t = r[cols].div(ts, axis=0).add_suffix("_per_t")
    d = r.groupby("vehicle_id")[cols + ["time_step"]].diff()
    rate = d[cols].div(d["time_step"].where(d["time_step"] > 0), axis=0).add_suffix("_recent")
    n_read = r.groupby("vehicle_id").cumcount().rename("n_readouts") + 1
    return pd.concat([r, per_t.astype("float32"), rate.astype("float32"), n_read], axis=1)


def specs(path: Path) -> pd.DataFrame:
    s = pd.read_csv(path)
    for c in s.columns[1:]:
        s[c] = s[c].str.replace("Cat", "", regex=False).astype("int16")
    return s


def train_table(feat: pd.DataFrame, tte: pd.DataFrame, spec: pd.DataFrame,
                neg_per_vehicle: int = 4, seed: int = 0) -> pd.DataFrame:
    """Every readout in the last 48 units before a repair, and up to neg_per_vehicle readouts more
    than 48 units before the repair or the end of study. feat comes from add_features."""
    f = feat.merge(tte, on="vehicle_id").merge(spec, on="vehicle_id", how="left")
    f["y"] = class_from_tte(f.length_of_study_time_step - f.time_step, f.in_study_repair)
    f = f[f.y >= 0]
    pos, neg = f[f.y > 0], f[f.y == 0]
    neg = neg.sample(frac=1.0, random_state=seed).groupby("vehicle_id").head(neg_per_vehicle)
    return pd.concat([pos, neg]).drop(columns=["length_of_study_time_step", "in_study_repair"]).reset_index(drop=True)


def draw_table(feat: pd.DataFrame, tte: pd.DataFrame, spec: pd.DataFrame, draws: int = 3, seed: int = 0) -> pd.DataFrame:
    """Mimic the validation and test files: one readout per truck taken at random as the 'present',
    repeated draws times. Readouts of non-repaired trucks inside the last 48 units count as class 0,
    as they would in practice (nobody knows yet)."""
    f = feat.merge(tte, on="vehicle_id")
    out = []
    for d in range(draws):
        pick = f.sample(frac=1.0, random_state=seed + d).groupby("vehicle_id").head(1).copy()
        y = class_from_tte(pick.length_of_study_time_step - pick.time_step, pick.in_study_repair)
        pick["y"] = np.where(y < 0, 0, y)
        pick["draw"] = d
        out.append(pick)
    t = pd.concat(out).merge(spec, on="vehicle_id", how="left")
    return t.drop(columns=["length_of_study_time_step", "in_study_repair"]).reset_index(drop=True)


def last_readout_table(readouts: pd.DataFrame, spec: pd.DataFrame) -> pd.DataFrame:
    f = add_features(readouts)
    f = f.groupby("vehicle_id").tail(1)
    return f.merge(spec, on="vehicle_id", how="left").reset_index(drop=True)


def total_cost(y_true, y_pred) -> float:
    return float(COST[np.asarray(y_true, int), np.asarray(y_pred, int)].sum())


def min_cost_class(proba: np.ndarray) -> np.ndarray:
    """Bayes decision: the class that minimises expected cost given class probabilities."""
    return np.argmin(proba @ COST, axis=1)


def alert_policy(p48: np.ndarray, threshold: float) -> np.ndarray:
    """Alert (predict class 4, an inspection now) when the probability of failure within 48 time
    units reaches the threshold, otherwise class 0."""
    return np.where(np.asarray(p48) >= threshold, 4, 0)


def threshold_curve(p48: np.ndarray, y_true: np.ndarray, grid=None) -> pd.DataFrame:
    grid = np.round(np.arange(0.0, 1.0001, 0.005), 3) if grid is None else grid
    y = np.asarray(y_true, int)
    rows = []
    for t in grid:
        pred = alert_policy(p48, t)
        row = {"threshold": float(t), "cost": total_cost(y, pred)}
        for k in range(5):
            row[f"alert_{k}"] = int(((pred == 4) & (y == k)).sum())
            row[f"quiet_{k}"] = int(((pred == 0) & (y == k)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("vehicle_id", "y", "class_label", "draw")]


def fit_models(tab: pd.DataFrame, draws: pd.DataFrame, seed: int = 0, folds: int = 5) -> dict:
    """Binary model for failure within 48 units and a 5-class model. Folds are grouped by vehicle;
    each fold's binary model scores the random-readout draws of its held-out trucks, which gives
    out-of-fold probabilities at the prevalence of the validation and test files, for the threshold."""
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold

    feats = feature_columns(tab)
    X, y, g = tab[feats], tab["y"].to_numpy(), tab["vehicle_id"].to_numpy()
    params = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.5, random_state=seed, verbose=-1)
    oof_bin, oof_draw = np.zeros(len(tab)), np.zeros(len(draws))
    for tr, va in GroupKFold(folds).split(X, y, g):
        b = lgb.LGBMClassifier(**params).fit(X.iloc[tr], (y[tr] > 0).astype(int))
        oof_bin[va] = b.predict_proba(X.iloc[va])[:, 1]
        held = draws.vehicle_id.isin(np.unique(g[va])).to_numpy()
        oof_draw[held] = b.predict_proba(draws.loc[held, feats])[:, 1]
    binary = lgb.LGBMClassifier(**params).fit(X, (y > 0).astype(int))
    multi = lgb.LGBMClassifier(objective="multiclass", **params).fit(X, y)
    return {"features": feats, "binary": binary, "multi": multi, "oof_bin": oof_bin, "oof_draw": oof_draw}


def best_threshold(curve: pd.DataFrame) -> float:
    return float(curve.loc[curve.cost.idxmin(), "threshold"])
