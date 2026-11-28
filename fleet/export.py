"""results/ -> results/site.json (the data file of the case-study app) and the example images."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import camera as cam
from .savings import BEHAVIOURS


def r(x, n=4):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


def example_trips(t: pd.DataFrame, pred: np.ndarray, work: Path, k: int = 10, max_points: int = 360) -> list[dict]:
    """Out-of-time trips of 4 to 15 km spread over the range of hard braking, with the speed trace,
    the GPS path (relative, no map), the events and the model's consumption next to the measured one."""
    te = t.assign(pred=pred)
    te = te[te.dist_km.between(4, 15)].sort_values("harsh_brake_per_100km")
    idx = np.linspace(0, len(te) - 1, k).round().astype(int)
    pick = te.iloc[idx]
    con = duckdb.connect(str(work / "fleet.duckdb"), read_only=True)
    out = []
    for _, row in pick.iterrows():
        s = con.execute("""select ts_s, speed_kmh, lat, lon, accel_ms2, brake_onset, accel_onset, idle_s
                           from ved_steps where trip_key = ? order by ts_s""", [row.trip_key]).df()
        s["t"] = s.ts_s - s.ts_s.iloc[0]
        step = max(1, int(np.ceil(len(s) / max_points)))
        d = s.iloc[::step]
        lat0, lon0 = float(s.lat.mean()), float(s.lon.mean())
        x = (d.lon - lon0) * 111.32 * np.cos(np.radians(lat0))      # km east
        y = (d.lat - lat0) * 110.57                                 # km north
        ev = s[s.brake_onset | s.accel_onset]
        out.append({
            "id": row.trip_key, "date": str(row.date.date()), "dist_km": r(row.dist_km, 2),
            "duration_min": r(row.duration_min, 1), "l100": r(row.l_per_100km, 2), "pred_l100": r(row.pred, 2),
            "harsh_brake_per_100km": r(row.harsh_brake_per_100km, 1), "harsh_accel_per_100km": r(row.harsh_accel_per_100km, 1),
            "idle_share": r(row.idle_share, 3), "overspeed_share": r(row.overspeed_share, 3), "oat": r(row.oat_day, 1),
            "share_highway": r(row.share_highway, 3),
            "t": [r(v, 1) for v in d.t], "v": [r(v, 1) for v in d.speed_kmh],
            "x": [r(v, 3) for v in x], "y": [r(v, 3) for v in y],
            "events": [{"t": r(e.t, 1), "type": "brake" if e.brake_onset else "accel",
                        "a": r(e.accel_ms2, 2), "x": r((e.lon - lon0) * 111.32 * np.cos(np.radians(lat0)), 3),
                        "y": r((e.lat - lat0) * 110.57, 3)} for e in ev.itertuples()],
        })
    return out


def camera_examples(results: Path, out_dir: Path, per_class: int = 1) -> list[dict]:
    """One image per class from the blocks the exported model never saw, centre-cropped to 224 px."""
    from PIL import Image, ImageOps

    idx = pd.read_csv(results / "camera_index.csv")
    summ = json.loads((results / "camera_summary.json").read_text())
    data_root = Path(summ["image_root"])
    held = set(summ["export_heldout"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ex = []
    for k, c in enumerate(cam.CLASSES):
        rows = idx[(idx.label == k) & idx.index.isin(held)].head(per_class)
        for i, row in enumerate(rows.itertuples()):
            im = ImageOps.exif_transpose(Image.open(data_root / row.file)).convert("RGB")
            w, h = im.size
            s = 256 / min(w, h)
            im = im.resize((round(w * s), round(h * s)), Image.BILINEAR)
            w, h = im.size
            im = im.crop(((w - 224) // 2, (h - 224) // 2, (w - 224) // 2 + 224, (h - 224) // 2 + 224))
            name = f"example_{c}_{i}.jpg"
            im.save(out_dir / name, quality=85)
            ex.append({"file": name, "label": c, "source": row.file})
    return ex


def build_site(results: Path, work: Path) -> Path:
    from .cli import load_trips
    from .drive import out_of_time

    drive = json.loads((results / "drive_summary.json").read_text())
    panel = pd.read_csv(results / "drive_panel.csv", index_col=0)
    shap = pd.read_csv(results / "drive_shap_importance.csv")
    anp = json.loads((results / "anp_diesel.json").read_text())
    sc = json.loads((results / "scania_summary.json").read_text())
    curve = pd.read_csv(results / "scania_threshold_validation.csv")
    eyes_s = json.loads((results / "eyes_summary.json").read_text())
    eyes_pp = pd.read_csv(results / "eyes_per_person.csv")
    cross = results / "eyes_cross_camera.json"

    t = load_trips()
    oot = out_of_time(t)
    trips = example_trips(oot["test"], oot["pred"], work)

    site = {
        "drive": {
            "trips": drive["trips"], "vehicles": drive["vehicles"], "mean_l100": r(drive["mean_l100"], 3),
            "date_min": drive["date_min"], "date_max": drive["date_max"],
            "effects": {b: r(drive["effects_relative"][b], 7) for b in BEHAVIOURS},
            "reference": {b: r(drive["reference_profile"][b], 4) for b in BEHAVIOURS},
            "p90": {b: r(drive["p90_profile"][b], 4) for b in BEHAVIOURS},
            "panel": [{"term": k, "coef": r(v.coef, 6), "se": r(v.se, 6), "rel": r(v.relative_per_unit, 7)}
                      for k, v in panel.iterrows()],
            "shap": [{"feature": f, "value": r(v, 4)} for f, v in zip(shap.feature, shap.mean_abs_shap)],
            "mae": {"vehicle_mean": r(drive["mae_vehicle_mean"], 3), "fe_panel": r(drive["mae_fe_panel"], 3),
                    "gbm": r(drive["mae_gbm"], 3)},
            "n_train": drive["n_train"], "n_test": drive["n_test"],
            "cv_week": r(drive["cv_week"], 4), "cv_between": r(drive["cv_between_same_model"], 4),
        },
        "anp": anp,
        "trips": trips,
        "scania": {**{k: v for k, v in sc.items()},
                   "curve": curve.round(3).to_dict(orient="list")},
        "eyes": eyes_s | {"people_errors": [{"tpr": r(p.tpr, 4), "fpr": r(p.fpr, 4), "n": int(p.n)}
                                            for p in eyes_pp.sort_values("fpr").itertuples()]}
                | ({"cross_camera": json.loads(cross.read_text())} if cross.exists() else {}),
    }
    out = results / "site.json"
    out.write_text(json.dumps(site, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return out
