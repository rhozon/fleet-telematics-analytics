"""Command line: python -m fleet.cli <step>. Paths come from environment variables (defaults in
parentheses): FLEET_DATA (C:/Users/rodri/data), FLEET_WORK (FLEET_DATA/fleet-work), FLEET_MLFLOW
(sqlite in FLEET_DATA/fleet-mlflow). Results land in results/."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("FLEET_DATA", "C:/Users/rodri/data"))
WORK = Path(os.environ.get("FLEET_WORK", DATA / "fleet-work"))
RESULTS = ROOT / "results"


@contextmanager
def mlflow_run(name: str):
    import mlflow

    uri = os.environ.get("FLEET_MLFLOW", "sqlite:///" + (DATA / "fleet-mlflow" / "mlflow.db").as_posix())
    if uri.startswith("sqlite:///"):
        Path(uri[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("fleet-telematics")
    with mlflow.start_run(run_name=name):
        yield mlflow


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def cmd_ved(_):
    from .ved import raw_to_parquet, static_to_parquet

    ved = DATA / "ved"
    static_to_parquet([ved / "VED_Static_Data_ICE&HEV.xlsx", ved / "VED_Static_Data_PHEV&EV.xlsx"], WORK / "vehicles.parquet")
    n = raw_to_parquet((ved / "dynamic" / "*.csv").as_posix(), WORK / "ved_raw.parquet")
    print("samples", n)
    env = dict(os.environ, FLEET_RAW=(WORK / "ved_raw.parquet").as_posix(),
               FLEET_VEHICLES=(WORK / "vehicles.parquet").as_posix(), FLEET_DUCKDB=(WORK / "fleet.duckdb").as_posix())
    dbt = Path(sys.executable).parent / ("dbt.exe" if os.name == "nt" else "dbt")
    subprocess.run([str(dbt), "build", "--profiles-dir", "."], cwd=ROOT / "dbt", env=env, check=True)


def load_trips() -> pd.DataFrame:
    import duckdb

    from .drive import clean_trips

    con = duckdb.connect(str(WORK / "fleet.duckdb"), read_only=True)
    trips = con.sql("select * from trip_features").df()
    return clean_trips(trips, pd.read_parquet(WORK / "vehicles.parquet"))


def cmd_drive(_):
    from .drive import BEHAVIOURS, fe_panel, out_of_time, shap_summary

    t = load_trips()
    panel = fe_panel(t)
    tab = panel.table()
    tab.to_csv(RESULTS / "drive_panel.csv", float_format="%.6g")
    oot = out_of_time(t)
    imp, dep = shap_summary(oot["model"], oot["test"][oot["features"]])
    imp.to_csv(RESULTS / "drive_shap_importance.csv", index=False, float_format="%.5g")
    dep.to_parquet(WORK / "drive_shap_dependence.parquet")
    # week-to-week and between-vehicle variation of consumption, for the experiment planner
    wk = t.assign(week=t.day // 7).groupby(["veh_id", "week"]).agg(l100=("l_per_100km", "mean"), n=("trip", "size"))
    wk = wk[wk.n >= 3].reset_index()
    vm = wk.groupby("veh_id").l100.agg(["mean", "std", "size"])
    vm = vm[vm["size"] >= 4]
    cv_week = float((vm["std"] / vm["mean"]).median())
    vmeta = t.drop_duplicates("veh_id").set_index("veh_id")[["displacement_l"]]
    vv = vm.join(vmeta).dropna(subset=["displacement_l"])
    # spread of vehicle means among cars with the same engine size (a fleet of one model is closer
    # to this than to the raw spread across all VED cars)
    resid = vv["mean"] / vv.groupby("displacement_l")["mean"].transform("mean")
    groups = vv.groupby("displacement_l").size()
    keep = vv["displacement_l"].isin(groups[groups >= 3].index)
    cv_between = float(resid[keep].std())
    ref = {b: float(t[b].median()) for b in BEHAVIOURS}
    summary = {
        "trips": int(len(t)), "vehicles": int(t.veh_id.nunique()), "mean_l100": float(t.l_per_100km.mean()),
        "date_min": str(t.date.min().date()), "date_max": str(t.date.max().date()),
        "reference_profile": ref,
        "p90_profile": {b: float(t[b].quantile(0.9)) for b in BEHAVIOURS},
        "p10_profile": {b: float(t[b].quantile(0.1)) for b in BEHAVIOURS},
        "effects_relative": {b: float(tab.loc[b, "relative_per_unit"]) for b in BEHAVIOURS},
        "cv_week": cv_week, "cv_between_same_model": cv_between, "n_vehicles_cv": int(len(vm)),
        **oot["metrics"],
    }
    save_json(summary, RESULTS / "drive_summary.json")
    with mlflow_run("drive-fuel") as mf:
        mf.log_params({"split_day": 273, "model": "lightgbm-l1", "features": len(oot["features"])})
        mf.log_metrics({k: v for k, v in oot["metrics"].items() if isinstance(v, float)})
        mf.log_artifact(str(RESULTS / "drive_panel.csv"))
    print(json.dumps(summary, indent=1, default=float))


def cmd_scania(_):
    from sklearn.metrics import roc_auc_score

    from . import scania as sc

    src, w = DATA / "scania-componentx" / "data", WORK / "scania"
    if not (w / "train_readouts.parquet").exists():
        sc.to_parquet(src, w)
    tte = pd.read_csv(src / "train_tte.csv")
    feat = sc.add_features(pd.read_parquet(w / "train_readouts.parquet"))
    spec_tr = sc.specs(src / "train_specifications.csv")
    tab = sc.train_table(feat, tte, spec_tr)
    draws = sc.draw_table(feat, tte, spec_tr, draws=3)
    del feat
    fm = sc.fit_models(tab, draws)
    curve_oof = sc.threshold_curve(fm["oof_draw"], draws.y.to_numpy())
    t_star = sc.best_threshold(curve_oof)
    va = sc.last_readout_table(pd.read_parquet(w / "validation_readouts.parquet"), sc.specs(src / "validation_specifications.csv"))
    va = va.merge(pd.read_csv(src / "validation_labels.csv"), on="vehicle_id")
    y = va.class_label.to_numpy()
    pb = fm["binary"].predict_proba(va[fm["features"]])[:, 1]
    pm = fm["multi"].predict_proba(va[fm["features"]])
    curve_val = sc.threshold_curve(pb, y)
    at = curve_val[np.isclose(curve_val.threshold, t_star)].iloc[0]
    imp = pd.DataFrame({"feature": fm["features"], "gain": fm["binary"].booster_.feature_importance("gain")})
    imp = imp.sort_values("gain", ascending=False).head(20)
    imp.to_csv(RESULTS / "scania_importance.csv", index=False, float_format="%.5g")
    curve_val.to_csv(RESULTS / "scania_threshold_validation.csv", index=False)
    curve_oof.to_csv(RESULTS / "scania_threshold_oof.csv", index=False)
    summary = {
        "train_rows": int(len(tab)), "train_trucks": int(tab.vehicle_id.nunique()),
        "trucks_repaired": int(tte.in_study_repair.sum()), "trucks_total": int(len(tte)),
        "auc_oof_rows": float(roc_auc_score(tab.y > 0, fm["oof_bin"])),
        "auc_oof_draws": float(roc_auc_score(draws.y > 0, fm["oof_draw"])),
        "auc_validation": float(roc_auc_score(y > 0, pb)),
        "threshold": t_star, "validation_trucks": int(len(y)),
        "validation_class_counts": {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "cost_at_threshold": float(at.cost), "cost_all_quiet": sc.total_cost(y, np.zeros_like(y)),
        "cost_all_alert": sc.total_cost(y, np.full_like(y, 4)),
        "cost_bayes_multiclass": sc.total_cost(y, sc.min_cost_class(pm)),
        "cost_best_hindsight": float(curve_val.cost.min()),
        "threshold_best_hindsight": float(curve_val.loc[curve_val.cost.idxmin(), "threshold"]),
        "alerts_at_threshold": int(sum(at[f"alert_{k}"] for k in range(5))),
        "caught_at_threshold": int(sum(at[f"alert_{k}"] for k in range(1, 5))),
        "positives_validation": int((y > 0).sum()),
    }
    save_json(summary, RESULTS / "scania_summary.json")
    with open(WORK / "scania_models.pkl", "wb") as fh:
        pickle.dump({"features": fm["features"], "binary": fm["binary"], "multi": fm["multi"]}, fh)
    with mlflow_run("scania-component-x") as mf:
        mf.log_params({"threshold": t_star, "neg_per_vehicle": 4, "draws": 3})
        mf.log_metrics({k: v for k, v in summary.items() if isinstance(v, float)})
    print(json.dumps(summary, indent=1))


def cmd_camera(args):
    """Images decoded once (centre crop and args.aug random crops each); the frozen backbone runs
    once; the head is trained per fold of a 5-fold split grouped by capture block, which gives
    out-of-fold predictions for every image, then once on all images for the exported model."""
    import torch
    from sklearn.metrics import confusion_matrix, f1_score
    from sklearn.model_selection import GroupKFold

    from . import camera as cam

    root = DATA / "driver-behavior-mendeley"
    out = WORK / "camera"
    out.mkdir(parents=True, exist_ok=True)
    df = cam.index_images(root)
    df.drop(columns=["path"]).assign(file=df.path.map(lambda p: Path(p).parent.name + "/" + Path(p).name)).to_csv(
        RESULTS / "camera_index.csv", index=False)
    cache = out / f"tensors_aug{args.aug}.npz"
    if cache.exists():
        z = np.load(cache)
        Xc, Xa, owner = z["Xc"], z["Xa"], z["owner"]
    else:
        Xc, _ = cam.cache_tensors(df, n_aug=0)
        Xa, _ = cam.cache_tensors(df, n_aug=args.aug, seed=0)
        owner = np.repeat(np.arange(len(df)), args.aug)
        np.savez(cache, Xc=Xc, Xa=Xa, owner=owner)
    y = df.label.to_numpy()
    model, backbone, head0 = cam.split_model()
    probe = cam.linear_probe(cam.split_model()[0].features, Xc, y, df.block.to_numpy())
    Zc, Za = cam.embed(backbone, Xc), cam.embed(backbone, Xa)
    oof = np.zeros((len(df), len(cam.CLASSES)))
    folds = list(GroupKFold(5).split(Xc, y, df.block))
    heads = []
    for tr, te in folds:
        rows = np.isin(owner, tr)
        h = cam.train_head(head0, Za[rows], y[owner[rows]], epochs=args.epochs)
        oof[te] = cam.head_probs(h, Zc[te])
        heads.append(h)
    # the exported model is the fold model whose held-out blocks cover the most classes, so the
    # example images on the page and the int8 check are images that model never saw
    f = max(range(5), key=lambda i: (len(np.unique(y[folds[i][1]])), len(folds[i][1])))
    head, held = heads[f], folds[f][1]
    # put the trained head back into the full MobileNetV2 for export
    model.features[cam.FROZEN:].load_state_dict(head[0].state_dict())
    model.classifier.load_state_dict(head[3].state_dict())
    model.eval()
    with torch.no_grad():
        full = torch.softmax(model(torch.from_numpy(Xc[:8])), 1).numpy()
    assert np.allclose(full, cam.head_probs(head, Zc[:8]), atol=1e-5)
    fp32, int8 = out / "driver_fp32.onnx", out / "driver_int8.onnx"
    cam.export_onnx(model, fp32)
    rng = np.random.default_rng(0)
    cam.quantize_int8(fp32, int8, Xa[rng.choice(len(Xa), 100, replace=False)])
    p32, p8 = cam.onnx_probs(fp32, Xc[held]), cam.onnx_probs(int8, Xc[held])
    pred = oof.argmax(1)
    maj = sum(int((y[te] == np.bincount(y[tr]).argmax()).sum()) for tr, te in folds) / len(df)
    summary = {
        "images": int(len(df)), "blocks": int(df.block.nunique()), "folds": 5,
        "classes": list(cam.CLASSES),
        "class_counts": {c: int((y == k).sum()) for k, c in enumerate(cam.CLASSES)},
        "cv_accuracy": float((pred == y).mean()), "cv_macro_f1": float(f1_score(y, pred, average="macro")),
        "cv_recall": {c: float((pred[y == k] == k).mean()) for k, c in enumerate(cam.CLASSES)},
        "cv_confusion": confusion_matrix(y, pred, labels=range(5)).tolist(),
        "majority_baseline": float(maj), "linear_probe": probe,
        "classes_by_block": df.groupby("block").cls.value_counts().unstack(fill_value=0).to_dict(orient="index"),
        "export_fold": int(f), "export_heldout": [int(i) for i in held],
        "export_heldout_accuracy_fp32": float((p32.argmax(1) == y[held]).mean()),
        "export_heldout_accuracy_int8": float((p8.argmax(1) == y[held]).mean()),
        "agreement_int8_fp32": float((p8.argmax(1) == p32.argmax(1)).mean()),
        "max_abs_prob_diff_int8": float(np.abs(p8 - p32).max()),
        "size_fp32_mb": fp32.stat().st_size / 1e6, "size_int8_mb": int8.stat().st_size / 1e6,
        "latency_fp32": cam.latency_ms(fp32), "latency_int8": cam.latency_ms(int8),
        "epochs": args.epochs, "aug_per_image": args.aug, "image_root": root.as_posix(),
        "oof_correct": [int(v) for v in (pred == y)],
    }
    save_json(summary, RESULTS / "camera_summary.json")
    tasks = cam.uncertainty_sample([Path(p).parent.name + "/" + Path(p).name for p in df.path], oof, k=25)
    save_json(tasks, ROOT / "labeling" / "next_batch_example.json")
    with mlflow_run("camera-mobilenetv2") as mf:
        mf.log_params({"epochs": args.epochs, "aug": args.aug, "folds": 5, "frozen_blocks": cam.FROZEN})
        mf.log_metrics({"cv_accuracy": summary["cv_accuracy"], "cv_macro_f1": summary["cv_macro_f1"],
                        "latency_int8_ms": summary["latency_int8"]["median_ms"]})
    print(json.dumps({k: v for k, v in summary.items() if k not in ("oof_correct", "export_heldout")}, indent=1))


def cmd_eyes(args):
    """Eye state on the MRL Eye Dataset: out-of-fold predictions from five folds grouped by person,
    a pixel logistic-regression baseline on the same folds (and on random folds, to measure the leak),
    error rates per person, the model trained on everyone exported to ONNX and int8."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    from . import camera as cam
    from . import eyes

    zip_path = DATA / "mrl-eye" / "mrlEyes_2018_01.zip"
    out = WORK / "eyes"
    out.mkdir(parents=True, exist_ok=True)
    df = eyes.index_mrl(zip_path)
    cache = out / f"mrl_{eyes.SIZE}.npy"
    if cache.exists():
        X = np.load(cache)
    else:
        X = eyes.load_mrl(zip_path, list(df.member))
        np.save(cache, X)
    y = df.open.to_numpy()                       # 1 open, 0 closed; the models score P(closed)
    closed = 1 - y
    folds = eyes.subject_folds(df.subject.to_numpy(), k=5)
    oof = np.zeros(len(df))
    sub_rng = np.random.default_rng(1)

    def subsample(idx):                          # consecutive video frames are near copies
        return idx if len(idx) <= args.max_train else np.sort(sub_rng.choice(idx, args.max_train, replace=False))

    for i, (tr, te) in enumerate(folds):
        tr = subsample(tr)
        m = eyes.train(X[tr], y[tr], epochs=args.epochs, seed=i)
        oof[te] = eyes.prob_closed(m, X[te])
        print(f"fold {i}: {df.subject.iloc[te].nunique()} people, AUC {roc_auc_score(closed[te], oof[te]):.4f}", flush=True)
    base_subj = eyes.pixel_baseline(X, y, folds)
    rand = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    base_rand = eyes.pixel_baseline(X, y, rand)

    def rates(p, mask=None, t=0.5):
        mask = np.ones(len(p), bool) if mask is None else mask
        c, hit = closed[mask], p[mask] >= t
        return {"n": int(mask.sum()), "accuracy": float((hit == c.astype(bool)).mean()),
                "tpr": float(hit[c == 1].mean()) if (c == 1).any() else None,
                "fpr": float(hit[c == 0].mean()) if (c == 0).any() else None}

    per_subject = []
    for s, g in df.groupby("subject"):
        r = rates(oof, df.subject.eq(s).to_numpy())
        if r["tpr"] is not None and r["fpr"] is not None:
            per_subject.append({"subject": s, **r, "measured_at_10pct": eyes.measured_perclos(0.10, r["tpr"], r["fpr"])})
    ps = pd.DataFrame(per_subject)
    ps.to_csv(RESULTS / "eyes_per_person_all.csv", index=False)
    np.save(out / "oof_prob_closed.npy", oof)
    kept, per_person = eyes.person_summary(ps, df)
    breakdown = {}
    for col, labels in (("glasses", {0: "no", 1: "yes"}), ("reflections", {0: "none", 1: "low", 2: "high"}),
                        ("good_light", {0: "bad", 1: "good"}), ("sensor", {1: "RealSense SR300", 2: "IDS", 3: "Aptina"})):
        breakdown[col] = {labels[v]: rates(oof, df[col].eq(v).to_numpy()) for v in sorted(df[col].unique())}

    all_idx = subsample(np.arange(len(df)))
    final = eyes.train(X[all_idx], y[all_idx], epochs=args.epochs, seed=99)
    fp32, int8 = out / "eyes_fp32.onnx", out / "eyes_int8.onnx"
    eyes.export_onnx(final, fp32)
    rng = np.random.default_rng(0)
    calib = eyes._batch(X, rng.choice(len(X), 200, replace=False), None).numpy()
    cam.quantize_int8(fp32, int8, calib)
    chk = rng.choice(len(X), 2000, replace=False)
    pt, p32, p8 = eyes.prob_closed(final, X[chk]), eyes.onnx_prob_closed(fp32, X[chk]), eyes.onnx_prob_closed(int8, X[chk])
    assert np.allclose(pt, p32, atol=1e-4)
    overall = rates(oof)
    summary = {
        "images": int(len(df)), "people": int(df.subject.nunique()), "closed_share": float(closed.mean()),
        "folds": 5, "epochs": args.epochs, "size": eyes.SIZE, "max_train": args.max_train,
        "cnn": {"auc": float(roc_auc_score(closed, oof)), **overall},
        "pixel_baseline_by_person": {"auc": float(roc_auc_score(closed, base_subj)), **rates(base_subj)},
        "pixel_baseline_random_folds": {"auc": float(roc_auc_score(closed, base_rand)), **rates(base_rand)},
        "per_person": per_person,
        "breakdown": breakdown,
        "int8_agreement": float(((p8 >= 0.5) == (p32 >= 0.5)).mean()),
        "int8_max_abs_diff": float(np.abs(p8 - p32).max()),
        "size_fp32_kb": fp32.stat().st_size / 1e3, "size_int8_kb": int8.stat().st_size / 1e3,
        "latency_fp32": eyes.latency_ms(fp32), "latency_int8": eyes.latency_ms(int8),
    }
    save_json(summary, RESULTS / "eyes_summary.json")
    kept.to_csv(RESULTS / "eyes_per_person.csv", index=False)
    with mlflow_run("eyes-mrl-cnn") as mf:
        mf.log_params({"epochs": args.epochs, "size": eyes.SIZE, "folds": 5})
        mf.log_metrics({"auc": summary["cnn"]["auc"], "tpr": overall["tpr"], "fpr": overall["fpr"],
                        "latency_int8_ms": summary["latency_int8"]["median_ms"]})
    print(json.dumps({k: v for k, v in summary.items() if k != "breakdown"}, indent=1))


def cmd_eyes_cross(_):
    """The deployed int8 eye model (trained on infrared MRL images only) on a different camera: the
    Raspberry Pi 5 visible-light frames. The crop size and the decision threshold are chosen on the
    dataset's training frames; everything is reported on its testing frames (same three people,
    other frames: the situation of a per-driver calibration)."""
    import io
    import zipfile

    from PIL import Image
    from sklearn.metrics import roc_auc_score

    from . import eyes

    root = DATA / "rpi-drowsiness"
    boxes = eyes.rpi_eye_boxes(json.loads((root / "info.labels").read_text(encoding="utf-8")))
    int8 = WORK / "eyes" / "eyes_int8.onnx"
    grey = {}
    for split in ("training", "testing"):
        with zipfile.ZipFile(root / f"{split}.zip") as z:
            for pth in boxes.loc[boxes.split == split, "path"].unique():
                grey[pth] = np.asarray(Image.open(io.BytesIO(z.read(pth))).convert("L"))

    def scores(df, scale):
        X = np.stack([eyes.resize_grey(eyes.crop_box(grey[r.path], r.x, r.y, r.w, r.h, scale)) for r in df.itertuples()])
        return eyes.onnx_prob_closed(int8, X)

    tr, te = boxes[boxes.split == "training"], boxes[boxes.split == "testing"]
    scales = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.4]
    auc_tr = {s: float(roc_auc_score(1 - tr.open, scores(tr, s))) for s in scales}
    s_best = max(auc_tr, key=auc_tr.get)
    p_tr, p_te = scores(tr, s_best), scores(te, s_best)
    t_cal = eyes.balanced_threshold(p_tr, 1 - tr.open.to_numpy())
    c_te = 1 - te.open.to_numpy()

    def rates(p, c, t):
        hit = p >= t
        return {"tpr": float(hit[c == 1].mean()), "fpr": float(hit[c == 0].mean()), "accuracy": float((hit == (c == 1)).mean())}

    raw, cal = rates(p_te, c_te, 0.5), rates(p_te, c_te, t_cal)
    out = {
        "boxes_training": {"closed": int((tr.open == 0).sum()), "open": int((tr.open == 1).sum())},
        "boxes_testing": {"closed": int(c_te.sum()), "open": int((1 - c_te).sum())},
        "people": sorted(boxes.person.unique().tolist()),
        "auc_training_by_scale": auc_tr, "crop_scale": s_best,
        "auc_testing": float(roc_auc_score(c_te, p_te)),
        "threshold_default": 0.5, "rates_default": raw,
        "threshold_calibrated": t_cal, "rates_calibrated": cal,
        "measured_at_10pct_default": eyes.measured_perclos(0.10, raw["tpr"], raw["fpr"]),
        "measured_at_10pct_calibrated": eyes.measured_perclos(0.10, cal["tpr"], cal["fpr"]),
        "per_person_testing": {pp: {"closed": int((g.open == 0).sum()), "open": int((g.open == 1).sum()),
                                    **rates(p_te[(te.person == pp).to_numpy()], c_te[(te.person == pp).to_numpy()], t_cal)}
                               for pp, g in te.groupby("person")},
    }
    save_json(out, RESULTS / "eyes_cross_camera.json")
    print(json.dumps({k: v for k, v in out.items() if k != "per_person_testing"}, indent=1))


def cmd_anp(_):
    from .anp import diesel_summary, read_weekly

    s = diesel_summary(read_weekly(DATA / "anp" / "diesel-resale" / "semanal-estados-desde-2013.xlsx"))
    save_json(s, RESULTS / "anp_diesel.json")
    print(s["week_end"], s["national"])


def cmd_export(_):
    from .export import build_site

    out = build_site(RESULTS, WORK)
    print("wrote", out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fleet")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ved", "drive", "scania", "anp", "export", "eyes-cross"):
        sub.add_parser(name)
    c = sub.add_parser("camera")
    c.add_argument("--epochs", type=int, default=15)
    c.add_argument("--aug", type=int, default=4)
    e = sub.add_parser("eyes")
    e.add_argument("--epochs", type=int, default=6)
    e.add_argument("--max-train", type=int, default=25000)
    a = ap.parse_args(argv)
    RESULTS.mkdir(exist_ok=True)
    {"ved": cmd_ved, "drive": cmd_drive, "scania": cmd_scania, "camera": cmd_camera, "eyes": cmd_eyes,
     "eyes-cross": cmd_eyes_cross, "anp": cmd_anp, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
