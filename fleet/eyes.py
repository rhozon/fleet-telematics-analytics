"""In-cab camera, version 2: eye state (open or closed) on infrared eye crops, and PERCLOS.

Training data: the MRL Eye Dataset (Fusek, 2018), 84,898 infrared eye images of 37 people, each named
with the subject id and the annotations (glasses, eye state, reflections, lighting, sensor). Every
evaluation keeps a person entirely on one side of the split. Out-of-camera check: the Annotated
Drowsiness Detection Dataset captured with a Raspberry Pi 5 (Mendeley Data, CC BY 4.0).

PERCLOS (percentage of eyelid closure) is the share of time the eyes are closed in a moving window,
the measure most used in drowsiness research. A classifier with a true positive rate TPR on closed
eyes and a false positive rate FPR on open eyes measures p * TPR + (1 - p) * FPR instead of the true
share p, which is why the error rates matter more than the accuracy.
"""
from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SIZE = 48
FIELDS = ("subject", "image", "female", "glasses", "open", "reflections", "good_light", "sensor")


# ---------------------------------------------------------------------------------- data

def parse_mrl_name(name: str) -> dict:
    """s0012_00123_1_1_0_2_0_03.png -> subject, image number, female, glasses, open, reflections,
    good lighting, sensor (1 RealSense SR300, 2 IDS, 3 Aptina)."""
    parts = Path(name).stem.split("_")
    return {"subject": parts[0], "image": int(parts[1]), "female": int(parts[2]), "glasses": int(parts[3]),
            "open": int(parts[4]), "reflections": int(parts[5]), "good_light": int(parts[6]),
            "sensor": int(parts[7])}


def index_mrl(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".png"))
    return pd.DataFrame([{"member": n, **parse_mrl_name(n)} for n in names])


def resize_grey(img, size: int = SIZE) -> np.ndarray:
    """Any grey or RGB image (array or PIL) -> size x size uint8, bilinear."""
    from PIL import Image

    im = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))
    return np.asarray(im.convert("L").resize((size, size), Image.BILINEAR), dtype=np.uint8)


def to_tensor(img, size: int = SIZE) -> np.ndarray:
    """Grey image -> (1, size, size) float32 in [-1, 1]; the browser applies the same scaling."""
    a = resize_grey(img, size).astype(np.float32) / 255.0
    return ((a - 0.5) / 0.5)[None]


def load_mrl(zip_path: Path, members: list[str], size: int = SIZE) -> np.ndarray:
    """All images resized once to (N, size, size) uint8."""
    from PIL import Image

    out = np.empty((len(members), size, size), dtype=np.uint8)
    with zipfile.ZipFile(zip_path) as z:
        for i, m in enumerate(members):
            out[i] = resize_grey(Image.open(io.BytesIO(z.read(m))), size)
    return out


# Indonesian: open eye, closed eye (the image labels use "terpejam", the video annotations "tertutup")
RPI_STATE = {"mata_terbuka": 1, "mata_terpejam": 0, "mata_tertutup": 0}


def rpi_eye_boxes(labels: dict) -> pd.DataFrame:
    """Eye boxes of the Raspberry Pi 5 dataset (Edge Impulse info.labels): one row per eye with the
    split, the person (last part of the frame name) and the state; yawning boxes are left out."""
    rows = []
    for f in labels["files"]:
        person = Path(f["name"]).stem.split("_")[-1]
        for b in f.get("boundingBoxes", []):
            if b["label"] in RPI_STATE:
                rows.append({"path": f["path"], "split": f["category"], "person": person, "open": RPI_STATE[b["label"]],
                             "x": int(b["x"]), "y": int(b["y"]), "w": int(b["width"]), "h": int(b["height"])})
    return pd.DataFrame(rows)


def crop_box(img: np.ndarray, x: int, y: int, w: int, h: int, scale: float) -> np.ndarray:
    """Square crop centred on the box, side = scale x the longer side, padded with zeros outside the image."""
    side = int(round(scale * max(w, h)))
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    out = np.zeros((side, side), dtype=img.dtype)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(img.shape[1], x0 + side), min(img.shape[0], y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def subject_folds(subjects: np.ndarray, k: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import GroupKFold

    return [(tr, te) for tr, te in GroupKFold(k).split(np.zeros(len(subjects)), groups=subjects)]


# --------------------------------------------------------------------------------- model

def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def EyeNet():
    """Four 3x3 conv blocks (16-32-64-64 channels) with batch norm, global average pooling and a
    linear layer: about 60 thousand weights, small enough for a dashboard camera."""
    torch, nn = _torch()

    def block(i, o, pool=True):
        layers = [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
        return layers + ([nn.MaxPool2d(2)] if pool else [])

    return nn.Sequential(*block(1, 16), *block(16, 32), *block(32, 64), *block(64, 64, pool=False),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, 2))


def _batch(X_u8: np.ndarray, idx: np.ndarray, rng: np.random.Generator | None):
    torch, _ = _torch()
    x = X_u8[idx].astype(np.float32) / 255.0
    if rng is not None:                                   # augmentation: flip, contrast, brightness, shift
        flip = rng.random(len(idx)) < 0.5
        x[flip] = x[flip, :, ::-1]
        x = x * rng.uniform(0.7, 1.3, (len(idx), 1, 1)) + rng.uniform(-0.15, 0.15, (len(idx), 1, 1))
        dx, dy = rng.integers(-3, 4, 2)
        x = np.roll(x, (int(dy), int(dx)), axis=(1, 2))
        x = np.clip(x, 0, 1)
    return torch.from_numpy(((x - 0.5) / 0.5)[:, None].astype(np.float32))


def train(X_u8: np.ndarray, y: np.ndarray, epochs: int = 6, seed: int = 0, batch: int = 256, lr: float = 3e-3):
    torch, nn = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = EyeNet()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(y) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss()
    yt = torch.from_numpy(y.astype(np.int64))
    for _ in range(epochs):
        m.train()
        for idx in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y) / batch))):
            opt.zero_grad()
            loss_fn(m(_batch(X_u8, idx, rng)), yt[idx]).backward()
            opt.step()
            sched.step()
    m.eval()
    return m


def prob_closed(m, X_u8: np.ndarray, batch: int = 1024) -> np.ndarray:
    torch, _ = _torch()
    out = []
    with torch.no_grad():
        for idx in np.array_split(np.arange(len(X_u8)), max(1, int(np.ceil(len(X_u8) / batch)))):
            out.append(torch.softmax(m(_batch(X_u8, idx, None)), 1)[:, 0].numpy())
    return np.concatenate(out)


def export_onnx(m, path: Path) -> None:
    torch, _ = _torch()
    m.eval()
    torch.onnx.export(m, torch.zeros(1, 1, SIZE, SIZE), str(path), input_names=["input"], output_names=["logits"],
                      opset_version=17, dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}}, dynamo=False)


def onnx_prob_closed(path: Path, X_u8: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    z = s.run(None, {"input": _batch(X_u8, np.arange(len(X_u8)), None).numpy()})[0]
    z = np.exp(z - z.max(1, keepdims=True))
    return (z / z.sum(1, keepdims=True))[:, 0]


def latency_ms(path: Path, n: int = 200, threads: int = 1) -> dict:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x = np.zeros((1, 1, SIZE, SIZE), dtype=np.float32)
    for _ in range(10):
        s.run(None, {"input": x})
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        s.run(None, {"input": x})
        ts.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": float(np.median(ts)), "p90_ms": float(np.percentile(ts, 90)), "threads": threads}


def pixel_baseline(X_u8: np.ndarray, y: np.ndarray, folds, size: int = 24) -> np.ndarray:
    """Logistic regression on 24 x 24 pixels: the simplest model, scored on the same folds."""
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    F = np.stack([np.asarray(Image.fromarray(x).resize((size, size), Image.BILINEAR), dtype=np.float32).ravel()
                  for x in X_u8]) / 255.0
    p = np.zeros(len(y))
    for tr, te in folds:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        clf.fit(F[tr], y[tr])
        p[te] = clf.predict_proba(F[te])[:, list(clf.classes_).index(0)]
    return p


def person_summary(pp: pd.DataFrame, index: pd.DataFrame, min_each: int = 100) -> tuple[pd.DataFrame, dict]:
    """Per-person error rates kept only for people with at least min_each images of each eye state:
    an error rate on a handful of open-eye images says nothing about that person."""
    counts = index.groupby("subject").open.agg(n_open="sum", n_all="count")
    counts["n_closed"] = counts.n_all - counts.n_open
    kept = pp.merge(counts[["n_open", "n_closed"]].reset_index(), on="subject")
    kept = kept[(kept.n_open >= min_each) & (kept.n_closed >= min_each)].reset_index(drop=True)
    m10 = kept.tpr * 0.10 + kept.fpr * 0.90
    return kept, {"tpr_q10": float(kept.tpr.quantile(0.1)), "tpr_median": float(kept.tpr.median()),
                  "fpr_median": float(kept.fpr.median()), "fpr_q90": float(kept.fpr.quantile(0.9)),
                  "measured_at_10pct_q10": float(m10.quantile(0.1)), "measured_at_10pct_q90": float(m10.quantile(0.9)),
                  "people_with_enough_images": int(len(kept)), "min_images_each_state": int(min_each)}


def balanced_threshold(p_closed: np.ndarray, closed: np.ndarray) -> float:
    """Threshold on P(closed) that maximises the mean of the two recalls; the lowest one on ties."""
    best, t_best = -1.0, 0.5
    for t in np.unique(p_closed):
        hit = p_closed >= t
        bal = (hit[closed == 1].mean() + (~hit[closed == 0]).mean()) / 2
        if bal > best + 1e-12:
            best, t_best = bal, float(t)
    return t_best


def person_calibration(p_open, p_closed, min_balanced: float = 0.75) -> dict:
    """Threshold for one person and one camera, from a few seconds with the eyes open and a few closed.

    The cut is the balanced threshold on these frames, moved down to midway between it and the highest
    score below it, so it keeps the same split of the calibration frames with a margin on both sides.
    It is not usable (ok False) when a sample is empty, when the closed eyes do not score higher than
    the open ones in the median, or when the split leaves the mean of the two recalls below min_balanced;
    the caller then keeps its default."""
    po, pc = np.asarray(p_open, dtype=float), np.asarray(p_closed, dtype=float)
    if not po.size or not pc.size:
        return {"threshold": None, "balanced_accuracy": None, "ok": False}
    p = np.concatenate([po, pc])
    closed = np.concatenate([np.zeros(po.size, int), np.ones(pc.size, int)])
    t = balanced_threshold(p, closed)
    below = p[p < t]
    thr = float((t + below.max()) / 2) if below.size else float(t)
    hit = p >= thr
    bal = float((hit[closed == 1].mean() + (~hit[closed == 0]).mean()) / 2)
    ok = bool(np.median(pc) > np.median(po) and bal >= min_balanced)
    return {"threshold": thr, "balanced_accuracy": bal, "ok": ok}


# ------------------------------------------------------------------------------- PERCLOS

def perclos(closed: np.ndarray, fps: float, window_s: float) -> np.ndarray:
    """Share of closed frames in the window ending at each frame; NaN until the window is full."""
    c = np.asarray(closed, dtype=float)
    n = int(round(fps * window_s))
    cs = np.concatenate([[0.0], np.cumsum(c)])
    out = np.full(len(c), np.nan)
    if len(c) >= n:
        out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out


def measured_perclos(p: float, tpr: float, fpr: float) -> float:
    """What a classifier reports when the eyes are truly closed a share p of the time."""
    return p * tpr + (1 - p) * fpr


def corrected_perclos(m: float, tpr: float, fpr: float) -> float:
    """Inverse of measured_perclos, given error rates measured on the same driver or camera."""
    return float(np.clip((m - fpr) / (tpr - fpr), 0, 1))


def eye_stream(minutes: float, fps: float, blinks_per_min: float, blink_s: float, microsleeps_per_min: float,
               microsleep_s: float, rng: np.random.Generator) -> np.ndarray:
    """A synthetic eye-closure sequence (1 = closed): blinks and microsleeps start as Poisson events."""
    n = int(minutes * 60 * fps)
    s = np.zeros(n, dtype=np.int8)
    for rate, dur in ((blinks_per_min, blink_s), (microsleeps_per_min, microsleep_s)):
        starts = np.flatnonzero(rng.random(n) < rate / (60 * fps))
        k = max(1, int(round(dur * fps)))
        for t in starts:
            s[t:t + k] = 1
    return s
