"""In-cab camera: a small distracted-driving classifier (MobileNetV2) trained on the Driver Behavior
Image Dataset (Mendeley Data, CC BY 4.0), exported to ONNX and quantized to int8 for the browser.

The dataset has no driver id. Drivers pose in turn for a few minutes each, so images are grouped in
capture blocks (EXIF time, a new block after a 3-minute gap or 10 minutes) and every split keeps a
block whole. A driver whose poses straddle a block boundary can still leak between train and test.
"""
from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ("safe_driving", "turning", "talking_phone", "texting_phone", "other_activities")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIZE = 224


def exif_time(path: Path) -> dt.datetime | None:
    from PIL import Image

    ex = Image.open(path).getexif()
    s = ex.get_ifd(0x8769).get(36867) or ex.get(306)
    return dt.datetime.strptime(s, "%Y:%m:%d %H:%M:%S") if s else None


def capture_blocks(times: list, max_minutes: float = 10.0, gap_minutes: float = 3.0) -> list[int]:
    """Block id per image: in time order, a new block starts after a gap of more than gap_minutes or
    once the block spans max_minutes. Images without a time stamp each get a block of their own."""
    order = sorted(range(len(times)), key=lambda i: (times[i] is None, times[i] or dt.datetime.max))
    block, out, start, prev = -1, [0] * len(times), None, None
    for i in order:
        t = times[i]
        if (t is None or prev is None or (t - prev).total_seconds() > gap_minutes * 60
                or (t - start).total_seconds() > max_minutes * 60):
            block += 1
            start = t
        out[i] = block
        prev = t
    return out


def index_images(root: Path) -> pd.DataFrame:
    rows = []
    for k, c in enumerate(CLASSES):
        for p in sorted((root / c).iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                rows.append({"path": str(p), "label": k, "cls": c, "time": exif_time(p)})
    df = pd.DataFrame(rows)
    df["block"] = capture_blocks(list(df["time"]))
    return df


def test_blocks(df: pd.DataFrame, frac: float = 0.2, seed: int = 7) -> list[int]:
    """Whole capture blocks drawn at random (fixed seed) until about frac of the images are held out."""
    rng = np.random.default_rng(seed)
    blocks = df.block.unique()
    rng.shuffle(blocks)
    out, n = [], 0
    for b in blocks:
        if n >= frac * len(df):
            break
        out.append(int(b))
        n += int((df.block == b).sum())
    return out


def load_tensor(path: str, size: int = SIZE, train: bool = False, rng: np.random.Generator | None = None) -> np.ndarray:
    """Resize the short side to 256, crop 224 (centre, or random with brightness jitter for
    training), scale to [0, 1] and normalise with the ImageNet mean and std. CHW float32."""
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    short = 256
    w, h = im.size
    r = short / min(w, h)
    im = im.resize((max(short, round(w * r)), max(short, round(h * r))), Image.BILINEAR)
    w, h = im.size
    if train and rng is not None:
        x0, y0 = int(rng.integers(0, w - size + 1)), int(rng.integers(0, h - size + 1))
    else:
        x0, y0 = (w - size) // 2, (h - size) // 2
    a = np.asarray(im.crop((x0, y0, x0 + size, y0 + size)), dtype=np.float32) / 255.0
    if train and rng is not None:
        a = np.clip(a * rng.uniform(0.8, 1.2) + rng.uniform(-0.08, 0.08), 0, 1)
    return ((a - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)


def preprocess_array(rgb: np.ndarray) -> np.ndarray:
    """Normalisation the browser applies to a 224x224 RGB canvas (HWC uint8 -> NCHW float32)."""
    a = rgb.astype(np.float32) / 255.0
    return ((a - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def build_model(n_classes: int = len(CLASSES), pretrained: bool = True):
    import torch.nn as nn
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    m = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.last_channel, n_classes))
    for p in m.features[:14].parameters():          # fine-tune the last blocks and the head only
        p.requires_grad = False
    return m


def cache_tensors(df: pd.DataFrame, n_aug: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Centre crops (n_aug = 0) or n_aug random crops per image, decoded once."""
    rng = np.random.default_rng(seed)
    if n_aug == 0:
        return np.stack([load_tensor(p) for p in df.path]), df.label.to_numpy()
    xs, ys = [], []
    for p, y in zip(df.path, df.label):
        for _ in range(n_aug):
            xs.append(load_tensor(p, train=True, rng=rng))
            ys.append(y)
    return np.stack(xs), np.array(ys)


def train(X: np.ndarray, y: np.ndarray, epochs: int = 6, seed: int = 0, pretrained: bool = True):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    m = build_model(pretrained=pretrained)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    counts = np.bincount(y, minlength=len(CLASSES)).astype(np.float32)
    w = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)))
    loss_fn = nn.CrossEntropyLoss(weight=w)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y).long()
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        m.train()
        for idx in torch.randperm(len(Xt), generator=g).split(32):
            opt.zero_grad()
            loss = loss_fn(m(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
    m.eval()
    return m


def predict(m, X: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        return torch.softmax(m(torch.from_numpy(X)), dim=1).numpy()


def export_onnx(m, path: Path) -> None:
    import torch

    m.eval()
    torch.onnx.export(m, torch.zeros(1, 3, SIZE, SIZE), str(path), input_names=["input"], output_names=["logits"],
                      opset_version=17, dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}}, dynamo=False)


def quantize_int8(fp32: Path, out: Path, calib: np.ndarray) -> None:
    """Static int8 quantization (QDQ, per-channel weights) calibrated on training images."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, x):
            self.it = iter([{"input": x[i:i + 1]} for i in range(len(x))])

        def get_next(self):
            return next(self.it, None)

    pre = out.with_name(out.stem + ".pre.onnx")
    quant_pre_process(str(fp32), str(pre))
    quantize_static(str(pre), str(out), Reader(calib), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    pre.unlink()


def onnx_probs(path: Path, X: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    z = np.concatenate([s.run(None, {"input": X[i:i + 1]})[0] for i in range(len(X))])
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def latency_ms(path: Path, n: int = 50, threads: int = 1) -> dict:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).standard_normal((1, 3, SIZE, SIZE)).astype(np.float32)
    for _ in range(5):
        s.run(None, {"input": x})
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        s.run(None, {"input": x})
        ts.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": float(np.median(ts)), "p90_ms": float(np.percentile(ts, 90)), "threads": threads}


def margin_uncertainty(probs: np.ndarray) -> np.ndarray:
    """1 - (top probability - second probability): close to 1 when the model hesitates."""
    s = np.sort(probs, axis=1)
    return 1.0 - (s[:, -1] - s[:, -2])


def uncertainty_sample(paths: list[str], probs: np.ndarray, k: int) -> list[dict]:
    """The k least certain images as Label Studio tasks, with the model guess as a pre-annotation."""
    u = margin_uncertainty(probs)
    order = np.argsort(-u)[:k]
    return [{"data": {"image": paths[i]},
             "predictions": [{"model_version": "mobilenetv2-int8", "score": float(probs[i].max()),
                              "result": [{"from_name": "behaviour", "to_name": "image", "type": "choices",
                                          "value": {"choices": [CLASSES[int(probs[i].argmax())]]}}]}],
             "meta": {"uncertainty": float(u[i])}} for i in order]


FROZEN = 14          # MobileNetV2 feature blocks kept at their ImageNet weights


def split_model(pretrained: bool = True):
    """(backbone, head): the frozen first blocks, and the rest of the network that is trained.
    Training the head on cached backbone outputs is the same as fine-tuning with those blocks
    frozen (in eval mode), only much faster on a CPU."""
    import torch.nn as nn

    m = build_model(pretrained=pretrained)
    backbone = m.features[:FROZEN].eval()
    head = nn.Sequential(m.features[FROZEN:], nn.AdaptiveAvgPool2d(1), nn.Flatten(), m.classifier)
    return m, backbone, head


def embed(backbone, X: np.ndarray, batch: int = 64) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(backbone(torch.from_numpy(X[i:i + batch])).numpy())
    return np.concatenate(out)


def train_head(head, Z: np.ndarray, y: np.ndarray, epochs: int = 15, seed: int = 0, lr: float = 1e-3):
    import copy

    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    head = copy.deepcopy(head)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    counts = np.bincount(y, minlength=len(CLASSES)).astype(np.float32)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1))))
    Zt, yt = torch.from_numpy(Z), torch.from_numpy(y).long()
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        head.train()
        for idx in torch.randperm(len(Zt), generator=g).split(32):
            opt.zero_grad()
            loss_fn(head(Zt[idx]), yt[idx]).backward()
            opt.step()
        sched.step()
    head.eval()
    return head


def head_probs(head, Z: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        return torch.softmax(head(torch.from_numpy(Z)), dim=1).numpy()


def linear_probe(backbone_full, X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0) -> dict:
    """Logistic regression on the pooled ImageNet features, scored two ways: folds drawn at random
    (photos of the same session on both sides) and folds grouped by capture block. The gap measures
    how much of the accuracy comes from recognising the session rather than the behaviour."""
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict

    backbone_full.eval()
    with torch.no_grad():
        F = np.concatenate([torch.nn.functional.adaptive_avg_pool2d(backbone_full(torch.from_numpy(X[i:i + 64])), 1)
                            .flatten(1).numpy() for i in range(0, len(X), 64)])
    lr = LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced")
    out = {}
    for name, cv in (("random_folds", StratifiedKFold(5, shuffle=True, random_state=seed).split(F, y)),
                     ("block_folds", GroupKFold(5).split(F, y, groups))):
        out[name] = float((cross_val_predict(lr, F, y, cv=list(cv)) == y).mean())
    return out
