import datetime as dt

import numpy as np
import pytest

from fleet import camera as cam


def test_capture_blocks_split_on_gap_and_length():
    t0 = dt.datetime(2024, 9, 30, 13, 0)
    times = [t0 + dt.timedelta(minutes=m) for m in (0, 1, 2, 9, 11, 12, 20)] + [None]
    # 0-2 together; gap of 7 min opens a block at 9; 11 and 12 join it (span < 10); gap at 20; None alone
    assert cam.capture_blocks(times) == [0, 0, 0, 1, 1, 1, 2, 3]
    long_run = [t0 + dt.timedelta(minutes=m) for m in range(0, 25, 2)]
    b = cam.capture_blocks(long_run)
    assert max(b) == 2 and b == sorted(b)


def test_preprocess_matches_imagenet_normalisation():
    rgb = np.full((224, 224, 3), 255, dtype=np.uint8)
    x = cam.preprocess_array(rgb)
    assert x.shape == (1, 3, 224, 224)
    assert x[0, :, 0, 0] == pytest.approx((1 - cam.MEAN) / cam.STD)


def test_uncertainty_sampling_picks_hesitant_images():
    p = np.array([[0.9, 0.05, 0.02, 0.02, 0.01],
                  [0.4, 0.38, 0.1, 0.1, 0.02],
                  [0.6, 0.3, 0.05, 0.03, 0.02]])
    u = cam.margin_uncertainty(p)
    assert u.tolist() == pytest.approx([0.15, 0.98, 0.7])
    tasks = cam.uncertainty_sample(["a.jpg", "b.jpg", "c.jpg"], p, k=2)
    assert [t["data"]["image"] for t in tasks] == ["b.jpg", "c.jpg"]
    assert tasks[0]["predictions"][0]["result"][0]["value"]["choices"] == ["safe_driving"]
