import numpy as np
import pytest

from fleet import eyes


def test_parse_mrl_name_reads_every_field():
    m = eyes.parse_mrl_name("s0012_00123_1_1_0_2_0_03.png")
    assert m == {"subject": "s0012", "image": 123, "female": 1, "glasses": 1, "open": 0,
                 "reflections": 2, "good_light": 0, "sensor": 3}


def test_subject_folds_never_share_a_person():
    subjects = np.array([f"s{i % 7}" for i in range(70)])
    folds = eyes.subject_folds(subjects, k=3)
    assert len(folds) == 3
    for tr, te in folds:
        assert not set(subjects[tr]) & set(subjects[te])
    assert sorted(np.concatenate([te for _, te in folds]).tolist()) == list(range(70))


def test_to_tensor_resizes_and_centres_grey_values():
    img = np.full((80, 90), 255, dtype=np.uint8)
    x = eyes.to_tensor(img)
    assert x.shape == (1, eyes.SIZE, eyes.SIZE)
    assert x.dtype == np.float32
    assert x.max() == pytest.approx(1.0) and x.min() == pytest.approx(1.0)


def test_eyenet_returns_two_logits():
    torch = pytest.importorskip("torch")
    m = eyes.EyeNet()
    out = m(torch.zeros(4, 1, eyes.SIZE, eyes.SIZE))
    assert tuple(out.shape) == (4, 2)


def test_perclos_is_the_share_of_closed_frames_in_the_window():
    closed = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0, 0])
    p = eyes.perclos(closed, fps=1, window_s=5)
    # first full window covers frames 0-4: three closed of five
    assert p[4] == pytest.approx(0.6)
    assert p[9] == pytest.approx(0.0)
    assert np.isnan(p[:4]).all()


def test_measured_perclos_mixes_true_rate_and_errors_and_can_be_inverted():
    m = eyes.measured_perclos(0.10, tpr=0.9, fpr=0.05)
    assert m == pytest.approx(0.10 * 0.9 + 0.90 * 0.05)
    assert eyes.corrected_perclos(m, tpr=0.9, fpr=0.05) == pytest.approx(0.10)


def test_blink_stream_hits_the_target_closure_share():
    rng = np.random.default_rng(0)
    s = eyes.eye_stream(minutes=30, fps=10, blinks_per_min=15, blink_s=0.3, microsleeps_per_min=0.5,
                        microsleep_s=2.0, rng=rng)
    expected = (15 * 0.3 + 0.5 * 2.0) / 60
    assert s.mean() == pytest.approx(expected, rel=0.15)


def test_augmented_batch_stays_float32():
    pytest.importorskip("torch")
    X = np.random.default_rng(0).integers(0, 255, (8, eyes.SIZE, eyes.SIZE), dtype=np.uint8)
    b = eyes._batch(X, np.arange(8), np.random.default_rng(1))
    assert str(b.dtype) == "torch.float32" and tuple(b.shape) == (8, 1, eyes.SIZE, eyes.SIZE)


def test_person_summary_keeps_only_people_with_enough_of_both_states():
    import pandas as pd
    pp = pd.DataFrame({"subject": ["a", "b", "c"], "tpr": [0.9, 1.0, 0.8], "fpr": [0.05, 1.0, 0.2]})
    idx = pd.DataFrame({"subject": ["a"] * 300 + ["b"] * 300 + ["c"] * 300,
                        "open": [1] * 150 + [0] * 150 + [1] * 1 + [0] * 299 + [1] * 120 + [0] * 180})
    kept, summ = eyes.person_summary(pp, idx, min_each=100)
    assert kept.subject.tolist() == ["a", "c"]
    assert kept.n_open.tolist() == [150, 120] and kept.n_closed.tolist() == [150, 180]
    assert summ["people_with_enough_images"] == 2 and summ["min_images_each_state"] == 100
    assert summ["fpr_median"] == pytest.approx(0.125)


def test_rpi_eye_boxes_from_edge_impulse_labels():
    labels = {"version": 1, "files": [
        {"path": "testing/frame_0755_nugro.jpg.jpg.5k32.ingestion-1.jpg", "name": "frame_0755_nugro.jpg", "category": "testing",
         "boundingBoxes": [{"label": "mata_terbuka", "x": 170, "y": 117, "width": 104, "height": 83},
                           {"label": "mata_terpejam", "x": 293, "y": 118, "width": 100, "height": 84},
                           {"label": "mata_tertutup", "x": 300, "y": 118, "width": 98, "height": 84},
                           {"label": "tidak_menguap", "x": 213, "y": 215, "width": 147, "height": 96}]}]}
    b = eyes.rpi_eye_boxes(labels)
    assert len(b) == 3
    assert b.person.tolist() == ["nugro"] * 3 and b.split.tolist() == ["testing"] * 3
    assert b.open.tolist() == [1, 0, 0] and b.w.tolist() == [104, 100, 98]


def test_crop_box_is_square_centred_and_padded():
    img = np.zeros((100, 200), dtype=np.uint8)
    img[40:60, 90:110] = 255
    c = eyes.crop_box(img, x=90, y=40, w=20, h=20, scale=2.0)
    assert c.shape == (40, 40)
    assert c[10:30, 10:30].min() == 255 and c[:10].max() == 0
    edge = eyes.crop_box(img, x=0, y=0, w=20, h=20, scale=2.0)      # partly outside: padded with zeros
    assert edge.shape == (40, 40)


def test_balanced_threshold_maximises_mean_of_both_recalls():
    p = np.array([0.1, 0.2, 0.3, 0.35, 0.6, 0.7, 0.8, 0.9])
    closed = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    t = eyes.balanced_threshold(p, closed)
    hit = p >= t
    bal = (hit[closed == 1].mean() + (~hit[closed == 0]).mean()) / 2
    assert bal == pytest.approx(0.875) and 0.3 < t <= 0.35


def test_person_calibration_puts_the_threshold_between_open_and_closed():
    c = eyes.person_calibration([0.08, 0.1, 0.2, 0.3], [0.6, 0.7, 0.9])
    assert c["ok"] and c["balanced_accuracy"] == pytest.approx(1.0)
    assert c["threshold"] == pytest.approx(0.45)   # midway between the highest open and the lowest closed value


def test_person_calibration_fails_when_closed_eyes_do_not_score_higher():
    c = eyes.person_calibration([0.2, 0.3, 0.4], [0.1, 0.2, 0.3])
    assert not c["ok"]


def test_person_calibration_fails_with_an_empty_sample():
    assert not eyes.person_calibration([], [0.9])["ok"] and eyes.person_calibration([], [0.9])["threshold"] is None
