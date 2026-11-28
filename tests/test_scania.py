import numpy as np
import pandas as pd
import pytest

from fleet import scania as sc


def test_classes_from_time_to_event():
    tte = np.array([100, 48, 30, 24, 13, 12, 7, 6, 1, 30, 100])
    rep = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
    assert sc.class_from_tte(tte, rep).tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 4, -1, 0]


def test_cost_matrix_is_the_challenge_one():
    assert sc.COST[0].tolist() == [0, 7, 8, 9, 10]
    assert sc.COST[4].tolist() == [500, 400, 300, 200, 0]
    assert np.all(np.diag(sc.COST) == 0)
    assert sc.total_cost([0, 4, 2], [1, 0, 2]) == 7 + 500


def test_bayes_decision_prefers_cheap_false_alarms():
    # a 5% chance of class 4 already makes an alert cheaper than silence (0.05*500 > 0.95*10)
    p = np.array([[0.95, 0, 0, 0, 0.05], [0.999, 0, 0, 0, 0.001]])
    assert sc.min_cost_class(p).tolist() == [4, 0]


def test_threshold_curve_counts_and_cost():
    p = np.array([0.9, 0.1, 0.6, 0.05])
    y = np.array([4, 0, 0, 2])
    c = sc.threshold_curve(p, y, grid=np.array([0.0, 0.5, 1.0]))
    r = c.set_index("threshold")
    assert r.loc[0.0, "cost"] == 10 + 10 + 8          # alert everyone
    assert r.loc[0.5, "cost"] == 10 + 300             # one false alarm, the class-2 truck missed
    assert r.loc[1.0, "cost"] == 500 + 300            # nobody alerted
    assert r.loc[0.5, "alert_4"] == 1 and r.loc[0.5, "quiet_2"] == 1
    assert sc.best_threshold(c) == 0.0


def test_features_and_tables():
    r = pd.DataFrame({"vehicle_id": [1, 1, 1, 2, 2], "time_step": [10.0, 20.0, 40.0, 5.0, 60.0],
                      "100_0": [1.0, 3.0, 7.0, 0.0, 11.0]})
    f = sc.add_features(r)
    assert f["100_0_per_t"].tolist() == pytest.approx([0.1, 0.15, 0.175, 0.0, 11 / 60])
    assert np.isnan(f.loc[0, "100_0_recent"])
    assert f.loc[2, "100_0_recent"] == pytest.approx(4 / 20)
    assert f["n_readouts"].tolist() == [1, 2, 3, 1, 2]
    tte = pd.DataFrame({"vehicle_id": [1, 2], "length_of_study_time_step": [45.0, 200.0], "in_study_repair": [1, 0]})
    spec = pd.DataFrame({"vehicle_id": [1, 2], "Spec_0": [0, 1]})
    tab = sc.train_table(f, tte, spec, neg_per_vehicle=5)
    lab = dict(zip(zip(tab.vehicle_id, tab.time_step), tab.y))
    assert lab[(1, 40.0)] == 4 and lab[(1, 20.0)] == 1 and lab[(1, 10.0)] == 1
    assert lab[(2, 5.0)] == 0 and lab[(2, 60.0)] == 0
    d = sc.draw_table(f, tte, spec, draws=2)
    assert len(d) == 4 and set(d.y) <= {0, 1, 2, 4}
    last = sc.last_readout_table(r, spec)
    assert last.time_step.tolist() == [40.0, 60.0]
