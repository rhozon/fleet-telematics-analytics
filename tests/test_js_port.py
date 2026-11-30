"""app/core.js (the site's calculations) against the Python originals, case by case, under Node."""
import json
import math
import shutil
import subprocess
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

from fleet import experiment as ex
from fleet import eyes as ey
from fleet import savings as sv
from fleet.scania import COST

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")

EFF = {"harsh_brake_per_100km": 0.0005, "harsh_accel_per_100km": 0.0003, "idle_share": 0.25, "overspeed_share": 0.4}
REF = {"harsh_brake_per_100km": 11.0, "harsh_accel_per_100km": 35.0, "idle_share": 0.19, "overspeed_share": 0.0}


def cases():
    rng = np.random.default_rng(1)
    out = []
    for _ in range(40):
        prof = {"harsh_brake_per_100km": float(rng.uniform(0, 120)), "harsh_accel_per_100km": float(rng.uniform(0, 200)),
                "idle_share": float(rng.uniform(0, 0.6)), "overspeed_share": float(rng.uniform(0, 0.3))}
        tgt = {k: v * float(rng.uniform(0.2, 1)) for k, v in prof.items()}
        base, n, km, price = float(rng.uniform(25, 45)), int(rng.integers(1, 500)), float(rng.uniform(2000, 15000)), float(rng.uniform(5, 8))
        out.append(("predictedL100", [base, EFF, REF, prof], sv.predicted_l100(base, EFF, REF, prof)))
        out.append(("scenario", [base, EFF, REF, prof, tgt, n, km, price], sv.scenario(base, EFF, REF, prof, tgt, n, km, price)))
    for x in np.linspace(-7, 7, 57):
        out.append(("normCdf", [float(x)], NormalDist().cdf(float(x))))
    for p in [1e-6, 0.001, 0.01, 0.024, 0.025, 0.2, 0.5, 0.8, 0.975, 0.976, 0.999, 1 - 1e-6]:
        out.append(("normInv", [p], NormalDist().inv_cdf(p)))
    for _ in range(40):
        eff, k, m, w = float(rng.uniform(0.02, 0.06)), int(rng.integers(2, 40)), int(rng.integers(2, 30)), int(rng.integers(1, 26))
        cb, cw, icc = float(rng.uniform(0.05, 0.2)), float(rng.uniform(0.05, 0.2)), float(rng.uniform(0, 0.3))
        out.append(("power", [eff, k, m, w, cb, cw, icc, 0.05], ex.power(eff, k, m, w, cb, cw, icc)))
        out.append(("branchesNeeded", [eff, m, w, cb, cw, icc, 0.8, 0.05, 500], ex.branches_needed(eff, m, w, cb, cw, icc)))
        out.append(("weeksNeeded", [eff, k, m, cb, cw, icc, 0.8, 0.05, 104], ex.weeks_needed(eff, k, m, cb, cw, icc)))
    for _ in range(30):
        p, tpr, fpr = float(rng.uniform(0, 0.5)), float(rng.uniform(0.6, 1)), float(rng.uniform(0, 0.4))
        m = ey.measured_perclos(p, tpr, fpr)
        out.append(("measuredPerclos", [p, tpr, fpr], m))
        out.append(("correctedPerclos", [m, tpr, fpr], ey.corrected_perclos(m, tpr, fpr)))
    for fps, win in ((1, 5), (10, 60), (5, 30)):
        closed = rng.random(int(fps * win * 3)) < 0.2
        want = [None if np.isnan(v) else float(v) for v in ey.perclos(closed, fps, win)]
        out.append(("perclos", [[int(c) for c in closed], fps, win], want))
    for _ in range(30):
        po = [round(float(x), 4) for x in rng.beta(2, 6, int(rng.integers(0, 40)))]
        pc = [round(float(x), 4) for x in rng.beta(float(rng.uniform(1, 6)), 2, int(rng.integers(0, 40)))]
        out.append(("personCalibration", [po, pc, 0.75], ey.person_calibration(po, pc)))
        if po and pc:
            lab = [0] * len(po) + [1] * len(pc)
            out.append(("balancedThreshold", [po + pc, lab], ey.balanced_threshold(np.array(po + pc), np.array(lab))))
    row = {f"alert_{k}": int(rng.integers(0, 50)) for k in range(5)} | {f"quiet_{k}": int(rng.integers(0, 50)) for k in range(5)}
    out.append(("policyCost", [row], float(sum(row[f"alert_{k}"] * COST[k, 4] + row[f"quiet_{k}"] * COST[k, 0] for k in range(5)))))
    return out


def close(a, b):
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(b, dict):
        return all(close(a[k], v) for k, v in b.items())
    if b is None:
        return a is None
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def test_core_js_matches_python(tmp_path):
    cs = cases()
    f = tmp_path / "cases.json"
    f.write_text(json.dumps([{"fn": fn, "args": args} for fn, args, _ in cs]))
    js = json.loads(subprocess.run(["node", str(ROOT / "tests" / "js" / "run_core.js"), str(f)],
                                   capture_output=True, text=True, check=True).stdout)
    bad = [(fn, args, want, got) for (fn, args, want), got in zip(cs, js) if not close(got, want)]
    assert not bad, bad[:3]
