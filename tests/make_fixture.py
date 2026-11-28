"""Writes the small test fixtures in tests/data (run once with the full data in place):

- ved_sample.parquet: 9 real ICE trips of 3 vehicles from VED (Apache-2.0) plus one synthetic trip
  (veh_id 9999) whose distance, fuel and events are known by construction;
- vehicles_sample.parquet: the matching rows of the vehicle table.

    python tests/make_fixture.py C:/Users/rodri/data/fleet-work
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "data"


def synthetic_trip() -> pd.DataFrame:
    """100 s at 36 km/h sampled every second, a hard stop from 36 km/h to 0 in 2 s (-5 m/s2), 20 s of
    idling at 800 rpm, then 30 s at 36 km/h. MAF 5 g/s while moving, 1 g/s idling, no fuel trim."""
    speed = [36.0] * 101 + [18.0, 0.0] + [0.0] * 20 + [36.0] * 30
    n = len(speed)
    return pd.DataFrame({
        "day_num": 10.5, "veh_id": 9999, "trip": 1, "ts_ms": np.arange(n, dtype=np.int64) * 1000,
        "lat": 42.28, "lon": -83.74, "speed_kmh": speed,
        "maf_gs": [5.0 if s > 0 else 1.0 for s in speed], "rpm": [1500.0 if s > 0 else 800.0 for s in speed],
        "abs_load": 30.0, "oat_c": 20.0, "fuel_rate_lph": np.nan,
        "stft1": 0.0, "stft2": np.nan, "ltft1": 0.0, "ltft2": np.nan,
    })


if __name__ == "__main__":
    work = Path(sys.argv[1])
    con = duckdb.connect()
    raw = (work / "ved_raw.parquet").as_posix()
    veh = pd.read_parquet(work / "vehicles.parquet")
    ice = veh[veh.vehicle_type == "ICE"].veh_id.tolist()[:3]
    trips = con.execute(f"""select veh_id, trip from '{raw}' where veh_id in ({','.join(map(str, ice))})
                            group by 1, 2 having count(*) between 300 and 900 order by 1, 2""").df()
    trips = trips.groupby("veh_id").head(3)
    keys = ",".join(f"({v},{t})" for v, t in zip(trips.veh_id, trips.trip))
    sample = con.execute(f"select * from '{raw}' where (veh_id, trip) in ({keys})").df()
    sample = pd.concat([sample, synthetic_trip()], ignore_index=True)
    OUT.mkdir(exist_ok=True)
    sample.to_parquet(OUT / "ved_sample.parquet", index=False)
    v = veh[veh.veh_id.isin(ice)].copy()
    v = pd.concat([v, pd.DataFrame([{"veh_id": 9999, "vehicle_type": "ICE", "vehicle_class": "Car",
                                     "engine": "4-FI 2.0L", "displacement_l": 2.0, "weight_lb": 3500}])],
                  ignore_index=True)
    v.to_parquet(OUT / "vehicles_sample.parquet", index=False)
    print(len(sample), "rows,", len(trips) + 1, "trips")
