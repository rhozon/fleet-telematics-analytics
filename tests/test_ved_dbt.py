"""dbt models on the fixture: the synthetic trip (tests/make_fixture.py) has known answers."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest

from fleet.ved import read_sql

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
F_MOVE = 5 * 3600 / (14.7 * 745)          # L/h at 5 g/s of air
F_IDLE = 1 * 3600 / (14.7 * 745)


@pytest.fixture(scope="module")
def trips(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("dbt")
    db = tmp / "fleet.duckdb"
    env = dict(os.environ, FLEET_RAW=(DATA / "ved_sample.parquet").as_posix(),
               FLEET_VEHICLES=(DATA / "vehicles_sample.parquet").as_posix(), FLEET_DUCKDB=db.as_posix())
    dbt = shutil.which("dbt") or str(Path(sys.executable).parent / "dbt")
    r = subprocess.run([dbt, "build", "--profiles-dir", ".", "--target-path", str(tmp / "target"),
                        "--log-path", str(tmp / "logs")], cwd=ROOT / "dbt", env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]
    con = duckdb.connect(str(db), read_only=True)
    return con.sql("select * from trip_features").df().set_index("trip_key")


def test_all_trips_present(trips):
    assert len(trips) == 9
    assert "9999-1" in trips.index


def test_synthetic_distance_time_fuel(trips):
    t = trips.loc["9999-1"]
    assert t.duration_min == pytest.approx(152 / 60)
    assert t.dist_km == pytest.approx(1.305)
    assert t.fuel_l == pytest.approx((131 * F_MOVE + 21 * F_IDLE) / 3600)
    assert t.l_per_100km == pytest.approx(100 * t.fuel_l / 1.305)


def test_synthetic_events(trips):
    t = trips.loc["9999-1"]
    assert t.harsh_brake_per_100km == pytest.approx(100 / 1.305)     # one hard stop at -5 m/s2
    assert t.harsh_accel_per_100km == pytest.approx(100 / 1.305)     # one launch at +5 m/s2, counted once
    assert t.idle_share == pytest.approx(21 / 152)
    assert t.stops_per_km == pytest.approx(1 / 1.305)
    assert t.overspeed_share == 0


def test_real_trips_plausible(trips):
    real = trips.drop(index="9999-1")
    assert (real.dist_km > 0).all()
    assert real.l_per_100km.between(2, 60).all()


def test_raw_reader_turns_nan_text_into_null(tmp_path):
    header = ("DayNum,VehId,Trip,Timestamp(ms),Latitude[deg],Longitude[deg],Vehicle Speed[km/h],MAF[g/sec],"
              "Engine RPM[RPM],Absolute Load[%],OAT[DegC],Fuel Rate[L/hr],Air Conditioning Power[kW],"
              "Air Conditioning Power[Watts],Heater Power[Watts],HV Battery Current[A],HV Battery SOC[%],"
              "HV Battery Voltage[V],Short Term Fuel Trim Bank 1[%],Short Term Fuel Trim Bank 2[%],"
              "Long Term Fuel Trim Bank 1[%],Long Term Fuel Trim Bank 2[%]")
    row = "1.5,7,3,1000,42.2,-83.7,30,NaN,1500,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,NaN,1.2,NaN,-0.5,NaN"
    f = tmp_path / "w.csv"
    f.write_text(header + "\n" + row + "\n")
    df = duckdb.sql(read_sql(f.as_posix())).df()
    assert df.loc[0, "speed_kmh"] == 30
    assert df["maf_gs"].isna().all() and df["oat_c"].isna().all()
    assert df.loc[0, "stft1"] == pytest.approx(1.2)
