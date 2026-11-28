"""The PySpark job and the dbt models give the same trip numbers on the fixture."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"

pytestmark = pytest.mark.skipif(shutil.which("java") is None, reason="Spark needs Java")


def test_spark_matches_dbt(tmp_path):
    pytest.importorskip("pyspark")
    sys.path.insert(0, str(ROOT / "spark"))
    from trip_features_spark import session, trip_features

    spark = session("test")
    try:
        rows = trip_features(spark.read.parquet(str(DATA / "ved_sample.parquet")),
                             spark.read.parquet(str(DATA / "vehicles_sample.parquet"))).collect()
        sp = pd.DataFrame([r.asDict() for r in rows])   # collect(): toPandas needs distutils on 3.12
    finally:
        spark.stop()
    db = tmp_path / "f.duckdb"
    env = dict(os.environ, FLEET_RAW=(DATA / "ved_sample.parquet").as_posix(),
               FLEET_VEHICLES=(DATA / "vehicles_sample.parquet").as_posix(), FLEET_DUCKDB=db.as_posix())
    dbt = shutil.which("dbt") or str(Path(sys.executable).parent / "dbt")
    subprocess.run([dbt, "run", "--profiles-dir", ".", "--target-path", str(tmp_path / "t"), "--log-path",
                    str(tmp_path / "l")], cwd=ROOT / "dbt", env=env, check=True, capture_output=True)
    db_df = duckdb.connect(str(db), read_only=True).sql("select * from trip_features").df()
    m = sp.merge(db_df, on="trip_key", suffixes=("_spark", "_dbt"))
    assert len(m) == len(db_df) == 9
    for c in ("duration_min", "dist_km", "fuel_l", "l_per_100km", "idle_share"):
        assert (m[f"{c}_spark"] - m[f"{c}_dbt"]).abs().max() < 1e-9, c
