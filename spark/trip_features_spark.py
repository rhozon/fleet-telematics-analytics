"""Per-trip distance, fuel, duration, idle share and L/100 km with PySpark, from the raw VED Parquet.

The same quantities come out of the dbt models (dbt/models/ved_steps.sql and trip_features.sql);
tests/test_spark.py checks that both give the same numbers on the fixture. This is the shape the job
would take on a cluster when the logger data no longer fits one machine.

    python spark/trip_features_spark.py RAW.parquet VEHICLES.parquet OUT_DIR
"""
from __future__ import annotations

import sys

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F


def trip_features(raw: DataFrame, vehicles: DataFrame) -> DataFrame:
    ice = vehicles.filter(F.col("vehicle_type") == "ICE").select("veh_id")
    s = (raw.join(ice, "veh_id")
         .filter(F.col("speed_kmh").isNotNull())
         .withColumn("trip_key", F.concat_ws("-", F.col("veh_id").cast("string"), F.col("trip").cast("string")))
         .withColumn("ts_s", F.col("ts_ms") / 1000.0)
         .withColumn("fuel_lph", F.col("maf_gs") * 3600.0 / (14.7 * 745.0)
                     * (1 + (F.coalesce(F.col("stft1"), F.lit(0.0)) + F.coalesce(F.col("ltft1"), F.lit(0.0))) / 100.0)))
    w = Window.partitionBy("trip_key").orderBy("ts_s")
    s = (s.withColumn("dt_s", F.col("ts_s") - F.lag("ts_s").over(w))
         .withColumn("prev_speed", F.lag("speed_kmh").over(w))
         .withColumn("prev_fuel", F.lag("fuel_lph").over(w))
         .withColumn("dt_ok", F.when((F.col("dt_s") > 0) & (F.col("dt_s") <= 5), F.col("dt_s")))
         .withColumn("dist_km", F.col("dt_ok") * (F.col("speed_kmh") + F.col("prev_speed")) / 2 / 3600.0)
         .withColumn("fuel_l", F.col("dt_ok") * (F.col("fuel_lph") + F.col("prev_fuel")) / 2 / 3600.0)
         .withColumn("idle_s", F.when((F.col("speed_kmh") < 1) & (F.col("rpm") > 300), F.col("dt_ok")).otherwise(F.lit(0.0))))
    return (s.groupBy("trip_key")
            .agg(F.sum("dt_ok").alias("dur_s"), F.sum("dist_km").alias("dist_km"), F.sum("fuel_l").alias("fuel_l"),
                 F.sum("idle_s").alias("idle_s"))
            .withColumn("duration_min", F.col("dur_s") / 60.0)
            .withColumn("l_per_100km", 100 * F.col("fuel_l") / F.col("dist_km"))
            .withColumn("idle_share", F.col("idle_s") / F.col("dur_s"))
            .select("trip_key", "duration_min", "dist_km", "fuel_l", "l_per_100km", "idle_share"))


def session(app: str = "fleet-trips") -> SparkSession:
    return (SparkSession.builder.master("local[2]").appName(app)
            .config("spark.sql.shuffle.partitions", "4").config("spark.ui.enabled", "false").getOrCreate())


if __name__ == "__main__":
    raw_path, veh_path, out = sys.argv[1:4]
    spark = session()
    trip_features(spark.read.parquet(raw_path), spark.read.parquet(veh_path)).write.mode("overwrite").parquet(out)
    spark.stop()
