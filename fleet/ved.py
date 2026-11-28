"""Raw Vehicle Energy Dataset (VED) to Parquet with DuckDB.

The weekly CSV files have 22 columns, many of them empty for a given vehicle type, which defeats
DuckDB's dialect sniffer, so the schema is given explicitly.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

RAW_COLUMNS = {
    "DayNum": "DOUBLE", "VehId": "INTEGER", "Trip": "INTEGER", "Timestamp(ms)": "BIGINT",
    "Latitude[deg]": "DOUBLE", "Longitude[deg]": "DOUBLE", "Vehicle Speed[km/h]": "DOUBLE",
    "MAF[g/sec]": "DOUBLE", "Engine RPM[RPM]": "DOUBLE", "Absolute Load[%]": "DOUBLE",
    "OAT[DegC]": "DOUBLE", "Fuel Rate[L/hr]": "DOUBLE", "Air Conditioning Power[kW]": "DOUBLE",
    "Air Conditioning Power[Watts]": "DOUBLE", "Heater Power[Watts]": "DOUBLE",
    "HV Battery Current[A]": "DOUBLE", "HV Battery SOC[%]": "DOUBLE", "HV Battery Voltage[V]": "DOUBLE",
    "Short Term Fuel Trim Bank 1[%]": "DOUBLE", "Short Term Fuel Trim Bank 2[%]": "DOUBLE",
    "Long Term Fuel Trim Bank 1[%]": "DOUBLE", "Long Term Fuel Trim Bank 2[%]": "DOUBLE",
}
RENAME = {
    "DayNum": "day_num", "VehId": "veh_id", "Trip": "trip", "Timestamp(ms)": "ts_ms",
    "Latitude[deg]": "lat", "Longitude[deg]": "lon", "Vehicle Speed[km/h]": "speed_kmh",
    "MAF[g/sec]": "maf_gs", "Engine RPM[RPM]": "rpm", "Absolute Load[%]": "abs_load",
    "OAT[DegC]": "oat_c", "Fuel Rate[L/hr]": "fuel_rate_lph",
    "Short Term Fuel Trim Bank 1[%]": "stft1", "Short Term Fuel Trim Bank 2[%]": "stft2",
    "Long Term Fuel Trim Bank 1[%]": "ltft1", "Long Term Fuel Trim Bank 2[%]": "ltft2",
}


def read_sql(glob: str) -> str:
    cols = ", ".join(f"'{k}': '{v}'" for k, v in RAW_COLUMNS.items())
    # The files write missing values as the text NaN; they become SQL nulls here.
    sel = ", ".join(f'"{k}" AS {v}' if RAW_COLUMNS[k] != "DOUBLE"
                    else f'CASE WHEN isnan("{k}") THEN NULL ELSE "{k}" END AS {v}' for k, v in RENAME.items())
    return (f"SELECT {sel} FROM read_csv('{glob}', header=true, delim=',', quote='', strict_mode=false, "
            f"auto_detect=false, columns={{{cols}}}, null_padding=true)")


def raw_to_parquet(glob: str, out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"COPY ({read_sql(glob)}) TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
    return con.execute(f"SELECT count(*) FROM '{out.as_posix()}'").fetchone()[0]


def static_to_parquet(xlsx_paths: list[Path], out: Path) -> pd.DataFrame:
    """Vehicle attributes. Weight in lb and displacement in litres as published; NO DATA becomes null."""
    frames = [pd.read_excel(p).rename(columns=lambda c: c.strip()).rename(columns={"EngineType": "Vehicle Type"})
              for p in xlsx_paths]
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"VehId": "veh_id", "Vehicle Type": "vehicle_type", "Vehicle Class": "vehicle_class",
                            "Engine Configuration & Displacement": "engine", "Transmission": "transmission",
                            "Drive Wheels": "drive_wheels", "Generalized_Weight": "weight_lb"})
    df = df.replace({"NO DATA": None})
    df["displacement_l"] = pd.to_numeric(df["engine"].astype(str).str.extract(r"(\d+(?:\.\d+)?)\s*L", expand=False),
                                         errors="coerce")
    df["weight_lb"] = pd.to_numeric(df["weight_lb"], errors="coerce")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df
