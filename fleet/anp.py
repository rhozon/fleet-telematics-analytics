"""ANP weekly resale prices (Levantamento de Precos de Combustiveis), diesel S10 by state."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

PRODUCT = "OLEO DIESEL S10"


def read_weekly(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, header=None, usecols=[0])
    header = int(raw.index[raw.iloc[:, 0].astype(str).str.contains("DATA INICIAL")][0])
    df = pd.read_excel(path, header=header)
    df = df.rename(columns={"DATA FINAL": "week_end", "ESTADO": "state", "PRODUTO": "product",
                            "NÚMERO DE POSTOS PESQUISADOS": "n_stations", "PREÇO MÉDIO REVENDA": "price"})
    return df[["week_end", "state", "product", "n_stations", "price"]]


def diesel_summary(df: pd.DataFrame, weeks: int = 104) -> dict:
    """Latest week by state, the station-weighted national mean, and the national weekly series."""
    d = df[df["product"] == PRODUCT].copy()
    d["price"] = pd.to_numeric(d["price"], errors="coerce")
    d = d.dropna(subset=["price"])
    d["w"] = d["n_stations"] * d["price"]
    nat = d.groupby("week_end").agg(w=("w", "sum"), n=("n_stations", "sum"))
    nat["price"] = nat["w"] / nat["n"]
    nat = nat.tail(weeks)
    last = d["week_end"].max()
    states = d[d["week_end"] == last].sort_values("state")
    return {
        "week_end": last.strftime("%Y-%m-%d"),
        "national": round(float(nat["price"].iloc[-1]), 3),
        "states": [{"state": s.title(), "price": round(float(p), 2)} for s, p in zip(states["state"], states["price"])],
        "series": [{"week_end": i.strftime("%Y-%m-%d"), "price": round(float(p), 3)} for i, p in nat["price"].items()],
    }
