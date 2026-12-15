"""Descarga M5 (dato público) y arma el subconjunto del ejemplo: ~500 series producto-tienda.

Uso (desde examples/m5/):

    uv run python prepare_data.py              # 500 series desde 2014-01-01
    uv run python prepare_data.py --series 100 --start 2015-01-01

Fuente: copia pública de los datos de la competencia M5 que mantiene Nixtla
(https://github.com/Nixtla/m5-forecasts), la misma que usa `datasetsforecast`.
"""

from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip"
HERE = Path(__file__).resolve().parent


def download(cache: Path, local_zip: Path | None = None) -> Path:
    target = cache / "m5"
    if not (target / "calendar.csv").exists():
        target.mkdir(parents=True, exist_ok=True)
        if local_zip is not None:
            payload = local_zip.read_bytes()
        else:
            print(f"Descargando {URL} …")
            with urllib.request.urlopen(URL) as resp:  # URL fija y pública
                payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            for member in zf.namelist():
                if member.endswith(".csv"):
                    (target / Path(member).name).write_bytes(zf.read(member))
    return target


def build(src: Path, n_series: int, start: str, seed: int) -> pd.DataFrame:
    cal = pd.read_csv(src / "calendar.csv", parse_dates=["date"])
    cal["d"] = [f"d_{i + 1}" for i in range(len(cal))]
    sales = pd.read_csv(src / "sales_train_evaluation.csv")
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    window = cal.loc[cal["date"] >= start, "d"]
    window = [d for d in window if d in day_cols]

    # series con ventas desde el inicio de la ventana (sin cold start, que es v0.2)
    first_days = sales[window[:28]].sum(axis=1) > 0
    candidates = sales[first_days]
    chosen = candidates.sample(n=min(n_series, len(candidates)), random_state=seed)

    ids = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
    long = chosen[ids + window].melt(id_vars=ids, var_name="d", value_name="sales")
    long = long.merge(
        cal[["d", "date", "wm_yr_wk", "event_name_1", "snap_CA", "snap_TX", "snap_WI"]], on="d"
    )
    snap = np.select(
        [long["state_id"] == s for s in ("CA", "TX", "WI")],
        [long["snap_CA"], long["snap_TX"], long["snap_WI"]],
    )
    long["snap"] = snap.astype("int8")
    prices = pd.read_csv(src / "sell_prices.csv")
    long = long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    long["event_name_1"] = long["event_name_1"].fillna("ninguno")
    cols = ["item_id", "store_id", "date", "sales", "sell_price", "event_name_1", "snap"]
    out = long[[*cols, "dept_id", "cat_id", "state_id"]]
    return out.sort_values(["item_id", "store_id", "date"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=int, default=500)
    parser.add_argument("--start", default="2014-01-01")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache", type=Path, default=HERE / ".cache")
    parser.add_argument("--zip", type=Path, default=None, help="m5.zip ya descargado")
    parser.add_argument("--out", type=Path, default=HERE / "data" / "raw" / "m5_subset.parquet")
    args = parser.parse_args()
    df = build(download(args.cache, args.zip), args.series, args.start, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    n = df[["item_id", "store_id"]].drop_duplicates().shape[0]
    first, last = df["date"].min(), df["date"].max()
    print(f"{len(df)} filas · {n} series · {first:%Y-%m-%d} a {last:%Y-%m-%d}")
    print(f"Escrito en {args.out}")


if __name__ == "__main__":
    main()
