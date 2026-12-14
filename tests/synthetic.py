"""Datos sintéticos pequeños para los tests (sin datos reales)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def forecasting_frame(
    n_series: int = 12, n_days: int = 200, seed: int = 0, intermittent_share: float = 0.25
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_days, freq="D")
    rows = []
    for i in range(n_series):
        store = f"S{i % 3}"
        cat = "A" if i % 2 else "B"
        base = 5 + 3 * i
        promo = rng.random(n_days) < 0.1
        price = 10 + rng.normal(0, 0.5, n_days)
        dow = np.sin(2 * np.pi * dates.dayofweek / 7)
        mean = base * (1 + 0.3 * dow + 0.5 * promo)
        y = rng.poisson(np.clip(mean, 0.1, None)).astype(float)
        if i < int(n_series * intermittent_share):
            y = np.where(rng.random(n_days) < 0.7, 0.0, y)
        rows.append(
            pd.DataFrame(
                {
                    "sku": f"P{i:02d}",
                    "tienda": store,
                    "fecha": dates,
                    "unidades": y,
                    "precio": price,
                    "promocion": promo.astype(int),
                    "categoria": cat,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def forecasting_card(**overrides: Any) -> dict[str, Any]:
    card: dict[str, Any] = {
        "card_version": 1,
        "project": "demo-sintetico",
        "business": {
            "question": "¿Cuántas unidades por SKU-tienda en los próximos 7 días?",
            "decision": "Reposición",
            "decision_owner": "Planificación",
            "cost_of_error": "Simétrico",
            "current_solution": {"description": "Promedio de 7 días", "rule": "moving_average_7"},
        },
        "task": {
            "type": "forecasting",
            "target": "unidades",
            "id_cols": ["sku", "tienda"],
            "time_col": "fecha",
            "freq": "D",
            "horizon": 7,
        },
        "data": {
            "path": "data/raw/ventas.parquet",
            "exogenous": ["precio", "promocion"],
            "known_in_future": ["promocion"],
            "static_features": ["categoria"],
        },
        "validation": {
            "scheme": "rolling_origin",
            "n_splits": 2,
            "step": 7,
            "holdout": {"kind": "last_periods", "size": 7},
        },
        "metrics": {"primary": "wape", "secondary": ["mase", "bias"]},
        "acceptance": {"min_relative_improvement": 0.0, "must_beat_current_solution": True},
        "search": {
            "models": ["lightgbm", "ridge"],
            "n_trials": 3,
            "timeout_minutes": 5,
            "ensemble": "weighted_mean",
            "challenger": "none",
        },
        "constraints": {"seed": 7},
    }
    for path, value in overrides.items():
        node = card
        *parents, leaf = path.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return card
