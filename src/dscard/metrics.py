"""Catálogo de métricas (SPEC §8).

Define, para cada código de métrica, en qué dirección es mejor y a qué tipos de problema
pertenece. Las implementaciones numéricas llegan con los adapters; acá vive solo el
contrato que usan `card.py` (validación) y `acceptance` (mejora relativa).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np


class Direction(StrEnum):
    HIGHER = "higher"  # mayor es mejor
    LOWER = "lower"  # menor es mejor
    ZERO = "zero"  # más cerca de 0 es mejor (sesgo)
    TARGET = "target"  # más cerca de un valor nominal es mejor (cobertura)


@dataclass(frozen=True)
class MetricSpec:
    code: str
    name: str
    direction: Direction


METRICS: dict[str, MetricSpec] = {
    m.code: m
    for m in [
        # error de pronóstico y regresión
        MetricSpec("wape", "WAPE", Direction.LOWER),
        MetricSpec("mase", "MASE", Direction.LOWER),
        MetricSpec("bias", "Sesgo", Direction.ZERO),
        MetricSpec("pinball", "Pérdida pinball", Direction.LOWER),
        MetricSpec("pinball_multi", "Pinball promedio (0.1, 0.5, 0.9)", Direction.LOWER),
        MetricSpec("coverage", "Cobertura del intervalo", Direction.TARGET),
        MetricSpec("mae", "MAE", Direction.LOWER),
        MetricSpec("rmse", "RMSE", Direction.LOWER),
        MetricSpec("r2", "R²", Direction.HIGHER),
        # clasificación
        MetricSpec("roc_auc", "ROC-AUC", Direction.HIGHER),
        MetricSpec("pr_auc", "PR-AUC", Direction.HIGHER),
        MetricSpec("log_loss", "Log-loss", Direction.LOWER),
        MetricSpec("brier", "Brier", Direction.LOWER),
        MetricSpec("expected_cost", "Costo esperado", Direction.LOWER),
        MetricSpec("macro_f1", "Macro-F1", Direction.HIGHER),
        MetricSpec("balanced_accuracy", "Accuracy balanceada", Direction.HIGHER),
        # no supervisado
        MetricSpec("silhouette", "Silhouette", Direction.HIGHER),
        MetricSpec("ari_stability", "Estabilidad ARI entre remuestreos", Direction.HIGHER),
        MetricSpec("min_cluster_share", "Tamaño mínimo de segmento", Direction.HIGHER),
        MetricSpec("precision_at_k", "Precision@k", Direction.HIGHER),
        MetricSpec("rank_stability", "Estabilidad del ranking", Direction.HIGHER),
        MetricSpec("alert_rate", "Tasa de alertas", Direction.TARGET),
    ]
}


@dataclass(frozen=True)
class FamilyMetrics:
    """Métricas permitidas para una familia de problemas, según la tabla de §8."""

    default_primary: str
    allowed: frozenset[str]
    always_secondary: tuple[str, ...]


# Clave: (task.type, subtype). `None` en subtype aplica a cualquier subtipo no listado.
CATALOG: dict[tuple[str, str | None], FamilyMetrics] = {
    ("forecasting", "point"): FamilyMetrics(
        "wape", frozenset({"wape", "pinball", "mase", "bias", "mae", "rmse"}), ("bias", "mase")
    ),
    ("forecasting", "probabilistic"): FamilyMetrics(
        "pinball_multi",
        frozenset({"pinball_multi", "pinball", "coverage", "wape", "mase", "bias"}),
        ("coverage",),
    ),
    ("regression", None): FamilyMetrics(
        "mae", frozenset({"mae", "rmse", "pinball", "r2", "bias"}), ("r2", "bias")
    ),
    ("classification", "binary"): FamilyMetrics(
        "roc_auc",
        frozenset({"roc_auc", "pr_auc", "log_loss", "brier", "expected_cost"}),
        ("brier", "expected_cost"),
    ),
    ("classification", "multiclass"): FamilyMetrics(
        "log_loss",
        frozenset({"log_loss", "macro_f1", "balanced_accuracy"}),
        ("balanced_accuracy",),
    ),
    ("clustering", None): FamilyMetrics(
        "silhouette",
        frozenset({"silhouette", "ari_stability", "min_cluster_share"}),
        ("min_cluster_share",),
    ),
    ("anomaly", None): FamilyMetrics(
        "precision_at_k",
        frozenset({"precision_at_k", "rank_stability", "alert_rate"}),
        ("alert_rate",),
    ),
}


def family(task_type: str, subtype: str | None) -> FamilyMetrics | None:
    """Devuelve las métricas de la familia, o None si el tipo/subtipo no es válido."""
    if task_type == "forecasting" and subtype is None:
        subtype = "point"
    return CATALOG.get((task_type, subtype)) or CATALOG.get((task_type, None))


def is_better(code: str, candidate: float, reference: float, target: float = 0.0) -> bool:
    """True si `candidate` es estrictamente mejor que `reference` para la métrica."""
    return relative_improvement(code, candidate, reference, target) > 0


def relative_improvement(
    code: str, candidate: float, reference: float, target: float = 0.0
) -> float:
    """Mejora relativa de `candidate` sobre `reference`, positiva si es mejor.

    Se usa para `acceptance.min_relative_improvement`. Para métricas de "menor es mejor"
    es (ref - cand) / |ref|; para "mayor es mejor", (cand - ref) / |ref|; para las de
    distancia a un objetivo (sesgo, cobertura) se compara |x - target|.
    """
    spec = METRICS[code]
    if spec.direction is Direction.HIGHER:
        gain, scale = candidate - reference, abs(reference)
    elif spec.direction is Direction.LOWER:
        gain, scale = reference - candidate, abs(reference)
    else:
        goal = 0.0 if spec.direction is Direction.ZERO else target
        ref_dist, cand_dist = abs(reference - goal), abs(candidate - goal)
        gain, scale = ref_dist - cand_dist, ref_dist
    if scale == 0:
        return 0.0 if gain == 0 else float("inf") if gain > 0 else float("-inf")
    return gain / scale


# --------------------------------------------------------------------------- cálculo
#
# Implementaciones de las métricas puntuales que usan los adapters de la v0.1
# (forecasting) y la v0.2 (regresión). Reciben arrays alineados.


def objective_value(code: str, value: float, target: float = 0.0) -> float:
    """Valor a optimizar: se maximiza en HIGHER y se minimiza en el resto."""
    spec = METRICS[code]
    if spec.direction is Direction.ZERO:
        return abs(value)
    if spec.direction is Direction.TARGET:
        return abs(value - target)
    return value


def optimize_direction(code: str) -> str:
    return "maximize" if METRICS[code].direction is Direction.HIGHER else "minimize"


def _arrays(y: Any, y_hat: Any) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(y, dtype=float), np.asarray(y_hat, dtype=float)


def wape(y: Any, y_hat: Any) -> float:
    y, y_hat = _arrays(y, y_hat)
    denom = np.abs(y).sum()
    return float(np.abs(y - y_hat).sum() / denom) if denom else float("nan")


def mae(y: Any, y_hat: Any) -> float:
    y, y_hat = _arrays(y, y_hat)
    return float(np.mean(np.abs(y - y_hat)))


def rmse(y: Any, y_hat: Any) -> float:
    y, y_hat = _arrays(y, y_hat)
    return float(np.sqrt(np.mean((y - y_hat) ** 2)))


def bias(y: Any, y_hat: Any) -> float:
    """Sesgo relativo: (Σŷ − Σy) / Σ|y|. Positivo = sobrepronóstico."""
    y, y_hat = _arrays(y, y_hat)
    denom = np.abs(y).sum()
    return float((y_hat - y).sum() / denom) if denom else float("nan")


def r2(y: Any, y_hat: Any) -> float:
    y, y_hat = _arrays(y, y_hat)
    ss_tot = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - y_hat) ** 2).sum() / ss_tot) if ss_tot else float("nan")


def pinball(y: Any, y_hat: Any, quantile: float) -> float:
    y, y_hat = _arrays(y, y_hat)
    diff = y - y_hat
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def mase(y: Any, y_hat: Any, scale: Any) -> float:
    """MASE agregado: promedio de |error| / escala, con la escala de cada fila.

    `scale` es, por serie, el MAE del pronóstico naive en el período de entrenamiento.
    Las series con escala 0 (constantes) se excluyen.
    """
    y, y_hat = _arrays(y, y_hat)
    scale = np.asarray(scale, dtype=float)
    ok = scale > 0
    if not ok.any():
        return float("nan")
    return float(np.mean(np.abs(y[ok] - y_hat[ok]) / scale[ok]))


def coverage(y: Any, lo: Any, hi: Any) -> float:
    y, lo = _arrays(y, lo)
    hi = np.asarray(hi, dtype=float)
    return float(np.mean((y >= lo) & (y <= hi)))
