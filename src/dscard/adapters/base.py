"""Interfaz común de los adapters (SPEC §9) y tipos de soporte.

Diferencia con el pseudocódigo de §9 (registrada en §18): el adapter se construye con el
card y recibe los datos una vez con `prepare(df)`. Así `fit_predict(spec, params, split)`
no necesita el DataFrame en cada llamada y la preparación (ids, tipos, rezagos de
exógenas) se hace una sola vez.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

import pandas as pd

if TYPE_CHECKING:
    import optuna

    from dscard.card import Card, Issue
    from dscard.schemas import FeaturesReport, Finding

ModelKind = Literal["baseline", "current_solution", "ml", "challenger"]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: ModelKind
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Split:
    """Una partición train/validación. `fold` es un entero o "holdout"."""

    fold: int | Literal["holdout"]
    train_end: pd.Timestamp | None = None
    valid_start: pd.Timestamp | None = None
    valid_end: pd.Timestamp | None = None
    train_idx: Any = None
    valid_idx: Any = None


@dataclass(frozen=True)
class SplitPlan:
    scheme: str
    folds: list[Split]
    holdout: Split | None
    n_periods: int | None = None
    periods: list[pd.Timestamp] | None = None

    def dev_end(self) -> pd.Timestamp | None:
        """Último período antes del holdout (todo lo que se puede usar al iterar)."""
        return self.holdout.train_end if self.holdout else None


# Predicciones: DataFrame con columnas `fold`, claves de fila, `y`, `y_hat` y opcionalmente
# `y_lo`/`y_hi` (intervalos). Los adapters documentan sus claves.
Predictions = pd.DataFrame


class TaskAdapter(Protocol):
    name: str
    kind: Literal["supervised", "unsupervised"]

    def __init__(self, card: Card) -> None: ...
    def validate_card(self, card: Card) -> list[Issue]: ...
    def prepare(self, df: pd.DataFrame) -> None: ...
    def audit(self, df: pd.DataFrame) -> list[Finding]: ...
    def eda(self, df: pd.DataFrame) -> dict[str, Any]: ...
    def make_splits(self, df: pd.DataFrame, card: Card) -> SplitPlan: ...
    def build_features(self, df: pd.DataFrame, card: Card, fit_idx: Any) -> FeaturesReport: ...
    def baselines(self, card: Card) -> list[ModelSpec]: ...
    def candidate_models(self, card: Card) -> list[ModelSpec]: ...
    def search_space(self, model: str, trial: optuna.Trial) -> dict[str, Any]: ...
    def fit_predict(self, spec: ModelSpec, params: dict[str, Any], split: Split) -> Predictions: ...
    def fit_final(self, spec: ModelSpec, params: dict[str, Any]) -> Any: ...
    def score(self, preds: Predictions, card: Card) -> dict[str, float]: ...
    def error_slices(self, preds: Predictions, card: Card) -> pd.DataFrame: ...


class AdapterNotAvailable(Exception):
    pass


def get_adapter(card: Card) -> TaskAdapter:
    """Devuelve el adapter del tipo de problema del card (§4: si no hay, la ruta es guiada)."""
    if card.task.type == "forecasting":
        try:
            from dscard.adapters.forecasting import ForecastingAdapter
        except ImportError as exc:  # pragma: no cover - depende del entorno
            raise AdapterNotAvailable(
                f"falta el extra de forecasting: `uv sync --extra forecast` ({exc})"
            ) from exc
        return ForecastingAdapter(card)
    raise AdapterNotAvailable(
        f"{card.task.type} no tiene adapter en esta versión: la ruta es guiada (route.md)"
    )
