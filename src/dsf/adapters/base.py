"""Interfaz común de los adapters (SPEC §9).

Solo el contrato. Los tipos de soporte (`SplitPlan`, `FeatureSet`, `ModelSpec`,
`Predictions`) se concretan en las sesiones 3 a 5; acá son marcadores para que la
interfaz quede escrita y tipada desde el esqueleto.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    import pandas as pd

    from dsf.card import Card, Issue

SplitPlan = Any
Split = Any
FeatureSet = Any
ModelSpec = Any
Predictions = Any
Trial = Any  # optuna.Trial


class TaskAdapter(Protocol):
    name: str
    kind: Literal["supervised", "unsupervised"]

    def validate_card(self, card: Card) -> list[Issue]: ...
    def make_splits(self, df: pd.DataFrame, card: Card) -> SplitPlan: ...
    def build_features(self, df: pd.DataFrame, card: Card, fit_idx: Any) -> FeatureSet: ...
    def baselines(self, card: Card) -> list[ModelSpec]: ...
    def candidate_models(self, card: Card) -> list[ModelSpec]: ...
    def search_space(self, model: str, trial: Trial) -> dict[str, Any]: ...
    def fit_predict(self, spec: ModelSpec, params: dict[str, Any], split: Split) -> Predictions: ...
    def score(self, preds: Predictions, card: Card) -> dict[str, float]: ...
    def error_slices(self, preds: Predictions, card: Card) -> pd.DataFrame: ...
