"""Problem card: esquema pydantic y reglas de validación (SPEC §7).

Hay dos niveles de validación:

1. **Esquema** (pydantic): tipos, campos obligatorios, valores permitidos.
2. **Reglas** (`check_rules`): reglas cruzadas de §7 que solo miran el card, y
   (`check_data`): reglas que necesitan las columnas o la historia de los datos.

Todas devuelven `Issue`s en vez de cortar en el primer error, para que `dscard validate`
muestre todo lo que hay que corregir de una vez.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError

from dscard import metrics

CARD_FILENAME = "problem_card.yaml"
PLACEHOLDER = "TODO"

TaskType = Literal["forecasting", "regression", "classification", "clustering", "anomaly"]
Scheme = Literal["kfold", "stratified_kfold", "group_kfold", "time_split", "rolling_origin"]

SUPERVISED = {"forecasting", "regression", "classification"}
UNSUPERVISED = {"clustering", "anomaly"}
FORECAST_SCHEMES = {"rolling_origin", "time_split"}
FORECAST_RULES = re.compile(r"^(naive|seasonal_naive|moving_average_\d+)$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- secciones


class CurrentSolution(_Strict):
    description: str | None = None
    predictions_col: str | None = None
    rule: str | None = None


class Business(_Strict):
    question: str
    decision: str
    decision_owner: str
    cost_of_error: str
    success_criteria: str | None = None
    current_solution: CurrentSolution | None = None


class Task(_Strict):
    type: TaskType
    subtype: Literal["point", "probabilistic", "binary", "multiclass"] | None = None
    target: str | None = None
    id_cols: list[str] = Field(default_factory=list)
    time_col: str | None = None
    freq: Literal["D", "W", "M"] | None = None
    horizon: PositiveInt | None = None
    group_col: str | None = None


class Sample(_Strict):
    series: PositiveInt | None = None
    rows: PositiveInt | None = None


class Data(_Strict):
    path: str
    exogenous: list[str] = Field(default_factory=list)
    known_in_future: list[str] = Field(default_factory=list)
    static_features: list[str] = Field(default_factory=list)
    drop_cols: list[str] = Field(default_factory=list)
    sample: Sample | None = None
    max_target_null: Annotated[float, Field(ge=0, le=1)] = 0.05  # §10: bloqueante configurable


class Features(_Strict):
    lags: Literal["auto"] | list[PositiveInt] = "auto"
    rolling: Literal["auto"] | list[PositiveInt] = "auto"
    calendar: bool = True
    encoding: Literal["auto", "onehot", "target", "native"] = "auto"
    extra: list[str] = Field(default_factory=list)


class Holdout(_Strict):
    kind: Literal["last_periods", "fraction"]
    size: Annotated[float, Field(gt=0)]


class Validation(_Strict):
    scheme: Scheme | None = None  # se resuelve según el tipo de problema
    n_splits: Annotated[int, Field(ge=2)] = 5
    step: PositiveInt | None = None  # rolling_origin; por defecto = horizon
    holdout: Holdout | None = None  # se resuelve según el tipo de problema


class Metrics(_Strict):
    primary: str | None = None  # por defecto, la primaria de §8 para el tipo
    secondary: list[str] | None = None  # por defecto, las "siempre secundarias" de §8
    quantile: Annotated[float, Field(gt=0, lt=1)] | None = None
    costs: dict[Literal["fp", "fn"], Annotated[float, Field(ge=0)]] | None = None
    threshold: Literal["optimize_cost"] | float | None = None


class Acceptance(_Strict):
    min_relative_improvement: Annotated[float, Field(ge=0)] = 0.0
    must_beat_current_solution: bool = True
    min_primary: float | None = None


class Search(_Strict):
    models: Literal["auto"] | list[str] = "auto"
    n_trials: PositiveInt = 100
    timeout_minutes: PositiveInt = 60
    ensemble: Literal["none", "mean", "weighted_mean", "stacking"] = "weighted_mean"
    challenger: Literal["none", "autogluon", "flaml"] = "autogluon"
    challenger_minutes: Annotated[float, Field(gt=0)] = 15


class Constraints(_Strict):
    interpretability: Literal["low", "medium", "high"] = "medium"
    max_train_minutes: PositiveInt = 120
    seed: int = 42


class Card(_Strict):
    card_version: Literal[1] = 1
    project: Annotated[str, Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")]
    business: Business
    task: Task
    data: Data
    features: Features = Field(default_factory=Features)
    validation: Validation = Field(default_factory=Validation)
    metrics: Metrics = Field(default_factory=Metrics)
    acceptance: Acceptance = Field(default_factory=Acceptance)
    search: Search = Field(default_factory=Search)
    constraints: Constraints = Field(default_factory=Constraints)


# --------------------------------------------------------------------------- issues


@dataclass(frozen=True)
class Issue:
    code: str
    path: str
    message: str
    level: Literal["error", "warning"] = "error"

    def __str__(self) -> str:
        return f"[{self.code}] {self.path}: {self.message}"


class CardError(Exception):
    def __init__(self, issues: list[Issue]):
        self.issues = issues
        super().__init__("\n".join(str(i) for i in issues))


# --------------------------------------------------------------------------- carga


def parse_card(raw: dict[str, Any]) -> Card:
    """Valida el esquema y resuelve los valores por defecto que dependen del tipo."""
    try:
        card = Card.model_validate(raw)
    except ValidationError as exc:
        raise CardError(
            [
                Issue("schema", ".".join(str(p) for p in err["loc"]) or "card", err["msg"])
                for err in exc.errors()
            ]
        ) from None
    return resolve_defaults(card)


def load_card(path: Path) -> Card:
    path = Path(path)
    if path.is_dir():
        path = path / CARD_FILENAME
    if not path.exists():
        raise CardError([Issue("missing", str(path), "no existe el problem card")])
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise CardError([Issue("yaml", str(path), str(exc))]) from None
    if not isinstance(raw, dict):
        raise CardError([Issue("yaml", str(path), "el card debe ser un mapa YAML")])
    return parse_card(raw)


def resolve_defaults(card: Card) -> Card:
    """Completa los valores por defecto de §7 que dependen del tipo de problema.

    - forecasting: esquema `rolling_origin`, `step` = horizonte, holdout de `horizon` períodos.
    - tabular con `time_col`: `time_split`; el holdout `last_periods` se declara a mano
      porque su tamaño depende del problema.
    - tabular con `group_col`: `group_kfold` (o `time_split` si hay tiempo).
    - tabular sin tiempo ni grupos: `stratified_kfold` en clasificación, `kfold` si no;
      holdout de fracción 0.2.
    - no supervisado: `kfold` (para remuestreos), sin holdout.
    - métricas: primaria y secundarias por defecto del catálogo §8.
    """
    card = card.model_copy(deep=True)
    t, v, m = card.task, card.validation, card.metrics

    if v.scheme is None:
        if t.type == "forecasting":
            v.scheme = "rolling_origin"
        elif t.type in UNSUPERVISED:
            v.scheme = "kfold"
        elif t.time_col:
            v.scheme = "time_split"
        elif t.group_col:
            v.scheme = "group_kfold"
        elif t.type == "classification":
            v.scheme = "stratified_kfold"
        else:
            v.scheme = "kfold"

    if v.step is None and v.scheme == "rolling_origin" and t.horizon:
        v.step = t.horizon

    if v.holdout is None and t.type in SUPERVISED:
        if t.type == "forecasting":
            if t.horizon:
                v.holdout = Holdout(kind="last_periods", size=t.horizon)
        elif not t.time_col:  # con tiempo, el tamaño del holdout se declara explícito
            v.holdout = Holdout(kind="fraction", size=0.2)

    fam = metrics.family(t.type, t.subtype)
    if fam is not None:
        if m.primary is None:
            m.primary = fam.default_primary
        if m.secondary is None:
            m.secondary = [c for c in fam.always_secondary if c != m.primary]
    return card


# --------------------------------------------------------------------------- reglas


def check_rules(card: Card) -> list[Issue]:
    """Reglas de §7 que se pueden verificar sin abrir los datos."""
    issues: list[Issue] = []
    add = issues.append
    t, d, v, m = card.task, card.data, card.validation, card.metrics
    cs = card.business.current_solution

    # Placeholders que dejó `dscard init --no-input`.
    for path, value in _walk(card.model_dump()):
        if value == PLACEHOLDER:
            add(Issue("placeholder", path, f"falta completar (dice {PLACEHOLDER})"))

    # Target
    if t.type in SUPERVISED and not t.target:
        add(Issue("target_required", "task.target", f"{t.type} exige target"))
    if t.type == "clustering" and t.target:
        add(Issue("unsupervised_target", "task.target", "clustering no lleva target"))

    # Forecasting
    if t.type == "forecasting":
        for field in ("time_col", "freq", "horizon", "id_cols"):
            if not getattr(t, field):
                add(Issue("forecasting_required", f"task.{field}", "forecasting lo exige"))
        if v.scheme not in FORECAST_SCHEMES:
            add(
                Issue(
                    "forecasting_scheme",
                    "validation.scheme",
                    "forecasting solo admite rolling_origin o time_split",
                )
            )
        if v.holdout is not None:
            if v.holdout.kind != "last_periods":
                add(
                    Issue(
                        "forecasting_holdout_kind",
                        "validation.holdout.kind",
                        "forecasting exige holdout last_periods",
                    )
                )
            elif t.horizon and v.holdout.size < t.horizon:
                add(
                    Issue(
                        "holdout_lt_horizon",
                        "validation.holdout.size",
                        f"debe ser >= horizon ({t.horizon})",
                    )
                )
        if cs and cs.rule and not FORECAST_RULES.match(cs.rule):
            add(
                Issue(
                    "unknown_rule",
                    "business.current_solution.rule",
                    f"'{cs.rule}' no está en el catálogo (naive, seasonal_naive, moving_average_N)",
                )
            )

    # Subtipo
    if t.type == "classification" and t.subtype not in {"binary", "multiclass"}:
        add(Issue("classification_subtype", "task.subtype", "exige binary o multiclass"))
    elif t.type == "forecasting" and t.subtype not in {None, "point", "probabilistic"}:
        add(Issue("subtype_mismatch", "task.subtype", "forecasting admite point o probabilistic"))
    elif t.type not in {"classification", "forecasting"} and t.subtype is not None:
        add(Issue("subtype_mismatch", "task.subtype", f"{t.type} no lleva subtype"))

    # Esquemas
    if v.scheme == "stratified_kfold" and t.type != "classification":
        add(Issue("stratified_scheme", "validation.scheme", "solo aplica a clasificación"))
    if v.scheme == "group_kfold" and not t.group_col:
        add(Issue("group_scheme", "validation.scheme", "group_kfold exige task.group_col"))
    if t.group_col and v.scheme in {"kfold", "stratified_kfold"}:
        add(
            Issue(
                "group_split",
                "validation.scheme",
                "con group_col un esquema aleatorio reparte grupos entre splits; "
                "usar group_kfold o time_split",
            )
        )
    if v.scheme in {"time_split", "rolling_origin"} and not t.time_col:
        add(Issue("time_scheme", "validation.scheme", f"{v.scheme} exige task.time_col"))

    # Holdout
    if v.holdout is None and t.type in SUPERVISED:
        add(Issue("holdout_required", "validation.holdout", "falta declarar el holdout"))
    if v.holdout is not None:
        if t.type in UNSUPERVISED:
            add(Issue("unsupervised_holdout", "validation.holdout", f"{t.type} no lleva holdout"))
        elif v.holdout.kind == "fraction" and not 0 < v.holdout.size < 1:
            add(Issue("holdout_fraction", "validation.holdout.size", "una fracción va entre 0 y 1"))
        elif v.holdout.kind == "last_periods" and v.holdout.size != int(v.holdout.size):
            add(Issue("holdout_periods", "validation.holdout.size", "debe ser un entero"))
        if v.holdout.kind == "last_periods" and not t.time_col and t.type != "forecasting":
            add(Issue("holdout_time", "validation.holdout.kind", "exige task.time_col"))

    # No supervisado
    if t.type in UNSUPERVISED and card.acceptance.min_primary is None:
        add(Issue("min_primary_required", "acceptance.min_primary", f"{t.type} lo exige"))

    # Métricas
    fam = metrics.family(t.type, t.subtype)
    if fam is not None:
        if m.primary not in fam.allowed:
            add(
                Issue(
                    "metric_catalog",
                    "metrics.primary",
                    f"'{m.primary}' no es del catálogo de {t.type}: {sorted(fam.allowed)}",
                )
            )
        for code in m.secondary or []:
            if code not in fam.allowed:
                add(Issue("metric_catalog", "metrics.secondary", f"'{code}' no es de {t.type}"))
    used = {m.primary, *(m.secondary or [])}
    if m.threshold == "optimize_cost" and not m.costs:
        add(Issue("costs_required", "metrics.costs", "threshold: optimize_cost exige costs"))
    if "expected_cost" in used and not m.costs:
        add(Issue("costs_required", "metrics.costs", "expected_cost exige costs"))
    if m.threshold is not None and not (t.type == "classification" and t.subtype == "binary"):
        add(Issue("threshold_binary", "metrics.threshold", "el umbral solo aplica a binaria"))
    if "pinball" in used and m.quantile is None:
        add(Issue("quantile_required", "metrics.quantile", "pinball exige quantile"))

    # Columnas
    unknown_future = set(d.known_in_future) - set(d.exogenous)
    if unknown_future:
        add(
            Issue(
                "known_in_future_subset",
                "data.known_in_future",
                f"no están en exogenous: {sorted(unknown_future)}",
            )
        )
    if cs and cs.predictions_col:
        feature_cols = {*d.exogenous, *d.static_features, *card.features.extra}
        if cs.predictions_col in feature_cols:
            add(
                Issue(
                    "predictions_col_feature",
                    "business.current_solution.predictions_col",
                    "la predicción actual nunca se usa como feature",
                )
            )
        if cs.predictions_col == t.target:
            add(
                Issue(
                    "predictions_col_feature",
                    "business.current_solution.predictions_col",
                    "no puede ser el target",
                )
            )
    if t.target and t.target in {*d.exogenous, *d.static_features, *card.features.extra}:
        add(Issue("target_as_feature", "data", "el target no puede ser feature"))
    return issues


@dataclass(frozen=True)
class DataInfo:
    """Lo mínimo de los datos que necesita `check_data`."""

    columns: frozenset[str]
    n_periods: int | None = None  # períodos distintos en time_col, si aplica


def read_data_info(card: Card, base_dir: Path) -> DataInfo:
    """Lee solo los nombres de columnas y la cantidad de períodos, sin cargar todo."""
    import pandas as pd

    path = (Path(base_dir) / card.data.path).resolve()
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        columns = list(pq.read_schema(path).names)
        reader = lambda cols: pd.read_parquet(path, columns=cols)  # noqa: E731
    elif path.suffix == ".csv":
        columns = list(pd.read_csv(path, nrows=0).columns)
        reader = lambda cols: pd.read_csv(path, usecols=cols)  # noqa: E731
    else:
        raise CardError([Issue("data_format", "data.path", "solo se admiten .csv y .parquet")])
    n_periods = None
    tc = card.task.time_col
    if tc and tc in columns:
        n_periods = int(reader([tc])[tc].nunique())
    return DataInfo(frozenset(columns), n_periods)


def check_data(card: Card, info: DataInfo) -> list[Issue]:
    """Reglas de §7 que dependen de los datos: columnas existentes e historia suficiente."""
    issues: list[Issue] = []
    t, d, v = card.task, card.data, card.validation
    cs = card.business.current_solution

    referenced = {
        "task.target": [t.target],
        "task.id_cols": t.id_cols,
        "task.time_col": [t.time_col],
        "task.group_col": [t.group_col],
        "data.exogenous": d.exogenous,
        "data.static_features": d.static_features,
        "data.drop_cols": d.drop_cols,
        "features.extra": card.features.extra,
        "business.current_solution.predictions_col": [cs.predictions_col if cs else None],
    }
    for path, cols in referenced.items():
        missing = [c for c in cols if c and c not in info.columns]
        if missing:
            issues.append(Issue("column_missing", path, f"no existen en los datos: {missing}"))

    if t.type == "forecasting" and info.n_periods is not None and t.horizon and v.holdout:
        step = v.step or t.horizon
        # mínimo: un horizonte para entrenar + las ventanas de CV + el holdout
        needed = t.horizon + step * (v.n_splits - 1) + t.horizon + int(v.holdout.size)
        if info.n_periods < needed:
            issues.append(
                Issue(
                    "history_too_short",
                    "validation",
                    f"hay {info.n_periods} períodos y holdout + {v.n_splits} ventanas de CV "
                    f"necesitan al menos {needed}",
                )
            )
    return issues


def validate(card: Card, base_dir: Path | None = None) -> tuple[list[Issue], bool]:
    """Corre todas las reglas. Devuelve (issues, si se revisaron los datos)."""
    issues = check_rules(card)
    if base_dir is None or not (Path(base_dir) / card.data.path).exists():
        return issues, False
    return issues + check_data(card, read_data_info(card, base_dir)), True


def _walk(obj: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if isinstance(obj, dict):
        return [kv for k, val in obj.items() for kv in _walk(val, f"{prefix}{k}.")]
    if isinstance(obj, list):
        return [kv for i, val in enumerate(obj) for kv in _walk(val, f"{prefix}{i}.")]
    return [(prefix.rstrip("."), obj)]
