"""Esquemas pydantic de cada artefacto JSON (SPEC §13).

Todo JSON que escribe o lee `dscard` pasa por acá. Cambiar un esquema sube su
`schema_version` y obliga a revisar las skills que lo leen.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Artifact(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Approval(Artifact):
    gate: Literal[1, 2, 3]
    approved_at: datetime
    approved_by: str
    hashes: dict[str, str] = Field(description="hash de cada sección cubierta por el gate")
    run_id: str | None = None  # solo Gate 3
    note: str | None = None
    mode: Literal["terminal", "test_mode"] = "terminal"  # §11.4: test_mode = DSCARD_TEST_MODE=1


class Approvals(Artifact):
    """`approvals.json`: registro append-only de aprobaciones; vale la última por gate.

    v2: cada aprobación registra `mode` (terminal o modo de prueba).
    """

    schema_version: Literal[1, 2] = 2
    approvals: list[Approval] = Field(default_factory=list)

    def latest(self, gate: int) -> Approval | None:
        found = [a for a in self.approvals if a.gate == gate]
        return found[-1] if found else None


A = TypeVar("A", bound=Artifact)


def write(path: Path, artifact: Artifact) -> None:
    Path(path).write_text(artifact.model_dump_json(indent=2) + "\n", encoding="utf-8")


def read(path: Path, model: type[A]) -> A:
    return model.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- datos (etapas 1-2)


class Finding(Artifact):
    """Resultado de un control de §10."""

    code: str
    level: Literal["blocking", "warning"]
    message: str
    columns: list[str] = Field(default_factory=list)
    count: int | None = None


class AuditReport(Artifact):
    """`artifacts/data/audit.json`."""

    schema_version: Literal[1] = 1
    created_at: datetime
    data_hash: str
    data_section_hash: str
    n_rows: int
    n_columns: int
    n_series: int | None = None
    findings: list[Finding] = Field(default_factory=list)

    @property
    def blocking(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "blocking"]


class ColumnProfile(Artifact):
    name: str
    dtype: str
    null_frac: float
    n_unique: int
    mean: float | None = None
    std: float | None = None
    min: float | str | None = None
    max: float | str | None = None


class EdaSummary(Artifact):
    """`artifacts/data/eda_summary.json`."""

    schema_version: Literal[1] = 1
    created_at: datetime
    data_hash: str
    n_rows: int
    n_series: int | None = None
    period_start: str | None = None
    period_end: str | None = None
    columns: list[ColumnProfile]
    target: dict[str, float] = Field(default_factory=dict)
    # forecasting: tipo de demanda (Syntetos-Boylan) → share de series
    demand_segments: dict[str, float] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class LeakageFlags(Artifact):
    """`artifacts/data/leakage_flags.json`: advertencias para el Gate 2."""

    schema_version: Literal[1] = 1
    created_at: datetime
    data_hash: str
    flags: list[Finding] = Field(default_factory=list)


# --------------------------------------------------------------------------- run (etapas 3-8)


class SplitInfo(Artifact):
    fold: int | Literal["holdout"]
    # posiciones [inicio, fin) sobre el eje de tiempo ordenado (forecasting)
    train_periods: tuple[int, int] | None = None
    valid_periods: tuple[int, int] | None = None
    train_end: str | None = None
    valid_start: str | None = None
    valid_end: str | None = None
    # índices de fila (tabular, v0.2)
    train_idx: list[int] | None = None
    valid_idx: list[int] | None = None


class SplitsFile(Artifact):
    """`runs/<run_id>/splits.json`."""

    schema_version: Literal[1] = 1
    scheme: str
    n_periods: int | None = None
    folds: list[SplitInfo]
    holdout: SplitInfo | None = None


class FeaturesReport(Artifact):
    """`runs/<run_id>/features_report.json`."""

    schema_version: Literal[1] = 1
    lags: list[int] | Literal["auto"]
    rolling: list[int] | Literal["auto"]
    calendar: list[str] = Field(default_factory=list)
    future_exogenous: list[str] = Field(default_factory=list)
    lagged_exogenous: dict[str, int] = Field(default_factory=dict)
    static: list[str] = Field(default_factory=list)
    extra: list[str] = Field(default_factory=list)
    checks: list[Finding] = Field(default_factory=list)


class FoldScore(Artifact):
    fold: int | Literal["holdout"]
    metrics: dict[str, float]


class ModelResult(Artifact):
    name: str
    kind: Literal["baseline", "current_solution", "ml", "ensemble", "challenger"]
    params: dict[str, object] = Field(default_factory=dict)
    cv: dict[str, float] = Field(default_factory=dict)
    folds: list[FoldScore] = Field(default_factory=list)
    n_trials: int | None = None
    fit_seconds: float | None = None


class ModelResults(Artifact):
    """`baselines.json`, `search.json` y `ensemble.json`."""

    schema_version: Literal[1] = 1
    primary: str
    results: list[ModelResult] = Field(default_factory=list)
    weights: dict[str, float] | None = None  # solo ensemble


class Comparison(Artifact):
    reference: str
    reference_value: float
    candidate_value: float
    relative_improvement: float
    required: float
    passed: bool


class EvalReport(Artifact):
    """`runs/<run_id>/eval.json`."""

    schema_version: Literal[1] = 1
    run_id: str
    created_at: datetime
    primary: str
    best: str
    best_kind: str
    cv: dict[str, float]
    comparisons: list[Comparison] = Field(default_factory=list)
    accepted: bool
    reasons: list[str] = Field(default_factory=list)
    holdout: dict[str, dict[str, float]] | None = None  # modelo → métricas en holdout
    holdout_evaluations: int = 0
    final_model_uri: str | None = None
    holdout_drop: float | None = None  # caída relativa de la primaria CV → holdout


class ChallengerReport(Artifact):
    """`runs/<run_id>/challenger.json`."""

    schema_version: Literal[1] = 1
    backend: Literal["autogluon", "flaml", "none"]
    minutes: float
    cv: dict[str, float] = Field(default_factory=dict)
    folds: list[FoldScore] = Field(default_factory=list)
    holdout: dict[str, float] | None = None
    note: str | None = None


class StageRecord(Artifact):
    name: str
    started_at: datetime
    seconds: float
    status: Literal["ok", "failed", "skipped"]
    detail: str | None = None


class Manifest(Artifact):
    """`runs/<run_id>/manifest.json` (§12).

    v2: `test_mode` marca si un paso humano (§11.4) corrió con DSCARD_TEST_MODE=1.
    """

    schema_version: Literal[1, 2] = 2
    run_id: str
    created_at: datetime
    card_hash: str
    data_hash: str
    git_commit: str | None = None
    seed: int
    libraries: dict[str, str] = Field(default_factory=dict)
    stages: list[StageRecord] = Field(default_factory=list)
    skip_gates: bool = False
    holdout_evaluations: int = 0
    test_mode: bool = False


class HoldoutEvent(Artifact):
    run_id: str
    at: datetime
    model: str
    mode: Literal["terminal", "test_mode"] = "terminal"


class HoldoutLog(Artifact):
    """`artifacts/holdout_log.json`: cada evaluación del holdout en el proyecto.

    v2: cada evento registra `mode`.
    """

    schema_version: Literal[1, 2] = 2
    events: list[HoldoutEvent] = Field(default_factory=list)


# --------------------------------------------------------------------------- capa IA


class ProfileColumn(Artifact):
    name: str
    dtype: str
    null_frac: float
    n_unique: int
    sensitive: bool = False
    min: float | str | None = None
    max: float | str | None = None
    mean: float | None = None


class Profile(Artifact):
    """Salida de `dscard profile --json`: lo que la IA puede saber de los datos (§11.5)."""

    schema_version: Literal[1] = 1
    path: str
    n_rows: int
    n_columns: int
    n_series: int | None = None
    period_start: str | None = None
    period_end: str | None = None
    columns: list[ProfileColumn]
    sample_rows: list[dict[str, object]] | None = None
    notes: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- catálogo (§11.9)

ToolStatus = Literal["pick", "alternative", "watch", "avoid"]
LicenseClass = Literal["open", "open-core", "restricted", "source-available", "proprietary-free"]
# Licencias que permiten recomendar una herramienta por defecto en un proyecto de empresa.
PICKABLE_LICENSES: frozenset[str] = frozenset({"open", "open-core"})


class ToolEntry(Artifact):
    """Una herramienta dentro de un desafío del catálogo."""

    name: str = Field(min_length=1)
    status: ToolStatus
    url: str = Field(pattern=r"^https://")
    license: str = Field(min_length=1)
    license_class: LicenseClass
    pypi: str | None = Field(default=None, description="paquete de PyPI, para revisar releases")
    in_framework: bool = False
    use_when: str = Field(min_length=1)
    avoid_when: str | None = None
    evidence: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _rules(self) -> ToolEntry:
        if self.status in ("watch", "avoid") and not self.avoid_when:
            raise ValueError(f"{self.name}: status {self.status} exige avoid_when")
        if self.status == "pick" and self.license_class not in PICKABLE_LICENSES:
            raise ValueError(f"{self.name}: un pick necesita licencia open u open-core")
        if any(not e.startswith("https://") for e in self.evidence):
            raise ValueError(f"{self.name}: la evidencia son URLs https")
        return self


class ToolCategory(Artifact):
    """Un desafío típico de un data scientist y sus herramientas."""

    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    title: str = Field(min_length=1)
    problem: str = Field(min_length=1)
    note: str | None = None
    tools: list[ToolEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_pick(self) -> ToolCategory:
        if not any(t.status == "pick" for t in self.tools):
            raise ValueError(f"{self.id}: cada desafío necesita al menos un pick")
        names = [t.name for t in self.tools]
        if len(names) != len(set(names)):
            raise ValueError(f"{self.id}: herramientas repetidas")
        return self


class Toolbox(Artifact):
    """`toolbox.yaml` del paquete: catálogo "desafío → herramientas"."""

    schema_version: Literal[1] = 1
    reviewed: date
    categories: list[ToolCategory] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> Toolbox:
        ids = [c.id for c in self.categories]
        if len(ids) != len(set(ids)):
            raise ValueError("ids de desafío repetidos")
        return self
