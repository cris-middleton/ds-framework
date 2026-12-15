"""`dscard audit`: controles bloqueantes de §10 y esquema pandera de los datos."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from dscard import schemas
from dscard.adapters.base import AdapterNotAvailable, get_adapter
from dscard.card import DataInfo, check_data
from dscard.errors import StageBlocked
from dscard.runtime import Project

AUDIT_FILE = "audit.json"
SCHEMA_FILE = "schema.py"


def is_fresh(project: Project, filename: str) -> bool:
    """El artefacto de datos existe y corresponde a los datos y a la sección `data` actuales."""
    path = project.data_artifacts / filename
    if not path.exists():
        return False
    model = {AUDIT_FILE: schemas.AuditReport, "eda_summary.json": schemas.EdaSummary}[filename]
    art = schemas.read(path, model)
    same_section = getattr(art, "data_section_hash", project.data_section_hash)
    return art.data_hash == project.data_hash and same_section == project.data_section_hash


def column_findings(project: Project, df: pd.DataFrame) -> list[schemas.Finding]:
    card = project.card
    t = card.task
    n_periods = None
    if t.time_col in df:
        n_periods = int(pd.to_datetime(df[t.time_col], errors="coerce").nunique())
    findings = [
        schemas.Finding(code=i.code, level="blocking", message=f"{i.path}: {i.message}")
        for i in check_data(card, DataInfo(frozenset(df.columns), n_periods))
    ]
    numeric_target = t.type in {"forecasting", "regression"}
    if t.target in df and numeric_target and not pd.api.types.is_numeric_dtype(df[t.target]):
        findings.append(
            schemas.Finding(
                code="bad_type",
                level="blocking",
                message=f"el target {t.target} debe ser numérico",
                columns=[t.target],
            )
        )
    if t.target in df:
        null_frac = float(df[t.target].isna().mean())
        if null_frac > card.data.max_target_null:
            findings.append(
                schemas.Finding(
                    code="target_nulls",
                    level="blocking",
                    message=f"el target es nulo en {null_frac:.1%} de las filas "
                    f"(máximo {card.data.max_target_null:.0%}, data.max_target_null)",
                    columns=[t.target],
                    count=int(df[t.target].isna().sum()),
                )
            )
    return findings


def pandera_schema(df: pd.DataFrame) -> str:
    """Código de un esquema pandera que describe los datos auditados."""
    lines = [
        '"""Esquema generado por `dscard audit`. Validar con: schema.validate(df)."""',
        "",
        "import pandera.pandas as pa",
        "",
        "schema = pa.DataFrameSchema(",
        "    {",
    ]
    for col in df.columns:
        dtype = str(df[col].dtype)
        if dtype == "object":
            dtype = "str"
        nullable = bool(df[col].isna().any())
        lines.append(f"        {col!r}: pa.Column({dtype!r}, nullable={nullable}, coerce=True),")
    lines += ["    },", "    strict=False,", ")", ""]
    return "\n".join(lines)


def run_audit(project: Project, force: bool = False) -> schemas.AuditReport:
    path = project.data_artifacts / AUDIT_FILE
    if not force and is_fresh(project, AUDIT_FILE):
        report = schemas.read(path, schemas.AuditReport)
    else:
        if not project.data_path.exists():
            raise StageBlocked("audit", f"no existe {project.card.data.path}")
        df = project.load_data()
        findings = column_findings(project, df)
        n_series = None
        if not any(f.level == "blocking" for f in findings):
            try:
                adapter = get_adapter(project.card)
            except AdapterNotAvailable:
                adapter = None
            if adapter is not None:
                findings += adapter.audit(df)
            t = project.card.task
            if t.id_cols:
                n_series = int(df[t.id_cols].drop_duplicates().shape[0])
        report = schemas.AuditReport(
            created_at=datetime.now(UTC),
            data_hash=project.data_hash,
            data_section_hash=project.data_section_hash,
            n_rows=len(df),
            n_columns=df.shape[1],
            n_series=n_series,
            findings=findings,
        )
        schemas.write(path, report)
        (project.data_artifacts / SCHEMA_FILE).write_text(pandera_schema(df), encoding="utf-8")
    if report.blocking:
        raise StageBlocked("audit", "la auditoría tiene hallazgos bloqueantes", report.blocking)
    return report
