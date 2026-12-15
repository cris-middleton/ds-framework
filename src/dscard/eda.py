"""`dscard eda`: perfil de los datos, segmentación y banderas de fuga (§10, advertencias)."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from importlib.resources import files

import numpy as np
import pandas as pd
from jinja2 import Template

from dscard import schemas
from dscard.adapters.base import AdapterNotAvailable, get_adapter
from dscard.audit import is_fresh, run_audit
from dscard.runtime import Project
from dscard.settings import load_settings

SUMMARY_FILE = "eda_summary.json"
FLAGS_FILE = "leakage_flags.json"
HTML_FILE = "eda.html"
CORR_THRESHOLD = 0.95
SUSPICIOUS_NAME = re.compile(
    r"(_final$|_resultado|resultado_|fecha_cierre|_cierre$|_post$|_after$|outcome|_result$)",
    re.IGNORECASE,
)
PROFILE_SAMPLE_ROWS = 200_000


def profile_columns(
    df: pd.DataFrame, sensitive: set[str] | frozenset[str] = frozenset()
) -> list[schemas.ColumnProfile]:
    """Perfil por columna; las sensibles (dscard.toml) no exponen valores (§11.5)."""
    out = []
    for col in df.columns:
        s = df[col]
        p = schemas.ColumnProfile(
            name=str(col),
            dtype=str(s.dtype),
            null_frac=round(float(s.isna().mean()), 6),
            n_unique=int(s.nunique(dropna=True)),
        )
        if col in sensitive:
            pass
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            desc = s.describe()
            p.mean, p.std = _num(desc.get("mean")), _num(desc.get("std"))
            p.min, p.max = _num(desc.get("min")), _num(desc.get("max"))
        elif pd.api.types.is_datetime64_any_dtype(s):
            p.min, p.max = str(s.min()), str(s.max())
        out.append(p)
    return out


def _num(x: object) -> float | None:
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return None if np.isnan(v) else round(v, 6)


def feature_columns(project: Project) -> list[str]:
    d, f = project.card.data, project.card.features
    return list(dict.fromkeys([*d.exogenous, *d.static_features, *f.extra]))


def leakage_flags(project: Project, df: pd.DataFrame) -> list[schemas.Finding]:
    card = project.card
    t = card.task
    target = t.target
    flags: list[schemas.Finding] = []
    feats = [c for c in feature_columns(project) if c in df]

    # nombres que sugieren información posterior al evento
    excluded = {target, t.time_col, *t.id_cols}
    suspicious = [c for c in df.columns if c not in excluded and SUSPICIOUS_NAME.search(str(c))]
    if suspicious:
        flags.append(
            schemas.Finding(
                code="suspicious_name",
                level="warning",
                message="nombres que sugieren información posterior al evento",
                columns=suspicious,
            )
        )
    if not target or target not in df:
        return flags
    y = pd.to_numeric(df[target], errors="coerce")

    # correlación muy alta con el target
    for c in feats:
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 1:
            corr = y.corr(df[c].astype(float))
            if pd.notna(corr) and abs(corr) > CORR_THRESHOLD:
                flags.append(
                    schemas.Finding(
                        code="high_correlation",
                        level="warning",
                        message=f"{c} tiene correlación {corr:.3f} con el target: posible fuga",
                        columns=[c],
                    )
                )

    # agregados del target calculados sobre todo el dataset
    groupings = [t.id_cols] if t.id_cols else []
    groupings += [[c] for c in card.data.static_features if c in df]
    for c in feats:
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        for g in groupings:
            grouped = df.groupby(g, observed=True, dropna=False)
            if grouped[c].nunique().max() > 1:
                continue
            target_mean = grouped[target].transform("mean")
            if np.allclose(df[c].astype(float), target_mean, equal_nan=True, rtol=1e-6):
                flags.append(
                    schemas.Finding(
                        code="global_aggregate",
                        level="warning",
                        message=f"{c} coincide con la media del target por {'+'.join(g)} "
                        "calculada sobre todo el dataset",
                        columns=[c],
                    )
                )
                break
    return flags


def _summary_notes(n_sample: int, n_rows: int, sensitive: set[str]) -> list[str]:
    notes = []
    if n_sample < n_rows:
        notes.append(f"perfil calculado sobre una muestra de {n_sample} filas")
    if sensitive:
        notes.append(f"columnas sensibles, sin valores (dscard.toml): {sorted(sensitive)}")
    return notes


def run_eda(project: Project, force: bool = False) -> schemas.EdaSummary:
    run_audit(project)
    path = project.data_artifacts / SUMMARY_FILE
    if not force and is_fresh(project, SUMMARY_FILE):
        return schemas.read(path, schemas.EdaSummary)
    card = project.card
    df = project.load_data()
    sample = df.sample(n=PROFILE_SAMPLE_ROWS, random_state=0) if len(df) > 200_000 else df
    sensitive = set(load_settings(project.dir).ai.sensitive_cols)
    target_stats: dict[str, float] = {}
    if card.task.target and card.task.target in df:
        y = pd.to_numeric(df[card.task.target], errors="coerce")
        target_stats = {
            "mean": float(y.mean()),
            "std": float(y.std()),
            "min": float(y.min()),
            "max": float(y.max()),
            "zero_frac": float((y == 0).mean()),
            "null_frac": float(y.isna().mean()),
        }
        if card.task.target in sensitive:
            target_stats = {"null_frac": target_stats["null_frac"]}
    extra: dict[str, object] = {}
    try:
        adapter = get_adapter(card)
        extra = adapter.eda(df)
    except AdapterNotAvailable:
        pass
    segments_table = extra.pop("segments_table", None)
    if isinstance(segments_table, pd.DataFrame):
        segments_table.to_csv(project.data_artifacts / "segments.csv", index=False)

    summary = schemas.EdaSummary(
        created_at=datetime.now(UTC),
        data_hash=project.data_hash,
        n_rows=len(df),
        n_series=extra.get("n_series"),  # type: ignore[arg-type]
        period_start=extra.get("period_start"),  # type: ignore[arg-type]
        period_end=extra.get("period_end"),  # type: ignore[arg-type]
        columns=profile_columns(sample, sensitive),
        target=target_stats,
        demand_segments=extra.get("demand_segments", {}),  # type: ignore[arg-type]
        notes=_summary_notes(len(sample), len(df), sensitive),
    )
    flags = schemas.LeakageFlags(
        created_at=summary.created_at,
        data_hash=project.data_hash,
        flags=leakage_flags(project, df),
    )
    schemas.write(path, summary)
    schemas.write(project.data_artifacts / FLAGS_FILE, flags)
    html = Template(
        (files("dscard") / "templates" / "eda.html.j2").read_text(encoding="utf-8")
    ).render(card=card, summary=summary, flags=flags.flags)
    (project.data_artifacts / HTML_FILE).write_text(html, encoding="utf-8")
    _maybe_profile(project, sample)
    return summary


def _maybe_profile(project: Project, sample: pd.DataFrame) -> None:
    """Si ydata-profiling está instalado (extra `eda`), agrega su reporte completo."""
    try:
        from ydata_profiling import ProfileReport  # type: ignore[import-not-found]
    except ImportError:
        return
    ProfileReport(sample, minimal=True, progress_bar=False).to_file(
        project.data_artifacts / "eda_profile.html"
    )
