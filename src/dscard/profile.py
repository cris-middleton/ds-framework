"""`dscard profile`: resumen de los datos para la capa IA, sin datos crudos (SPEC §11.5).

Entrega esquema, tipos, nulos, cardinalidad y rangos. Las columnas marcadas como sensibles
en `dscard.toml` (`ai.sensitive_cols`) solo muestran tipo, nulos y cardinalidad. Una muestra
de hasta 20 filas se entrega solo si `ai.allow_row_sample = true` y se pide explícitamente.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dscard import schemas
from dscard.errors import StageBlocked
from dscard.runtime import Project
from dscard.settings import MAX_SAMPLE_ROWS, load_settings


def _num(x: object) -> float | None:
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return None if np.isnan(v) else round(v, 6)


def profile_column(s: pd.Series, sensitive: bool) -> schemas.ProfileColumn:
    col = schemas.ProfileColumn(
        name=str(s.name),
        dtype=str(s.dtype),
        null_frac=round(float(s.isna().mean()), 6),
        n_unique=int(s.nunique(dropna=True)),
        sensitive=sensitive,
    )
    if sensitive:
        return col
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        col.min, col.max, col.mean = _num(s.min()), _num(s.max()), _num(s.mean())
    elif pd.api.types.is_datetime64_any_dtype(s):
        col.min, col.max = str(s.min()), str(s.max())
    return col


def build_profile(project: Project, sample: bool = False) -> schemas.Profile:
    if not project.data_path.exists():
        raise StageBlocked("profile", f"no existe {project.card.data.path}")
    settings = load_settings(project.dir)
    sensitive = set(settings.ai.sensitive_cols)
    df = project.load_data()
    t = project.card.task
    notes: list[str] = []
    if t.time_col in df:
        df[t.time_col] = pd.to_datetime(df[t.time_col], errors="coerce")
    n_series = None
    if t.id_cols and all(c in df for c in t.id_cols):
        n_series = int(df[t.id_cols].drop_duplicates().shape[0])
    start = end = None
    if t.time_col in df and t.time_col not in sensitive:
        start, end = str(df[t.time_col].min().date()), str(df[t.time_col].max().date())

    rows = None
    if sample:
        if settings.ai.allow_row_sample:
            visible = [c for c in df.columns if c not in sensitive]
            picked = df[visible].sample(n=min(MAX_SAMPLE_ROWS, len(df)), random_state=0)
            rows = [
                {k: (None if pd.isna(v) else str(v)) for k, v in r.items()}
                for r in picked.to_dict("records")
            ]
            if sensitive:
                notes.append(f"muestra sin columnas sensibles: {sorted(sensitive)}")
        else:
            notes.append("muestra de filas desactivada (dscard.toml: ai.allow_row_sample = false)")

    return schemas.Profile(
        path=project.card.data.path,
        n_rows=len(df),
        n_columns=df.shape[1],
        n_series=n_series,
        period_start=start,
        period_end=end,
        columns=[profile_column(df[c], c in sensitive) for c in df.columns],
        sample_rows=rows,
        notes=notes,
    )
