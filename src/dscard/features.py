"""`dscard features`: splits y reporte de features con controles de fuga (§10)."""

from __future__ import annotations

import pandas as pd

from dscard import schemas
from dscard.adapters.base import SplitPlan, TaskAdapter
from dscard.card import Card
from dscard.errors import StageBlocked
from dscard.runtime import Project, Run

SPLITS_FILE = "splits.json"
REPORT_FILE = "features_report.json"


def unlagged_exogenous(card: Card) -> list[str]:
    """Columnas que entrarían sin rezago aunque no se conozcan al momento de predecir.

    En forecasting, `features.extra` entra como feature del período a predecir: solo es
    legítimo si está en `known_in_future` o en `static_features`.
    """
    if card.task.type != "forecasting":
        return []
    allowed = {*card.data.known_in_future, *card.data.static_features}
    return [c for c in card.features.extra if c not in allowed]


def temporal_findings(plan: SplitPlan) -> list[schemas.Finding]:
    out = []
    for split in plan.folds:
        if split.train_end is not None and split.valid_start is not None:
            if split.train_end >= split.valid_start:
                out.append(
                    schemas.Finding(
                        code="future_information",
                        level="blocking",
                        message=f"fold {split.fold}: el entrenamiento llega hasta "
                        f"{split.train_end} y la validación empieza en {split.valid_start}",
                    )
                )
        if plan.holdout and plan.holdout.valid_start is not None and split.valid_end is not None:
            if split.valid_end >= plan.holdout.valid_start:
                out.append(
                    schemas.Finding(
                        code="holdout_overlap",
                        level="blocking",
                        message=f"fold {split.fold} toca el holdout",
                    )
                )
    return out


def group_findings(
    df: pd.DataFrame, group_col: str | None, plan: SplitPlan
) -> list[schemas.Finding]:
    """Mismo `group_col` en train y validación: bloqueante (§10)."""
    if not group_col or group_col not in df:
        return []
    out = []
    splits = [*plan.folds, *([plan.holdout] if plan.holdout else [])]
    for split in splits:
        if split.train_idx is None or split.valid_idx is None:
            continue
        shared = set(df[group_col].iloc[split.train_idx]) & set(df[group_col].iloc[split.valid_idx])
        if shared:
            out.append(
                schemas.Finding(
                    code="group_overlap",
                    level="blocking",
                    message=f"split {split.fold}: {len(shared)} valores de {group_col} "
                    "aparecen en train y validación",
                    columns=[group_col],
                    count=len(shared),
                )
            )
    return out


def splits_artifact(plan: SplitPlan) -> schemas.SplitsFile:
    def info(split) -> schemas.SplitInfo:  # type: ignore[no-untyped-def]
        periods = plan.periods or []
        pos = {p: i for i, p in enumerate(periods)}
        ti = vi = None
        if split.train_end is not None and periods:
            ti = (0, pos[split.train_end] + 1)
            vi = (pos[split.valid_start], pos[split.valid_end] + 1)
        return schemas.SplitInfo(
            fold=split.fold,
            train_periods=ti,
            valid_periods=vi,
            train_end=str(split.train_end.date()) if split.train_end is not None else None,
            valid_start=str(split.valid_start.date()) if split.valid_start is not None else None,
            valid_end=str(split.valid_end.date()) if split.valid_end is not None else None,
            train_idx=list(map(int, split.train_idx)) if split.train_idx is not None else None,
            valid_idx=list(map(int, split.valid_idx)) if split.valid_idx is not None else None,
        )

    return schemas.SplitsFile(
        scheme=plan.scheme,
        n_periods=plan.n_periods,
        folds=[info(s) for s in plan.folds],
        holdout=info(plan.holdout) if plan.holdout else None,
    )


def run_features(
    project: Project, run: Run, adapter: TaskAdapter, df: pd.DataFrame
) -> tuple[SplitPlan, schemas.FeaturesReport]:
    card = project.card
    plan = adapter.make_splits(df, card)
    report = adapter.build_features(df, card, None)
    findings = temporal_findings(plan) + group_findings(df, card.task.group_col, plan)
    unlagged = unlagged_exogenous(card)
    if unlagged:
        findings.append(
            schemas.Finding(
                code="exogenous_without_lag",
                level="blocking",
                message="columnas usadas sin rezago que no están en known_in_future "
                "ni en static_features",
                columns=unlagged,
            )
        )
    short_lags = {
        c: lag for c, lag in report.lagged_exogenous.items() if lag < (card.task.horizon or 0)
    }
    if short_lags:
        findings.append(
            schemas.Finding(
                code="exogenous_without_lag",
                level="blocking",
                message=f"exógenas con rezago menor al horizonte: {short_lags}",
                columns=list(short_lags),
            )
        )
    report.checks = findings
    schemas.write(run.path(SPLITS_FILE), splits_artifact(plan))
    schemas.write(run.path(REPORT_FILE), report)
    blocking = [f for f in findings if f.level == "blocking"]
    if blocking:
        raise StageBlocked("features", "los controles de fuga bloquean la etapa", blocking)
    return plan, report
