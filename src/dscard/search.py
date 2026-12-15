"""Baselines y bucle genérico de búsqueda con Optuna (SPEC §6 etapas 4-5, §9 núcleo)."""

from __future__ import annotations

import time
from typing import Any

import optuna
import pandas as pd

from dscard import metrics, schemas
from dscard.adapters.base import ModelSpec, SplitPlan, TaskAdapter
from dscard.card import Card
from dscard.runtime import Project, Run
from dscard.tracking import Tracker, save_preds

BASELINES_FILE = "baselines.json"
SEARCH_FILE = "search.json"
STUDY_FILE = "study.db"


def cross_validate(
    adapter: TaskAdapter, spec: ModelSpec, params: dict[str, Any], plan: SplitPlan
) -> pd.DataFrame:
    return pd.concat([adapter.fit_predict(spec, params, s) for s in plan.folds], ignore_index=True)


def score_result(
    adapter: TaskAdapter,
    card: Card,
    spec: ModelSpec,
    preds: pd.DataFrame,
    params: dict[str, Any],
    seconds: float,
    n_trials: int | None = None,
) -> schemas.ModelResult:
    folds = [
        schemas.FoldScore(fold=int(f), metrics=adapter.score(g, card))
        for f, g in preds.groupby("fold", sort=True)
    ]
    return schemas.ModelResult(
        name=spec.name,
        kind=spec.kind,
        params=params,
        cv=adapter.score(preds, card),
        folds=folds,
        n_trials=n_trials,
        fit_seconds=round(seconds, 3),
    )


def run_baselines(
    project: Project, run: Run, adapter: TaskAdapter, plan: SplitPlan, tracker: Tracker
) -> schemas.ModelResults:
    card = project.card
    out = schemas.ModelResults(primary=card.metrics.primary or "")
    for spec in adapter.baselines(card):
        t0 = time.perf_counter()
        preds = cross_validate(adapter, spec, {}, plan)
        result = score_result(adapter, card, spec, preds, {}, time.perf_counter() - t0)
        save_preds(run, "cv", spec.name, preds)
        with tracker.model_run(spec.name, spec.kind):
            tracker.log(metrics={f"cv_{k}": v for k, v in result.cv.items()})
        out.results.append(result)
    schemas.write(run.path(BASELINES_FILE), out)
    return out


def _objective(adapter: TaskAdapter, card: Card, spec: ModelSpec, plan: SplitPlan) -> Any:
    primary = card.metrics.primary or ""

    def objective(trial: optuna.Trial) -> float:
        params = adapter.search_space(spec.name, trial)
        parts: list[pd.DataFrame] = []
        value = float("nan")
        for step, split in enumerate(plan.folds):
            parts.append(adapter.fit_predict(spec, params, split))
            score = adapter.score(pd.concat(parts, ignore_index=True), card)[primary]
            value = metrics.objective_value(primary, score)
            trial.report(value, step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return value

    return objective


def run_search(
    project: Project, run: Run, adapter: TaskAdapter, plan: SplitPlan, tracker: Tracker
) -> schemas.ModelResults:
    """Optuna por modelo con estudio persistido en SQLite: si se corta, se reanuda."""
    card = project.card
    primary = card.metrics.primary or ""
    specs = adapter.candidate_models(card)
    storage = f"sqlite:///{run.path(STUDY_FILE)}"
    per_model_seconds = card.search.timeout_minutes * 60 / max(len(specs), 1)
    sample = card.data.sample.series if card.data.sample else None
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    studies: dict[str, optuna.Study] = {}
    adapter.use_sample(sample)  # type: ignore[attr-defined]
    try:
        for spec in specs:
            study = optuna.create_study(
                study_name=spec.name,
                storage=storage,
                direction=metrics.optimize_direction(primary),
                sampler=optuna.samplers.TPESampler(seed=card.constraints.seed),
                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
                load_if_exists=True,
            )
            finished = [
                t
                for t in study.trials
                if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
            ]
            remaining = card.search.n_trials - len(finished)
            if remaining > 0:
                study.enqueue_trial(adapter.default_params(spec.name), skip_if_exists=True)  # type: ignore[attr-defined]
                study.optimize(
                    _objective(adapter, card, spec, plan),
                    n_trials=remaining,
                    timeout=per_model_seconds,
                    gc_after_trial=True,
                    catch=(Exception,),  # un trial que falla queda FAIL y la búsqueda sigue
                )
            studies[spec.name] = study
    finally:
        adapter.use_sample(None)  # type: ignore[attr-defined]

    out = schemas.ModelResults(primary=primary)
    for spec in specs:
        study = studies[spec.name]
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not completed:
            continue
        params = {**adapter.default_params(spec.name), **study.best_params}  # type: ignore[attr-defined]
        t0 = time.perf_counter()
        preds = cross_validate(adapter, spec, params, plan)
        result = score_result(
            adapter, card, spec, preds, params, time.perf_counter() - t0, len(study.trials)
        )
        save_preds(run, "cv", spec.name, preds)
        with tracker.model_run(spec.name, spec.kind):
            tracker.log(
                params=params,
                metrics={
                    **{f"cv_{k}": v for k, v in result.cv.items()},
                    "n_trials": len(study.trials),
                },
            )
        out.results.append(result)
    schemas.write(run.path(SEARCH_FILE), out)
    return out
