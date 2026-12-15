"""`dscard evaluate`: CV con criterios de aceptación, retador y holdout único (§6 etapa 7)."""

from __future__ import annotations

import tempfile
import time
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from dscard import metrics, schemas
from dscard.adapters.base import ModelSpec, SplitPlan, TaskAdapter
from dscard.card import Card
from dscard.ensemble import (
    CHALLENGER_FILE,
    ENSEMBLE_FILE,
    combine,
    write_leaderboard,
)
from dscard.errors import StageBlocked
from dscard.runtime import Project, Run
from dscard.search import BASELINES_FILE, SEARCH_FILE
from dscard.tracking import Tracker, load_preds, log_final_model, save_preds

EVAL_FILE = "eval.json"
SLICES_FILE = "error_slices.csv"
SLICES_HOLDOUT_FILE = "error_slices_holdout.csv"


# --------------------------------------------------------------------------- retador


def challenger_predict(
    adapter: TaskAdapter, card: Card, split: Any, seconds: float
) -> pd.DataFrame:
    backend = card.search.challenger
    if backend == "flaml":
        spec = ModelSpec("flaml", "challenger")
        return adapter.fit_predict(spec, {"seconds": seconds}, split)
    if backend == "autogluon":
        try:
            import autogluon.timeseries  # noqa: F401

            from dscard.adapters.forecasting import autogluon_predict
        except ImportError as exc:
            raise StageBlocked(
                "evaluate",
                "el retador autogluon necesita el extra `autogluon` "
                "(uv sync --extra autogluon) o usar search.challenger: flaml",
            ) from exc
        with tempfile.TemporaryDirectory() as tmp:
            return autogluon_predict(adapter, split, seconds, tmp)  # type: ignore[arg-type]
    raise ValueError(backend)


def run_challenger_cv(
    project: Project, run: Run, adapter: TaskAdapter, plan: SplitPlan, tracker: Tracker
) -> schemas.ChallengerReport:
    card = project.card
    backend = card.search.challenger
    path = run.path(CHALLENGER_FILE)
    if backend == "none" or adapter.kind != "supervised":
        report = schemas.ChallengerReport(backend="none", minutes=0, note="sin retador")
        schemas.write(path, report)
        return report
    seconds = card.search.challenger_minutes * 60 / len(plan.folds)
    t0 = time.perf_counter()
    preds = pd.concat(
        [challenger_predict(adapter, card, s, seconds) for s in plan.folds], ignore_index=True
    )
    save_preds(run, "cv", f"challenger_{backend}", preds)
    folds = [
        schemas.FoldScore(fold=int(f), metrics=adapter.score(g, card))
        for f, g in preds.groupby("fold", sort=True)
    ]
    report = schemas.ChallengerReport(
        backend=backend,
        minutes=round((time.perf_counter() - t0) / 60, 2),
        cv=adapter.score(preds, card),
        folds=folds,
    )
    with tracker.model_run(f"challenger_{backend}", "challenger"):
        tracker.log(metrics={f"cv_{k}": v for k, v in report.cv.items()})
    schemas.write(path, report)
    return report


# --------------------------------------------------------------------------- aceptación


def _results(run: Run, name: str) -> list[schemas.ModelResult]:
    path = run.path(name)
    return schemas.read(path, schemas.ModelResults).results if path.exists() else []


def best_of(card: Card, results: list[schemas.ModelResult]) -> schemas.ModelResult | None:
    primary = card.metrics.primary or ""
    sign = 1 if metrics.optimize_direction(primary) == "minimize" else -1
    valid = [r for r in results if pd.notna(r.cv.get(primary))]
    if not valid:
        return None
    return min(valid, key=lambda r: sign * metrics.objective_value(primary, r.cv[primary]))


def acceptance(
    card: Card,
    best: schemas.ModelResult,
    baselines: list[schemas.ModelResult],
    challenger: schemas.ChallengerReport | None,
) -> tuple[list[schemas.Comparison], bool, list[str]]:
    primary = card.metrics.primary or ""
    acc = card.acceptance
    value = best.cv[primary]
    comparisons, reasons, accepted = [], [], True

    def compare(ref_name: str, ref_value: float, required: float) -> schemas.Comparison:
        imp = metrics.relative_improvement(primary, value, ref_value)
        passed = imp > 0 and imp >= required
        return schemas.Comparison(
            reference=ref_name,
            reference_value=ref_value,
            candidate_value=value,
            relative_improvement=imp,
            required=required,
            passed=passed,
        )

    pure = [b for b in baselines if b.kind == "baseline"]
    best_base = best_of(card, pure)
    if best_base is not None:
        c = compare(best_base.name, best_base.cv[primary], acc.min_relative_improvement)
        comparisons.append(c)
        if not c.passed:
            accepted = False
            reasons.append(
                f"no supera al mejor baseline ({best_base.name}) por al menos "
                f"{acc.min_relative_improvement:.1%} (mejora: {c.relative_improvement:.1%})"
            )
    current = next((b for b in baselines if b.kind == "current_solution"), None)
    if current is not None and pd.notna(current.cv.get(primary)):
        c = compare("current_solution", current.cv[primary], 0.0)
        comparisons.append(c)
        if acc.must_beat_current_solution and not c.passed:
            accepted = False
            reasons.append("no supera a la solución actual")
    elif acc.must_beat_current_solution:
        reasons.append("advertencia: la solución actual no es medible; se ignora ese criterio")
    if challenger is not None and challenger.cv.get(primary) is not None:
        c = compare(f"challenger_{challenger.backend}", challenger.cv[primary], 0.0)
        comparisons.append(c)  # informativo: el retador no bloquea, se reporta
        if not c.passed:
            reasons.append(f"nota: el retador {challenger.backend} es igual o mejor en CV")
    if acc.min_primary is not None:
        ok = metrics.relative_improvement(primary, value, acc.min_primary) >= 0
        if not ok:
            accepted = False
            reasons.append(f"{primary} = {value:.4g} no alcanza min_primary = {acc.min_primary}")
    return comparisons, accepted, reasons


def run_evaluate_cv(
    project: Project, run: Run, adapter: TaskAdapter, plan: SplitPlan, tracker: Tracker
) -> schemas.EvalReport:
    card = project.card
    primary = card.metrics.primary or ""
    challenger = run_challenger_cv(project, run, adapter, plan, tracker)
    write_leaderboard(run, card)
    candidates = _results(run, SEARCH_FILE) + _results(run, ENSEMBLE_FILE)
    baselines = _results(run, BASELINES_FILE)
    best = best_of(card, candidates)
    if best is None:
        raise StageBlocked("evaluate", "no hay modelos candidatos con resultados de CV")
    comparisons, accepted, reasons = acceptance(card, best, baselines, challenger)
    preds = load_preds(run, "cv", best.name)
    adapter.error_slices(preds, card).to_csv(run.path(SLICES_FILE), index=False)
    report = schemas.EvalReport(
        run_id=run.id,
        created_at=datetime.now(UTC),
        primary=primary,
        best=best.name,
        best_kind=best.kind,
        cv=best.cv,
        comparisons=comparisons,
        accepted=accepted,
        reasons=reasons,
        holdout_evaluations=len(project.holdout_log().events),
    )
    schemas.write(run.path(EVAL_FILE), report)
    return report


# --------------------------------------------------------------------------- holdout


def _members(run: Run, best: str) -> tuple[list[schemas.ModelResult], dict[str, float]]:
    search = {r.name: r for r in _results(run, SEARCH_FILE)}
    if best in search:
        return [search[best]], {best: 1.0}
    ens = schemas.read(run.path(ENSEMBLE_FILE), schemas.ModelResults)
    weights = ens.weights or {}
    return [search[n] for n in weights], weights


def run_evaluate_final(
    project: Project,
    run: Run,
    adapter: TaskAdapter,
    plan: SplitPlan,
    tracker: Tracker,
    force: bool = False,
    mode: str = "terminal",
) -> schemas.EvalReport:
    """Evalúa una vez en el holdout, reentrena con todo y registra el modelo final.

    La confirmación humana (§11.4) la hace la CLI antes de llamar acá; `mode` la registra.
    """
    card = project.card
    primary = card.metrics.primary or ""
    if not run.path(EVAL_FILE).exists():
        raise StageBlocked("evaluate", "falta la evaluación en CV (dscard evaluate)")
    report = schemas.read(run.path(EVAL_FILE), schemas.EvalReport)
    if not report.accepted and not force:
        raise StageBlocked(
            "evaluate",
            "el mejor candidato no cumple acceptance en CV: iterar antes de tocar el holdout "
            "(o usar --force, que queda registrado)",
        )
    if plan.holdout is None:
        raise StageBlocked("evaluate", "este tipo de problema no tiene holdout")

    holdout: dict[str, dict[str, float]] = {}
    frames: dict[str, pd.DataFrame] = {}
    members, weights = _members(run, report.best)
    for r in members:
        frames[r.name] = adapter.fit_predict(ModelSpec(r.name, "ml"), r.params, plan.holdout)
    best_preds = frames[report.best] if report.best in frames else combine(frames, weights)
    holdout[report.best] = adapter.score(best_preds, card)
    save_preds(run, "holdout", report.best, best_preds)
    for b in _results(run, BASELINES_FILE):
        preds = adapter.fit_predict(ModelSpec(b.name, b.kind), {}, plan.holdout)  # type: ignore[arg-type]
        holdout[b.name] = adapter.score(preds, card)
        save_preds(run, "holdout", b.name, preds)

    challenger_path = run.path(CHALLENGER_FILE)
    if challenger_path.exists():
        ch = schemas.read(challenger_path, schemas.ChallengerReport)
        if ch.backend != "none":
            seconds = card.search.challenger_minutes * 60
            preds = challenger_predict(adapter, card, plan.holdout, seconds)
            ch.holdout = adapter.score(preds, card)
            holdout[f"challenger_{ch.backend}"] = ch.holdout
            schemas.write(challenger_path, ch)

    count = project.record_holdout(run.id, report.best, mode)
    run.update_manifest(
        holdout_evaluations=count, test_mode=run.manifest.test_mode or mode == "test_mode"
    )
    adapter.error_slices(best_preds, card).to_csv(run.path(SLICES_HOLDOUT_FILE), index=False)

    cv_value, ho_value = report.cv[primary], holdout[report.best][primary]
    drop = -metrics.relative_improvement(primary, ho_value, cv_value)

    fitted = {r.name: adapter.fit_final(ModelSpec(r.name, "ml"), r.params) for r in members}
    info = {
        "run_id": run.id,
        "best": report.best,
        "weights": weights,
        "params": {r.name: r.params for r in members},
        "card_hash": project.card_hash,
        "data_hash": project.data_hash,
        "holdout": holdout[report.best],
    }
    uri = log_final_model(tracker, fitted, weights, info)

    report = report.model_copy(
        update={
            "holdout": holdout,
            "holdout_evaluations": count,
            "final_model_uri": uri,
            "holdout_drop": drop,
            "reasons": report.reasons
            + (["evaluación del holdout forzada sin cumplir acceptance"] if force else [])
            + (
                [f"advertencia: el holdout se evaluó {count} veces en el proyecto"]
                if count > 1
                else []
            ),
        }
    )
    schemas.write(run.path(EVAL_FILE), report)
    return report
