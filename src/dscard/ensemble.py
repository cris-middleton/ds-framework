"""Ensembles sobre las predicciones de CV y leaderboard (SPEC §6 etapa 6)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from dscard import metrics, schemas
from dscard.adapters.base import ModelSpec, TaskAdapter
from dscard.card import Card
from dscard.runtime import Project, Run
from dscard.search import BASELINES_FILE, SEARCH_FILE, score_result
from dscard.tracking import Tracker, load_preds, save_preds

ENSEMBLE_FILE = "ensemble.json"
MAX_MEMBERS = 3  # el ensemble combina los mejores modelos en CV
LEADERBOARD_FILE = "leaderboard.csv"
CHALLENGER_FILE = "challenger.json"
PRED_COLS = ("y_hat", "y_lo", "y_hi")


def key_columns(preds: pd.DataFrame) -> list[str]:
    return [c for c in preds.columns if c not in PRED_COLS]


def combine(frames: dict[str, pd.DataFrame], weights: dict[str, float]) -> pd.DataFrame:
    """Promedio ponderado de predicciones alineadas por sus claves."""
    names = list(weights)
    base = frames[names[0]]
    keys = key_columns(base)
    out = base[keys].copy()
    for col in PRED_COLS:
        if all(col in frames[n] for n in names):
            acc = np.zeros(len(out))
            for n in names:
                aligned = base[keys].merge(frames[n][[*keys, col]], on=keys, how="left")[col]
                acc += weights[n] * aligned.to_numpy(dtype=float)
            out[col] = acc / sum(weights.values())
    return out


def performance_weights(card: Card, results: list[schemas.ModelResult]) -> dict[str, float]:
    """Pesos proporcionales al desempeño en CV: inverso del error, o la métrica si sube."""
    primary = card.metrics.primary or ""
    direction = metrics.optimize_direction(primary)
    raw = {}
    for r in results:
        value = metrics.objective_value(primary, r.cv[primary])
        raw[r.name] = value if direction == "maximize" else 1.0 / max(value, 1e-12)
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()}


def stacking_weights(frames: dict[str, pd.DataFrame]) -> dict[str, float]:
    """Pesos no negativos por mínimos cuadrados sobre las predicciones de CV."""
    from scipy.optimize import nnls

    names = list(frames)
    keys = key_columns(frames[names[0]])
    base = frames[names[0]][keys]
    x = np.column_stack(
        [base.merge(frames[n][[*keys, "y_hat"]], on=keys, how="left")["y_hat"] for n in names]
    )
    y = base["y"].to_numpy(dtype=float)
    ok = ~np.isnan(x).any(axis=1) & ~np.isnan(y)
    w, _ = nnls(x[ok], y[ok])
    if w.sum() == 0:
        w = np.ones(len(names))
    return {n: float(v / w.sum()) for n, v in zip(names, w, strict=True)}


def run_ensemble(
    project: Project, run: Run, adapter: TaskAdapter, tracker: Tracker
) -> schemas.ModelResults:
    card = project.card
    primary = card.metrics.primary or ""
    search = schemas.read(run.path(SEARCH_FILE), schemas.ModelResults)
    out = schemas.ModelResults(primary=primary)
    method = card.search.ensemble
    members = top_models(card, search.results, MAX_MEMBERS)
    if method != "none" and len(members) >= 2:
        frames = {r.name: load_preds(run, "cv", r.name) for r in members}
        if method == "mean":
            weights = {r.name: 1.0 / len(members) for r in members}
            preds = combine(frames, weights)
        elif method == "weighted_mean":
            weights = performance_weights(card, members)
            preds = combine(frames, weights)
        else:  # stacking: pesos ajustados sin el fold que se evalúa
            folds = sorted(frames[members[0].name]["fold"].unique())
            parts = []
            for f in folds:
                train = {n: d[d["fold"] != f] for n, d in frames.items()}
                test = {n: d[d["fold"] == f] for n, d in frames.items()}
                w = stacking_weights(train) if len(folds) > 1 else stacking_weights(test)
                parts.append(combine(test, w))
            preds = pd.concat(parts, ignore_index=True)
            weights = stacking_weights(frames)
        spec = ModelSpec(f"ensemble_{method}", "ml")
        result = score_result(adapter, card, spec, preds, {"weights": weights}, 0.0)
        result = result.model_copy(update={"kind": "ensemble"})
        out.results.append(result)
        out.weights = weights
        save_preds(run, "cv", spec.name, preds)
        with tracker.model_run(spec.name, "ensemble"):
            tracker.log(params=weights, metrics={f"cv_{k}": v for k, v in result.cv.items()})
    schemas.write(run.path(ENSEMBLE_FILE), out)
    write_leaderboard(run, card)
    return out


def top_models(card: Card, results: list[schemas.ModelResult], k: int) -> list[schemas.ModelResult]:
    primary = card.metrics.primary or ""
    sign = 1 if metrics.optimize_direction(primary) == "minimize" else -1
    ranked = sorted(results, key=lambda r: sign * metrics.objective_value(primary, r.cv[primary]))
    return ranked[:k]


def all_results(run: Run) -> list[schemas.ModelResult]:
    results: list[schemas.ModelResult] = []
    for name in (BASELINES_FILE, SEARCH_FILE, ENSEMBLE_FILE):
        if run.path(name).exists():
            results += schemas.read(run.path(name), schemas.ModelResults).results
    if run.path(CHALLENGER_FILE).exists():
        ch = schemas.read(run.path(CHALLENGER_FILE), schemas.ChallengerReport)
        if ch.cv:
            results.append(
                schemas.ModelResult(
                    name=f"challenger_{ch.backend}", kind="challenger", cv=ch.cv, folds=ch.folds
                )
            )
    return results


def write_leaderboard(run: Run, card: Card) -> pd.DataFrame:
    primary = card.metrics.primary or ""
    rows = []
    for r in all_results(run):
        row: dict[str, object] = {"model": r.name, "kind": r.kind}
        row |= {code: r.cv.get(code) for code in [primary, *(card.metrics.secondary or [])]}
        row |= {f"{primary}_fold{f.fold}": f.metrics.get(primary) for f in r.folds}
        row["n_trials"] = r.n_trials
        rows.append(row)
    board = pd.DataFrame(rows)
    if not board.empty:
        board["_obj"] = [metrics.objective_value(primary, v) for v in board[primary]]
        ascending = metrics.optimize_direction(primary) == "minimize"
        board = board.sort_values("_obj", ascending=ascending).drop(columns="_obj")
    board.to_csv(run.path(LEADERBOARD_FILE), index=False)
    return board
