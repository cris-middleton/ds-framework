"""Sesiones 4 a 6: motor, evaluación, reportes y `dscard run` sobre datos sintéticos."""

from __future__ import annotations

import json
from pathlib import Path

import optuna
import pandas as pd
import pytest
from typer.testing import CliRunner

from dscard import schemas
from dscard.cli import app
from dscard.pipeline import Context, run_until
from dscard.runtime import Project
from dscard.search import STUDY_FILE
from tests.conftest import make_project
from tests.synthetic import forecasting_card

runner = CliRunner()


def cli(project: Path, *args: str):
    return runner.invoke(app, [*args, "-p", str(project)])


def test_run_stops_at_pending_gates(tmp_path: Path) -> None:
    make_project(tmp_path)
    res = cli(tmp_path, "run")
    assert res.exit_code == 3 and "Gate 1" in res.output
    assert cli(tmp_path, "approve", "1", "--by", "t").exit_code == 0
    res = cli(tmp_path, "run")
    assert res.exit_code == 3 and "Gate 2" in res.output
    # audit y eda sí corrieron antes de detenerse
    assert (tmp_path / "artifacts/data/eda_summary.json").exists()
    # cambiar una sección del Gate 1 lo reabre y vuelve a detener
    raw = forecasting_card(**{"acceptance.min_relative_improvement": 0.01})
    from tests.conftest import write_card

    write_card(tmp_path, raw)
    res = cli(tmp_path, "audit")
    assert res.exit_code == 3 and "reabierto" in res.output


def test_full_flow(tmp_path: Path) -> None:
    make_project(tmp_path, gates=True)
    res = cli(tmp_path, "run")
    assert res.exit_code == 0, res.output
    project = Project(tmp_path)
    run = project.compatible_run()
    assert run is not None

    board = pd.read_csv(run.path("leaderboard.csv"))
    kinds = board["kind"].value_counts().to_dict()
    assert kinds["baseline"] >= 2 and kinds["ml"] == 2 and kinds["ensemble"] == 1
    assert "current_solution" in set(board["model"])

    # todo artefacto JSON valida contra su esquema
    for name, model in {
        "manifest.json": schemas.Manifest,
        "splits.json": schemas.SplitsFile,
        "features_report.json": schemas.FeaturesReport,
        "baselines.json": schemas.ModelResults,
        "search.json": schemas.ModelResults,
        "ensemble.json": schemas.ModelResults,
        "eval.json": schemas.EvalReport,
        "challenger.json": schemas.ChallengerReport,
    }.items():
        schemas.read(run.path(name), model)
    assert run.path(STUDY_FILE).exists() and run.path("error_slices.csv").exists()

    ev = schemas.read(run.path("eval.json"), schemas.EvalReport)
    assert ev.holdout is None and ev.holdout_evaluations == 0
    stages = [s.name for s in run.manifest.stages]
    assert stages == ["features", "baseline", "search", "ensemble", "evaluate"]

    # un segundo `dscard run` no rehace nada
    res = cli(tmp_path, "run")
    assert res.output.count("al día") == 5

    # holdout: solo con --final, queda contado
    res = cli(tmp_path, "evaluate", "--final")
    assert res.exit_code == 0, res.output
    ev = schemas.read(run.path("eval.json"), schemas.EvalReport)
    assert ev.holdout is not None and ev.holdout_evaluations == 1
    assert ev.final_model_uri
    assert run.manifest.holdout_evaluations == 1
    log = schemas.read(tmp_path / "artifacts/holdout_log.json", schemas.HoldoutLog)
    assert len(log.events) == 1

    res = cli(tmp_path, "report")
    assert res.exit_code == 0, res.output
    model_card = run.path("model_card.md").read_text()
    assert "Leaderboard en CV" in model_card and "Holdout" in model_card
    assert "Propuesta" in (tmp_path / "decision.md").read_text()

    res = cli(tmp_path, "approve", "3", "--by", "t")
    assert res.exit_code == 0, res.output
    approvals = json.loads((tmp_path / "approvals.json").read_text())["approvals"]
    assert approvals[-1]["run_id"] == run.id

    # el modelo final registrado se puede cargar y predice
    import mlflow

    from dscard.tracking import tracking_uri

    mlflow.set_tracking_uri(tracking_uri(project))
    model = mlflow.pyfunc.load_model(ev.final_model_uri)
    assert model is not None


def test_final_requires_acceptance(tmp_path: Path) -> None:
    card = forecasting_card(**{"acceptance.min_relative_improvement": 0.9})
    make_project(tmp_path, card=card, gates=True)
    assert cli(tmp_path, "run").exit_code == 0
    res = cli(tmp_path, "evaluate", "--final")
    assert res.exit_code == 1 and "acceptance" in res.output
    assert not (tmp_path / "artifacts/holdout_log.json").exists()


def test_skip_gates_is_recorded(tmp_path: Path) -> None:
    make_project(tmp_path)
    res = cli(tmp_path, "features", "--skip-gates")
    assert res.exit_code == 0, res.output
    assert "omitido con --skip-gates" in res.output
    run = Project(tmp_path).compatible_run()
    assert run is not None and run.manifest.skip_gates


def _primary_values(directory: Path) -> dict[str, float]:
    # presupuesto por trials (no por tiempo): con timeout, la cantidad de trials depende
    # de la carga de la máquina y la corrida deja de ser reproducible
    card = forecasting_card(**{"search.timeout_minutes": 60})
    make_project(directory, card=card, gates=True)
    ctx = Context(Project(directory), log=lambda _: None, track=False)
    run_until(ctx, "ensemble")
    board = pd.read_csv(ctx.run.path("leaderboard.csv"))
    return dict(zip(board["model"], board["wape"], strict=True))


def test_same_seed_same_metrics(tmp_path: Path) -> None:
    a, b = _primary_values(tmp_path / "a"), _primary_values(tmp_path / "b")
    assert a.keys() == b.keys()
    for name in a:
        assert abs(a[name] - b[name]) <= 0.001 * abs(a[name]), name


def test_search_resumes_from_study(tmp_path: Path) -> None:
    make_project(tmp_path, gates=True)
    ctx = Context(Project(tmp_path), log=lambda _: None, track=False)
    run_until(ctx, "baseline")
    # simula una búsqueda cortada: el estudio ya tiene 1 trial de lightgbm
    storage = f"sqlite:///{ctx.run.path(STUDY_FILE)}"
    study = optuna.create_study(study_name="lightgbm", storage=storage, direction="minimize")
    study.enqueue_trial({"lag_set": "short", "rolling": False, "n_estimators": 60})
    study.optimize(
        lambda t: 1.0 + t.suggest_float("learning_rate", 0.01, 0.3, log=True), n_trials=1
    )
    run_until(ctx, "search")
    resumed = optuna.load_study(study_name="lightgbm", storage=storage)
    assert len(resumed.trials) == 3  # n_trials del card: 1 previo + 2 nuevos
    # y si ya está completo, no agrega trials
    run_until(ctx, "search", force=True)
    assert len(optuna.load_study(study_name="lightgbm", storage=storage).trials) == 3


@pytest.mark.parametrize("method", ["mean", "stacking", "none"])
def test_ensemble_methods(tmp_path: Path, method: str) -> None:
    card = forecasting_card(**{"search.ensemble": method, "search.n_trials": 2})
    make_project(tmp_path, card=card, gates=True)
    ctx = Context(Project(tmp_path), log=lambda _: None, track=False)
    run_until(ctx, "evaluate")
    ens = schemas.read(ctx.run.path("ensemble.json"), schemas.ModelResults)
    if method == "none":
        assert ens.results == []
    else:
        assert ens.results[0].name == f"ensemble_{method}"
        assert sum(ens.weights.values()) == pytest.approx(1.0)


def test_flaml_challenger_same_splits(tmp_path: Path) -> None:
    card = forecasting_card(
        **{
            "search.challenger": "flaml",
            "search.challenger_minutes": 0.1,
            "search.n_trials": 2,
            "search.models": ["ridge"],
        }
    )
    make_project(tmp_path, card=card, gates=True)
    assert cli(tmp_path, "run").exit_code == 0
    run = Project(tmp_path).compatible_run()
    ch = schemas.read(run.path("challenger.json"), schemas.ChallengerReport)
    assert ch.backend == "flaml" and [f.fold for f in ch.folds] == [0, 1]
    board = pd.read_csv(run.path("leaderboard.csv"))
    assert "challenger_flaml" in set(board["model"])
    ev = schemas.read(run.path("eval.json"), schemas.EvalReport)
    assert any(c.reference == "challenger_flaml" for c in ev.comparisons)


def test_autogluon_missing_is_explained(tmp_path: Path) -> None:
    pytest.importorskip("mlforecast")
    try:
        import autogluon.timeseries  # noqa: F401

        pytest.skip("autogluon instalado")
    except ImportError:
        pass
    card = forecasting_card(**{"search.challenger": "autogluon", "search.n_trials": 1})
    make_project(tmp_path, card=card, gates=True)
    res = cli(tmp_path, "run")
    assert res.exit_code == 1 and "autogluon" in res.output


def test_probabilistic_and_pinball(tmp_path: Path) -> None:
    card = forecasting_card(
        **{
            "task.subtype": "probabilistic",
            "metrics": {"primary": "pinball_multi", "secondary": ["coverage", "wape"]},
            "search.models": ["lightgbm"],
            "search.n_trials": 1,
        }
    )
    make_project(tmp_path / "p", card=card, gates=True)
    ctx = Context(Project(tmp_path / "p"), log=lambda _: None, track=False)
    run_until(ctx, "search")
    res = schemas.read(ctx.run.path("search.json"), schemas.ModelResults).results[0]
    assert 0 <= res.cv["coverage"] <= 1 and res.cv["pinball_multi"] > 0

    card = forecasting_card(
        **{
            "metrics": {"primary": "pinball", "quantile": 0.7, "secondary": ["wape"]},
            "search.n_trials": 1,
        }
    )
    make_project(tmp_path / "q", card=card, gates=True)
    ctx = Context(Project(tmp_path / "q"), log=lambda _: None, track=False)
    run_until(ctx, "search")
    names = [
        r.name for r in schemas.read(ctx.run.path("search.json"), schemas.ModelResults).results
    ]
    assert names == ["lightgbm"]  # ridge no tiene objetivo cuantil


def test_status_shows_stages(tmp_path: Path) -> None:
    make_project(tmp_path, gates=True)
    cli(tmp_path, "features")
    res = cli(tmp_path, "status")
    assert "features hecho" in res.output and "search pendiente" in res.output


def test_final_model_predicts(tmp_path: Path) -> None:
    from dscard.adapters.base import ModelSpec
    from dscard.tracking import FinalForecastModel

    make_project(tmp_path, gates=True)
    ctx = Context(Project(tmp_path), log=lambda _: None, track=False)
    adapter = ctx.adapter
    fitted = {
        name: adapter.fit_final(ModelSpec(name, "ml"), adapter.default_params(name))
        for name in ("lightgbm", "ridge")
    }
    model = FinalForecastModel(fitted, {"lightgbm": 0.6, "ridge": 0.4}, {})
    last = adapter.data["ds"].max()
    future = pd.date_range(last + pd.Timedelta(days=1), periods=7, freq="D")
    ids = adapter.data["unique_id"].unique()
    x_df = pd.MultiIndex.from_product([ids, future], names=["unique_id", "ds"]).to_frame(
        index=False
    )
    x_df["promocion"] = 0
    x_df["precio_lag7"] = 10.0
    pred = model.predict(None, x_df)
    assert len(pred) == len(ids) * 7 and pred["y_hat"].notna().all()


def test_git_commit_in_manifest(tmp_path: Path) -> None:
    import subprocess

    from dscard.runtime import git_commit

    assert git_commit(tmp_path) is None
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    assert git_commit(tmp_path) is None  # repo sin commits
