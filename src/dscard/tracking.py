"""Tracking en MLflow local (`mlruns/` del proyecto, backend SQLite) y predicciones de CV."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd

from dscard.runtime import Project, Run

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

PREDS_DIR = "preds"


def tracking_uri(project: Project) -> str:
    project.mlruns.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{project.mlruns / 'mlflow.db'}"


class Tracker:
    """Una corrida de MLflow por modelo evaluado, todas etiquetadas con el `run_id` de dscard."""

    def __init__(self, project: Project, run: Run, enabled: bool = True):
        self.project, self.run, self.enabled = project, run, enabled
        if enabled:
            import mlflow

            mlflow.set_tracking_uri(tracking_uri(project))
            artifacts = (project.mlruns / "artifacts").as_uri()
            name = f"dscard/{project.card.project}"
            if mlflow.get_experiment_by_name(name) is None:
                mlflow.create_experiment(name, artifact_location=artifacts)
            mlflow.set_experiment(name)

    @contextmanager
    def model_run(self, name: str, kind: str) -> Iterator[Any]:
        if not self.enabled:
            yield None
            return
        import mlflow

        tags = {
            "dscard.run_id": self.run.id,
            "dscard.kind": kind,
            "dscard.card_hash": self.project.card_hash,
        }
        with mlflow.start_run(run_name=f"{self.run.id}/{name}", tags=tags) as active:
            yield active

    def log(self, params: dict[str, Any] | None = None, metrics: dict[str, float] | None = None):
        if not self.enabled:
            return
        import mlflow

        if params:
            mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
        if metrics:
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if pd.notna(v)})


def preds_path(run: Run, stage: str, name: str) -> Path:
    path = run.dir / PREDS_DIR / stage
    path.mkdir(parents=True, exist_ok=True)
    return path / f"{name}.parquet"


def save_preds(run: Run, stage: str, name: str, preds: pd.DataFrame) -> None:
    preds.to_parquet(preds_path(run, stage, name), index=False)


def load_preds(run: Run, stage: str, name: str) -> pd.DataFrame:
    return pd.read_parquet(preds_path(run, stage, name))


def log_final_model(
    tracker: Tracker,
    fitted: dict[str, Any],
    weights: dict[str, float],
    info: dict[str, Any],
) -> str | None:
    """Registra el modelo final (uno o un ensemble) como modelo pyfunc de MLflow."""
    if not tracker.enabled:
        return None
    import mlflow

    model = FinalForecastModel(fitted, weights, info)
    name = f"dscard-{tracker.project.card.project}"
    with tracker.model_run("final", "final"):
        mlflow.log_dict(info, "dscard_final.json")
        logged = mlflow.pyfunc.log_model(
            name="model", python_model=model, registered_model_name=name
        )
    return logged.model_uri


try:  # la clase base solo existe si MLflow está instalado
    from mlflow.pyfunc import PythonModel as _PythonModel
except ImportError:  # pragma: no cover
    _PythonModel = object  # type: ignore[assignment,misc]


class FinalForecastModel(_PythonModel):  # type: ignore[misc,valid-type]
    """Modelo final: promedio ponderado de pronosticadores mlforecast ya ajustados.

    `predict` recibe el `X_df` del horizonte (unique_id, ds y exógenas conocidas) y
    devuelve `unique_id`, `ds`, `y_hat`.
    """

    def __init__(self, fitted: dict[str, Any], weights: dict[str, float], info: dict[str, Any]):
        self.fitted, self.weights, self.info = fitted, weights, info

    def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> pd.DataFrame:
        h = int(model_input.groupby("unique_id")["ds"].nunique().max())
        total = None
        for name, fcst in self.fitted.items():
            x_df = model_input if model_input.shape[1] > 2 else None
            pred = fcst.predict(h=h, X_df=x_df)
            col = next(c for c in pred.columns if c not in ("unique_id", "ds"))
            pred = pred.rename(columns={col: "y_hat"})
            pred["y_hat"] *= self.weights.get(name, 1.0)
            total = pred if total is None else total.assign(y_hat=total["y_hat"] + pred["y_hat"])
        assert total is not None
        total["y_hat"] /= sum(self.weights.get(n, 1.0) for n in self.fitted)
        return total
