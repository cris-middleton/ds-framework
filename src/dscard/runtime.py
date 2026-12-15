"""Proyecto en disco, carpetas de run y manifest (SPEC §12)."""

from __future__ import annotations

import hashlib
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import cached_property
from importlib import metadata
from pathlib import Path

import pandas as pd

from dscard import schemas
from dscard.card import CARD_FILENAME, Card, load_card
from dscard.gates import card_hash, section_hash

TRACKED_LIBRARIES = (
    "dscard",
    "pandas",
    "numpy",
    "scikit-learn",
    "optuna",
    "mlflow-skinny",
    "statsforecast",
    "mlforecast",
    "lightgbm",
    "xgboost",
    "catboost",
    "flaml",
    "autogluon.timeseries",
)


def file_hash(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()[:12]


def library_versions() -> dict[str, str]:
    out = {}
    for name in TRACKED_LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def git_commit(directory: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=directory,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if res.returncode != 0:  # sin git o repo sin commits
        return None
    return res.stdout.strip() or None


class Project:
    """Un proyecto creado con `dscard init`."""

    def __init__(self, directory: Path, card: Card | None = None):
        self.dir = Path(directory).resolve()
        self.card = card or load_card(self.dir / CARD_FILENAME)

    # rutas -----------------------------------------------------------------------------

    @property
    def data_path(self) -> Path:
        return (self.dir / self.card.data.path).resolve()

    @property
    def data_artifacts(self) -> Path:
        path = self.dir / "artifacts" / "data"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def runs_dir(self) -> Path:
        path = self.dir / "runs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def mlruns(self) -> Path:
        return self.dir / "mlruns"

    @property
    def holdout_log_path(self) -> Path:
        return self.dir / "artifacts" / "holdout_log.json"

    # datos -----------------------------------------------------------------------------

    @cached_property
    def data_hash(self) -> str:
        return file_hash(self.data_path)

    @cached_property
    def data_section_hash(self) -> str:
        return section_hash(self.card.data.model_dump(mode="json"))

    @cached_property
    def card_hash(self) -> str:
        return card_hash(self.card)

    def load_data(self) -> pd.DataFrame:
        path = self.data_path
        if path.suffix == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
        drop = [c for c in self.card.data.drop_cols if c in df.columns]
        return df.drop(columns=drop)

    # holdout ---------------------------------------------------------------------------

    def holdout_log(self) -> schemas.HoldoutLog:
        if self.holdout_log_path.exists():
            return schemas.read(self.holdout_log_path, schemas.HoldoutLog)
        return schemas.HoldoutLog()

    def record_holdout(self, run_id: str, model: str, mode: str = "terminal") -> int:
        log = self.holdout_log()
        log.events.append(
            schemas.HoldoutEvent(
                run_id=run_id,
                at=datetime.now(UTC),
                model=model,
                mode=mode,  # type: ignore[arg-type]
            )
        )
        self.holdout_log_path.parent.mkdir(parents=True, exist_ok=True)
        schemas.write(self.holdout_log_path, log)
        return len(log.events)

    # runs ------------------------------------------------------------------------------

    def runs(self) -> list[Run]:
        found = [Run(p) for p in sorted(self.runs_dir.iterdir()) if (p / "manifest.json").exists()]
        return sorted(found, key=lambda r: r.id)

    def compatible_run(self) -> Run | None:
        """La última carpeta de run hecha con el mismo card y los mismos datos."""
        for run in reversed(self.runs()):
            m = run.manifest
            if m.card_hash == self.card_hash and m.data_hash == self.data_hash:
                return run
        return None

    def new_run(self, skip_gates: bool = False) -> Run:
        now = datetime.now(UTC)
        run_id = f"{now:%Y%m%d-%H%M%S}_{self.card_hash[:7]}"
        directory = self.runs_dir / run_id
        suffix = 1
        while directory.exists():  # dos runs en el mismo segundo
            directory = self.runs_dir / f"{run_id}-{suffix}"
            suffix += 1
        directory.mkdir(parents=True)
        manifest = schemas.Manifest(
            run_id=directory.name,
            created_at=now,
            card_hash=self.card_hash,
            data_hash=self.data_hash,
            git_commit=git_commit(self.dir),
            seed=self.card.constraints.seed,
            libraries=library_versions(),
            skip_gates=skip_gates,
            holdout_evaluations=len(self.holdout_log().events),
        )
        schemas.write(directory / "manifest.json", manifest)
        return Run(directory)

    def run_for_stage(self, skip_gates: bool = False) -> Run:
        run = self.compatible_run() or self.new_run(skip_gates=skip_gates)
        if skip_gates and not run.manifest.skip_gates:
            run.update_manifest(skip_gates=True)
        return run


class Run:
    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.id = self.dir.name

    @property
    def manifest_path(self) -> Path:
        return self.dir / "manifest.json"

    @property
    def manifest(self) -> schemas.Manifest:
        return schemas.read(self.manifest_path, schemas.Manifest)

    def update_manifest(self, **changes: object) -> None:
        m = self.manifest.model_copy(update=changes)
        schemas.write(self.manifest_path, m)

    def done(self, stage: str) -> bool:
        return any(s.name == stage and s.status == "ok" for s in self.manifest.stages)

    def path(self, name: str) -> Path:
        return self.dir / name

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        started = datetime.now(UTC)
        t0 = time.perf_counter()
        status, detail = "ok", None
        try:
            yield
        except Exception as exc:
            status, detail = "failed", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            m = self.manifest
            m.stages = [s for s in m.stages if s.name != name]
            m.stages.append(
                schemas.StageRecord(
                    name=name,
                    started_at=started,
                    seconds=round(time.perf_counter() - t0, 3),
                    status=status,
                    detail=detail,
                )
            )
            schemas.write(self.manifest_path, m)
