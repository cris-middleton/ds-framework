"""Sesión 3: cada control de §10 que aplica a forecasting se dispara con una fuga plantada."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dscard import schemas
from dscard.adapters.base import Split, SplitPlan
from dscard.audit import run_audit
from dscard.eda import run_eda
from dscard.errors import StageBlocked
from dscard.features import group_findings, run_features, temporal_findings
from dscard.pipeline import Context
from dscard.runtime import Project
from tests.conftest import make_project
from tests.synthetic import forecasting_card, forecasting_frame


def audit_codes(tmp_path: Path, df: pd.DataFrame, **card_overrides) -> set[str]:
    make_project(tmp_path, df, forecasting_card(**card_overrides))
    try:
        report = run_audit(Project(tmp_path))
    except StageBlocked as exc:
        return {f.code for f in exc.findings}
    return {f.code for f in report.findings}


def flag_codes(tmp_path: Path, df: pd.DataFrame, **card_overrides) -> set[str]:
    make_project(tmp_path, df, forecasting_card(**card_overrides))
    project = Project(tmp_path)
    run_eda(project)
    flags = schemas.read(project.data_artifacts / "leakage_flags.json", schemas.LeakageFlags)
    return {f.code for f in flags.flags}


def test_clean_data_passes(tmp_path: Path) -> None:
    assert audit_codes(tmp_path, forecasting_frame()) == set()
    assert flag_codes(tmp_path, forecasting_frame()) == set()


# --------------------------------------------------------------------------- bloqueantes


def test_missing_column_blocks(tmp_path: Path) -> None:
    df = forecasting_frame().drop(columns=["precio"])
    assert "column_missing" in audit_codes(tmp_path, df)


def test_incompatible_type_blocks(tmp_path: Path) -> None:
    df = forecasting_frame()
    df["unidades"] = "x" + df["unidades"].astype(str)
    assert "bad_type" in audit_codes(tmp_path, df)


def test_bad_dates_block(tmp_path: Path) -> None:
    df = forecasting_frame()
    df["fecha"] = df["fecha"].astype(str)
    df.loc[0, "fecha"] = "no-es-fecha"
    assert "bad_type" in audit_codes(tmp_path, df)


def test_duplicate_keys_block(tmp_path: Path) -> None:
    df = forecasting_frame()
    df = pd.concat([df, df.head(3)], ignore_index=True)
    assert "duplicate_keys" in audit_codes(tmp_path, df)


def test_target_nulls_block_and_are_configurable(tmp_path: Path) -> None:
    df = forecasting_frame()
    df.loc[df.sample(frac=0.1, random_state=0).index, "unidades"] = np.nan
    assert "target_nulls" in audit_codes(tmp_path / "a", df)
    assert "target_nulls" not in audit_codes(tmp_path / "b", df, **{"data.max_target_null": 0.2})


def test_exogenous_without_lag_blocks(tmp_path: Path) -> None:
    card = forecasting_card(**{"features.extra": ["precio"]})  # precio no es known_in_future
    make_project(tmp_path, card=card, gates=True)
    ctx = Context(Project(tmp_path), log=lambda _: None, track=False)
    with pytest.raises(StageBlocked) as exc:
        run_features(ctx.project, ctx.run, ctx.adapter, ctx.df)
    assert {f.code for f in exc.value.findings} == {"exogenous_without_lag"}
    report = schemas.read(ctx.run.path("features_report.json"), schemas.FeaturesReport)
    assert report.checks[0].columns == ["precio"]


def test_lagged_exogenous_report(tmp_path: Path) -> None:
    make_project(tmp_path, gates=True)
    ctx = Context(Project(tmp_path), log=lambda _: None, track=False)
    _, report = run_features(ctx.project, ctx.run, ctx.adapter, ctx.df)
    assert report.lagged_exogenous == {"precio": 7}
    assert report.future_exogenous == ["promocion"]
    splits = schemas.read(ctx.run.path("splits.json"), schemas.SplitsFile)
    assert len(splits.folds) == 2 and splits.holdout is not None
    assert splits.folds[-1].valid_periods[1] <= splits.holdout.valid_periods[0]


def test_group_overlap_blocks() -> None:
    df = pd.DataFrame({"cliente": ["a", "a", "b", "c"]})
    plan = SplitPlan("group_kfold", [Split(0, train_idx=[0, 2], valid_idx=[1, 3])], holdout=None)
    assert [f.code for f in group_findings(df, "cliente", plan)] == ["group_overlap"]
    ok = SplitPlan("group_kfold", [Split(0, train_idx=[0, 1], valid_idx=[2, 3])], None)
    assert group_findings(df, "cliente", ok) == []


def test_future_information_blocks() -> None:
    t = pd.Timestamp
    bad = SplitPlan(
        "rolling_origin",
        [Split(0, t("2024-01-10"), t("2024-01-05"), t("2024-01-12"))],
        Split("holdout", t("2024-01-11"), t("2024-01-11"), t("2024-01-20")),
    )
    codes = {f.code for f in temporal_findings(bad)}
    assert codes == {"future_information", "holdout_overlap"}


# --------------------------------------------------------------------------- advertencias


def test_unordered_dates_warn(tmp_path: Path) -> None:
    df = forecasting_frame()
    df = pd.concat([df.iloc[5:], df.iloc[:5]], ignore_index=True)
    assert "dates_unordered" in audit_codes(tmp_path, df)


def test_frequency_gaps_warn(tmp_path: Path) -> None:
    df = forecasting_frame().drop(index=[10, 11, 12])
    assert "frequency_gaps" in audit_codes(tmp_path, df)


def test_short_series_warn(tmp_path: Path) -> None:
    df = forecasting_frame()
    short = df[df["sku"] == "P00"].head(10)
    df = pd.concat([df[df["sku"] != "P00"], short], ignore_index=True)
    assert "short_series" in audit_codes(tmp_path, df)


def test_high_correlation_warns(tmp_path: Path) -> None:
    df = forecasting_frame()
    df["precio"] = df["unidades"] * 2 + 0.01
    assert "high_correlation" in flag_codes(tmp_path, df)


def test_suspicious_names_warn(tmp_path: Path) -> None:
    df = forecasting_frame()
    df["venta_final"] = 1
    assert "suspicious_name" in flag_codes(tmp_path, df)


def test_global_aggregate_warns(tmp_path: Path) -> None:
    df = forecasting_frame()
    df["media_sku"] = df.groupby(["sku", "tienda"])["unidades"].transform("mean")
    card = {"data.static_features": ["categoria", "media_sku"]}
    assert "global_aggregate" in flag_codes(tmp_path, df, **card)


# --------------------------------------------------------------------------- artefactos


def test_data_artifacts_and_freshness(tmp_path: Path) -> None:
    make_project(tmp_path)
    project = Project(tmp_path)
    summary = run_eda(project)
    assert summary.n_series == 12
    assert set(summary.demand_segments) == {"suave", "intermitente"}
    for name in ["audit.json", "eda_summary.json", "leakage_flags.json", "eda.html", "schema.py"]:
        assert (project.data_artifacts / name).exists(), name
    compile((project.data_artifacts / "schema.py").read_text(), "schema.py", "exec")
    mtime = (project.data_artifacts / "audit.json").stat().st_mtime_ns
    run_eda(Project(tmp_path))  # mismos datos: no se regenera
    assert (project.data_artifacts / "audit.json").stat().st_mtime_ns == mtime
    forecasting_frame(seed=1).to_parquet(tmp_path / "data/raw/ventas.parquet", index=False)
    run_eda(Project(tmp_path))  # datos nuevos: se regenera
    assert (project.data_artifacts / "audit.json").stat().st_mtime_ns != mtime


def test_csv_data(tmp_path: Path) -> None:
    card = forecasting_card(**{"data.path": "data/raw/ventas.csv"})
    make_project(tmp_path, card=card)
    assert run_audit(Project(tmp_path)).n_rows == 2400


def test_audit_requires_data(tmp_path: Path) -> None:
    make_project(tmp_path)
    (tmp_path / "data/raw/ventas.parquet").unlink()
    with pytest.raises(StageBlocked):
        run_audit(Project(tmp_path, None))
