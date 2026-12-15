"""Cada regla de §7 tiene al menos un caso que la hace fallar."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from dscard.card import (
    CardError,
    DataInfo,
    check_data,
    check_rules,
    load_card,
    parse_card,
    validate,
)
from tests.conftest import EXAMPLES, load_example

Raw = dict[str, Any]


def codes(raw: Raw) -> set[str]:
    return {i.code for i in check_rules(parse_card(raw))}


# --------------------------------------------------------------------------- Apéndice A


@pytest.mark.parametrize("name", ["m5", "adult"])
def test_appendix_cards_are_valid(name: str) -> None:
    card = load_card(EXAMPLES / name / "problem_card.yaml")
    assert check_rules(card) == []


def test_defaults_resolved_for_m5() -> None:
    card = parse_card(load_example("m5"))
    assert card.validation.scheme == "rolling_origin"
    assert card.metrics.secondary == ["mase", "bias"]
    assert card.search.challenger == "autogluon"


def test_defaults_by_type() -> None:
    raw = load_example("adult")
    del raw["validation"], raw["metrics"]["primary"]
    card = parse_card(raw)
    assert card.validation.scheme == "stratified_kfold"
    assert card.validation.holdout is not None and card.validation.holdout.kind == "fraction"
    assert card.metrics.primary == "roc_auc"


def test_tabular_with_time_defaults_to_time_split() -> None:
    raw = load_example("adult")
    del raw["validation"]
    raw["task"]["time_col"] = "fecha"
    card = parse_card(raw)
    assert card.validation.scheme == "time_split"
    assert "holdout_required" in {i.code for i in check_rules(card)}
    raw["validation"] = {"holdout": {"kind": "last_periods", "size": 3}}
    assert check_rules(parse_card(raw)) == []


def test_tabular_with_group_defaults_to_group_kfold() -> None:
    raw = load_example("adult")
    del raw["validation"]
    raw["task"]["group_col"] = "cliente"
    assert parse_card(raw).validation.scheme == "group_kfold"
    raw["task"]["time_col"] = "fecha"
    assert parse_card(raw).validation.scheme == "time_split"


def test_rolling_origin_step_defaults_to_horizon() -> None:
    raw = load_example("m5")
    del raw["validation"]["step"]
    assert parse_card(raw).validation.step == 28


# --------------------------------------------------------------------------- esquema


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["business"].pop("question"),
        lambda r: r["task"].update(type="survival"),
        lambda r: r.update(project="Mi Proyecto"),
        lambda r: r["data"].pop("path"),
        lambda r: r.update(extra_field=1),
        lambda r: r["validation"].update(n_splits=1),
        lambda r: r["search"].update(ensemble="max"),
    ],
)
def test_schema_errors(m5_raw: Raw, mutate: Callable[[Raw], Any]) -> None:
    mutate(m5_raw)
    with pytest.raises(CardError) as exc:
        parse_card(m5_raw)
    assert all(i.code == "schema" for i in exc.value.issues)


# --------------------------------------------------------------------------- reglas §7


def _m5(mutate: Callable[[Raw], Any]) -> Raw:
    raw = load_example("m5")
    mutate(raw)
    return raw


def _adult(mutate: Callable[[Raw], Any]) -> Raw:
    raw = load_example("adult")
    mutate(raw)
    return raw


def _clustering(**extra: Any) -> Raw:
    raw = load_example("adult")
    raw["task"] = {"type": "clustering"}
    raw["metrics"] = {}
    raw.pop("validation")
    raw["acceptance"] = {"min_primary": 0.3}
    for key, value in extra.items():
        raw.setdefault(key, {}).update(value) if isinstance(value, dict) else raw.update(
            {key: value}
        )
    return raw


RULE_CASES: dict[str, list[Raw]] = {
    # forecasting exige time_col, freq, horizon e id_cols
    "forecasting_required": [
        _m5(lambda r: r["task"].pop("time_col")),
        _m5(lambda r: r["task"].pop("freq")),
        _m5(lambda r: (r["task"].pop("horizon"), r["validation"].pop("holdout"))),
        _m5(lambda r: r["task"].pop("id_cols")),
    ],
    # su scheme debe ser rolling_origin o time_split
    "forecasting_scheme": [_m5(lambda r: r["validation"].update(scheme="kfold"))],
    # classification exige subtype
    "classification_subtype": [_adult(lambda r: r["task"].pop("subtype"))],
    # stratified_kfold solo aplica a clasificación
    "stratified_scheme": [
        _adult(lambda r: r["task"].update(type="regression", subtype=None))
        | {"metrics": {"primary": "mae"}}
    ],
    # con group_col el holdout/CV no pueden repartir grupos
    "group_split": [_adult(lambda r: r["task"].update(group_col="cliente"))],
    "group_scheme": [_adult(lambda r: r["validation"].update(scheme="group_kfold"))],
    # clustering/anomaly no llevan target ni holdout y exigen min_primary
    "unsupervised_target": [_clustering(task={"target": "class"})],
    "unsupervised_holdout": [
        _clustering(validation={"holdout": {"kind": "fraction", "size": 0.2}})
    ],
    "min_primary_required": [_clustering(acceptance={"min_primary": None})],
    # holdout.size >= horizon
    "holdout_lt_horizon": [_m5(lambda r: r["validation"]["holdout"].update(size=7))],
    "forecasting_holdout_kind": [
        _m5(lambda r: r["validation"].update(holdout={"kind": "fraction", "size": 0.2}))
    ],
    # optimize_cost exige costs; pinball exige quantile
    "costs_required": [
        _adult(lambda r: r["metrics"].update(costs=None, secondary=["brier"])),
    ],
    "quantile_required": [_m5(lambda r: r["metrics"].update(primary="pinball"))],
    # predictions_col nunca es feature
    "predictions_col_feature": [
        _m5(
            lambda r: r["business"]["current_solution"].update(
                predictions_col="sell_price", rule=None
            )
        )
    ],
    # exógenas: known_in_future ⊆ exogenous
    "known_in_future_subset": [_m5(lambda r: r["data"]["known_in_future"].append("weather"))],
    # metrics.primary del catálogo de su tipo
    "metric_catalog": [
        _m5(lambda r: r["metrics"].update(primary="roc_auc")),
        _adult(lambda r: r["metrics"].update(secondary=["wape"])),
    ],
    # complementarias
    "target_required": [_m5(lambda r: r["task"].pop("target"))],
    "time_scheme": [_adult(lambda r: r["validation"].update(scheme="time_split"))],
    "holdout_fraction": [_adult(lambda r: r["validation"]["holdout"].update(size=2))],
    "holdout_periods": [_m5(lambda r: r["validation"]["holdout"].update(size=28.5))],
    "holdout_time": [_adult(lambda r: r["validation"]["holdout"].update(kind="last_periods"))],
    "holdout_required": [_m5(lambda r: (r["task"].pop("horizon"), r["validation"].pop("holdout")))],
    "threshold_binary": [_m5(lambda r: r["metrics"].update(threshold=0.5))],
    "subtype_mismatch": [_m5(lambda r: r["task"].update(subtype="binary"))],
    "unknown_rule": [_m5(lambda r: r["business"]["current_solution"].update(rule="magia"))],
    "target_as_feature": [_m5(lambda r: r["data"]["static_features"].append("sales"))],
    "placeholder": [_m5(lambda r: r["business"].update(question="TODO"))],
}


@pytest.mark.parametrize(
    ("code", "raw"),
    [(code, raw) for code, raws in RULE_CASES.items() for raw in raws],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_rule_fails(code: str, raw: Raw) -> None:
    assert code in codes(raw)


def test_valid_clustering_card() -> None:
    assert codes(_clustering()) == set()


# --------------------------------------------------------------------------- reglas con datos


def m5_info(**kw: Any) -> DataInfo:
    cols = {"item_id", "store_id", "date", "sales", "sell_price", "event_name_1", "snap"}
    cols |= {"dept_id", "cat_id", "state_id"}
    return DataInfo(frozenset(kw.pop("columns", cols)), kw.pop("n_periods", 500))


def test_data_ok() -> None:
    assert check_data(parse_card(load_example("m5")), m5_info()) == []


def test_column_missing() -> None:
    info = m5_info(columns={"item_id", "store_id", "date", "sales"})
    issues = check_data(parse_card(load_example("m5")), info)
    assert {i.path for i in issues if i.code == "column_missing"} == {
        "data.exogenous",
        "data.static_features",
    }


def test_features_extra_and_predictions_col_must_exist() -> None:
    raw = load_example("m5")
    raw["features"] = {"extra": ["precio_relativo"]}
    raw["business"]["current_solution"]["predictions_col"] = "pred_actual"
    paths = {i.path for i in check_data(parse_card(raw), m5_info())}
    assert {"features.extra", "business.current_solution.predictions_col"} <= paths


def test_history_too_short() -> None:
    # 28 (train) + 28*2 (ventanas) + 28 (horizonte) + 28 (holdout) = 140
    card = parse_card(load_example("m5"))
    assert check_data(card, m5_info(n_periods=140)) == []
    assert [i.code for i in check_data(card, m5_info(n_periods=139))] == ["history_too_short"]


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_validate_reads_data(tmp_path: Path, fmt: str) -> None:
    raw = load_example("m5")
    raw["data"]["path"] = f"ventas.{fmt}"
    df = pd.DataFrame(
        {
            c: range(10)
            for c in ["item_id", "store_id", "sales", "sell_price", "event_name_1", "snap"]
        }
        | {"date": pd.date_range("2020-01-01", periods=10)}
    )
    getattr(df, f"to_{fmt}")(tmp_path / f"ventas.{fmt}", index=False)
    issues, checked = validate(parse_card(raw), tmp_path)
    assert checked
    assert {i.code for i in issues} == {"column_missing", "history_too_short"}


def test_validate_skips_missing_data(tmp_path: Path) -> None:
    issues, checked = validate(parse_card(load_example("m5")), tmp_path)
    assert issues == [] and not checked


def test_load_card_errors(tmp_path: Path) -> None:
    with pytest.raises(CardError):
        load_card(tmp_path)
    (tmp_path / "problem_card.yaml").write_text("- a\n- b\n")
    with pytest.raises(CardError):
        load_card(tmp_path)
    (tmp_path / "problem_card.yaml").write_text("a: [\n")
    with pytest.raises(CardError):
        load_card(tmp_path)
