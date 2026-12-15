from __future__ import annotations

from pathlib import Path

import pytest

from dscard import gates
from dscard.card import parse_card
from tests.conftest import load_example


@pytest.fixture
def card():
    return parse_card(load_example("m5"))


def test_gate_flow_and_reopen(tmp_path: Path, card) -> None:
    approvals = gates.load(tmp_path)
    assert gates.status(card, approvals, 1).state == "pending"

    gates.approve(tmp_path, card, 1, by="ana")
    approvals = gates.load(tmp_path)
    st = gates.status(card, approvals, 1)
    assert st.state == "approved" and st.approval.approved_by == "ana"

    # features/search/constraints no reabren nada
    free = card.model_copy(deep=True)
    free.search.n_trials = 999
    free.features.lags = [1, 7]
    assert gates.status(free, approvals, 1).state == "approved"

    # cambiar una sección cubierta reabre el gate
    changed = card.model_copy(deep=True)
    changed.metrics.primary = "mase"
    st = gates.status(changed, approvals, 1)
    assert st.state == "reopened" and st.changed == ("metrics",)


@pytest.mark.parametrize(
    ("section", "mutate"),
    [
        ("business", lambda c: setattr(c.business, "decision_owner", "otro")),
        ("task", lambda c: setattr(c.task, "horizon", 14)),
        ("validation", lambda c: setattr(c.validation, "n_splits", 5)),
        ("acceptance", lambda c: setattr(c.acceptance, "min_relative_improvement", 0.1)),
    ],
)
def test_each_gate1_section_reopens(tmp_path: Path, card, section, mutate) -> None:
    gates.approve(tmp_path, card, 1, by="ana")
    changed = card.model_copy(deep=True)
    mutate(changed)
    assert gates.status(changed, gates.load(tmp_path), 1).changed == (section,)


def test_gate2_covers_data_and_requires_gate1(tmp_path: Path, card) -> None:
    with pytest.raises(gates.GateError):
        gates.approve(tmp_path, card, 2, by="ana")
    gates.approve(tmp_path, card, 1, by="ana")
    gates.approve(tmp_path, card, 2, by="ana")
    changed = card.model_copy(deep=True)
    changed.data.exogenous.append("precio_lista")
    approvals = gates.load(tmp_path)
    assert gates.status(changed, approvals, 2).state == "reopened"
    assert gates.status(changed, approvals, 1).state == "approved"


def test_gate3_needs_run_id(tmp_path: Path, card) -> None:
    gates.approve(tmp_path, card, 1, by="ana")
    gates.approve(tmp_path, card, 2, by="ana")
    with pytest.raises(gates.GateError):
        gates.approve(tmp_path, card, 3, by="ana")
    approval = gates.approve(tmp_path, card, 3, by="ana", run_id="20261214-000000_abc")
    assert approval.run_id == "20261214-000000_abc"
    assert gates.status(card, gates.load(tmp_path), 3).state == "approved"


def test_invalid_gate(tmp_path: Path, card) -> None:
    with pytest.raises(gates.GateError):
        gates.approve(tmp_path, card, 4, by="ana")


def test_approvals_is_append_only(tmp_path: Path, card) -> None:
    gates.approve(tmp_path, card, 1, by="ana")
    gates.approve(tmp_path, card, 1, by="beto")
    approvals = gates.load(tmp_path)
    assert len(approvals.approvals) == 2
    assert approvals.latest(1).approved_by == "beto"


def test_default_approver() -> None:
    assert gates.default_approver()
