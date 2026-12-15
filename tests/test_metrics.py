from __future__ import annotations

import math

import pytest

from dscard import metrics


def test_every_catalog_code_is_defined() -> None:
    for fam in metrics.CATALOG.values():
        assert fam.default_primary in fam.allowed
        assert set(fam.allowed) <= set(metrics.METRICS)
        assert set(fam.always_secondary) <= fam.allowed


@pytest.mark.parametrize(
    ("code", "cand", "ref", "expected"),
    [
        ("wape", 0.19, 0.20, 0.05),  # menor es mejor
        ("roc_auc", 0.84, 0.80, 0.05),  # mayor es mejor
        ("bias", -0.05, 0.10, 0.5),  # más cerca de 0
        ("wape", 0.22, 0.20, -0.1),
    ],
)
def test_relative_improvement_direction(code: str, cand: float, ref: float, expected: float):
    assert metrics.relative_improvement(code, cand, ref) == pytest.approx(expected)


def test_relative_improvement_target_and_zero_reference() -> None:
    assert metrics.relative_improvement("coverage", 0.79, 0.70, target=0.8) == pytest.approx(0.9)
    assert metrics.relative_improvement("wape", 0.1, 0.0) == -math.inf
    assert metrics.relative_improvement("roc_auc", 0.1, 0.0) == math.inf
    assert metrics.relative_improvement("wape", 0.0, 0.0) == 0.0
    assert metrics.is_better("mae", 1.0, 2.0)
    assert not metrics.is_better("mae", 2.0, 2.0)


def test_family_lookup() -> None:
    assert metrics.family("forecasting", None).default_primary == "wape"
    assert metrics.family("regression", None).default_primary == "mae"
    assert metrics.family("classification", None) is None
