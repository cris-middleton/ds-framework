from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(autouse=True)
def _test_mode_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Los tests corren sin terminal: DSCARD_TEST_MODE=1 (§11.4). Los de TTY lo quitan."""
    monkeypatch.setenv("DSCARD_TEST_MODE", "1")


def load_example(name: str) -> dict[str, Any]:
    return yaml.safe_load((EXAMPLES / name / "problem_card.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def m5_raw() -> dict[str, Any]:
    return copy.deepcopy(load_example("m5"))


@pytest.fixture
def adult_raw() -> dict[str, Any]:
    return copy.deepcopy(load_example("adult"))


def write_card(directory: Path, raw: dict[str, Any]) -> Path:
    path = directory / "problem_card.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def make_project(
    directory: Path, df: Any = None, card: dict[str, Any] | None = None, gates: bool = False
) -> Path:
    """Proyecto sintético listo para correr (opcionalmente con los gates 1 y 2 aprobados)."""
    from dscard import gates as g
    from dscard.card import load_card
    from tests.synthetic import forecasting_card, forecasting_frame

    card = card or forecasting_card()
    (directory / "data" / "raw").mkdir(parents=True, exist_ok=True)
    write_card(directory, card)
    frame = forecasting_frame() if df is None else df
    target = directory / card["data"]["path"]
    if target.suffix == ".csv":
        frame.to_csv(target, index=False)
    else:
        frame.to_parquet(target, index=False)
    if gates:
        parsed = load_card(directory)
        g.approve(directory, parsed, 1, by="test")
        g.approve(directory, parsed, 2, by="test")
    return directory
