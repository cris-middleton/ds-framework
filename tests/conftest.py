from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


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
