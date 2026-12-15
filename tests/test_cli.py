from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from dscard.cli import app
from tests.conftest import load_example, write_card

runner = CliRunner()


def invoke(*args: str):
    return runner.invoke(app, list(args))


def test_init_no_input_creates_structure(tmp_path: Path) -> None:
    target = tmp_path / "mi-proyecto"
    res = invoke("init", "mi-proyecto", "--path", str(target), "--no-input")
    assert res.exit_code == 0, res.output
    for rel in [
        "problem_card.yaml",
        "approvals.json",
        "route.md",
        "iterations.md",
        "decision.md",
        "AGENTS.md",
        "CLAUDE.md",
        "dscard.toml",
        ".gitignore",
        ".claude/skills/frame-problem/SKILL.md",
        ".claude/skills/review-eda/SKILL.md",
        ".claude/skills/next-iteration/SKILL.md",
        ".claude/skills/decision-memo/SKILL.md",
        "data/raw",
        "artifacts/data",
        "runs",
        "notebooks",
    ]:
        assert (target / rel).exists(), rel
    assert json.loads((target / "approvals.json").read_text())["approvals"] == []
    # con TODOs el card no valida
    res = invoke("validate", "-p", str(target))
    assert res.exit_code == 1
    assert "placeholder" in res.output


def test_init_interactive(tmp_path: Path) -> None:
    target = tmp_path / "demanda"
    answers = "\n".join(
        [
            "¿Cuánto venderemos?",
            "Reponer",
            "Planificación",
            "Quiebre cuesta más",
            "forecasting",
            "data/raw/ventas.parquet",
            "unidades",
            "sku, tienda",
            "fecha",
            "W",
            "4",
        ]
    )
    res = runner.invoke(app, ["init", "demanda", "--path", str(target)], input=answers + "\n")
    assert res.exit_code == 0, res.output
    card = yaml.safe_load((target / "problem_card.yaml").read_text())
    assert card["task"]["id_cols"] == ["sku", "tienda"]
    assert card["task"]["horizon"] == 4
    res = invoke("validate", "-p", str(target))
    assert res.exit_code == 0, res.output
    assert "se omitieron" in res.output


@pytest.mark.parametrize("kind", ["classification", "clustering", "anomaly"])
def test_init_other_types_skeleton(tmp_path: Path, kind: str) -> None:
    from dscard.project import card_skeleton

    sk = card_skeleton("x", {"type": kind})
    assert sk["task"]["type"] == kind


def test_init_rejects_bad_name_and_existing(tmp_path: Path) -> None:
    assert invoke("init", "Mal Nombre", "--no-input").exit_code == 1
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "algo.txt").write_text("hola")
    assert invoke("init", "x", "--path", str(tmp_path / "x"), "--no-input").exit_code == 1


def test_validate_appendix_cards(tmp_path: Path) -> None:
    for name in ["m5", "adult"]:
        d = tmp_path / name
        d.mkdir()
        write_card(d, load_example(name))
        res = invoke("validate", "-p", str(d))
        assert res.exit_code == 0, res.output


def test_validate_schema_error(tmp_path: Path) -> None:
    raw = load_example("m5")
    raw["task"]["type"] = "otra-cosa"
    write_card(tmp_path, raw)
    res = invoke("validate", "-p", str(tmp_path))
    assert res.exit_code == 1 and "schema" in res.output


def test_approve_and_status(tmp_path: Path) -> None:
    write_card(tmp_path, load_example("m5"))
    res = invoke("status", "-p", str(tmp_path))
    assert "Gate 1 · encuadre: pendiente" in res.output

    assert invoke("approve", "2", "-p", str(tmp_path), "--by", "ana").exit_code == 1
    res = invoke("approve", "1", "-p", str(tmp_path), "--by", "ana")
    assert res.exit_code == 0, res.output
    assert invoke("approve", "2", "-p", str(tmp_path), "--by", "ana").exit_code == 0

    raw = load_example("m5")
    raw["acceptance"]["min_relative_improvement"] = 0.1
    write_card(tmp_path, raw)
    res = invoke("status", "-p", str(tmp_path))
    assert "Gate 1 · encuadre: reabierto (cambió: acceptance)" in res.output
    assert "Gate 2 · datos (EDA): aprobado" in res.output
    assert "Siguiente: aprobar el Gate 1." in res.output


def test_approve_requires_valid_native_card(tmp_path: Path) -> None:
    write_card(tmp_path, load_example("adult"))  # válido, pero tabular es v0.2: ruta guiada
    res = invoke("approve", "1", "-p", str(tmp_path), "--by", "ana")
    assert res.exit_code == 1 and "guided" in res.output

    raw = load_example("m5")
    raw["validation"]["holdout"]["size"] = 7
    write_card(tmp_path, raw)
    res = invoke("approve", "1", "-p", str(tmp_path), "--by", "ana")
    assert res.exit_code == 1 and "holdout_lt_horizon" in res.output


@pytest.mark.parametrize(
    "stage",
    ["run", "audit", "eda", "features", "baseline", "search", "ensemble", "evaluate"],
)
def test_stages_stop_at_gate_1(tmp_path: Path, stage: str) -> None:
    write_card(tmp_path, load_example("m5"))
    res = invoke(stage, "-p", str(tmp_path))
    assert res.exit_code == 3 and "Gate 1" in res.output


def test_report_without_eval(tmp_path: Path) -> None:
    from tests.conftest import make_project

    make_project(tmp_path, gates=True)
    res = invoke("report", "-p", str(tmp_path))
    assert res.exit_code == 1 and "eval.json" in res.output


def test_approve_3_needs_final(tmp_path: Path) -> None:
    from tests.conftest import make_project

    make_project(tmp_path, gates=True)
    res = invoke("approve", "3", "-p", str(tmp_path))
    assert res.exit_code == 1 and "--final" in res.output
