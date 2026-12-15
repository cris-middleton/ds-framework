"""Pasos humanos (§11.4), salida --json (§11.3) y privacidad de la capa IA (§11.5)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from dscard import gates, interactive, schemas
from dscard.cli import app
from tests.conftest import load_example, make_project, write_card

runner = CliRunner()


def invoke(*args: str, input: str | None = None):
    return runner.invoke(app, list(args), input=input)


@pytest.fixture
def no_test_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(interactive.TEST_MODE_ENV, raising=False)


# --------------------------------------------------------------------------- terminal


@pytest.mark.usefixtures("no_test_mode")
def test_approve_without_terminal_does_nothing(tmp_path: Path) -> None:
    write_card(tmp_path, load_example("m5"))
    res = invoke("approve", "1", "-p", str(tmp_path), "--by", "agente")
    assert res.exit_code == 2
    assert interactive.HUMAN_ONLY in res.output
    assert gates.load(tmp_path).approvals == []

    res = invoke("approve", "1", "-p", str(tmp_path), "--json")
    body = json.loads(res.stdout)
    assert res.exit_code == 2 and body["ok"] is False and body["human_required"] is True


def test_no_yes_flag() -> None:
    # click responde con error de uso (código 2) ante una opción que no existe
    assert invoke("evaluate", "--final", "--yes").exit_code == 2
    assert invoke("approve", "1", "--yes").exit_code == 2
    assert invoke("approve", "1", "--help").exit_code == 0


@pytest.mark.usefixtures("no_test_mode")
def test_evaluate_final_without_terminal_does_nothing(tmp_path: Path) -> None:
    make_project(tmp_path, gates=True)
    res = invoke("evaluate", "--final", "-p", str(tmp_path), "--force")
    assert res.exit_code == 2
    assert interactive.HUMAN_ONLY in res.output
    assert not list((tmp_path / "runs").glob("*/holdout_log.json"))
    assert not (tmp_path / "runs" / "holdout_log.json").exists()


@pytest.mark.usefixtures("no_test_mode")
def test_approve_in_terminal_asks_project_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(interactive, "is_interactive", lambda: True)
    write_card(tmp_path, load_example("m5"))
    project = load_example("m5")["project"]

    res = invoke("approve", "1", "-p", str(tmp_path), "--by", "ana", input="otro\n")
    assert res.exit_code == 1 and "no coincide" in res.output
    assert gates.load(tmp_path).approvals == []

    res = invoke("approve", "1", "-p", str(tmp_path), "--by", "ana", input=f"{project}\n")
    assert res.exit_code == 0, res.output
    approval = gates.load(tmp_path).latest(1)
    assert approval is not None and approval.mode == "terminal"


def test_test_mode_is_recorded(tmp_path: Path) -> None:
    write_card(tmp_path, load_example("m5"))
    res = invoke("approve", "1", "-p", str(tmp_path), "--by", "ci")
    assert res.exit_code == 0 and "modo de prueba" in res.output
    raw = json.loads((tmp_path / gates.APPROVALS_FILENAME).read_text())
    assert raw["schema_version"] == 2
    assert raw["approvals"][0]["mode"] == "test_mode"


def test_old_approvals_still_load(tmp_path: Path) -> None:
    old = {
        "schema_version": 1,
        "approvals": [
            {
                "gate": 1,
                "approved_by": "ana",
                "approved_at": "2026-12-14T00:00:00+00:00",
                "hashes": {"business": "y"},
            }
        ],
    }
    (tmp_path / gates.APPROVALS_FILENAME).write_text(json.dumps(old))
    approvals = gates.load(tmp_path)
    assert approvals.approvals[0].mode == "terminal"


# --------------------------------------------------------------------------- --json


@pytest.mark.parametrize("args", [["validate"], ["status"], ["profile"]])
def test_json_output_is_one_object(tmp_path: Path, args: list[str]) -> None:
    make_project(tmp_path)
    res = invoke(*args, "-p", str(tmp_path), "--json")
    assert res.exit_code == 0, res.output
    body = json.loads(res.stdout)
    assert body["ok"] is True


def test_json_status_fields(tmp_path: Path) -> None:
    make_project(tmp_path, gates=True)
    body = json.loads(invoke("status", "-p", str(tmp_path), "--json").stdout)
    assert body["gates"] == {"1": "approved", "2": "approved", "3": "pending"}
    assert body["next"] == "aprobar el Gate 3"


def test_json_stage_stops_at_gate(tmp_path: Path) -> None:
    make_project(tmp_path)
    res = invoke("audit", "-p", str(tmp_path), "--json")
    body = json.loads(res.stdout)
    assert res.exit_code == 3 and body == {"ok": False, "error": body["error"], "gate": 1}


def test_json_validate_errors(tmp_path: Path) -> None:
    raw = load_example("m5")
    raw["task"]["horizon"] = 0
    write_card(tmp_path, raw)
    res = invoke("validate", "-p", str(tmp_path), "--json")
    body = json.loads(res.stdout)
    assert res.exit_code == 1 and body["ok"] is False and body["issues"]


def test_init_json(tmp_path: Path) -> None:
    res = invoke("init", "nuevo", "--path", str(tmp_path / "nuevo"), "--json")
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["ok"] is True
    assert (tmp_path / "nuevo" / "AGENTS.md").exists()
    assert (tmp_path / "nuevo" / "CLAUDE.md").read_text().strip() == "@AGENTS.md"
    toml = (tmp_path / "nuevo" / "dscard.toml").read_text()
    assert "allow_row_sample = false" in toml


# --------------------------------------------------------------------------- profile


def _set_toml(directory: Path, body: str) -> None:
    (directory / "dscard.toml").write_text(body, encoding="utf-8")


def test_profile_has_no_rows_by_default(tmp_path: Path) -> None:
    make_project(tmp_path)
    body = json.loads(invoke("profile", "-p", str(tmp_path), "--sample", "--json").stdout)
    assert body["sample_rows"] is None
    assert any("allow_row_sample" in n for n in body["notes"])
    cols = {c["name"]: c for c in body["columns"]}
    assert cols["unidades"]["min"] is not None and body["n_series"] > 1


def test_profile_sample_when_allowed_and_sensitive_cols(tmp_path: Path) -> None:
    make_project(tmp_path)
    _set_toml(tmp_path, '[ai]\nallow_row_sample = true\nsensitive_cols = ["precio"]\n')
    body = json.loads(invoke("profile", "-p", str(tmp_path), "--sample", "--json").stdout)
    assert 0 < len(body["sample_rows"]) <= 20
    assert all("precio" not in row and "sku" in row for row in body["sample_rows"])
    y = next(c for c in body["columns"] if c["name"] == "precio")
    assert y["sensitive"] and y["min"] is None and y["max"] is None and y["mean"] is None
    assert y["n_unique"] > 0


def test_profile_without_sample_flag_has_no_rows(tmp_path: Path) -> None:
    make_project(tmp_path)
    _set_toml(tmp_path, "[ai]\nallow_row_sample = true\n")
    body = json.loads(invoke("profile", "-p", str(tmp_path), "--json").stdout)
    assert body["sample_rows"] is None


def test_profile_rejects_unknown_settings(tmp_path: Path) -> None:
    from dscard.settings import load_settings

    _set_toml(tmp_path, "[ai]\nallow_rows = true\n")
    with pytest.raises(ValueError):
        load_settings(tmp_path)


def test_profile_missing_data(tmp_path: Path) -> None:
    write_card(tmp_path, load_example("m5"))
    res = invoke("profile", "-p", str(tmp_path), "--json")
    assert res.exit_code == 1 and json.loads(res.stdout)["ok"] is False


def test_eda_summary_hides_sensitive_values(tmp_path: Path) -> None:
    make_project(tmp_path, gates=True)
    _set_toml(tmp_path, '[ai]\nsensitive_cols = ["precio", "unidades"]\n')
    res = invoke("eda", "-p", str(tmp_path))
    assert res.exit_code == 0, res.output
    summary = json.loads((tmp_path / "artifacts" / "data" / "eda_summary.json").read_text())
    for name in ("precio", "unidades"):
        col = next(c for c in summary["columns"] if c["name"] == name)
        assert col.get("min") is None and col.get("mean") is None and col["n_unique"] > 0
    assert set(summary["target"]) == {"null_frac"}
    assert any("sensibles" in n for n in summary["notes"])


def test_profile_schema_roundtrip(tmp_path: Path) -> None:
    prof = schemas.Profile(path="x.parquet", n_rows=1, n_columns=0, columns=[])
    schemas.write(tmp_path / "p.json", prof)
    assert schemas.read(tmp_path / "p.json", schemas.Profile).n_rows == 1
