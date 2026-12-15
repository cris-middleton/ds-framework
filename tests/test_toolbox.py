"""Catálogo de herramientas por desafío (SPEC §11.9)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from dscard import schemas, toolbox
from dscard.cli import app

ROOT = Path(__file__).parents[1]
runner = CliRunner()


def _tool(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "name": "X",
        "status": "pick",
        "url": "https://x.dev",
        "license": "MIT",
        "license_class": "open",
        "use_when": "siempre",
        "evidence": ["https://x.dev"],
    }
    return {**base, **kw}


def _box(*tools: dict[str, object]) -> dict[str, object]:
    return {
        "reviewed": "2026-12-15",
        "categories": [{"id": "demo", "title": "Demo", "problem": "p", "tools": list(tools)}],
    }


def test_el_catalogo_del_paquete_valida() -> None:
    tb = toolbox.load()
    assert len(tb.categories) >= 15
    for cat in tb.categories:
        assert any(t.status == "pick" for t in cat.tools)


def test_docs_toolbox_esta_al_dia() -> None:
    expected = toolbox.render_markdown(toolbox.load())
    actual = (ROOT / "docs" / "TOOLBOX.md").read_text(encoding="utf-8")
    assert actual == expected, "Regenera con: python scripts/check_toolbox.py --write-docs"


@pytest.mark.parametrize(
    ("tools", "message"),
    [
        ([_tool(status="alternative")], "al menos un pick"),
        ([_tool(license_class="restricted")], "open u open-core"),
        ([_tool(), _tool(name="Y", status="watch")], "exige avoid_when"),
        ([_tool(), _tool(name="Y", status="avoid")], "exige avoid_when"),
        ([_tool(), _tool()], "repetidas"),
        ([_tool(evidence=["http://x.dev"])], "https"),
        ([_tool(evidence=[])], "at least 1"),
    ],
)
def test_reglas_del_esquema(tools: list[dict[str, object]], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        schemas.Toolbox.model_validate(_box(*tools))


def test_ids_repetidos_fallan() -> None:
    box = _box(_tool())
    box["categories"] = box["categories"] * 2  # type: ignore[operator]
    with pytest.raises(ValidationError, match="repetidos"):
        schemas.Toolbox.model_validate(box)


def test_stale() -> None:
    tb = schemas.Toolbox.model_validate(_box(_tool()))
    assert not toolbox.is_stale(tb, today=date(2027, 1, 1))
    assert toolbox.is_stale(tb, today=date(2027, 12, 1))


def test_search_ignora_tildes_y_filtra_herramientas() -> None:
    tb = toolbox.load()
    ids = [c.id for c in toolbox.search(tb, "transcripcion")]
    assert "speech-to-text" in ids
    hits = toolbox.search(tb, "obscura")
    assert [c.id for c in hits] == ["web-scraping"]
    assert [t.name for t in hits[0].tools] == ["Obscura"]
    assert toolbox.search(tb, "zzzz-no-existe") == []


def test_cli_lista_desafios_json() -> None:
    res = runner.invoke(app, ["tools", "--json"])
    assert res.exit_code == 0, res.output
    body = json.loads(res.output)
    assert body["ok"] and body["reviewed"] == toolbox.load().reviewed.isoformat()
    assert {"id", "title", "pick"} <= set(body["categories"][0])


def test_cli_detalle_de_un_desafio() -> None:
    res = runner.invoke(app, ["tools", "local-llm", "--json"])
    assert res.exit_code == 0, res.output
    (cat,) = json.loads(res.output)["categories"]
    names = {t["name"]: t for t in cat["tools"]}
    assert names["Ollama"]["status"] == "pick"
    assert names["colibrì"]["status"] == "watch"


def test_cli_desafio_desconocido_lista_opciones() -> None:
    res = runner.invoke(app, ["tools", "no-existe", "--json"])
    assert res.exit_code == 1
    body = json.loads(res.output)
    assert not body["ok"] and "web-scraping" in body["options"]


def test_cli_busqueda_y_texto() -> None:
    res = runner.invoke(app, ["tools", "--search", "pdf"])
    assert res.exit_code == 0, res.output
    assert "Docling" in res.output and "★" in res.output


def test_skill_de_mantencion_cumple_11_3() -> None:
    from tests.test_skills import check_skill

    path = ROOT / ".claude" / "skills" / "update-toolbox" / "SKILL.md"
    assert check_skill(path.read_text(encoding="utf-8"), "update-toolbox") == []
