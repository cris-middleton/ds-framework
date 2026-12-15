"""Catálogo "desafío → mejores herramientas" (SPEC §11.9).

El catálogo vive en `toolbox.yaml` dentro del paquete y se valida con `schemas.Toolbox`.
No consulta la red: es una lista curada con fecha de revisión. `dscard tools` lo expone y
`docs/TOOLBOX.md` es su vista legible, generada con `scripts/check_toolbox.py --write-docs`.
"""

from __future__ import annotations

import unicodedata
from datetime import date
from importlib.resources import files

import yaml

from dscard import schemas

CATALOG_FILE = "toolbox.yaml"
STALE_AFTER_DAYS = 180

STATUS_LABELS: dict[str, str] = {
    "pick": "recomendada",
    "alternative": "alternativa",
    "watch": "en observación",
    "avoid": "evitar",
}
LICENSE_WARNINGS: dict[str, str] = {
    "restricted": "licencia con límites: revisar antes de usarla en una empresa",
    "source-available": "código visible pero licencia no OSI",
    "proprietary-free": "cerrada, gratuita",
}


class UnknownCategory(KeyError):
    def __init__(self, category: str, options: list[str]):
        super().__init__(category)
        self.category = category
        self.options = options

    def __str__(self) -> str:
        return f"Desafío desconocido: {self.category}. Opciones: {', '.join(self.options)}"


def load() -> schemas.Toolbox:
    text = files("dscard").joinpath(CATALOG_FILE).read_text(encoding="utf-8")
    return schemas.Toolbox.model_validate(yaml.safe_load(text))


def is_stale(toolbox: schemas.Toolbox, today: date | None = None) -> bool:
    """True si la última revisión tiene más de STALE_AFTER_DAYS días."""
    return ((today or date.today()) - toolbox.reviewed).days > STALE_AFTER_DAYS


def _fold(text: str) -> str:
    """Minúsculas y sin tildes, para buscar "linea" y encontrar "línea"."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def get(toolbox: schemas.Toolbox, category: str) -> schemas.ToolCategory:
    for cat in toolbox.categories:
        if cat.id == category:
            return cat
    raise UnknownCategory(category, [c.id for c in toolbox.categories])


def search(toolbox: schemas.Toolbox, query: str) -> list[schemas.ToolCategory]:
    """Desafíos que calzan con todas las palabras de `query`.

    Si las palabras están en el desafío (id, título o problema) se devuelve completo; si no,
    solo las herramientas cuyo nombre o uso las contiene.
    """
    words = _fold(query).split()
    found: list[schemas.ToolCategory] = []
    for cat in toolbox.categories:
        head = _fold(" ".join([cat.id, cat.title, cat.problem, cat.note or ""]))
        if all(w in head for w in words):
            found.append(cat)
            continue
        tools = [
            t
            for t in cat.tools
            if all(w in head + " " + _fold(f"{t.name} {t.use_when}") for w in words)
        ]
        if tools:
            found.append(cat.model_copy(update={"tools": tools}))
    return found


def summary(toolbox: schemas.Toolbox) -> list[dict[str, str]]:
    """Lista compacta de desafíos con su recomendación por defecto."""
    return [
        {
            "id": c.id,
            "title": c.title,
            "pick": ", ".join(t.name for t in c.tools if t.status == "pick"),
        }
        for c in toolbox.categories
    ]


def render_markdown(toolbox: schemas.Toolbox) -> str:
    """Vista legible del catálogo (docs/TOOLBOX.md)."""
    lines = [
        "# Herramientas por desafío",
        "",
        "<!-- Generado desde src/dscard/toolbox.yaml con "
        "`python scripts/check_toolbox.py --write-docs`. No editar a mano. -->",
        "",
        f"Revisado: {toolbox.reviewed.isoformat()} · versión del esquema {toolbox.schema_version}"
        f" · {len(toolbox.categories)} desafíos.",
        "",
        "Consulta desde la terminal o desde un agente: `dscard tools`, `dscard tools <id> --json`"
        " o `dscard tools --search <tema> --json`. Cómo se mantiene: SPEC §11.9.",
        "",
        "Estados: **recomendada** (pick por defecto), alternativa (mejor en el caso que indica),"
        " en observación (nueva, inestable o con licencia por confirmar), evitar.",
        "",
        "| Desafío | Recomendada |",
        "| --- | --- |",
    ]
    lines += [
        f"| [{c.title}](#{c.id}) | {', '.join(t.name for t in c.tools if t.status == 'pick')} |"
        for c in toolbox.categories
    ]
    for c in toolbox.categories:
        lines += ["", f'<a id="{c.id}"></a>', f"## {c.title}", "", f"`{c.id}` · {c.problem}"]
        if c.note:
            lines += ["", f"> {c.note}"]
        lines += [
            "",
            "| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |",
            "| --- | --- | --- | --- | --- |",
        ]
        for t in c.tools:
            status = STATUS_LABELS[t.status]
            status = f"**{status}**" if t.status == "pick" else status
            if t.in_framework:
                status += " (en el framework)"
            caveats = [x for x in (LICENSE_WARNINGS.get(t.license_class), t.avoid_when) if x]
            refs = " ".join(f"[{i}]({u})" for i, u in enumerate(t.evidence, 1))
            lines.append(
                f"| [{t.name}]({t.url}) | {status} | {t.license} | {t.use_when} {refs} |"
                f" {'. '.join(caveats)} |"
            )
    return "\n".join(lines) + "\n"
