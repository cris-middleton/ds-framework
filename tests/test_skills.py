"""Las skills del template cumplen las reglas de compatibilidad de SPEC §11.3."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

TEMPLATE = Path(__file__).parents[1] / "src" / "dscard" / "project_template"
SKILLS_DIR = TEMPLATE / ".claude" / "skills"
EXPECTED = {"frame-problem", "review-eda", "next-iteration", "decision-memo"}
SKILL_FILES = sorted(SKILLS_DIR.glob("*/SKILL.md"))
NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
MAX_LINES = 300
# Herramientas o sintaxis de un solo agente, y lecturas directas de datos (§11.3, §11.5).
FORBIDDEN = (
    "AskUserQuestion",
    "TodoWrite",
    "subagent",
    "subagente",
    "$ARGUMENTS",
    "read_parquet",
    "read_csv",
)
HUMAN_STEPS = ("dscard approve", "dscard evaluate --final")


def check_skill(text: str, folder: str) -> list[str]:
    """Problemas de compatibilidad de un SKILL.md (vacío si cumple §11.3)."""
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.DOTALL)
    if not match:
        return ["falta el frontmatter entre líneas ---"]
    meta = yaml.safe_load(match.group(1)) or {}
    body = match.group(2)
    problems: list[str] = []
    if set(meta) != {"name", "description"}:
        problems.append(f"frontmatter solo admite name y description, tiene {sorted(meta)}")
    name = meta.get("name", "")
    if name != folder or not NAME_RE.match(str(name)):
        problems.append(f"name {name!r} debe ir en minúsculas con guiones e igual a {folder!r}")
    description = str(meta.get("description", ""))
    if len(description) < 40 or "usar" not in description.lower():
        problems.append("la descripción debe decir qué hace la skill y cuándo usarla")
    if len(text.splitlines()) >= MAX_LINES:
        problems.append(f"SKILL.md debe tener menos de {MAX_LINES} líneas")
    problems += [f"usa {word!r}" for word in FORBIDDEN if word in body]
    if re.search(r"(?<![\w`])@[\w./-]+\.(md|ya?ml|json|csv)", body):
        problems.append("menciona archivos con @ en vez de rutas relativas")
    for cmd in re.findall(r"`(dscard [^`]+)`", body):
        if not cmd.startswith(HUMAN_STEPS) and "--json" not in cmd:
            problems.append(f"comando sin --json: {cmd}")
    for line in body.splitlines():
        if any(step in line for step in HUMAN_STEPS):
            start = body.index(line)
            if "persona" not in body[max(0, start - 300) : start + len(line)]:
                problems.append(f"el paso humano debe pedirse a la persona: {line.strip()}")
    return problems


def test_las_cuatro_skills_existen_solo_en_claude_skills() -> None:
    assert {p.parent.name for p in SKILL_FILES} == EXPECTED
    assert not (TEMPLATE / ".github").exists()
    assert not (TEMPLATE / ".agents").exists()


@pytest.mark.parametrize("path", SKILL_FILES, ids=lambda p: p.parent.name)
def test_skill_cumple_11_3(path: Path) -> None:
    assert check_skill(path.read_text(encoding="utf-8"), path.parent.name) == []


GOOD = (
    "---\nname: demo\ndescription: Hace algo útil en un proyecto dscard. Usar al empezar.\n---\n"
    "Correr `dscard status --json` y pedir a la persona que corra `dscard approve 1`.\n"
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (GOOD.replace("name: demo\n", "name: demo\nmodel: opus\n"), "frontmatter"),
        (GOOD.replace("name: demo\n", "name: demo\nallowed-tools: Bash\n"), "frontmatter"),
        (GOOD.replace("name: demo", "name: Demo"), "name"),
        (GOOD.replace(" Usar al empezar.", ""), "descripción"),
        (GOOD + "x\n" * MAX_LINES, "líneas"),
        (GOOD + "Usar AskUserQuestion.\n", "AskUserQuestion"),
        (GOOD + "Ver @problem_card.yaml.\n", "@"),
        (GOOD.replace("status --json", "status"), "--json"),
        (GOOD.replace("pedir a la persona que corra", "correr"), "persona"),
        ("sin frontmatter", "frontmatter"),
    ],
)
def test_check_skill_detecta_cada_regla(text: str, expected: str) -> None:
    assert check_skill(GOOD, "demo") == []
    problems = check_skill(text, "demo")
    assert any(expected in p for p in problems), problems
