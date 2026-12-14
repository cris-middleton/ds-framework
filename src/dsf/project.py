"""`dsf init`: estructura de un proyecto nuevo (SPEC §12)."""

from __future__ import annotations

import shutil
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

from dsf import gates, schemas
from dsf.card import CARD_FILENAME, PLACEHOLDER

DIRS = (
    "data/raw",
    "data/interim",
    "data/processed",
    "artifacts/data",
    "runs",
    "notebooks",
    ".claude/skills",
)
# nombre en el template -> nombre en el proyecto (los dotfiles no viajan bien en wheels)
TEMPLATE_RENAMES = {"gitignore": ".gitignore", "claude": ".claude"}


def card_skeleton(project: str, answers: dict[str, Any] | None = None) -> dict[str, Any]:
    """Card mínimo. Lo que no viene en `answers` queda como TODO y `dsf validate` lo marca."""
    a = answers or {}
    task_type = a.get("type", "forecasting")
    task: dict[str, Any] = {"type": task_type, "target": a.get("target", PLACEHOLDER)}
    if task_type == "forecasting":
        task |= {
            "id_cols": a.get("id_cols", [PLACEHOLDER]),
            "time_col": a.get("time_col", PLACEHOLDER),
            "freq": a.get("freq", "W"),
            "horizon": a.get("horizon", 1),
        }
    elif task_type == "classification":
        task["subtype"] = a.get("subtype", "binary")
    elif task_type == "clustering":
        task.pop("target")
    card: dict[str, Any] = {
        "card_version": 1,
        "project": project,
        "business": {
            k: a.get(k, PLACEHOLDER)
            for k in ("question", "decision", "decision_owner", "cost_of_error")
        },
        "task": task,
        "data": {"path": a.get("data_path", f"data/raw/{PLACEHOLDER}.parquet")},
    }
    if task_type in {"clustering", "anomaly"}:
        card["acceptance"] = {"min_primary": a.get("min_primary", PLACEHOLDER)}
    return card


def init_project(target: Path, project: str, answers: dict[str, Any] | None = None) -> Path:
    target = Path(target)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"{target} ya existe y no está vacío")
    target.mkdir(parents=True, exist_ok=True)

    template = files("dsf") / "project_template"
    for item in template.iterdir():
        dest = target / TEMPLATE_RENAMES.get(item.name, item.name)
        if item.is_dir():
            shutil.copytree(str(item), dest, dirs_exist_ok=True)
        else:
            dest.write_text(item.read_text(encoding="utf-8"), encoding="utf-8")
    for d in DIRS:
        (target / d).mkdir(parents=True, exist_ok=True)
        if not any((target / d).iterdir()):
            (target / d / ".gitkeep").touch()

    card = card_skeleton(project, answers)
    (target / CARD_FILENAME).write_text(
        "# Problem card (ver docs/SPEC.md §7 del framework). Validar con `dsf validate`.\n"
        + yaml.safe_dump(card, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    schemas.write(target / gates.APPROVALS_FILENAME, schemas.Approvals())
    return target
