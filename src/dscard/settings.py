"""`dscard.toml` del proyecto: opciones locales de privacidad de la capa IA (SPEC §11.5)."""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

SETTINGS_FILENAME = "dscard.toml"
MAX_SAMPLE_ROWS = 20


class AISettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allow_row_sample: bool = False  # entregar hasta 20 filas reales a la IA
    sensitive_cols: list[str] = Field(default_factory=list)  # sin valores individuales


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ai: AISettings = Field(default_factory=AISettings)


def load_settings(project_dir: Path) -> Settings:
    path = Path(project_dir) / SETTINGS_FILENAME
    if not path.exists():
        return Settings()
    return Settings.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
