"""Esquemas pydantic de cada artefacto JSON (SPEC §13).

Todo JSON que escribe o lee `dsf` pasa por acá. Cambiar un esquema sube su
`schema_version` y obliga a revisar las skills que lo leen.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field


class Artifact(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Approval(Artifact):
    gate: Literal[1, 2, 3]
    approved_at: datetime
    approved_by: str
    hashes: dict[str, str] = Field(description="hash de cada sección cubierta por el gate")
    run_id: str | None = None  # solo Gate 3
    note: str | None = None


class Approvals(Artifact):
    """`approvals.json`: registro append-only de aprobaciones; vale la última por gate."""

    schema_version: Literal[1] = 1
    approvals: list[Approval] = Field(default_factory=list)

    def latest(self, gate: int) -> Approval | None:
        found = [a for a in self.approvals if a.gate == gate]
        return found[-1] if found else None


A = TypeVar("A", bound=Artifact)


def write(path: Path, artifact: Artifact) -> None:
    Path(path).write_text(artifact.model_dump_json(indent=2) + "\n", encoding="utf-8")


def read(path: Path, model: type[A]) -> A:
    return model.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
