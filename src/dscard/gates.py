"""Gates humanos y `approvals.json` (SPEC §3, principio 6).

Cada gate guarda el hash de las secciones del card que cubre. Si alguna cambia, el gate
vuelve a quedar pendiente ("reabierto"). `features`, `search` y `constraints` no están
cubiertos: se cambian libremente al iterar.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from dscard import schemas
from dscard.card import Card

APPROVALS_FILENAME = "approvals.json"

GATE_SECTIONS: dict[int, tuple[str, ...]] = {
    1: ("business", "task", "validation", "metrics", "acceptance"),
    2: ("data",),
    3: ("run_id",),
}
GATE_NAMES = {1: "encuadre", 2: "datos (EDA)", 3: "decisión"}
STATE_LABELS = {"approved": "aprobado", "pending": "pendiente", "reopened": "reabierto"}

GateState = Literal["approved", "pending", "reopened"]


class GateError(Exception):
    pass


def section_hash(value: object) -> str:
    blob = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def card_hash(card: Card) -> str:
    return section_hash(card.model_dump(mode="json"))


def gate_hashes(card: Card, gate: int, run_id: str | None = None) -> dict[str, str]:
    if gate == 3:
        if not run_id:
            raise GateError("el Gate 3 se aprueba sobre un run_id final")
        return {"run_id": section_hash(run_id)}
    dumped = card.model_dump(mode="json")
    return {s: section_hash(dumped[s]) for s in GATE_SECTIONS[gate]}


def load(project_dir: Path) -> schemas.Approvals:
    path = Path(project_dir) / APPROVALS_FILENAME
    if not path.exists():
        return schemas.Approvals()
    return schemas.read(path, schemas.Approvals)


@dataclass(frozen=True)
class GateStatus:
    gate: int
    state: GateState
    changed: tuple[str, ...] = ()  # secciones que cambiaron desde la aprobación
    approval: schemas.Approval | None = None


def status(card: Card, approvals: schemas.Approvals, gate: int) -> GateStatus:
    approval = approvals.latest(gate)
    if approval is None:
        return GateStatus(gate, "pending")
    if gate == 3:
        # el run_id aprobado queda fijo; se reabre al aprobar otro (en sesiones futuras,
        # cuando cambie el modelo final registrado).
        return GateStatus(gate, "approved", approval=approval)
    current = gate_hashes(card, gate)
    changed = tuple(s for s, h in current.items() if approval.hashes.get(s) != h)
    return GateStatus(gate, "reopened" if changed else "approved", changed, approval)


def approve(
    project_dir: Path,
    card: Card,
    gate: int,
    *,
    by: str | None = None,
    run_id: str | None = None,
    note: str | None = None,
    now: datetime | None = None,
    mode: Literal["terminal", "test_mode"] = "terminal",
) -> schemas.Approval:
    """Registra la aprobación. Exige que el gate anterior esté aprobado y vigente."""
    if gate not in GATE_SECTIONS:
        raise GateError(f"gate inválido: {gate} (1, 2 o 3)")
    approvals = load(project_dir)
    if gate > 1:
        prev = status(card, approvals, gate - 1)
        if prev.state != "approved":
            raise GateError(f"primero hay que aprobar el Gate {gate - 1} ({prev.state})")
    approval = schemas.Approval(
        gate=gate,
        approved_at=now or datetime.now(UTC),
        approved_by=by or default_approver(),
        hashes=gate_hashes(card, gate, run_id),
        run_id=run_id if gate == 3 else None,
        note=note,
        mode=mode,
    )
    approvals.approvals.append(approval)
    schemas.write(Path(project_dir) / APPROVALS_FILENAME, approvals)
    return approval


def default_approver() -> str:
    try:
        name = subprocess.run(
            ["git", "config", "user.name"], capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError:
        name = ""
    return name or os.environ.get("USER") or getpass.getuser()
