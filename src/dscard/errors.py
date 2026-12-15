"""Errores de etapa compartidos por la CLI."""

from __future__ import annotations

from dscard.schemas import Finding


class StageBlocked(Exception):
    """Una etapa encontró hallazgos bloqueantes (§10) o le falta un insumo."""

    def __init__(self, stage: str, message: str, findings: list[Finding] | None = None):
        self.stage = stage
        self.findings = findings or []
        super().__init__(message)


class GatePending(Exception):
    def __init__(self, gate: int, message: str):
        self.gate = gate
        super().__init__(message)
