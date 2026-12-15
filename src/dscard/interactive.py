"""Confirmación humana para `dscard approve` y `dscard evaluate --final` (SPEC §11.4).

Estos pasos solo corren en una terminal interactiva y piden escribir el nombre del
proyecto. Sin terminal (por ejemplo, cuando los lanza un agente) terminan sin hacer nada.
`DSCARD_TEST_MODE=1` los habilita para tests y CI; ese uso queda registrado.
"""

from __future__ import annotations

import os
import sys
from typing import Literal

TEST_MODE_ENV = "DSCARD_TEST_MODE"
HUMAN_ONLY = "Este paso lo ejecuta una persona en su terminal"

ConfirmMode = Literal["terminal", "test_mode"]


class HumanRequired(Exception):
    """No hay una terminal interactiva: el paso debe correrlo una persona."""


class NotConfirmed(Exception):
    """La persona no escribió el nombre del proyecto."""


def test_mode() -> bool:
    return os.environ.get(TEST_MODE_ENV) == "1"


def is_interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def confirm_human(project: str, action: str) -> ConfirmMode:
    """Exige terminal interactiva y que se escriba el nombre del proyecto."""
    if test_mode():
        return "test_mode"
    if not is_interactive():
        raise HumanRequired(f"{HUMAN_ONLY}: `{action}` no se puede ejecutar sin terminal.")
    import typer

    typed = typer.prompt(f"{action}. Para confirmar, escribe el nombre del proyecto ({project})")
    if typed.strip() != project:
        raise NotConfirmed("El nombre no coincide: no se hizo nada.")
    return "terminal"
