"""Ruta de un problema (SPEC §4): nativo, guiado o sin ML."""

from __future__ import annotations

from typing import Literal

from dscard.card import Card

Route = Literal["native", "guided", "no_ml"]

# Tipos con adapter implementado en esta versión. Mientras un tipo no tenga adapter,
# se trata como guiado (§4).
NATIVE_TYPES: frozenset[str] = frozenset({"forecasting"})


def route_for(card: Card) -> Route:
    return "native" if card.task.type in NATIVE_TYPES else "guided"
