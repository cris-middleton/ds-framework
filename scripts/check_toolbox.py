"""Revisa el catálogo de herramientas (SPEC §11.9). Lo usa quien mantiene el framework.

    python scripts/check_toolbox.py                # valida y revisa releases en PyPI
    python scripts/check_toolbox.py --write-docs   # además regenera docs/TOOLBOX.md
    python scripts/check_toolbox.py --offline      # solo valida, sin red

Marca las herramientas cuyo paquete no publica una versión hace más de `--max-age` días.
Es una señal para revisar a mano, no una regla automática.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from dscard import toolbox

DOCS = Path(__file__).parents[1] / "docs" / "TOOLBOX.md"


def latest_release(package: str) -> tuple[str, datetime] | None:
    """Última versión de un paquete en PyPI y su fecha, o None si no se pudo consultar."""
    url = f"https://pypi.org/pypi/{package}/json"
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            data = json.load(resp)
    except OSError:
        return None
    version = data["info"]["version"]
    files = data["releases"].get(version) or []
    if not files:
        return None
    stamps = [f["upload_time_iso_8601"].replace("Z", "+00:00") for f in files]
    uploaded = min(datetime.fromisoformat(s) for s in stamps)
    return version, uploaded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-docs", action="store_true", help="regenera docs/TOOLBOX.md")
    parser.add_argument("--offline", action="store_true", help="no consultar PyPI")
    parser.add_argument("--max-age", type=int, default=365, help="días sin release para avisar")
    args = parser.parse_args(argv)

    tb = toolbox.load()  # falla con un error de pydantic si el YAML no cumple el esquema
    n_tools = sum(len(c.tools) for c in tb.categories)
    print(
        f"Catálogo válido: {len(tb.categories)} desafíos, {n_tools} herramientas,"
        f" revisado {tb.reviewed}."
    )
    if toolbox.is_stale(tb):
        print(f"AVISO: la revisión tiene más de {toolbox.STALE_AFTER_DAYS} días.")

    if args.write_docs:
        DOCS.write_text(toolbox.render_markdown(tb), encoding="utf-8")
        print(f"Escrito {DOCS}")

    if args.offline:
        return 0
    now = datetime.now(UTC)
    old: list[str] = []
    seen: set[str] = set()
    for cat in tb.categories:
        for tool in cat.tools:
            if not tool.pypi or tool.pypi in seen:
                continue
            seen.add(tool.pypi)
            info = latest_release(tool.pypi)
            if info is None:
                print(f"  ?  {tool.pypi}: no se pudo consultar PyPI")
                continue
            version, uploaded = info
            age = (now - uploaded).days
            flag = "VIEJO" if age > args.max_age else "ok"
            when = f"{uploaded.date()}, hace {age} días"
            print(f"  {flag:<5} {tool.pypi} {version} ({when}) [{cat.id}]")
            if age > args.max_age and tool.status in ("pick", "alternative"):
                old.append(f"{tool.name} [{cat.id}]")
    if old:
        print("Revisar (recomendadas sin releases recientes): " + "; ".join(old))
    return 0


if __name__ == "__main__":
    sys.exit(main())
