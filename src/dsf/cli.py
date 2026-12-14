"""CLI `dsf` (SPEC §2 y §13).

En la v0.1-dev solo `init`, `validate`, `approve` y `status` tienen lógica; el resto de
los comandos existen con su firma y avisan en qué sesión del plan (§15) se implementan.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated

import typer

from dsf import gates
from dsf.card import CARD_FILENAME, Card, CardError, Issue, load_card, validate
from dsf.project import init_project
from dsf.routes import route_for

app = typer.Typer(
    help="dsf: del problema de negocio a una decisión de modelo justificada.",
    no_args_is_help=True,
    add_completion=False,
)

ProjectDir = Annotated[
    Path, typer.Option("--project", "-p", help="Carpeta del proyecto.", file_okay=False)
]

EXIT_INVALID = 1
EXIT_NOT_IMPLEMENTED = 2


def _print_issues(issues: list[Issue]) -> None:
    for issue in issues:
        color = typer.colors.RED if issue.level == "error" else typer.colors.YELLOW
        typer.secho(f"  ✗ {issue}", fg=color)


def _load_or_exit(project: Path) -> Card:
    try:
        return load_card(project / CARD_FILENAME)
    except CardError as exc:
        typer.secho("El card no pasa el esquema:", fg=typer.colors.RED, err=True)
        _print_issues(exc.issues)
        raise typer.Exit(EXIT_INVALID) from None


# --------------------------------------------------------------------------- init


@app.command()
def init(
    name: Annotated[str, typer.Argument(help="Slug del proyecto, ej. reposicion-quincenal.")],
    path: Annotated[Path | None, typer.Option(help="Dónde crearlo (por defecto ./NAME).")] = None,
    no_input: Annotated[
        bool, typer.Option("--no-input", help="No preguntar; deja TODO en el card.")
    ] = False,
) -> None:
    """Crea la estructura del proyecto, el problem card y la capa de Claude Code."""
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name):
        typer.secho("El nombre debe ser un slug: minúsculas, números y guiones.", fg="red")
        raise typer.Exit(EXIT_INVALID)
    answers = None if no_input else _ask_basics()
    target = path or Path(name)
    try:
        init_project(target, name, answers)
    except FileExistsError as exc:
        typer.secho(str(exc), fg="red", err=True)
        raise typer.Exit(EXIT_INVALID) from None
    typer.secho(f"Proyecto creado en {target}", fg="green")
    typer.echo("Siguiente paso: completar el encuadre (/frame-problem) y correr `dsf validate`.")


def _ask_basics() -> dict[str, object]:
    p = typer.prompt
    a: dict[str, object] = {
        "question": p("Pregunta de negocio"),
        "decision": p("Qué decisión se tomará con la predicción"),
        "decision_owner": p("Quién toma esa decisión"),
        "cost_of_error": p("Qué cuesta equivocarse (en cada dirección)"),
        "type": p(
            "Tipo (forecasting|regression|classification|clustering|anomaly)",
            default="forecasting",
        ),
        "data_path": p("Ruta del dataset (CSV o Parquet)", default="data/raw/datos.parquet"),
    }
    if a["type"] != "clustering":
        a["target"] = p("Columna target")
    if a["type"] == "forecasting":
        a["id_cols"] = [c.strip() for c in p("Columnas que identifican cada serie").split(",")]
        a["time_col"] = p("Columna de fecha")
        a["freq"] = p("Frecuencia (D|W|M)", default="W")
        a["horizon"] = p("Horizonte (pasos a predecir)", type=int)
    elif a["type"] == "classification":
        a["subtype"] = p("Subtipo (binary|multiclass)", default="binary")
    return a


# --------------------------------------------------------------------------- validate


@app.command("validate")
def validate_cmd(project: ProjectDir = Path(".")) -> None:
    """Valida el problem card contra el esquema y las reglas de §7."""
    card = _load_or_exit(project)
    try:
        issues, data_checked = validate(card, project)
    except CardError as exc:
        issues, data_checked = exc.issues, True
    errors = [i for i in issues if i.level == "error"]
    if not data_checked:
        typer.secho(
            f"  ! No se encontró {card.data.path}: se omitieron las reglas que miran los datos.",
            fg=typer.colors.YELLOW,
        )
    if errors:
        typer.secho(f"Card inválido ({len(errors)} errores):", fg="red")
        _print_issues(issues)
        raise typer.Exit(EXIT_INVALID)
    _print_issues(issues)
    typer.secho(f"Card válido · ruta: {route_for(card)}", fg="green")


# --------------------------------------------------------------------------- approve


@app.command()
def approve(
    gate: Annotated[int, typer.Argument(help="1 (encuadre), 2 (datos) o 3 (decisión).")],
    project: ProjectDir = Path("."),
    by: Annotated[str | None, typer.Option(help="Quién aprueba (default: git user).")] = None,
    run_id: Annotated[str | None, typer.Option(help="run_id final (Gate 3).")] = None,
    note: Annotated[str | None, typer.Option(help="Comentario opcional.")] = None,
) -> None:
    """Aprueba un gate y registra fecha, persona y hashes en approvals.json."""
    card = _load_or_exit(project)
    if gate == 1:
        issues, _ = validate(card, project)
        if any(i.level == "error" for i in issues):
            typer.secho("No se puede aprobar el Gate 1: el card no es válido.", fg="red")
            _print_issues(issues)
            raise typer.Exit(EXIT_INVALID)
        route = route_for(card)
        if route != "native":
            typer.secho(
                f"No se puede aprobar el Gate 1: la ruta es '{route}' ({card.task.type} no "
                "tiene adapter en esta versión). Ver route.md.",
                fg="red",
            )
            raise typer.Exit(EXIT_INVALID)
    try:
        approval = gates.approve(project, card, gate, by=by, run_id=run_id, note=note)
    except gates.GateError as exc:
        typer.secho(str(exc), fg="red", err=True)
        raise typer.Exit(EXIT_INVALID) from None
    typer.secho(
        f"Gate {gate} ({gates.GATE_NAMES[gate]}) aprobado por {approval.approved_by}.",
        fg="green",
    )


# --------------------------------------------------------------------------- status


@app.command()
def status(project: ProjectDir = Path(".")) -> None:
    """Muestra el estado del card y de los gates."""
    card = _load_or_exit(project)
    issues, _ = validate(card, project)
    n_errors = sum(i.level == "error" for i in issues)
    typer.echo(f"Proyecto: {card.project} · tipo: {card.task.type} · ruta: {route_for(card)}")
    typer.echo(f"Card: {'válido' if n_errors == 0 else f'{n_errors} errores (dsf validate)'}")
    approvals = gates.load(project)
    next_gate = None
    for g in gates.GATE_SECTIONS:
        st = gates.status(card, approvals, g)
        label = {"approved": "aprobado", "pending": "pendiente", "reopened": "reabierto"}
        extra = f" (cambió: {', '.join(st.changed)})" if st.changed else ""
        typer.echo(f"Gate {g} · {gates.GATE_NAMES[g]}: {label[st.state]}{extra}")
        if st.state != "approved" and next_gate is None:
            next_gate = g
    typer.echo(
        f"Siguiente: aprobar el Gate {next_gate}." if next_gate else "Todos los gates aprobados."
    )


# --------------------------------------------------------------------------- etapas


def _not_implemented(stage: str, session: int) -> None:
    typer.secho(
        f"`dsf {stage}` todavía no está implementado (sesión {session} del plan, SPEC §15).",
        fg=typer.colors.YELLOW,
        err=True,
    )
    raise typer.Exit(EXIT_NOT_IMPLEMENTED)


@app.command()
def run(
    project: ProjectDir = Path("."),
    skip_gates: Annotated[bool, typer.Option("--skip-gates", help="Solo pruebas.")] = False,
) -> None:
    """Ejecuta las etapas pendientes hasta evaluate (CV); se detiene ante un gate."""
    _not_implemented("run", 6)


@app.command()
def audit(project: ProjectDir = Path(".")) -> None:
    """Auditoría de datos y controles bloqueantes de §10."""
    _not_implemented("audit", 3)


@app.command()
def eda(project: ProjectDir = Path(".")) -> None:
    """EDA, segmentación y banderas de fuga."""
    _not_implemented("eda", 3)


@app.command()
def features(project: ProjectDir = Path(".")) -> None:
    """Splits y reporte de features con controles de fuga."""
    _not_implemented("features", 3)


@app.command()
def baseline(project: ProjectDir = Path(".")) -> None:
    """Baselines y solución actual."""
    _not_implemented("baseline", 5)


@app.command()
def search(project: ProjectDir = Path(".")) -> None:
    """Búsqueda de modelos con Optuna."""
    _not_implemented("search", 4)


@app.command()
def ensemble(project: ProjectDir = Path(".")) -> None:
    """Ensembles y leaderboard."""
    _not_implemented("ensemble", 4)


@app.command()
def evaluate(
    project: ProjectDir = Path("."),
    final: Annotated[bool, typer.Option("--final", help="Evaluar en el holdout.")] = False,
) -> None:
    """Evaluación en CV, o en el holdout con --final."""
    _not_implemented("evaluate", 6)


@app.command()
def report(project: ProjectDir = Path(".")) -> None:
    """Model card y leaderboard."""
    _not_implemented("report", 6)


if __name__ == "__main__":  # pragma: no cover
    app()
