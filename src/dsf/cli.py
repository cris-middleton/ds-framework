"""CLI `dsf` (SPEC §2 y §13).

Los comandos de etapa ejecutan las etapas previas que falten y se detienen ante un gate
pendiente (código de salida 3).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer

from dsf import gates
from dsf.adapters.base import AdapterNotAvailable
from dsf.card import CARD_FILENAME, Card, CardError, Issue, load_card, validate
from dsf.errors import GatePending, StageBlocked
from dsf.pipeline import Context, evaluate_final, run_until, stage_status
from dsf.pipeline import report as report_stage
from dsf.project import init_project
from dsf.routes import route_for
from dsf.runtime import Project

app = typer.Typer(
    help="dsf: del problema de negocio a una decisión de modelo justificada.",
    no_args_is_help=True,
    add_completion=False,
)

ProjectDir = Annotated[
    Path, typer.Option("--project", "-p", help="Carpeta del proyecto.", file_okay=False)
]

EXIT_INVALID = 1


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
    if gate == 3 and run_id is None:
        last = Project(project, card).compatible_run()
        if last is None or not last.done("evaluate_final"):
            typer.secho(
                "El Gate 3 necesita un run con `dsf evaluate --final` (o --run-id).", fg="red"
            )
            raise typer.Exit(EXIT_INVALID)
        run_id = last.id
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
        label = gates.STATE_LABELS
        extra = f" (cambió: {', '.join(st.changed)})" if st.changed else ""
        typer.echo(f"Gate {g} · {gates.GATE_NAMES[g]}: {label[st.state]}{extra}")
        if st.state != "approved" and next_gate is None:
            next_gate = g
    if Project(project, card).data_path.exists():
        st = stage_status(Project(project, card))
        typer.echo(f"Run: {st.pop('run_id')}")
        typer.echo("Etapas: " + " · ".join(f"{k} {v}" for k, v in st.items()))
    typer.echo(
        f"Siguiente: aprobar el Gate {next_gate}." if next_gate else "Todos los gates aprobados."
    )


# --------------------------------------------------------------------------- etapas

EXIT_GATE = 3


@contextmanager
def _stage_errors() -> Iterator[None]:
    try:
        yield
    except GatePending as exc:
        typer.secho(f"Detenido: {exc}", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(EXIT_GATE) from None
    except StageBlocked as exc:
        typer.secho(f"{exc.stage}: {exc}", fg="red", err=True)
        for f in exc.findings:
            cols = f" ({', '.join(f.columns)})" if f.columns else ""
            typer.secho(f"  ✗ [{f.code}] {f.message}{cols}", fg="red", err=True)
        raise typer.Exit(EXIT_INVALID) from None
    except (AdapterNotAvailable, CardError) as exc:
        typer.secho(str(exc), fg="red", err=True)
        raise typer.Exit(EXIT_INVALID) from None


def _context(project: Path, skip_gates: bool = False) -> Context:
    proj = Project(project, _load_or_exit(project))
    return Context(proj, skip_gates=skip_gates, log=typer.echo)


def _stage(project: Path, stage: str, force: bool, skip_gates: bool) -> None:
    ctx = _context(project, skip_gates)
    with _stage_errors():
        run_until(ctx, stage, force=force)
    for note in ctx.notes:
        typer.secho(f"  ! {note}", fg=typer.colors.YELLOW)
    if ctx._run is not None:
        typer.echo(f"run_id: {ctx._run.id}")


Force = Annotated[bool, typer.Option("--force", help="Rehacer esta etapa aunque esté al día.")]
SkipGates = Annotated[
    bool, typer.Option("--skip-gates", help="Solo pruebas: no exige gates (queda registrado).")
]


@app.command()
def run(project: ProjectDir = Path("."), skip_gates: SkipGates = False) -> None:
    """Ejecuta las etapas pendientes hasta evaluate (CV); se detiene ante un gate."""
    ctx = _context(project, skip_gates)
    with _stage_errors():
        run_until(ctx, "evaluate")
    for note in ctx.notes:
        typer.secho(f"  ! {note}", fg=typer.colors.YELLOW)
    from dsf import schemas
    from dsf.evaluate import EVAL_FILE

    ev = schemas.read(ctx.run.path(EVAL_FILE), schemas.EvalReport)
    typer.echo(
        f"run_id: {ctx.run.id} · mejor: {ev.best} · {ev.primary} CV = {ev.cv[ev.primary]:.4g}"
    )
    for r in ev.reasons:
        typer.echo(f"  - {r}")
    if ev.accepted:
        typer.secho("Cumple acceptance en CV. Siguiente: `dsf evaluate --final`.", fg="green")
    else:
        typer.secho(
            "No cumple acceptance: iterar (/next-iteration) y volver a `dsf run`.", fg="yellow"
        )


@app.command()
def audit(project: ProjectDir = Path("."), force: Force = False, skip_gates: SkipGates = False):
    """Auditoría de datos y controles bloqueantes de §10."""
    _stage(project, "audit", force, skip_gates)


@app.command()
def eda(project: ProjectDir = Path("."), force: Force = False, skip_gates: SkipGates = False):
    """EDA, segmentación y banderas de fuga."""
    _stage(project, "eda", force, skip_gates)


@app.command()
def features(project: ProjectDir = Path("."), force: Force = False, skip_gates: SkipGates = False):
    """Splits y reporte de features con controles de fuga."""
    _stage(project, "features", force, skip_gates)


@app.command()
def baseline(project: ProjectDir = Path("."), force: Force = False, skip_gates: SkipGates = False):
    """Baselines y solución actual."""
    _stage(project, "baseline", force, skip_gates)


@app.command()
def search(project: ProjectDir = Path("."), force: Force = False, skip_gates: SkipGates = False):
    """Búsqueda de modelos con Optuna (estudio persistido: se reanuda si se corta)."""
    _stage(project, "search", force, skip_gates)


@app.command()
def ensemble(project: ProjectDir = Path("."), force: Force = False, skip_gates: SkipGates = False):
    """Ensembles y leaderboard."""
    _stage(project, "ensemble", force, skip_gates)


@app.command()
def evaluate(
    project: ProjectDir = Path("."),
    final: Annotated[bool, typer.Option("--final", help="Evaluar en el holdout.")] = False,
    yes: Annotated[bool, typer.Option("--yes", help="No pedir confirmación (--final).")] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="--final aunque no cumpla acceptance (queda registrado)."),
    ] = False,
    skip_gates: SkipGates = False,
) -> None:
    """Evaluación en CV, o en el holdout con --final (una sola vez, queda registrada)."""
    if not final:
        _stage(project, "evaluate", force, skip_gates)
        return
    ctx = _context(project, skip_gates)
    n = len(ctx.project.holdout_log().events)
    if not yes:
        typer.confirm(
            f"El holdout se evaluó {n} veces en este proyecto. ¿Evaluarlo ahora?", abort=True
        )
    with _stage_errors():
        ev = evaluate_final(ctx, force=force)
    typer.echo(f"run_id: {ctx.run.id} · {ev.best}")
    for name, ms in (ev.holdout or {}).items():
        typer.echo(f"  {name}: {ev.primary} = {ms.get(ev.primary, float('nan')):.4g}")
    if ev.final_model_uri:
        typer.echo(f"Modelo final: {ev.final_model_uri}")
    typer.echo("Siguiente: `dsf report` y /decision-memo.")


@app.command()
def report(project: ProjectDir = Path(".")) -> None:
    """Model card y borrador de decision.md."""
    ctx = _context(project)
    with _stage_errors():
        written = report_stage(ctx)
    for path in written:
        typer.echo(f"Escrito: {path}")


if __name__ == "__main__":  # pragma: no cover
    app()
