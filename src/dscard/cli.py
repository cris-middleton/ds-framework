"""CLI `dscard` (SPEC §2, §11 y §13).

- Todo comando acepta `--json` y entonces imprime un único objeto JSON compacto en stdout
  (§11.3): es la forma que usan las skills.
- Los comandos de etapa ejecutan las etapas previas que falten y se detienen ante un gate
  pendiente (código de salida 3).
- `approve` y `evaluate --final` exigen una persona en una terminal interactiva (§11.4).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer

from dscard import gates, schemas
from dscard.adapters.base import AdapterNotAvailable
from dscard.card import CARD_FILENAME, Card, CardError, Issue, load_card, validate
from dscard.errors import GatePending, StageBlocked
from dscard.interactive import HumanRequired, NotConfirmed, confirm_human
from dscard.pipeline import Context, evaluate_final, run_until, stage_status
from dscard.pipeline import report as report_stage
from dscard.project import init_project
from dscard.routes import route_for
from dscard.runtime import Project

app = typer.Typer(
    help="dscard: del problema de negocio a una decisión de modelo justificada.",
    no_args_is_help=True,
    add_completion=False,
)

ProjectDir = Annotated[
    Path, typer.Option("--project", "-p", help="Carpeta del proyecto.", file_okay=False)
]
JsonOut = Annotated[bool, typer.Option("--json", help="Salida JSON compacta (para agentes).")]
Force = Annotated[bool, typer.Option("--force", help="Rehacer esta etapa aunque esté al día.")]
SkipGates = Annotated[
    bool, typer.Option("--skip-gates", help="Solo pruebas: no exige gates (queda registrado).")
]

EXIT_INVALID = 1
EXIT_HUMAN = 2  # el paso lo debe ejecutar una persona
EXIT_GATE = 3


# --------------------------------------------------------------------------- salida


class Out:
    """Texto para personas o un único objeto JSON para agentes."""

    def __init__(self, json_mode: bool):
        self.json = json_mode

    def say(self, message: str, fg: str | None = None, err: bool = False) -> None:
        if not self.json:
            typer.secho(message, fg=fg, err=err)

    def issues(self, issues: list[Issue]) -> None:
        for issue in issues:
            self.say(f"  ✗ {issue}", fg="red" if issue.level == "error" else "yellow")

    def done(self, payload: dict[str, Any]) -> None:
        if self.json:
            typer.echo(json.dumps({"ok": True, **payload}, ensure_ascii=False, default=str))

    def fail(self, code: int, message: str, **extra: Any) -> NoReturn:
        if self.json:
            body = {"ok": False, "error": message, **extra}
            typer.echo(json.dumps(body, ensure_ascii=False, default=str))
        else:
            typer.secho(message, fg="red", err=True)
            for f in extra.get("findings", []):
                cols = f" ({', '.join(f['columns'])})" if f.get("columns") else ""
                typer.secho(f"  ✗ [{f['code']}] {f['message']}{cols}", fg="red", err=True)
            for i in extra.get("issues", []):
                typer.secho(f"  ✗ [{i['code']}] {i['path']}: {i['message']}", fg="red", err=True)
        raise typer.Exit(code)


def _issue_dicts(issues: list[Issue]) -> list[dict[str, str]]:
    return [
        {"code": i.code, "path": i.path, "message": i.message, "level": i.level} for i in issues
    ]


def _load(out: Out, project: Path) -> Card:
    try:
        return load_card(project / CARD_FILENAME)
    except CardError as exc:
        out.fail(EXIT_INVALID, "El card no pasa el esquema", issues=_issue_dicts(exc.issues))


@contextmanager
def _errors(out: Out) -> Iterator[None]:
    try:
        yield
    except GatePending as exc:
        out.fail(EXIT_GATE, f"Detenido: {exc}", gate=exc.gate)
    except StageBlocked as exc:
        out.fail(
            EXIT_INVALID,
            f"{exc.stage}: {exc}",
            stage=exc.stage,
            findings=[f.model_dump() for f in exc.findings],
        )
    except HumanRequired as exc:
        out.fail(EXIT_HUMAN, str(exc), human_required=True)
    except NotConfirmed as exc:
        out.fail(EXIT_INVALID, str(exc))
    except (AdapterNotAvailable, CardError) as exc:
        out.fail(EXIT_INVALID, str(exc))


# --------------------------------------------------------------------------- init


@app.command()
def init(
    name: Annotated[str, typer.Argument(help="Slug del proyecto, ej. reposicion-quincenal.")],
    path: Annotated[Path | None, typer.Option(help="Dónde crearlo (por defecto ./NAME).")] = None,
    no_input: Annotated[
        bool, typer.Option("--no-input", help="No preguntar; deja TODO en el card.")
    ] = False,
    json_out: JsonOut = False,
) -> None:
    """Crea la estructura del proyecto, el problem card, AGENTS.md y las skills."""
    out = Out(json_out)
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name):
        out.fail(EXIT_INVALID, "El nombre debe ser un slug: minúsculas, números y guiones.")
    answers = None if (no_input or json_out) else _ask_basics()
    target = path or Path(name)
    try:
        init_project(target, name, answers)
    except FileExistsError as exc:
        out.fail(EXIT_INVALID, str(exc))
    out.say(f"Proyecto creado en {target}", fg="green")
    out.say("Siguiente paso: completar el encuadre (/frame-problem) y correr `dscard validate`.")
    out.done({"path": str(target), "next": "/frame-problem y dscard validate"})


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
def validate_cmd(project: ProjectDir = Path("."), json_out: JsonOut = False) -> None:
    """Valida el problem card contra el esquema y las reglas de §7."""
    out = Out(json_out)
    card = _load(out, project)
    try:
        issues, data_checked = validate(card, project)
    except CardError as exc:
        issues, data_checked = exc.issues, True
    errors = [i for i in issues if i.level == "error"]
    if not data_checked:
        out.say(
            f"  ! No se encontró {card.data.path}: se omitieron las reglas que miran los datos.",
            fg="yellow",
        )
    if errors:
        out.say(f"Card inválido ({len(errors)} errores):", fg="red")
        out.issues(issues)
        out.fail(
            EXIT_INVALID,
            f"Card inválido ({len(errors)} errores)",
            issues=_issue_dicts(issues),
            data_checked=data_checked,
        )
    out.issues(issues)
    out.say(f"Card válido · ruta: {route_for(card)}", fg="green")
    out.done(
        {
            "valid": True,
            "route": route_for(card),
            "data_checked": data_checked,
            "issues": _issue_dicts(issues),
        }
    )


# --------------------------------------------------------------------------- approve


@app.command()
def approve(
    gate: Annotated[int, typer.Argument(help="1 (encuadre), 2 (datos) o 3 (decisión).")],
    project: ProjectDir = Path("."),
    by: Annotated[str | None, typer.Option(help="Quién aprueba (default: git user).")] = None,
    run_id: Annotated[str | None, typer.Option(help="run_id final (Gate 3).")] = None,
    note: Annotated[str | None, typer.Option(help="Comentario opcional.")] = None,
    json_out: JsonOut = False,
) -> None:
    """Aprueba un gate (solo una persona, en su terminal) y lo registra en approvals.json."""
    out = Out(json_out)
    card = _load(out, project)
    if gate == 1:
        issues, _ = validate(card, project)
        if any(i.level == "error" for i in issues):
            out.issues(issues)
            out.fail(
                EXIT_INVALID,
                "No se puede aprobar el Gate 1: el card no es válido.",
                issues=_issue_dicts(issues),
            )
        route = route_for(card)
        if route != "native":
            out.fail(
                EXIT_INVALID,
                f"No se puede aprobar el Gate 1: la ruta es '{route}' ({card.task.type} no "
                "tiene adapter en esta versión). Ver route.md.",
            )
    if gate == 3 and run_id is None:
        last = Project(project, card).compatible_run()
        if last is None or not last.done("evaluate_final"):
            out.fail(EXIT_INVALID, "El Gate 3 necesita un run con `dscard evaluate --final`.")
        run_id = last.id
    with _errors(out):
        name = gates.GATE_NAMES.get(gate, str(gate))
        mode = confirm_human(card.project, f"Aprobar el Gate {gate} ({name})")
    try:
        approval = gates.approve(project, card, gate, by=by, run_id=run_id, note=note, mode=mode)
    except gates.GateError as exc:
        out.fail(EXIT_INVALID, str(exc))
    suffix = " [modo de prueba]" if mode == "test_mode" else ""
    out.say(
        f"Gate {gate} ({gates.GATE_NAMES[gate]}) aprobado por {approval.approved_by}.{suffix}",
        fg="green",
    )
    out.done({"gate": gate, "approved_by": approval.approved_by, "mode": mode, "run_id": run_id})


# --------------------------------------------------------------------------- status y profile


@app.command()
def status(project: ProjectDir = Path("."), json_out: JsonOut = False) -> None:
    """Estado del card, de los gates y de las etapas."""
    out = Out(json_out)
    card = _load(out, project)
    issues, _ = validate(card, project)
    n_errors = sum(i.level == "error" for i in issues)
    approvals = gates.load(project)
    states, changed, next_gate = {}, {}, None
    for g in gates.GATE_SECTIONS:
        st = gates.status(card, approvals, g)
        states[g], changed[g] = st.state, list(st.changed)
        if st.state != "approved" and next_gate is None:
            next_gate = g
    stages: dict[str, str] = {}
    run_id = None
    if Project(project, card).data_path.exists():
        stages = stage_status(Project(project, card))
        run_id = stages.pop("run_id")
    next_step = f"aprobar el Gate {next_gate}" if next_gate else "todos los gates aprobados"

    out.say(f"Proyecto: {card.project} · tipo: {card.task.type} · ruta: {route_for(card)}")
    out.say(f"Card: {'válido' if n_errors == 0 else f'{n_errors} errores (dscard validate)'}")
    for g, state in states.items():
        extra = f" (cambió: {', '.join(changed[g])})" if changed[g] else ""
        out.say(f"Gate {g} · {gates.GATE_NAMES[g]}: {gates.STATE_LABELS[state]}{extra}")
    if stages:
        out.say(f"Run: {run_id}")
        out.say("Etapas: " + " · ".join(f"{k} {v}" for k, v in stages.items()))
    out.say(f"Siguiente: {next_step}.")
    out.done(
        {
            "project": card.project,
            "type": card.task.type,
            "route": route_for(card),
            "card_errors": n_errors,
            "gates": {str(g): s for g, s in states.items()},
            "gates_changed": {str(g): c for g, c in changed.items() if c},
            "run_id": run_id,
            "stages": stages,
            "next": next_step,
        }
    )


@app.command()
def profile(
    project: ProjectDir = Path("."),
    sample: Annotated[
        bool, typer.Option("--sample", help="Incluir hasta 20 filas si dscard.toml lo permite.")
    ] = False,
    json_out: JsonOut = False,
) -> None:
    """Esquema, tipos, nulos, cardinalidad y rangos de los datos, sin datos crudos (§11.5)."""
    from dscard.profile import build_profile

    out = Out(json_out)
    card = _load(out, project)
    with _errors(out):
        prof = build_profile(Project(project, card), sample=sample)
    if out.json:
        typer.echo(json.dumps({"ok": True, **prof.model_dump()}, ensure_ascii=False, default=str))
        return
    out.say(f"{prof.path}: {prof.n_rows} filas · {prof.n_columns} columnas")
    if prof.n_series:
        out.say(f"{prof.n_series} series · {prof.period_start} a {prof.period_end}")
    for c in prof.columns:
        rng = f" · {c.min} a {c.max}" if c.min is not None else ""
        tag = " [sensible]" if c.sensitive else ""
        out.say(f"  {c.name}: {c.dtype} · nulos {c.null_frac:.1%} · {c.n_unique} únicos{rng}{tag}")
    for n in prof.notes:
        out.say(f"  ! {n}", fg="yellow")


# --------------------------------------------------------------------------- etapas


def _context(out: Out, project: Path, skip_gates: bool = False) -> Context:
    proj = Project(project, _load(out, project))
    log = (lambda _: None) if out.json else typer.echo
    return Context(proj, skip_gates=skip_gates, log=log)


def _stage(project: Path, stage: str, force: bool, skip_gates: bool, json_out: bool) -> None:
    out = Out(json_out)
    ctx = _context(out, project, skip_gates)
    with _errors(out):
        run_until(ctx, stage, force=force)
    for note in ctx.notes:
        out.say(f"  ! {note}", fg="yellow")
    run_id = ctx._run.id if ctx._run is not None else None
    if run_id:
        out.say(f"run_id: {run_id}")
    out.done({"stage": stage, "run_id": run_id, "notes": ctx.notes})


def _eval_summary(ev: schemas.EvalReport) -> dict[str, Any]:
    return {
        "best": ev.best,
        "primary": ev.primary,
        "cv": ev.cv,
        "accepted": ev.accepted,
        "reasons": ev.reasons,
        "holdout": ev.holdout,
        "holdout_evaluations": ev.holdout_evaluations,
    }


@app.command()
def run(project: ProjectDir = Path("."), skip_gates: SkipGates = False, json_out: JsonOut = False):
    """Ejecuta las etapas pendientes hasta evaluate (CV); se detiene ante un gate."""
    from dscard.evaluate import EVAL_FILE

    out = Out(json_out)
    ctx = _context(out, project, skip_gates)
    with _errors(out):
        run_until(ctx, "evaluate")
    for note in ctx.notes:
        out.say(f"  ! {note}", fg="yellow")
    ev = schemas.read(ctx.run.path(EVAL_FILE), schemas.EvalReport)
    value = ev.cv[ev.primary]
    out.say(f"run_id: {ctx.run.id} · mejor: {ev.best} · {ev.primary} CV = {value:.4g}")
    for r in ev.reasons:
        out.say(f"  - {r}")
    if ev.accepted:
        out.say("Cumple acceptance en CV. Siguiente: `dscard evaluate --final`.", fg="green")
        next_step = "una persona corre `dscard evaluate --final`"
    else:
        out.say("No cumple acceptance: iterar (/next-iteration) y `dscard run`.", fg="yellow")
        next_step = "/next-iteration"
    out.done({"run_id": ctx.run.id, **_eval_summary(ev), "notes": ctx.notes, "next": next_step})


@app.command()
def audit(
    project: ProjectDir = Path("."),
    force: Force = False,
    skip_gates: SkipGates = False,
    json_out: JsonOut = False,
):
    """Auditoría de datos y controles bloqueantes de §10."""
    _stage(project, "audit", force, skip_gates, json_out)


@app.command()
def eda(
    project: ProjectDir = Path("."),
    force: Force = False,
    skip_gates: SkipGates = False,
    json_out: JsonOut = False,
):
    """EDA, segmentación y banderas de fuga."""
    _stage(project, "eda", force, skip_gates, json_out)


@app.command()
def features(
    project: ProjectDir = Path("."),
    force: Force = False,
    skip_gates: SkipGates = False,
    json_out: JsonOut = False,
):
    """Splits y reporte de features con controles de fuga."""
    _stage(project, "features", force, skip_gates, json_out)


@app.command()
def baseline(
    project: ProjectDir = Path("."),
    force: Force = False,
    skip_gates: SkipGates = False,
    json_out: JsonOut = False,
):
    """Baselines y solución actual."""
    _stage(project, "baseline", force, skip_gates, json_out)


@app.command()
def search(
    project: ProjectDir = Path("."),
    force: Force = False,
    skip_gates: SkipGates = False,
    json_out: JsonOut = False,
):
    """Búsqueda de modelos con Optuna (estudio persistido: se reanuda si se corta)."""
    _stage(project, "search", force, skip_gates, json_out)


@app.command()
def ensemble(
    project: ProjectDir = Path("."),
    force: Force = False,
    skip_gates: SkipGates = False,
    json_out: JsonOut = False,
):
    """Ensembles y leaderboard."""
    _stage(project, "ensemble", force, skip_gates, json_out)


@app.command()
def evaluate(
    project: ProjectDir = Path("."),
    final: Annotated[bool, typer.Option("--final", help="Evaluar en el holdout.")] = False,
    force: Annotated[
        bool, typer.Option("--force", help="--final sin cumplir acceptance (queda registrado).")
    ] = False,
    skip_gates: SkipGates = False,
    json_out: JsonOut = False,
) -> None:
    """Evaluación en CV, o en el holdout con --final (una persona, en su terminal)."""
    if not final:
        _stage(project, "evaluate", force, skip_gates, json_out)
        return
    out = Out(json_out)
    ctx = _context(out, project, skip_gates)
    n = len(ctx.project.holdout_log().events)
    with _errors(out):
        mode = confirm_human(
            ctx.project.card.project,
            f"Evaluar el holdout (evaluaciones previas en el proyecto: {n})",
        )
        ev = evaluate_final(ctx, force=force, mode=mode)
    out.say(f"run_id: {ctx.run.id} · {ev.best}")
    for name, ms in (ev.holdout or {}).items():
        out.say(f"  {name}: {ev.primary} = {ms.get(ev.primary, float('nan')):.4g}")
    if ev.final_model_uri:
        out.say(f"Modelo final: {ev.final_model_uri}")
    out.say("Siguiente: `dscard report` y /decision-memo.")
    out.done(
        {
            "run_id": ctx.run.id,
            **_eval_summary(ev),
            "final_model_uri": ev.final_model_uri,
            "mode": mode,
        }
    )


@app.command()
def report(project: ProjectDir = Path("."), json_out: JsonOut = False) -> None:
    """Model card y borrador de decision.md."""
    out = Out(json_out)
    ctx = _context(out, project)
    with _errors(out):
        written = report_stage(ctx)
    for path in written:
        out.say(f"Escrito: {path}")
    out.done({"written": written})


# --------------------------------------------------------------------------- catálogo (§11.9)


@app.command()
def tools(
    category: Annotated[
        str | None,
        typer.Argument(help="Id del desafío (p. ej. web-scraping). Sin él, lista los desafíos."),
    ] = None,
    search: Annotated[
        str | None, typer.Option("--search", "-s", help="Buscar por tema, p. ej. 'pdf'.")
    ] = None,
    json_out: JsonOut = False,
) -> None:
    """Mejores herramientas por desafío: catálogo curado con licencia y fecha (§11.9)."""
    from dscard import toolbox

    out = Out(json_out)
    tb = toolbox.load()
    stale = toolbox.is_stale(tb)
    meta = {"reviewed": tb.reviewed.isoformat(), "stale": stale}
    if stale:
        out.say(
            f"Ojo: el catálogo se revisó el {tb.reviewed} (hace más de "
            f"{toolbox.STALE_AFTER_DAYS} días). Verifica antes de decidir.",
            fg="yellow",
        )
    if category is None and search is None:
        rows = toolbox.summary(tb)
        for r in rows:
            out.say(f"{r['id']:<24} {r['title']} · {r['pick']}")
        out.say("Detalle: `dscard tools <id>` o `dscard tools --search <tema>`.")
        out.done({**meta, "categories": rows})
        return
    try:
        cats = [toolbox.get(tb, category)] if category else []
    except toolbox.UnknownCategory as exc:
        out.fail(EXIT_INVALID, str(exc), options=exc.options)
    if search:
        scope = tb.model_copy(update={"categories": cats}) if cats else tb
        cats = toolbox.search(scope, search)
    if not cats:
        out.fail(EXIT_INVALID, f"Nada calza con {search!r}.", options=[c.id for c in tb.categories])
    for c in cats:
        out.say(f"\n{c.title} [{c.id}]", fg="cyan")
        out.say(f"  {c.problem}")
        for t in c.tools:
            mark = {"pick": "★", "alternative": "·", "watch": "?", "avoid": "✗"}[t.status]
            warn = toolbox.LICENSE_WARNINGS.get(t.license_class)
            out.say(f"  {mark} {t.name} ({t.license}) {t.url}")
            out.say(f"      {t.use_when}")
            for extra in (warn, t.avoid_when):
                if extra:
                    out.say(f"      ojo: {extra}", fg="yellow")
    out.done({**meta, "categories": [c.model_dump(mode="json", exclude_none=True) for c in cats]})


if __name__ == "__main__":  # pragma: no cover
    app()
