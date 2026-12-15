"""Orquestación de etapas: `dscard run` y los comandos de etapa (SPEC §2 y §6).

Cada comando de etapa ejecuta las etapas previas que falten (como `make`) y se detiene
ante un gate pendiente. Las etapas de datos se rehacen si cambian los datos o la sección
`data` del card; las de modelado viven en la carpeta de run del card actual.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from dscard import gates
from dscard.adapters.base import SplitPlan, TaskAdapter, get_adapter
from dscard.audit import run_audit
from dscard.eda import run_eda
from dscard.ensemble import run_ensemble
from dscard.errors import GatePending
from dscard.evaluate import run_evaluate_cv, run_evaluate_final
from dscard.features import run_features
from dscard.report import run_report
from dscard.runtime import Project, Run
from dscard.search import run_baselines, run_search
from dscard.tracking import Tracker

DATA_STAGES = ("audit", "eda")
RUN_STAGES = ("features", "baseline", "search", "ensemble", "evaluate")
STAGES = (*DATA_STAGES, *RUN_STAGES)
GATE_BEFORE = {"audit": 1, "features": 2}

Log = Callable[[str], None]


@dataclass
class Context:
    project: Project
    skip_gates: bool = False
    log: Log = print
    track: bool = True
    _run: Run | None = None
    _adapter: TaskAdapter | None = None
    _plan: SplitPlan | None = None
    _tracker: Tracker | None = None
    _df: Any = None
    notes: list[str] = field(default_factory=list)

    @property
    def run(self) -> Run:
        if self._run is None:
            self._run = self.project.run_for_stage(skip_gates=self.skip_gates)
        return self._run

    @property
    def df(self) -> Any:
        if self._df is None:
            self._df = self.project.load_data()
        return self._df

    @property
    def adapter(self) -> TaskAdapter:
        if self._adapter is None:
            self._adapter = get_adapter(self.project.card)
            self._adapter.prepare(self.df)
        return self._adapter

    @property
    def plan(self) -> SplitPlan:
        if self._plan is None:
            self._plan = self.adapter.make_splits(self.df, self.project.card)
        return self._plan

    @property
    def tracker(self) -> Tracker:
        if self._tracker is None:
            self._tracker = Tracker(self.project, self.run, enabled=self.track)
        return self._tracker


def check_gate(ctx: Context, gate: int) -> None:
    project = ctx.project
    st = gates.status(project.card, gates.load(project.dir), gate)
    if st.state == "approved":
        return
    if ctx.skip_gates:
        ctx.notes.append(f"Gate {gate} {gates.STATE_LABELS[st.state]}: omitido con --skip-gates")
        return
    extra = f" (cambió: {', '.join(st.changed)})" if st.changed else ""
    raise GatePending(
        gate,
        f"Gate {gate} ({gates.GATE_NAMES[gate]}) {gates.STATE_LABELS[st.state]}{extra}: "
        f"revisar y aprobar con `dscard approve {gate}`",
    )


def _do(ctx: Context, stage: str) -> None:
    if stage == "audit":
        run_audit(ctx.project)
        return
    if stage == "eda":
        run_eda(ctx.project)
        return
    run, adapter, plan, tracker = ctx.run, ctx.adapter, ctx.plan, ctx.tracker
    with run.stage(stage):
        if stage == "features":
            run_features(ctx.project, run, adapter, ctx.df)
        elif stage == "baseline":
            run_baselines(ctx.project, run, adapter, plan, tracker)
        elif stage == "search":
            run_search(ctx.project, run, adapter, plan, tracker)
        elif stage == "ensemble":
            run_ensemble(ctx.project, run, adapter, tracker)
        elif stage == "evaluate":
            run_evaluate_cv(ctx.project, run, adapter, plan, tracker)


def run_until(ctx: Context, target: str, force: bool = False) -> Run | None:
    """Ejecuta las etapas hasta `target` inclusive, saltando las que ya están hechas."""
    for stage in STAGES[: STAGES.index(target) + 1]:
        if stage in GATE_BEFORE:
            check_gate(ctx, GATE_BEFORE[stage])
        if stage in RUN_STAGES:
            if ctx.skip_gates and not ctx.run.manifest.skip_gates:
                ctx.run.update_manifest(skip_gates=True)
            if ctx.run.done(stage) and not (force and stage == target):
                ctx.log(f"· {stage}: al día ({ctx.run.id})")
                continue
        ctx.log(f"→ {stage}")
        _do(ctx, stage)
    return ctx._run


def evaluate_final(ctx: Context, force: bool = False, mode: str = "terminal") -> Any:
    run_until(ctx, "evaluate")
    run = ctx.run
    with run.stage("evaluate_final"):
        return run_evaluate_final(ctx.project, run, ctx.adapter, ctx.plan, ctx.tracker, force, mode)


def report(ctx: Context) -> list[str]:
    run = ctx.project.compatible_run()
    if run is None:
        run = ctx.run
    with run.stage("report"):
        return run_report(ctx.project, run)


def stage_status(project: Project) -> dict[str, str]:
    """Estado de cada etapa para `dscard status`."""
    from dscard.audit import is_fresh

    out = {}
    out["audit"] = "al día" if is_fresh(project, "audit.json") else "pendiente"
    out["eda"] = "al día" if is_fresh(project, "eda_summary.json") else "pendiente"
    run = project.compatible_run() if project.data_path.exists() else None
    for stage in (*RUN_STAGES, "evaluate_final", "report"):
        out[stage] = "hecho" if run and run.done(stage) else "pendiente"
    out["run_id"] = run.id if run else "-"
    return out
