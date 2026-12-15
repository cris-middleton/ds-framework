"""`dscard report`: model card y borrador de decisión (§12)."""

from __future__ import annotations

from importlib.resources import files

import pandas as pd
from jinja2 import Environment

from dscard import gates, schemas
from dscard.ensemble import CHALLENGER_FILE, LEADERBOARD_FILE
from dscard.errors import StageBlocked
from dscard.evaluate import EVAL_FILE, SLICES_FILE, SLICES_HOLDOUT_FILE
from dscard.features import SPLITS_FILE
from dscard.routes import route_for
from dscard.runtime import Project, Run

MODEL_CARD = "model_card.md"
DECISION = "decision.md"
DECISION_PLACEHOLDER = "_Pendiente"


def _env() -> Environment:
    env = Environment(trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True)
    env.filters["fmt"] = lambda v: "" if v is None or pd.isna(v) else f"{v:.4g}"
    env.filters["pct"] = lambda v: "" if v is None or pd.isna(v) else f"{100 * v:.1f} %"
    return env


def _template(name: str):  # type: ignore[no-untyped-def]
    return _env().from_string((files("dscard") / "templates" / name).read_text(encoding="utf-8"))


def _slices(path, limit: int = 8) -> dict[str, list[dict]]:  # type: ignore[no-untyped-def]
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    out = {}
    for name, g in df.groupby("slice", sort=False):
        g = g.sort_values("actual", ascending=False) if name == "series" else g
        out[str(name)] = g.head(limit).to_dict("records")
    return out


def context(project: Project, run: Run) -> dict[str, object]:
    if not run.path(EVAL_FILE).exists():
        raise StageBlocked("report", "falta eval.json: correr dscard evaluate")
    card = project.card
    ev = schemas.read(run.path(EVAL_FILE), schemas.EvalReport)
    board = pd.read_csv(run.path(LEADERBOARD_FILE))
    challenger = (
        schemas.read(run.path(CHALLENGER_FILE), schemas.ChallengerReport)
        if run.path(CHALLENGER_FILE).exists()
        else None
    )
    splits = schemas.read(run.path(SPLITS_FILE), schemas.SplitsFile)
    audit = schemas.read(project.data_artifacts / "audit.json", schemas.AuditReport)
    eda = schemas.read(project.data_artifacts / "eda_summary.json", schemas.EdaSummary)
    flags = schemas.read(project.data_artifacts / "leakage_flags.json", schemas.LeakageFlags)
    approvals = gates.load(project.dir).approvals
    manifest = run.manifest
    test_mode = manifest.test_mode or any(a.mode == "test_mode" for a in approvals)
    metric_cols = [c for c in board.columns if c in {ev.primary, *(card.metrics.secondary or [])}]
    return {
        "card": card,
        "route": route_for(card),
        "ev": ev,
        "board": board.to_dict("records"),
        "metric_cols": metric_cols,
        "challenger": challenger,
        "splits": splits,
        "audit": audit,
        "eda": eda,
        "flags": flags.flags,
        "manifest": manifest,
        "approvals": approvals,
        "test_mode": test_mode,
        "slices": _slices(run.path(SLICES_HOLDOUT_FILE)) or _slices(run.path(SLICES_FILE)),
        "slices_source": "holdout" if run.path(SLICES_HOLDOUT_FILE).exists() else "CV",
        "holdout_log": project.holdout_log(),
    }


def run_report(project: Project, run: Run) -> list[str]:
    ctx = context(project, run)
    written = []
    run.path(MODEL_CARD).write_text(_template("model_card.md.j2").render(**ctx), encoding="utf-8")
    written.append(str(run.path(MODEL_CARD)))
    decision = project.dir / DECISION
    current = decision.read_text(encoding="utf-8") if decision.exists() else ""
    if not current.strip() or DECISION_PLACEHOLDER in current:
        decision.write_text(_template("decision.md.j2").render(**ctx), encoding="utf-8")
        written.append(str(decision))
    return written
