# AGENTS.md — proyecto dsf

Este proyecto sigue el flujo de `dsf` (framework de data science). El card
(`problem_card.yaml`) es el contrato: todo cambio de enfoque pasa por él y por la CLI `dsf`.
Este archivo es la fuente de verdad para cualquier agente (Claude Code lo carga vía `CLAUDE.md`;
GitHub Copilot lo lee directo). Las skills están en `.claude/skills/`.

## Flujo

| Etapa | Comando (lo corre el agente) | Paso humano (lo corre la persona) | Skill |
| --- | --- | --- | --- |
| Encuadre | `dsf profile --json`, `dsf validate --json` | `dsf approve 1` | `/frame-problem` |
| Datos | `dsf run --json` (audit + eda; se detiene en el Gate 2), `dsf eda --json` | `dsf approve 2` | `/review-eda` |
| Modelado | `dsf run --json` (features → baselines → búsqueda → ensemble → evaluación en CV) | | `/next-iteration` |
| Cierre | `dsf report --json` | `dsf evaluate --final`, `dsf approve 3` | `/decision-memo` |

`dsf status --json` dice en qué etapa está el proyecto, qué gate falta y cuál es el siguiente paso.

## Reglas

- Nunca editar `problem_card.yaml` sin mostrar el diff y pedir confirmación.
- No ajustar modelos fuera de `dsf`. Los notebooks son solo para exploración.
- Toda afirmación sobre desempeño cita el `run_id` y la métrica de donde sale.
- Antes de proponer una feature, verificar que estará disponible al predecir
  (`known_in_future` o con rezago suficiente).
- Nunca intentar ejecutar `dsf approve` ni `dsf evaluate --final`: preparar el paso y pedir a
  la persona que lo corra en su terminal (`dsf` lo exige y falla si lo corre un agente).
  Nunca proponer cambios basados en resultados del holdout.
- No abrir archivos de `data/`, `mlruns/` ni modelos. Usar `dsf <comando> --json` y los
  artefactos de `artifacts/` y `runs/`.
- Registrar cada hipótesis en `iterations.md` antes y después de correrla.
- Si un cambio toca una sección cubierta por un gate aprobado, decirlo: reabre ese gate.
  Gate 1 cubre `business`, `task`, `validation`, `metrics`, `acceptance`; Gate 2 cubre `data`.
  `features`, `search` y `constraints` se cambian libremente al iterar.

## Dónde están las cosas

- `dsf.toml`: privacidad de la capa IA (`ai.allow_row_sample`, `ai.sensitive_cols`).
- `artifacts/data/`: `audit.json`, `eda_summary.json`, `leakage_flags.json`, `eda.html`, `schema.py`.
- `runs/<run_id>/`: `manifest.json`, `splits.json`, `features_report.json`, `baselines.json`,
  `search.json`, `ensemble.json`, `leaderboard.csv`, `eval.json`, `error_slices.csv`,
  `challenger.json`, `model_card.md`.
