# AGENTS.md — proyecto dscard

Este proyecto sigue el flujo de `dscard` (framework de data science). El card
(`problem_card.yaml`) es el contrato: todo cambio de enfoque pasa por él y por la CLI `dscard`.
Este archivo es la fuente de verdad para cualquier agente (Claude Code lo carga vía `CLAUDE.md`;
GitHub Copilot lo lee directo). Las skills están en `.claude/skills/`.

## Flujo

| Etapa | Comando (lo corre el agente) | Paso humano (lo corre la persona) | Skill |
| --- | --- | --- | --- |
| Encuadre | `dscard profile --json`, `dscard validate --json` | `dscard approve 1` | `/frame-problem` |
| Datos | `dscard run --json` (audit + eda; se detiene en el Gate 2), `dscard eda --json` | `dscard approve 2` | `/review-eda` |
| Modelado | `dscard run --json` (features → baselines → búsqueda → ensemble → evaluación en CV) | | `/next-iteration` |
| Cierre | `dscard report --json` | `dscard evaluate --final`, `dscard approve 3` | `/decision-memo` |

`dscard status --json` dice en qué etapa está el proyecto, qué gate falta y cuál es el siguiente paso.

## Reglas

- Nunca editar `problem_card.yaml` sin mostrar el diff y pedir confirmación.
- No ajustar modelos fuera de `dscard`. Los notebooks son solo para exploración.
- Toda afirmación sobre desempeño cita el `run_id` y la métrica de donde sale.
- Antes de proponer una feature, verificar que estará disponible al predecir
  (`known_in_future` o con rezago suficiente).
- Nunca intentar ejecutar `dscard approve` ni `dscard evaluate --final`: preparar el paso y pedir a
  la persona que lo corra en su terminal (`dscard` lo exige y falla si lo corre un agente).
  Nunca proponer cambios basados en resultados del holdout.
- No abrir archivos de `data/`, `mlruns/` ni modelos. Usar `dscard <comando> --json` y los
  artefactos de `artifacts/` y `runs/`.
- Registrar cada hipótesis en `iterations.md` antes y después de correrla.
- Antes de recomendar una herramienta externa (scraping, LLM local, lectura de PDFs,
  serving, monitoreo…), consultar `dscard tools --search <tema> --json` y preferir la
  marcada `pick`. Si su `license_class` no es `open`, advertirlo; si el catálogo dice
  `stale: true`, verificar con una búsqueda antes de decidir.
- Si un cambio toca una sección cubierta por un gate aprobado, decirlo: reabre ese gate.
  Gate 1 cubre `business`, `task`, `validation`, `metrics`, `acceptance`; Gate 2 cubre `data`.
  `features`, `search` y `constraints` se cambian libremente al iterar.

## Dónde están las cosas

- `dscard.toml`: privacidad de la capa IA (`ai.allow_row_sample`, `ai.sensitive_cols`).
- `artifacts/data/`: `audit.json`, `eda_summary.json`, `leakage_flags.json`, `eda.html`, `schema.py`.
- `runs/<run_id>/`: `manifest.json`, `splits.json`, `features_report.json`, `baselines.json`,
  `search.json`, `ensemble.json`, `leaderboard.csv`, `eval.json`, `error_slices.csv`,
  `challenger.json`, `model_card.md`.
