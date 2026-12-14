# Proyecto dsf

Este proyecto sigue el flujo de `dsf` (framework de data science). El card
(`problem_card.yaml`) es el contrato: todo cambio de enfoque pasa por él y por la CLI `dsf`.

## Flujo

| Etapa | Comando | Skill |
| --- | --- | --- |
| Encuadre | `dsf validate`, `dsf approve 1` | `/frame-problem` |
| Datos | `dsf run` (audit + eda; se detiene en el Gate 2), `dsf approve 2` | `/review-eda` |
| Modelado | `dsf run` (features → baselines → búsqueda → ensemble → evaluación en CV) | `/next-iteration` |
| Cierre | `dsf evaluate --final`, `dsf report`, `dsf approve 3` | `/decision-memo` |

`dsf status` muestra en qué etapa está el proyecto y qué gate falta.

## Reglas

- Nunca editar `problem_card.yaml` sin mostrar el diff y pedir confirmación.
- No ajustar modelos fuera de `dsf`. Los notebooks son solo para exploración.
- Toda afirmación sobre desempeño cita el `run_id` y la métrica de donde sale.
- Antes de proponer una feature, verificar que estará disponible al predecir
  (`known_in_future` o con rezago suficiente).
- Nunca ejecutar `dsf evaluate --final` sin aprobación explícita; nunca proponer cambios
  basados en resultados del holdout.
- Registrar cada hipótesis en `iterations.md` antes y después de correrla.
- Si un cambio toca una sección cubierta por un gate aprobado, decirlo: reabre ese gate.
  Gate 1 cubre `business`, `task`, `validation`, `metrics`, `acceptance`; Gate 2 cubre `data`.
  `features`, `search` y `constraints` se cambian libremente al iterar.

## Dónde están las cosas

- `artifacts/data/`: `audit.json`, `eda_summary.json`, `leakage_flags.json`, `eda.html`, `schema.py`.
- `runs/<run_id>/`: `manifest.json`, `splits.json`, `features_report.json`, `baselines.json`,
  `search.json`, `ensemble.json`, `leaderboard.csv`, `eval.json`, `error_slices.csv`,
  `challenger.json`, `model_card.md`.
- `mlruns/`: MLflow local (`sqlite:///mlruns/mlflow.db`).
