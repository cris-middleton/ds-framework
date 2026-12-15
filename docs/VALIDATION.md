# Validación de la v0.1 (criterios de §16)

Estado al 2026-12-14, sobre el ejemplo M5 (`examples/m5`, 500 series, card del Apéndice A
sin cambios) en un contenedor Linux de 4 núcleos y 15 GB de RAM. Los resultados de esa
corrida están en [`examples/m5/resultado/`](../examples/m5/resultado/).

| Criterio | Estado | Evidencia |
| --- | --- | --- |
| `init`, `validate`, `approve` y `status` funcionan con los cards del Apéndice A | ✔ | `tests/test_cli.py`, `tests/test_card.py` |
| `dscard run` sobre ~500 series de M5 termina en < 45 min, retador incluido | ✔ | 30 min 0 s (features 1 s, baselines 63 s, búsqueda 17,8 min con 4 modelos, retador AutoGluon 11 min) |
| `dscard run` se detiene ante un gate pendiente y lo informa | ✔ | `test_run_stops_at_pending_gates` (código de salida 3) |
| `leaderboard.csv` con ≥ 2 baselines, 3 modelos ML, ensemble y retador, mismos splits | ✔ | M5: 7 baselines (incluida la solución actual), 4 ML, `ensemble_weighted_mean`, `challenger_autogluon` |
| Misma semilla → métricas con diferencia < 0,1 % | ✔ con presupuesto por trials | `test_same_seed_same_metrics` y corrida doble sobre M5 (ver abajo). Si la búsqueda termina por `timeout_minutes`, la cantidad de trials depende de la carga de la máquina y el resultado puede variar |
| El holdout solo se evalúa con `--final` y el manifest cuenta sus evaluaciones | ✔ | `test_full_flow`, `test_final_requires_acceptance`; `artifacts/holdout_log.json` |
| Cada control de §10 que aplica a forecasting tiene un test | ✔ | `tests/test_data_stages.py` (salvo "importancia anómala", ver §18) |
| Cada artefacto JSON valida contra su esquema de `schemas.py` | ✔ | `test_full_flow` lee cada JSON con su esquema |
| `model_card.md` y `decision.md` se generan y se entienden sin abrir el código | ✔ (a revisar por una persona) | `examples/m5/resultado/model_card.md` |
| CI en verde, cobertura ≥ 70 % en `src/dscard/` | ✔ | GitHub Actions (3.11 y 3.12); cobertura local 94 % |
| El repo no contiene datos, nombres ni reglas de ninguna empresa | ✔ | Solo M5 y adult (públicos) y datos sintéticos en los tests |
| Las 4 skills corren de punta a punta en Claude Code y en Copilot CLI | Pendiente | Requiere una sesión real en cada agente; las skills cumplen §11.3 y usan solo la CLI con `--json`. Se valida en el piloto (sesión 8) |
| Un test de CI verifica que cada `SKILL.md` cumple §11.3 | ✔ | `tests/test_skills.py` (y un caso que falla por cada regla) |
| `approve` y `evaluate --final` no corren sin terminal salvo con `DSCARD_TEST_MODE=1`, registrado | ✔ | `tests/test_human.py`: sin terminal salen con código 2 y no escriben nada; con terminal piden el nombre del proyecto; el modo de prueba queda en `approvals.json`, `holdout_log.json`, el manifest y el model card |

## Resultado de la corrida M5

Con el card del Apéndice A tal cual (acceptance: 5 % de mejora sobre el mejor baseline):

- Mejor candidato en CV: XGBoost (pérdida tweedie), WAPE 0,703 frente a 0,725 de AutoETS
  (3,0 % de mejora, por debajo del 5 % exigido) y 0,734 de la solución actual.
- El retador AutoGluon TimeSeries quedó primero en CV (WAPE 0,679), con un sesgo de −27 %.
- `dscard run` concluye "no cumple acceptance: iterar", que es el comportamiento esperado.
- Para ejercitar el cierre se forzó `dscard evaluate --final --force` (queda registrado en
  `eval.json`): en holdout, XGBoost 0,676, AutoETS 0,674, AutoGluon 0,663.

Es un buen ejemplo de lo que el framework busca: el modelo ML no se adopta solo porque
existe, y el retador deja a la vista cuánto margen queda.

## Reproducibilidad sobre M5

Dos proyectos independientes con el card de M5, `n_trials: 3`, LightGBM y XGBoost y sin
retador: las 10 filas del leaderboard coinciden en todos los decimales (por ejemplo,
XGBoost 0,7249568983439448 en ambas).

## `/frame-problem` sobre M5

No fue posible abrir una sesión interactiva de Claude Code en el entorno de desarrollo, así
que la skill se recorrió siguiendo su guion paso a paso sobre `m5_subset.parquet`:

1. ¿Qué decisión se tomará? → cantidad diaria a reponer.
2. ¿Quién la toma? → planificación.
3. ¿Qué cuesta equivocarse? → quiebre y sobrestock cuestan parecido → `wape`.
4. ¿Cómo se resuelve hoy? → promedio de los últimos 28 días → `rule: moving_average_28`.
5. ¿Unidad y granularidad? → producto × tienda × día → `id_cols: [item_id, store_id]`, `freq: D`.
6. ¿Horizonte? → 28 días.
7. ¿Qué se conoce al predecir? → calendario de eventos y SNAP; el precio no → `known_in_future: [event_name_1, snap]`.
8. ¿Cómo se mide el éxito? → 5 % mejor que el mejor baseline.

El card resultante coincide con `examples/m5/problem_card.yaml` y pasa `dscard validate`
(8 preguntas). Queda pendiente confirmarlo en una sesión real de Claude Code (ver
`docs/FRICTION.md`).
