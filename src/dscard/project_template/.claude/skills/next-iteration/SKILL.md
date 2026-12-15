---
name: next-iteration
description: Propone la siguiente iteración de modelado de un proyecto dscard a partir del leaderboard, eval.json y el análisis de error en CV. Usar después de un `dscard run --json` que no cumple acceptance o cuando el usuario quiere mejorar el modelo.
---

# /next-iteration — siguiente iteración

Objetivo: 1 a 3 hipótesis concretas, cada una con su cambio exacto en `features`, `search` o
`constraints`, registradas en `iterations.md` antes de correrlas. Solo se usa CV: el holdout
no se mira.

## Pasos

1. Ubicar el último run con `dscard status --json` (campo `run_id`) y leer en `runs/<run_id>/`:
   - `leaderboard.csv`: modelos, métricas y valor por fold (estabilidad).
   - `eval.json`: mejor candidato, comparaciones, `accepted` y `reasons`.
   - `error_slices.csv`: WAPE y sesgo por serie, segmento de demanda, nivel de volumen y estáticas.
   - `search.json`: mejores hiperparámetros y trials por modelo.
   - `iterations.md` (en la raíz): qué se probó antes (no repetir hipótesis descartadas).
2. **Diagnóstico** (citar siempre `run_id` y métrica de donde sale cada afirmación):
   - ¿El mejor ML gana a los baselines? ¿Por cuánto y en qué folds?
   - ¿Dónde se concentra el error? (segmento intermitente, volumen bajo, alguna categoría)
   - ¿Hay sesgo sistemático?
   - ¿Algún modelo agotó el presupuesto de trials o el timeout?
3. **Proponer 1 a 3 hipótesis.** Cada una con: qué se espera mejorar, cambio exacto y riesgo.
   Cambios típicos permitidos sin reabrir gates:
   - `features.lags` / `features.rolling` (listas explícitas), `features.calendar`.
   - `search.models`, `search.n_trials`, `search.timeout_minutes`, `search.ensemble`.
   - `constraints.interpretability`.
   Si la hipótesis requiere tocar `data`, `task`, `validation`, `metrics` o `acceptance`,
   decirlo explícitamente: reabre un gate. Si cambian los datos o el target, se vuelve a la etapa 1.
4. Antes de proponer una feature nueva, verificar que estará disponible al predecir.
5. **Registrar en `iterations.md` antes de correr:** fecha, hipótesis, cambio en el card,
   `run_id` vacío. Mostrar el diff del card y pedir confirmación.
6. Correr `dscard run --json`. Después, completar en `iterations.md` el `run_id` nuevo y el resultado
   (métrica primaria en CV y si cumple acceptance).

## Reglas

- Nunca proponer cambios basados en resultados del holdout.
- No ajustar modelos fuera de `dscard`.
- No abrir archivos de `data/`, `mlruns/` ni modelos.
