---
name: review-eda
description: Revisión del EDA y de las banderas de fuga de un proyecto dscard antes del Gate 2. Usar después de `dscard run --json` o `dscard eda --json`, cuando el flujo se detiene esperando el Gate 2.
---

# /review-eda — revisión de datos y Gate 2

Objetivo: decidir qué features entran, documentar las fugas revisadas y dejar listo el
Gate 2 para que la persona lo apruebe. Toda conclusión sale de los artefactos; no recalcules a mano.

## Pasos

1. Correr `dscard eda --json` (corre la auditoría si hace falta; si está al día no rehace nada).
2. Leer:
   - `artifacts/data/audit.json`: hallazgos bloqueantes (si los hay, el flujo no sigue) y advertencias.
   - `artifacts/data/eda_summary.json`: filas, series, período, target, `demand_segments`.
   - `artifacts/data/leakage_flags.json`: posibles fugas.
   - `artifacts/data/segments.csv` si hace falta el detalle por serie.
3. **Revisar cada bandera de fuga** y proponer una acción por bandera:
   - `high_correlation`: ¿la columna se conoce antes del período a predecir? Si no, sacarla
     de `exogenous`/`static_features`/`features.extra`, o dejarla solo con rezago (fuera de `known_in_future`).
   - `suspicious_name`: confirmar con el usuario qué significa la columna.
   - `global_aggregate`: si es una media del target sobre todo el dataset, sacarla.
4. **Revisar las advertencias de auditoría:** saltos de frecuencia, series cortas, fechas
   fuera de orden. Decir cuántas series afecta cada una y si conviene filtrarlas en los datos.
5. **Segmentos de demanda:** si hay muchas series intermitentes o irregulares, anotarlo como
   hipótesis (los baselines de Croston/ADIDA/IMAPA ya corren solos).
6. **Proponer cambios al card** (`data.exogenous`, `data.known_in_future`,
   `data.static_features`, `data.drop_cols`, `features.extra`). Mostrar el diff y pedir
   confirmación. Recordar que cambiar `data` reabre el Gate 2 y obliga a rehacer la auditoría.
7. **Registrar en `iterations.md`** las hipótesis iniciales (una fila por hipótesis, sin
   `run_id` todavía).
8. Resumir en 5 líneas lo revisado y pedir a la persona que apruebe el Gate 2 corriendo en
   su terminal `dscard approve 2`. No intentar correrlo: `dscard` lo rechaza si lo corre un agente.

## Reglas

- Antes de aceptar una feature, verificar que estará disponible al predecir
  (`known_in_future`, estática o con rezago ≥ horizonte).
- Nunca editar el card sin mostrar el diff.
- No abrir archivos de `data/` ni `mlruns/`: todo sale de `artifacts/data/`.
