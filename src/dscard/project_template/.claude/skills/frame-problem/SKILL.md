---
name: frame-problem
description: Encuadre de un proyecto dscard (etapa 0). Entrevista de hasta 8 preguntas para completar problem_card.yaml y route.md, elegir la métrica y el esquema de validación. Usar al empezar un proyecto o cuando el usuario quiere reencuadrar el problema.
---

# /frame-problem — encuadre del problema

Objetivo: un `problem_card.yaml` válido (`dscard validate --json` sin errores) y un `route.md` que
diga por qué la ruta es nativa, guiada o sin ML. No ajustes modelos ni calcules nada a mano.

## Pasos

1. **Leer lo que hay.**
   - `problem_card.yaml` (lo que dejó la creación del proyecto) y `route.md`.
   - Si existe `data.path`, correr `dscard profile --json`: columnas, tipos, nulos, cardinalidad,
     rangos, número de series y período. Nunca abrir el archivo de datos directamente.
   - Solo si `dscard.toml` tiene `ai.allow_row_sample = true` y hace falta ver filas:
     `dscard profile --sample --json` (hasta 20 filas, sin columnas sensibles).

2. **Entrevista: máximo 8 preguntas, una por mensaje,** saltando las que ya respondan el card
   o los datos. En este orden:
   1. ¿Qué decisión se tomará con la predicción?
   2. ¿Quién toma esa decisión?
   3. ¿Qué cuesta equivocarse en cada dirección (pasarse vs quedarse corto, falso positivo vs falso negativo)?
   4. ¿Cómo se resuelve hoy? (regla, planilla, columna con la predicción actual)
   5. ¿Cuál es la unidad y la granularidad? (por ejemplo SKU × tienda × semana)
   6. ¿Con cuánta anticipación y para cuántos períodos se necesita la predicción? (horizonte)
   7. ¿Qué datos estarán disponibles al momento de predecir? (define `known_in_future`; todo lo demás solo entra con rezago)
   8. ¿Cómo se medirá el éxito? (criterio de negocio y mejora mínima exigida)

3. **Clasificar la ruta** (SPEC §4):
   - **Nativo** si `task.type` tiene adapter en esta versión (v0.1: `forecasting`).
   - **Guiado** si es otro tipo (tabular, ranking, causal, texto…): escribir en `route.md`
     el enfoque y las herramientas recomendadas, tomadas de
     `dscard tools --search <tema> --json` (preferir `pick` y anotar la licencia si no es
     `open`). Lo mismo si conseguir los datos exige algo externo (por ejemplo scraping).
     Si se puede reformular a un tipo nativo,
     proponerlo y pedir aprobación.
   - **Sin ML** si la pregunta se responde con un análisis descriptivo o una regla simple:
     documentarlo en `route.md` y detenerse.

4. **Elegir la métrica con la tabla de §8** a partir del costo del error:
   - Forecasting: `wape` por defecto; `pinball` con `quantile` > 0.5 si quedarse corto cuesta
     más; `mase` si se comparan series de escalas muy distintas. Secundarias: `bias`, `mase`.
   - Binaria: `roc_auc`; `pr_auc` si la clase positiva es < 10 %; `log_loss` si se usan las
     probabilidades. Con costos asimétricos: `metrics.costs` + `threshold: optimize_cost`.
   Explicar en una frase por qué esa métrica.

5. **Proponer la validación:** forecasting → `rolling_origin` con `step` = horizonte, 3–4
   ventanas y un holdout de al menos un horizonte (`last_periods`). Tabular con tiempo →
   `time_split`; con entidades repetidas → `group_col`.

6. **Mostrar el diff del card y pedir confirmación antes de escribirlo.** Nunca editar el
   card sin mostrar el diff. Luego escribir `problem_card.yaml` y `route.md`.

7. **Validar:** `dscard validate --json`. Corregir con el usuario cada error que aparezca.

8. **Gate 1:** resumir el encuadre en 5 líneas (decisión, unidad, horizonte, métrica,
   validación) y pedir a la persona que lo apruebe corriendo en su terminal `dscard approve 1`.
   No intentar correrlo: `dscard` lo rechaza si no hay una persona en la terminal.

## Reglas

- Si cambiar algo toca `business`, `task`, `validation`, `metrics` o `acceptance` y el
  Gate 1 ya estaba aprobado, decirlo: reabre el Gate 1.
- No inventar columnas: toda columna del card debe existir en los datos.
- No usar datos de otros proyectos ni de ejemplos para completar el card.
- No abrir archivos de `data/`, `mlruns/` ni modelos.
