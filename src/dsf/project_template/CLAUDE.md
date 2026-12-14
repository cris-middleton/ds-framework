# Proyecto dsf

Este proyecto sigue el flujo de `dsf`. El card (`problem_card.yaml`) es el contrato:
todo cambio de enfoque pasa por él y por la CLI `dsf`.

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

## Comandos

`dsf validate` · `dsf status` · `dsf approve N` · `dsf run` · `dsf evaluate --final` · `dsf report`
