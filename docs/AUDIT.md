# AUDIT.md — diagnóstico del repo de modelos existente (sesión 1)

**Estado: pendiente.** La sesión 1 (§15) revisa el repo de modelos de la empresa para
marcar qué lógica es genérica (Optuna, ensembles, features, validación) y qué depende de
datos o reglas de la empresa. Ese repo no estuvo disponible al implementar las sesiones 2 a 7,
así que `search.py`, `ensemble.py` y `tracking.py` se escribieron desde cero sobre Optuna,
NumPy/SciPy y MLflow (decisión registrada en §18).

Cuando se haga el diagnóstico, completar la tabla y comparar con lo ya implementado:

| Módulo del repo existente | Qué hace | ¿Genérico? | Destino en `src/dsf/` | Nota |
| --- | --- | --- | --- | --- |
| | | | | |

Regla: nada que dependa de datos, nombres o reglas de la empresa entra a este repo (§0.5).
