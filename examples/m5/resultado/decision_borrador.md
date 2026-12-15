# Decisión · m5-demo

_Borrador generado por `dscard report` con los datos del run `20261214-035907_b754801`. Completar con `/decision-memo`._

## Decisión

Propuesta: **no adoptar** o **iterar**: el candidato no cumplió los criterios de aceptación.

## Impacto esperado

Cantidad diaria a reponer. Criterio de éxito: (no definido en el card).

## Comparación con la solución actual

- auto_ets: wape 0.7249 → 0.7033 (3.0 %).
- current_solution: wape 0.7341 → 0.7033 (4.2 %).
- challenger_autogluon: wape 0.6792 → 0.7033 (-3.5 %).
- En holdout: xgboost 0.6757, naive 0.9095, seasonal_naive 0.8095, auto_ets 0.6742, croston_optimized 0.7026, adida 0.6886, imapa 0.6892, current_solution 0.6946, challenger_autogluon 0.6628.

## Supuestos y riesgos

- Quiebre y sobrestock cuestan parecido
- no supera al mejor baseline (auto_ets) por al menos 5.0% (mejora: 3.0%)
- nota: el retador autogluon es igual o mejor en CV
- evaluación del holdout forzada sin cumplir acceptance

## Evaluaciones del holdout

1.

## Próximos pasos

- 
