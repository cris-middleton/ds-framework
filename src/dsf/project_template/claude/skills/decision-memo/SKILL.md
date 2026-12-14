---
name: decision-memo
description: Redacta decision.md en lenguaje de negocio a partir de la evaluación final en holdout de un proyecto dsf y lleva al Gate 3. Usar después de `dsf evaluate --final` y `dsf report`.
---

# /decision-memo — memo de decisión y Gate 3

Objetivo: un `decision.md` que alguien de negocio entienda sin abrir el código, y la
aprobación del Gate 3.

## Pasos

1. Verificar que el holdout está evaluado: `runs/<run_id>/eval.json` debe tener `holdout`.
   Si no, detenerse: correr `dsf evaluate --final` exige aprobación explícita del usuario.
2. Si falta, correr `dsf report` (genera `model_card.md` y un borrador de `decision.md`).
3. Leer `eval.json`, `model_card.md`, `challenger.json`, `iterations.md` y el card.
4. **Redactar `decision.md`** con estas secciones, en lenguaje de negocio:
   - **Decisión:** adoptar, no adoptar o iterar, en una frase.
   - **Impacto esperado:** traducir la mejora de la métrica a la decisión del card
     (`business.decision`), sin prometer más de lo medido. Citar `run_id` y métrica.
   - **Comparación con la solución actual** y con el retador AutoML.
   - **Supuestos y riesgos:** segmentos donde el modelo es peor (de `error_slices_holdout.csv`),
     caída entre CV y holdout (`holdout_drop`), limitaciones del model card.
   - **Evaluaciones del holdout:** cuántas (`holdout_evaluations`). Si es más de una, advertir
     que el resultado es optimista.
   - **Próximos pasos.**
5. **Si el holdout decepciona** (empeora bastante respecto de CV): no iterar contra el
   holdout. Documentarlo y proponer una de tres salidas: aceptar con advertencia, rediseñar
   la validación o reservar un holdout nuevo con datos más recientes.
6. Mostrar el memo y preguntar si se aprueba la decisión. Solo con un sí explícito:
   `dsf approve 3` (usa el run con `evaluate --final`).

## Reglas

- Toda cifra cita su `run_id` y su métrica.
- No reentrenar ni reevaluar nada desde esta skill.
