# AUDIT.md — diagnóstico del repo de modelos existente (sesión 1)

**Estado: hecho (2026-12-15).** Fuente revisada: el notebook personal de Cris con un modelo
tabular de regresión de precios de inmuebles (XGBoost + Optuna), en su repo de utilidades.
Es el único código de modelos con Optuna disponible; no hay un repo aparte con ensembles.

Este repo es público, así que aquí van solo los patrones: no se copia código, ni consultas,
ni nombres de tablas, columnas o clientes (§0.5). Las sesiones 2 a 7 ya implementaron el
motor desde cero; este diagnóstico compara el notebook con lo implementado y dice a dónde
va cada pieza útil.

## Qué hace el notebook

1. Lee una tabla de una base SQL con una consulta que une hechos, una dimensión de zonas y
   un tipo de cambio diario para expresar montos en una unidad indexada.
2. Normaliza texto (minúsculas, sin tildes), convierte números que vienen como texto,
   imputa nulos (mediana en numéricas, `sin_info` en categóricas).
3. Quita outliers del target con IQR dentro de cada grupo geográfico y corta extremos en dos
   variables.
4. Crea features de razón (baños por dormitorio, metros por dormitorio), un indicador binario
   y partes de la fecha (año, mes, día).
5. Preprocesa con `ColumnTransformer` (mediana + MinMax en numéricas, moda + one-hot en
   categóricas) dentro de un `Pipeline` de scikit-learn.
6. Busca hiperparámetros de XGBoost con `OptunaSearchCV` (100 trials, KFold de 5 con
   barajado, RMSE). CatBoost tiene el mismo esquema, comentado.
7. Separa un test del 40 % solo entre las filas que tienen la tasación actual, entrena con el
   resto y compara el modelo contra esa tasación (RMSE, MAE, MAPE).
8. Explica el modelo con SHAP (`TreeExplainer`, importancia media absoluta).

## Tabla de módulos

| Pieza del notebook | ¿Genérico? | Destino en `src/dscard/` | Estado en dscard |
| --- | --- | --- | --- |
| Conexión y consulta SQL | No (depende de la base y del negocio) | Fuera del framework: el proyecto deja un parquet en `data/raw/` | `data.path` del card; el framework nunca se conecta a bases |
| Normalizar texto y convertir números en texto | Sí | `audit.py` (avisar) y `features.py` de tabular (v0.2) | La auditoría ya detecta tipos y fechas inválidas; la limpieza queda para el TabularAdapter |
| Imputación mediana / `sin_info` | Sí | `adapters/tabular.py` (v0.2), dentro del pipeline por fold | Pendiente v0.2. En el notebook se imputa sobre todo el dataset antes de separar: fuga leve |
| Outliers del target por grupo (IQR) | Parcial: la regla es genérica, los cortes fijos no | `audit.py` (advertencia) + opción explícita en el card en v0.2 | No implementado. Debe aplicarse solo al entrenamiento de cada fold y quedar declarado en el card |
| Features de razón y partes de fecha | Sí (calendario); las razones son del dominio | `features.py` (`features.calendar` ya existe en forecasting); razones vía `features.extra` en v0.2 | Calendario hecho para forecasting; tabular v0.2 |
| `ColumnTransformer` + `Pipeline` | Sí | `adapters/tabular.py` (v0.2) | Es el patrón correcto para §9 ("el encoding lo ajusta solo el fold de entrenamiento") |
| Espacios de búsqueda de XGBoost y CatBoost | Sí | `adapters/*` (`search_space`) y `search.py` | Hecho para forecasting (LightGBM, XGBoost, CatBoost, Ridge). Los rangos del notebook coinciden en orden de magnitud con los implementados |
| `OptunaSearchCV` con KFold barajado | Parcial | `search.py` | dscard usa `optuna.create_study` con SQLite, TPE con semilla, pruning y reanudación, y los splits del card. Se descarta `OptunaSearchCV`: no persiste ni reanuda y no respeta el holdout |
| Elegir hiperparámetros sobre todo el dataset y luego evaluar en un test sacado de ese mismo dataset | No (es un error) | — | dscard lo impide por construcción: el holdout se reserva antes de la búsqueda y solo se evalúa con `--final` (§12) |
| Pasar los mejores parámetros a mano al modelo final | No (frágil) | `search.py` | En el notebook se pierde `gamma` al reconstruir el modelo. dscard reentrena con `best_params` completos (`fit_final`) |
| Comparar contra la tasación actual en el mismo test | Sí, y es el patrón más valioso | `business.current_solution` (`predictions_col`) y `evaluate.py` | Hecho: la solución actual entra al leaderboard como baseline y `acceptance` exige ganarle |
| Test solo sobre filas con solución actual | Sí | `evaluate.py` (v0.2: comparar en el subconjunto donde existe `predictions_col`) | Pendiente v0.2; anotar en §18 al implementar tabular |
| MAPE propio | Parcial | `metrics.py` | §8 recomienda MAE para regresión y evitar MAPE con ceros. Se puede agregar `mape` como secundaria en v0.2 si el negocio la pide |
| SHAP | Sí | `report.py` / model card (v0.2, extra opcional) | No implementado; candidato para el análisis de error del TabularAdapter |
| Ensembles | No hay en el notebook | `ensemble.py` | Implementado desde cero (promedio, promedio ponderado, stacking NNLS) |

## Lo que se aprende para el framework

- **Validación temporal.** Los datos tienen fecha y se usa KFold barajado. Para un precio que
  cambia con el tiempo, el card debería usar `time_split` con `time_col`; `dscard validate`
  ya exige declarar el esquema y el holdout.
- **Fuga por preprocesar antes de separar.** Imputar con la mediana global y quitar outliers
  con cuartiles de todo el dataset usan información del test. Refuerza la regla de §9 para
  tabular: todo lo que aprende de los datos va dentro del pipeline de cada fold.
- **El test no debe tocar la búsqueda.** El notebook busca hiperparámetros con todas las
  filas y después evalúa en un subconjunto de ellas, así que el resultado es optimista. Es el
  caso que el holdout de §12 y el contador de evaluaciones previenen.
- **La comparación con la solución actual es lo que convence al negocio.** Ya está en el card
  (`current_solution`) y en `acceptance`.
- **Unidades indexadas.** Expresar montos en una unidad indexada antes de modelar es una
  decisión de datos del proyecto, no del framework; va en `route.md` o en la preparación de
  `data/raw/`.

## Qué no entra al repo

La consulta SQL, los nombres de bases, tablas y columnas, los cortes fijos de outliers, las
variables propias del negocio y los resultados numéricos del notebook.
