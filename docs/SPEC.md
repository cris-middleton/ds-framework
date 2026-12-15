# SPEC — Framework de Data Science (`dscard`)

**Versión del documento:** 0.4 · 2026-12-14
**Estado:** listo para implementar la v0.1 del framework
**Nombre del paquete:** `dscard` (provisorio, ver §18)
**Agentes soportados:** Claude Code y GitHub Copilot (CLI, VS Code y cloud agent), ver §11

---

## 0. Cómo usar este documento (instrucciones para el agente de código)

Estas instrucciones valen igual para Claude Code y para GitHub Copilot CLI.

1. Este archivo es la fuente de verdad. Vive en `docs/SPEC.md` del repo del framework.
2. Implementa por sesiones, en el orden de §15. Una sesión termina cuando pasan sus criterios de "hecho".
3. No implementes funcionalidades de versiones posteriores a la que está en curso (§14).
4. Si algo del SPEC es ambiguo, contradictorio o inviable: **pregunta antes de implementar** y registra la decisión en §18.
5. Nunca agregues datos, nombres, reglas ni código de una empresa a este repo. Los ejemplos usan solo datasets públicos.
6. Nada del framework puede depender de un agente específico: todo lo que use la capa IA tiene que funcionar en Claude Code y en Copilot CLI (§11.3).

---

## 1. Resumen

`dscard` automatiza la primera parte del trabajo de un data scientist: desde que tiene un problema de negocio y un dataset, hasta que toma una decisión de modelo justificada.

- **Entrada:** una pregunta de negocio y un dataset tabular (CSV o Parquet).
- **Salida:** una decisión documentada:
  - el modelo elegido, o la conclusión de que no hace falta ML;
  - su desempeño frente a baselines, frente a la solución actual y frente a un AutoML "retador", medido en un holdout que no se tocó durante las iteraciones;
  - un model card y el registro de cada iteración.
- **Para quién:** un data scientist trabajando solo o un equipo que quiere el mismo estándar en todos sus proyectos.
- **Fuera de alcance:** despliegue, monitoreo en producción, feature store y orquestación en la nube. `dscard` termina con un modelo final registrado en MLflow; llevarlo a producción es otro proyecto.

`dscard` es un orquestador. No reimplementa algoritmos: integra Optuna, mlforecast, statsforecast, LightGBM, XGBoost, CatBoost, scikit-learn, AutoGluon o FLAML y MLflow. Lo propio es el encuadre del problema, la validación correcta, los controles de leakage y el registro de decisiones.

---

## 2. Uso en la práctica

```bash
# 1. Crear un proyecto (estructura + problem card + AGENTS.md + skills)
dscard init reposicion-quincenal
cd reposicion-quincenal

# 2. Encuadre: abrir el agente en la carpeta del proyecto (`claude` o `copilot`)
#    y conversar con /frame-problem
#    (sin IA: editar problem_card.yaml a mano; `dscard init` ya hizo las preguntas básicas)
dscard validate                      # valida el card
dscard approve 1                     # Gate 1

# 3. Datos: auditoría y EDA, luego revisar con /review-eda
dscard run                           # se detiene antes de features: falta el Gate 2
dscard approve 2                     # Gate 2

# 4. Modelado: features → baselines → búsqueda → ensemble → evaluación (CV)
dscard run

# 5. Iterar: /next-iteration propone cambios; se aplican al card y se repite `dscard run`

# 6. Cierre: evaluación única en holdout + modelo final + reporte, luego /decision-memo
dscard evaluate --final
dscard report
dscard approve 3                     # Gate 3
```

`dscard run` ejecuta, en orden, las etapas que faltan o cuyo insumo cambió (card o datos), desde `audit` hasta `evaluate` en CV, y se detiene ante un gate no aprobado. `dscard status` muestra en qué etapa está el proyecto y qué gate falta. La evaluación en holdout siempre exige `--final` de forma explícita.

Las skills (`/frame-problem`, `/review-eda`, `/next-iteration`, `/decision-memo`) se invocan igual en Claude Code y en Copilot CLI: escribiendo su nombre con `/` en el prompt. En Copilot también se cargan solas cuando el pedido calza con su descripción.

`dscard approve` y `dscard evaluate --final` los corre siempre una persona en su terminal (§11.4): el agente puede preparar el paso, pero no ejecutarlo.

---

## 3. Principios de diseño

1. **Configuración antes que código.** Todo proyecto parte de un `problem_card.yaml`. Cambiar de problema no implica reescribir el pipeline.
2. **El motor ejecuta, la IA propone.** El pipeline es determinístico y reproducible. El agente (Claude Code o Copilot) encuadra, interpreta artefactos y sugiere iteraciones, pero todo pasa por el card y por `dscard`.
3. **Siempre hay un baseline y un retador.** Ningún modelo se acepta sin vencer al mejor baseline, a la solución actual (si existe) y, en problemas supervisados, sin compararse con un AutoML con los mismos splits.
4. **Holdout intocable** (problemas supervisados). Las iteraciones solo usan validación cruzada sobre los datos de desarrollo. El holdout se evalúa una vez, al cerrar. Cada evaluación adicional queda registrada y marcada en el reporte.
5. **Cada etapa deja artefactos.** JSON para máquinas, HTML o Markdown para personas. Cada etapa lee artefactos de la anterior, no variables en memoria.
6. **Tres gates humanos:** después del encuadre (1), después del EDA (2) y antes de la decisión (3). Se aprueban con `dscard approve N`, que solo corre en una terminal interactiva (§11.4) y registra fecha, persona y el hash de las secciones del card que cubre ese gate en `approvals.json`. El Gate 1 cubre `business`, `task`, `validation`, `metrics` y `acceptance`; el Gate 2 cubre `data`; el Gate 3, el `run_id` final. Si una sección cubierta cambia, su gate vuelve a quedar pendiente. `features`, `search` y `constraints` se pueden cambiar libremente al iterar, porque los controles automáticos de fuga (§10) los revisan en cada corrida. `--skip-gates` existe para pruebas y queda registrado en el manifest.
7. **Funciona sin IA.** La CLI hace todo el trabajo de cómputo; la capa IA agrega encuadre, interpretación y redacción.
8. **Genérico por diseño.** Lo específico de cada proyecto vive en su card y en su repo, nunca en el framework.
9. **Independiente del agente.** La capa IA usa solo formatos abiertos que leen Claude Code y GitHub Copilot (`AGENTS.md` y `SKILL.md`). Las garantías importantes (gates, holdout, fugas) viven en `dscard`, no en la configuración de un agente, así que se cumplen con cualquier agente o sin ninguno.
10. **Barato en tokens.** La IA lee resúmenes JSON y Markdown, nunca datos crudos ni tablas completas. El cómputo pesado corre localmente y no consume créditos.

---

## 4. Tipos de problema

La etapa 0 (encuadre) clasifica el problema en una de tres **rutas**:

- **Nativo:** existe un adapter y el flujo completo corre.
- **Guiado:** no hay adapter. El encuadre genera `route.md` con el enfoque y las herramientas recomendadas, y el flujo se detiene. Con aprobación, puede reformularse a un tipo nativo (ej. multietiqueta como N clasificaciones binarias).
- **Sin ML:** la pregunta se responde con análisis descriptivo o con una regla simple. El encuadre lo documenta en `route.md` y el flujo se detiene.

| Tipo | Ejemplos | Ruta | Versión |
| --- | --- | --- | --- |
| Forecasting multiserie | demanda por SKU-tienda, llamadas por día | Nativo (`ForecastingAdapter`) | v0.1 |
| ↳ demanda intermitente | repuestos, productos de baja rotación | Nativo (modelos de Croston y similares) | v0.1 |
| ↳ series sin historia (cold start) | lanzamientos | Nativo (modelo global con features estáticas) | v0.2 |
| ↳ jerarquías | SKU → categoría → total | Nativo (reconciliación con hierarchicalforecast) | v0.3 |
| Regresión | precio, tiempo de entrega | Nativo (`TabularAdapter`) | v0.2 |
| Clasificación binaria | churn, fraude, quiebre sí/no | Nativo (`TabularAdapter`) | v0.2 |
| Clasificación multiclase | tipo de reclamo | Nativo (`TabularAdapter`) | v0.2 |
| Clustering / segmentación | segmentos de clientes o tiendas | Nativo (`UnsupervisedAdapter`) | v0.3 |
| Detección de anomalías | ventas atípicas, fraude sin etiquetas | Nativo (`UnsupervisedAdapter`) | v0.3 |
| Tiempo hasta evento | tiempo hasta la fuga | Guiado (lifelines, scikit-survival) | — |
| Ranking / recomendación | productos sugeridos | Guiado (LightFM, implicit, learning-to-rank de LightGBM) | — |
| Efecto causal / uplift / A/B | impacto de una promoción | Guiado (DoWhy, EconML, CausalML) | — |
| Optimización sobre un pronóstico | niveles de inventario | Guiado (OR-Tools, PuLP; usa el forecast como insumo) | — |
| Texto o imágenes | clasificar reclamos por texto | Guiado (AutoGluon multimodal) | — |
| Análisis descriptivo | ¿qué categoría cayó más? | Sin ML | — |

Mientras un tipo no tenga su adapter implementado, se trata como **Guiado**.

---

## 5. Arquitectura

```mermaid
flowchart TB
  subgraph IA["Capa IA · Claude Code o Copilot CLI (AGENTS.md + skills)"]
    FP["/frame-problem"]
    RE["/review-eda"]
    NI["/next-iteration"]
    DM["/decision-memo"]
  end
  CARD[["problem_card.yaml"]]
  subgraph MOTOR["Motor Python · CLI dscard (determinístico)"]
    direction LR
    A[audit] --> E[eda] --> F[features] --> B[baseline] --> S[search] --> EN[ensemble] --> EV[evaluate] --> R[report]
    subgraph AD["Adapters"]
      FA[ForecastingAdapter]
      TA[TabularAdapter]
      UA[UnsupervisedAdapter]
    end
  end
  ART[("runs/ · artefactos + MLflow")]
  FP -->|genera y edita| CARD
  CARD -->|todas las etapas lo leen| MOTOR
  MOTOR -->|cada etapa escribe| ART
  ART -->|la IA lee y propone| IA
```

- **Núcleo** (agnóstico al tipo de problema): CLI, card, auditoría, EDA, bucle de búsqueda con Optuna, ensembles, tracking, reportes.
- **Adapters** (uno por familia de problemas): splits, features, baselines, modelos candidatos, espacios de búsqueda, métricas y análisis de error.
- **Capa IA:** `AGENTS.md` y cuatro skills en formato `SKILL.md`, que funcionan en Claude Code y en GitHub Copilot. Leen y escriben solo el card, `iterations.md`, `route.md` y `decision.md`.

---

## 6. Flujo por etapas

Los artefactos van en tres lugares (detalle en §12): la raíz del proyecto (`[raíz]`), `artifacts/data/` para lo que depende solo de los datos (`[data]`) y `runs/<run_id>/` para cada iteración de modelado (`[run]`).

| # | Etapa | Comando | Artefactos | Condición para avanzar |
| --- | --- | --- | --- | --- |
| 0 | Encuadre | `dscard init` + `/frame-problem`, `dscard validate` | `[raíz]` `problem_card.yaml`, `route.md` | **Gate 1:** ruta nativa, card válido, aprobado |
| 1 | Auditoría | `dscard audit` | `[data]` `audit.json`, `schema.py` (pandera) | Sin hallazgos bloqueantes (§10) |
| 2 | EDA | `dscard eda` + `/review-eda` | `[data]` `eda.html`, `eda_summary.json`, `leakage_flags.json` | **Gate 2:** fugas revisadas, features aprobadas en el card |
| 3 | Features | `dscard features` | `[run]` `splits.json`, `features_report.json` | Ninguna feature viola `known_in_future` ni usa información del futuro |
| 4 | Baselines | `dscard baseline` | `[run]` `baselines.json` | Siempre corre; fija la vara mínima |
| 5 | Búsqueda | `dscard search` | `[run]` `study.db` (Optuna) + corridas en MLflow | Presupuesto de trials o tiempo agotado |
| 6 | Ensemble | `dscard ensemble` | `[run]` `leaderboard.csv` | Corre si `search.ensemble` ≠ `none` |
| 7 | Evaluación | `dscard evaluate` (CV) · `dscard evaluate --final` (holdout) | `[run]` `eval.json`, `error_slices.csv`, `challenger.json` | CV: cumple `acceptance` → pasar a `--final`; si no, iterar |
| 8 | Decisión | `dscard report` + `/decision-memo` | `[run]` `model_card.md` · `[raíz]` `decision.md` | **Gate 3:** decisión aprobada |

`dscard evaluate --final` evalúa el mejor candidato (ensemble o modelo individual, el de mejor métrica en CV) una sola vez en el holdout, lo reentrena con todos los datos y lo registra en MLflow como **modelo final** del proyecto.

**Bucle de iteración:** las etapas 3 a 7 (en CV) se repiten. Antes de cada iteración, `/next-iteration` registra en `iterations.md` la hipótesis y el cambio en el card; después registra el resultado. Cambios de datos o de target obligan a volver a la etapa 1.

**Si el holdout decepciona** (la métrica cae más de lo esperado respecto de CV): no se itera contra el holdout. Se documenta en `decision.md` y se decide entre aceptar con advertencia, rediseñar la validación o reservar un holdout nuevo con datos más recientes.

```mermaid
flowchart LR
  G1{{Gate 1}} --> AU[audit] --> ED[eda] --> G2{{Gate 2}} --> FE[features] --> BA[baseline] --> SE[search] --> EN[ensemble] --> EV[evaluate CV]
  EV -->|no cumple acceptance| NI["/next-iteration"] --> FE
  EV -->|cumple| FI[evaluate --final] --> RP[report] --> G3{{Gate 3}}
```

---

## 7. Problem card

El card es el contrato del proyecto. Se valida con pydantic (`dscard validate`). Los campos marcados como `[req]` son obligatorios; los demás tienen valores por defecto.

```yaml
card_version: 1
project: reposicion-quincenal                 # [req] slug

business:
  question: "¿Cuántas unidades venderá cada SKU-tienda en las próximas 2 semanas?"   # [req]
  decision: "Cantidad a reponer por SKU-tienda"      # [req] qué se hará con la predicción
  decision_owner: "Planificación de demanda"          # [req]
  cost_of_error: "Un quiebre de stock cuesta más que el sobrestock"   # [req] guía la métrica
  success_criteria: "WAPE al menos 5 % menor que la solución actual"
  current_solution:                                   # cómo se resuelve hoy; se mide como un baseline más
    description: "Promedio móvil de 8 semanas"
    predictions_col: null        # columna con la predicción que se usa hoy, si viene en los datos
    rule: moving_average_8       # o una regla del catálogo de baselines del adapter; null si no aplica

task:
  type: forecasting            # [req] forecasting | regression | classification | clustering | anomaly
  subtype: point               # forecasting: point | probabilistic · classification: binary | multiclass
  target: unidades             # [req] salvo clustering
  id_cols: [sku, tienda]       # forecasting: identifica cada serie
  time_col: fecha              # [req] en forecasting
  freq: W                      # [req] en forecasting: D | W | M
  horizon: 2                   # [req] en forecasting: pasos a predecir
  group_col: null              # entidad que no debe repartirse entre splits (cliente, tienda)

data:
  path: data/raw/ventas.parquet     # [req]
  exogenous: [precio, promocion, feriado]
  known_in_future: [promocion, feriado]   # exógenas disponibles al momento de predecir
  static_features: [categoria, formato_tienda]
  drop_cols: []
  sample: null                 # para la búsqueda en datos grandes: {series: 500} o {rows: 200000}

features:
  lags: auto                   # auto | lista de enteros
  rolling: auto                # auto | lista de ventanas
  calendar: true
  encoding: auto               # tabular: auto | onehot | target | native
  extra: []                    # features adicionales aprobadas en el Gate 2

validation:
  scheme: rolling_origin       # kfold | stratified_kfold | group_kfold | time_split | rolling_origin
  n_splits: 4                  # folds o ventanas
  step: 2                      # solo rolling_origin: avance entre ventanas
  holdout:
    kind: last_periods         # last_periods (temporal) | fraction (aleatorio o por grupo)
    size: 4

metrics:
  primary: wape                # código del catálogo §8
  secondary: [mase, bias]
  quantile: null               # forecasting/regresión con pinball: cuantil objetivo (ej. 0.7)
  costs: null                  # binaria: {fp: 1, fn: 5}; lo usa threshold: optimize_cost
  threshold: null              # binaria: optimize_cost | número fijo

acceptance:
  min_relative_improvement: 0.05   # mejora relativa mínima vs el mejor baseline, en CV
  must_beat_current_solution: true # se ignora con advertencia si current_solution no es medible
  min_primary: null                # umbral absoluto opcional (obligatorio en clustering y anomalías)

search:
  models: auto                 # auto (según adapter) | lista explícita
  n_trials: 100                # por modelo
  timeout_minutes: 60          # total de la etapa
  ensemble: weighted_mean      # none | mean | weighted_mean | stacking
  challenger: autogluon        # none | autogluon | flaml
  challenger_minutes: 15       # límite de tiempo del retador

constraints:
  interpretability: medium     # low | medium | high (high restringe a modelos lineales/árboles simples)
  max_train_minutes: 120
  seed: 42
```

**Reglas de validación del card** (errores, no advertencias):

- `forecasting` exige `time_col`, `freq`, `horizon` e `id_cols`. Su `scheme` debe ser `rolling_origin` o `time_split`.
- `classification` exige `subtype`. `stratified_kfold` solo aplica a clasificación.
- Si hay `time_col` en un problema tabular, el esquema por defecto es `time_split` y el holdout es `last_periods`.
- Si `group_col` está definido, el esquema por defecto es `group_kfold` (o `time_split` si hay tiempo) y el holdout no puede repartir grupos.
- `clustering` y `anomaly` no llevan `target` ni `holdout`; exigen `acceptance.min_primary`.
- En forecasting, `holdout.size` debe ser mayor o igual a `horizon`, y la historia debe alcanzar para el holdout más todas las ventanas de CV.
- `threshold: optimize_cost` exige `metrics.costs`. `pinball` exige `metrics.quantile`.
- `current_solution.predictions_col` debe existir en los datos y nunca se usa como feature.
- Toda columna en `features.extra` y en `exogenous` debe existir en los datos. Una exógena fuera de `known_in_future` solo puede usarse con rezago (lag ≥ horizonte).
- `metrics.primary` debe pertenecer al catálogo de su tipo de problema.

En el Apéndice A hay ejemplos completos para forecasting y para clasificación binaria.

---

## 8. Catálogo de métricas

`/frame-problem` elige la métrica primaria a partir de `cost_of_error`. Esta tabla es la regla; entre paréntesis va el código que se usa en el card.

| Tipo | Primaria por defecto | Cambiar a… cuando… | Siempre como secundaria |
| --- | --- | --- | --- |
| Forecasting | WAPE (`wape`) | pinball (`pinball`) con `quantile` > 0.5 cuando quedarse corto cuesta más que pasarse; MASE (`mase`) para comparar series de distinta escala | sesgo (`bias`), `mase` |
| Forecasting probabilístico | pinball promedio en 0.1, 0.5 y 0.9 (`pinball_multi`) | — | cobertura del intervalo (`coverage`) |
| Regresión | MAE (`mae`) | RMSE (`rmse`) si los errores grandes son desproporcionadamente caros; `pinball` si el error es asimétrico; evitar MAPE si el target tiene ceros | R² (`r2`), `bias` |
| Binaria | ROC-AUC (`roc_auc`) | PR-AUC (`pr_auc`) si la clase positiva es < 10 %; log-loss (`log_loss`) si se usan las probabilidades directamente | Brier (`brier`), costo esperado con el umbral elegido (`expected_cost`) |
| Multiclase | log-loss (`log_loss`) | macro-F1 (`macro_f1`) si importa el desempeño en clases chicas | accuracy balanceada (`balanced_accuracy`) |
| Clustering | silhouette (`silhouette`) | estabilidad entre remuestreos (`ari_stability`) si los segmentos deben durar | tamaño mínimo de segmento (`min_cluster_share`) |
| Anomalías | precision@k (`precision_at_k`) si hay algunas etiquetas | estabilidad del ranking entre remuestreos (`rank_stability`) si no hay etiquetas | tasa de alertas (`alert_rate`) |

`metrics.py` define para cada código si mayor es mejor, de modo que la mejora relativa de `acceptance` se calcule siempre en la dirección correcta.

---

## 9. Adapters

Todos implementan la misma interfaz. El núcleo no sabe qué tipo de problema está resolviendo.

```python
class TaskAdapter(Protocol):
    name: str
    kind: Literal["supervised", "unsupervised"]

    def validate_card(self, card: Card) -> list[Issue]: ...
    def make_splits(self, df: pd.DataFrame, card: Card) -> SplitPlan: ...        # folds de CV + holdout
    def build_features(self, df: pd.DataFrame, card: Card, fit_idx) -> FeatureSet: ...  # ajusta solo con fit_idx
    def baselines(self, card: Card) -> list[ModelSpec]: ...
    def candidate_models(self, card: Card) -> list[ModelSpec]: ...
    def search_space(self, model: str, trial: optuna.Trial) -> dict: ...
    def fit_predict(self, spec: ModelSpec, params: dict, split: Split) -> Predictions: ...
    def score(self, preds: Predictions, card: Card) -> dict[str, float]: ...
    def error_slices(self, preds: Predictions, card: Card) -> pd.DataFrame: ...
```

**Núcleo compartido:** bucle de búsqueda (Optuna con estudio persistido en SQLite, pruning y presupuesto por modelo), ensembles (promedio simple, ponderado por desempeño en CV, stacking), tracking, reportes.

### ForecastingAdapter (v0.1)

- **Splits:** rolling origin con `n_splits` ventanas y avance `step`; el holdout son los últimos `size` períodos, posteriores a todas las ventanas.
- **Segmentación en EDA:** clasifica cada serie como suave, errática, intermitente o irregular con ADI y CV² (Syntetos-Boylan, cortes 1.32 y 0.49) y reporta el porcentaje de cada tipo.
- **Baselines** (statsforecast): Naive, SeasonalNaive, AutoETS; si hay series intermitentes, CrostonOptimized, ADIDA e IMAPA para ese segmento. Además, la `current_solution` (por `predictions_col` o por `rule`, p. ej. `moving_average_8`).
- **Features:** las construye mlforecast dentro del ajuste; `dscard features` valida la configuración y genera el reporte sin materializar una tabla.
- **Modelos** (mlforecast, globales): LightGBM, XGBoost, CatBoost, Ridge. Optuna ajusta hiperparámetros, lags y ventanas móviles.
- **Probabilístico:** intervalos conformales de mlforecast cuando `subtype: probabilistic`.
- **Análisis de error:** WAPE por serie, por segmento de demanda, por nivel de volumen y por cada columna de `static_features`.

### TabularAdapter (v0.2): regresión, binaria y multiclase

- **Splits:** según §7 (kfold, stratified, group o temporal).
- **Baselines:** dummy (media o clase mayoritaria), lineal regularizado (Ridge o regresión logística) y la `current_solution` si es medible.
- **Modelos:** LightGBM, XGBoost, CatBoost y lineales. El encoding lo ajusta solo el fold de entrenamiento.
- **Binaria:** pesos de clase si hay desbalance; calibración (isotónica o sigmoide) si se usan probabilidades; umbral que minimiza el costo esperado definido en el encuadre.
- **Análisis de error:** por decil de predicción y por categorías relevantes.
- **Retador:** AutoGluon Tabular o FLAML.

### UnsupervisedAdapter (v0.3): clustering y anomalías

- **Clustering:** k-means como baseline; k-means, GMM y HDBSCAN con escalado. Optuna busca k y los parámetros. Se evalúa con silhouette y con la estabilidad entre remuestreos, y se genera un perfil de cada segmento.
- **Anomalías:** IsolationForest como baseline; LOF y ECOD (PyOD). Sin etiquetas, el reporte incluye los top-k casos para revisión humana.
- En estos tipos no aplican el holdout ni el retador AutoML.

---

## 10. Auditoría de datos y controles de leakage

`dscard audit` y `dscard eda` ejecutan estos controles. Los **bloqueantes** detienen el flujo; las **advertencias** van a `leakage_flags.json` para el Gate 2.

| Control | Nivel |
| --- | --- |
| Columnas del card que no existen o tienen un tipo incompatible | Bloqueante |
| Claves duplicadas (`id_cols` + `time_col`) | Bloqueante |
| Target nulo en más del 5 % de las filas | Bloqueante (configurable) |
| Fechas fuera de orden, saltos de frecuencia o series con menos de 2 × horizonte de historia | Advertencia (se informa cuántas series hay) |
| Feature con correlación > 0.95 o importancia anómala respecto del target | Advertencia: posible fuga |
| Exógena usada sin rezago que no está en `known_in_future` | Bloqueante |
| Mismo `group_col` en train y validación | Bloqueante |
| Columnas con nombres que sugieren información posterior al evento (`_final`, `_resultado`, `fecha_cierre`) | Advertencia |
| Agregados calculados sobre todo el dataset (medias globales del target) | Advertencia |

---

## 11. Capa IA (Claude Code y GitHub Copilot)

Un `AGENTS.md` y cuatro skills. `dscard init` los copia a cada proyecto nuevo, así que quien abra el proyecto en Claude Code o en GitHub Copilot (CLI, VS Code o cloud agent) tiene el mismo flujo. Desde la v0.3 se distribuyen también como plugin (§11.7).

### 11.1 Dónde vive cada pieza

| Archivo | Qué es | Claude Code | Copilot (CLI, VS Code, cloud agent) |
| --- | --- | --- | --- |
| `AGENTS.md` | Reglas del proyecto; **fuente de verdad** | Lo carga vía `CLAUDE.md` | Lo lee directo |
| `CLAUDE.md` | Una sola línea: `@AGENTS.md` | Lo lee e importa `AGENTS.md` | No lo necesita |
| `.claude/skills/<nombre>/SKILL.md` | Las 4 skills | Lo lee | Lo lee (también busca en `.github/skills/` y `.agents/skills/`) |

- Las skills van **solo** en `.claude/skills/`, porque es la única carpeta que leen los dos agentes. No se duplican en `.github/skills/`.
- No se crea `.github/copilot-instructions.md`: duplicaría `AGENTS.md`.
- Nada de la capa IA usa hooks, subagentes ni configuraciones propias de un agente.

### 11.2 Skills

| Skill | Cuándo | Lee | Escribe |
| --- | --- | --- | --- |
| `/frame-problem` | Etapa 0 | Descripción del problema, `dscard profile --json` (esquema, tipos, nulos, cardinalidad, rangos) | `problem_card.yaml`, `route.md`; al final pide a la persona correr `dscard approve 1` |
| `/review-eda` | Gate 2 | `eda_summary.json`, `leakage_flags.json`, `audit.json` | Features aprobadas y descartadas en el card; hipótesis iniciales en `iterations.md`; al final pide a la persona correr `dscard approve 2` |
| `/next-iteration` | Entre iteraciones | `dscard status --json`, `leaderboard.csv`, `eval.json`, `error_slices.csv`, `iterations.md` | 1 a 3 hipótesis con su cambio concreto en `features`, `search` o `constraints` |
| `/decision-memo` | Gate 3 | `eval.json` (con holdout), `model_card.md`, `challenger.json`, `iterations.md` | `decision.md` en lenguaje de negocio |

Las skills se escriben como guiones de pasos que llaman a `dscard` y leen sus artefactos; nunca reimplementan cálculos. Si cambiar algo exige tocar una sección cubierta por un gate aprobado, lo dicen explícitamente porque reabre ese gate.

**`/frame-problem`** entrevista con un máximo de 8 preguntas, de a una por mensaje: la decisión que se tomará, quién la toma, qué cuesta equivocarse en cada dirección, cuál es la solución actual, la unidad y la granularidad, el horizonte, qué datos estarán disponibles al momento de predecir y cómo se medirá el éxito. Luego clasifica la ruta (§4), elige la métrica (§8) y propone el esquema de validación.

### 11.3 Reglas para escribir skills compatibles

1. **Frontmatter mínimo:** solo `name` (minúsculas y guiones, igual al nombre de la carpeta) y `description`. La descripción dice qué hace la skill y cuándo usarla, porque Copilot decide cuándo cargarla según ese texto.
2. **Sin campos propios de un agente** (`allowed-tools`, `model`, `disable-model-invocation`, `argument-hint`, etc.). En particular, ninguna skill pre-aprueba la terminal: el agente siempre pide permiso antes de correr un comando.
3. **Sin herramientas propias de un agente:** nada de formularios de preguntas, listas de tareas ni subagentes. Las preguntas se hacen en texto, de a una.
4. **`SKILL.md` de menos de 300 líneas.** El detalle (catálogo de métricas, reglas del card) va en `references/` dentro de la carpeta de la skill y se lee solo cuando hace falta.
5. **Salida de máquina compacta:** todo comando de `dscard` acepta `--json` y devuelve un resumen corto. Las skills usan siempre esa forma.
6. **Rutas explícitas:** las skills nombran los archivos por su ruta relativa a la raíz del proyecto, sin depender de menciones con `@` ni de archivos abiertos en el editor.

### 11.4 Las garantías viven en el motor

Las reglas del `AGENTS.md` orientan al agente, pero las garantías importantes las impone `dscard`, así que se cumplen con cualquier agente:

- `dscard approve N` y `dscard evaluate --final` exigen una **terminal interactiva**: piden escribir el nombre del proyecto para confirmar. Si no hay terminal (como cuando los corre un agente), terminan con el mensaje "Este paso lo ejecuta una persona en su terminal" y no hacen nada. No existe un `--yes`.
- Para tests y CI, `DSCARD_TEST_MODE=1` permite correrlos sin terminal. Queda registrado en `approvals.json` y en el manifest, y `dscard report` lo marca.
- Los controles de fuga (§10) y el contador de evaluaciones del holdout (§12) corren siempre, los pida o no el agente.

### 11.5 Datos y privacidad

- La IA **nunca lee datos crudos**. `AGENTS.md` prohíbe abrir archivos de `data/`, `mlruns/` y modelos; la IA trabaja con los resúmenes de `dscard profile --json` y los artefactos de `artifacts/` y `runs/`.
- Una muestra de filas reales (hasta 20) solo se entrega si `dscard.toml` del proyecto tiene `ai.allow_row_sample = true`. Por defecto es `false`, pensando en datos de empresa.
- `dscard profile` y `eda_summary.json` no incluyen valores individuales de columnas marcadas como sensibles en `dscard.toml` (`ai.sensitive_cols`); solo tipo, nulos y cardinalidad.

### 11.6 Modelos y costo

En Copilot el uso se cobra por tokens con créditos mensuales, así que la capa IA está diseñada para ser liviana (principio 10). Recomendación de modelo, que se elige con `/model` en ambos agentes:

| Tarea | Modelo sugerido | Por qué |
| --- | --- | --- |
| `/frame-problem`, `/decision-memo` | El de mayor razonamiento disponible (familia Opus) | Pocas llamadas, alto impacto en el resultado |
| `/review-eda`, `/next-iteration` | Uno intermedio (familia Sonnet o equivalente) | Lectura de JSON y propuestas acotadas |
| Desarrollo del código de `dscard` | El que use el desarrollador | Fuera del flujo de un proyecto |

**Meta de costo:** el flujo completo de un proyecto (las 4 skills y 3 iteraciones) cuesta menos de US$5 en créditos de Copilot. Se mide en la sesión 7 (§15) y el resultado queda en §18.

### 11.7 Distribución

- **v0.1–v0.2:** `dscard init` copia `AGENTS.md`, `CLAUDE.md` y `.claude/skills/` desde `project_template/`.
- **v0.3:** además se publican como plugin para Claude Code y para Copilot CLI (`/plugin install owner/repo`), y las skills sueltas con `gh skill`. Si un mismo repo no puede servir de plugin para ambos, se generan los dos empaquetados desde `project_template/` en CI.

### 11.8 Reglas del `AGENTS.md` de cada proyecto

- Nunca editar `problem_card.yaml` sin mostrar el diff y pedir confirmación.
- No ajustar modelos fuera de `dscard`. Los notebooks son solo para exploración.
- Toda afirmación sobre desempeño cita el `run_id` y la métrica de donde sale.
- Antes de proponer una feature, verificar que estará disponible al predecir (`known_in_future` o con rezago suficiente).
- Nunca intentar ejecutar `dscard approve` ni `dscard evaluate --final`: preparar el paso y pedir a la persona que lo corra. Nunca proponer cambios basados en resultados del holdout.
- No abrir archivos de `data/`, `mlruns/` ni modelos. Usar `dscard <comando> --json` y los artefactos.
- Registrar cada hipótesis en `iterations.md` antes y después de correrla.

### 11.9 Catálogo de herramientas por desafío

Un data scientist que construye soluciones enfrenta desafíos que quedan fuera del flujo del card: hacer scraping, correr un LLM en local, leer PDFs, servir o monitorear un modelo. `dscard` incluye un catálogo curado que dice, para cada desafío, cuál es la mejor herramienta hoy y en qué caso conviene otra. Es conocimiento, no código: `dscard` no instala ni integra esas herramientas.

- **Dónde vive:** `src/dscard/toolbox.yaml`, validado por `schemas.Toolbox` (versionado como todo artefacto). La vista legible es `docs/TOOLBOX.md`, generada desde el YAML; un test verifica que estén sincronizados.
- **Qué guarda por herramienta:** estado (`pick`, `alternative`, `watch`, `avoid`), cuándo usarla y cuándo no, licencia del código y de los pesos con su clase (`open`, `open-core`, `restricted`, `source-available`, `proprietary-free`), paquete de PyPI si existe, si ya la usa el framework y al menos un link de evidencia. El catálogo tiene una fecha de revisión.
- **Reglas que impone el esquema:** cada desafío tiene al menos un `pick`; un `pick` tiene licencia `open` u `open-core`, porque el framework se usa con datos de empresa; `watch` y `avoid` dicen por qué en `avoid_when`.
- **Consulta:** `dscard tools` lista los desafíos con su recomendación; `dscard tools <id>` y `dscard tools --search <tema>` dan el detalle; todos aceptan `--json`. Si la revisión tiene más de 180 días, la salida lo advierte (`stale: true`).
- **Uso desde la capa IA:** el `AGENTS.md` del proyecto pide consultar `dscard tools --search <tema> --json` antes de recomendar una herramienta externa y advertir la licencia cuando no es `open`. `/frame-problem` lo usa cuando el problema necesita algo fuera de `dscard` (por ejemplo, conseguir los datos con scraping).
- **Mantención:** la skill `update-toolbox` del repo del framework (en `.claude/skills/` de la raíz, no en `project_template/`) toma candidatos (links pegados, por ejemplo de las descripciones de videos del canal AI Search, releases o benchmarks), los filtra, los verifica con búsqueda web y propone el cambio. Una herramienta nueva entra como `watch` salvo evidencia comparativa independiente. `scripts/check_toolbox.py` valida el YAML, regenera la vista y marca los paquetes sin releases en el último año.

---

## 12. Artefactos, proyecto y reproducibilidad

**Estructura que crea `dscard init`:**

```text
mi-proyecto/
├── problem_card.yaml
├── approvals.json            # gates aprobados (§3, principio 6)
├── route.md                  # ruta elegida en el encuadre
├── iterations.md             # bitácora: fecha, hipótesis, cambio, run_id, resultado
├── decision.md               # se completa en el Gate 3
├── data/{raw,interim,processed}/   # en .gitignore
├── artifacts/data/           # auditoría y EDA; se regeneran si cambia el hash de los datos
├── runs/<run_id>/            # una carpeta por iteración de modelado
├── notebooks/                # solo exploración
├── mlruns/                   # MLflow local (en .gitignore)
├── dscard.toml                  # opciones locales: privacidad de la capa IA (§11.5)
├── AGENTS.md                 # reglas para el agente (Claude Code o Copilot), §11.8
├── CLAUDE.md                 # una línea: @AGENTS.md
└── .claude/skills/           # las 4 skills; las leen Claude Code y Copilot
```

En git van el card, `approvals.json`, `dscard.toml`, los `.md` de la raíz, `.claude/skills/` y los reportes (`*.md`, `*.html`, `*.json` livianos); los datos, `mlruns/` y los modelos no.

**`run_id`** = `AAAAMMDD-HHMMSS_<hash corto del card>`. `dscard run` crea una carpeta nueva cuando cambia el card; los comandos de etapa sueltos usan la última carpeta compatible.

**`runs/<run_id>/manifest.json`** registra: hash del card, hash de los datos, commit de git, semilla, versiones de librerías, etapas ejecutadas con su duración, uso de `--skip-gates` y cuántas veces se ha evaluado el holdout en el proyecto.

**`model_card.md`** contiene: problema y ruta, datos (período, filas o series, hash), esquema de validación, leaderboard en CV, resultado en holdout frente a baselines, solución actual y retador, análisis de error por segmento, importancia de variables (SHAP desde la v0.2), limitaciones conocidas.

**`decision.md`** contiene: decisión (adoptar, no adoptar o iterar), impacto esperado en términos del negocio, comparación con la solución actual, supuestos y riesgos, número de evaluaciones del holdout y próximos pasos.

**Reproducibilidad:** `uv.lock` versionado, semilla global propagada a todos los modelos, LightGBM con `deterministic=True`, splits guardados como índices en `splits.json`.

---

## 13. Repo del framework y stack

```text
ds-framework/
├── pyproject.toml            # uv; extras: [forecast], [tabular], [unsupervised], [challenger]
├── uv.lock
├── README.md
├── AGENTS.md                 # reglas para desarrollar el framework (ver abajo)
├── CLAUDE.md                 # una línea: @AGENTS.md
├── docs/SPEC.md              # este documento
├── src/dscard/
│   ├── cli.py                # typer: init | validate | approve | status | profile | run | audit | eda | features | baseline | search | ensemble | evaluate | report | tools (todos con --json)
│   ├── gates.py              # approvals.json y hashes por sección
│   ├── card.py               # esquema pydantic + reglas de validación §7
│   ├── audit.py              # controles §10 + esquema pandera
│   ├── eda.py                # ydata-profiling (con muestreo) + eda_summary.json
│   ├── features.py           # orquesta build_features del adapter + controles de fuga
│   ├── search.py             # bucle Optuna genérico
│   ├── ensemble.py
│   ├── evaluate.py           # CV, holdout, error slices, retador
│   ├── tracking.py           # MLflow + manifest
│   ├── report.py             # model card y leaderboard (Jinja2)
│   ├── metrics.py            # catálogo §8
│   ├── toolbox.py + toolbox.yaml  # catálogo de herramientas por desafío (§11.9)
│   ├── schemas.py            # modelos pydantic de cada artefacto JSON, versionados
│   ├── adapters/{base,forecasting,tabular,unsupervised}.py
│   ├── interactive.py        # confirmación en terminal para approve y evaluate --final (§11.4)
│   └── project_template/     # lo que copia `dscard init`: AGENTS.md, CLAUDE.md, dscard.toml y .claude/skills/
├── examples/                 # M5 (forecasting), adult de OpenML (tabular)
└── tests/                    # pytest; datos sintéticos pequeños
```

**`AGENTS.md` del framework** (distinto del que `dscard init` pone en cada proyecto; `CLAUDE.md` solo lo importa): seguir §0; código tipado y probado; todo artefacto JSON se escribe y se lee a través de `schemas.py`; un cambio en un esquema sube su versión y actualiza las skills que lo leen; las skills cumplen §11.3; ningún dato ni regla de empresa.

**Stack:** Python 3.11+, uv, typer, pydantic v2, pandas (polars opcional para lectura), Optuna, MLflow, statsforecast, mlforecast, LightGBM, XGBoost, CatBoost, scikit-learn, SHAP, ydata-profiling, pandera, Jinja2, pytest, ruff, GitHub Actions. Opcionales: AutoGluon, FLAML, hierarchicalforecast, PyOD, hdbscan.

---

## 14. Roadmap

| Versión | Contenido | Gate para pasar a la siguiente |
| --- | --- | --- |
| **v0.1** | Núcleo completo, `ForecastingAdapter` (incluye intermitencia), retador AutoGluon TimeSeries, 4 skills, ejemplo M5 | Un problema real resuelto de punta a punta |
| **v0.2** | `TabularAdapter` (regresión, binaria, multiclase), cold start en forecasting, SHAP en el model card, `dscard predict` con el modelo final, ejemplo adult | Tabular entra sin modificar el núcleo |
| **v0.3** | `UnsupervisedAdapter`, jerarquías en forecasting, plugin para Claude Code y Copilot CLI, documentación y tutorial | Un colega lo usa sin ayuda |
| **v1.0** | Modo explorador opcional con AIDE ML, registro de modelos, puente hacia Kedro para producción | — |

---

## 15. Plan de implementación (v0.1)

Cada sesión empieza leyendo `docs/SPEC.md` y termina con tests en verde y un commit. Los prompts sirven igual en Claude Code y en Copilot CLI. El framework se desarrolla en un repo personal con datos públicos; el agente que se use en cada lugar es el que esté permitido ahí.

1. **Diagnóstico del repo existente.** Si ese repo pertenece a un empleador, esta sesión se hace dentro de su entorno y con su herramienta aprobada, y `AUDIT.md` describe solo patrones genéricos, sin copiar código. Las sesiones siguientes reescriben esa lógica desde cero.
   *Prompt:* "Lee docs/SPEC.md. Revisa mi repo de modelos en [ruta]: identifica la lógica de Optuna, ensembles, features y validación. Marca qué es genérico y qué depende de datos o reglas de la empresa. No modifiques nada. Entrega docs/AUDIT.md."
   *Hecho cuando:* `AUDIT.md` lista cada módulo reutilizable con su destino en `src/dscard/`.
2. **Esqueleto.**
   *Prompt:* "Crea el repo según §13: pyproject con uv y extras, CLI con todos los comandos (sin lógica todavía) y opción `--json`, card.py con el esquema y las reglas de §7, metrics.py con el catálogo de §8, gates.py, interactive.py, `dscard init`, `dscard validate`, `dscard approve`, `dscard status` y `dscard profile`, AGENTS.md y CLAUDE.md del framework, ruff, pytest y GitHub Actions."
   *Hecho cuando:* los dos cards del Apéndice A validan, cada regla de §7 tiene un test que la hace fallar, cambiar una sección cubierta reabre su gate, `dscard approve` sin terminal falla con el mensaje de §11.4, y CI pasa.
3. **Datos.**
   *Prompt:* "Implementa `dscard audit`, `dscard eda` y la parte genérica de `dscard features` con los controles de §10 y el manifest de §12."
   *Hecho cuando:* un dataset sintético con fugas plantadas dispara cada control de §10.
4. **Motor.**
   *Prompt:* "Implementa search.py, ensemble.py y tracking.py, extrayendo mi lógica según AUDIT.md, sin dependencias de la empresa."
   *Hecho cuando:* una búsqueda con un adapter de prueba persiste el estudio, registra en MLflow y puede reanudarse.
5. **ForecastingAdapter.**
   *Prompt:* "Implementa adapters/forecasting.py según §9, incluida la segmentación de demanda y los baselines intermitentes."
   *Hecho cuando:* corre `features → ensemble` sobre un subconjunto de M5 de unas 500 series.
6. **Evaluación y reportes.**
   *Prompt:* "Implementa `dscard evaluate` (CV y `--final`, con reentrenamiento y registro del modelo final), el retador con AutoGluon TimeSeries sobre los mismos splits, `dscard report` y `dscard run` con detención en gates."
   *Hecho cuando:* se cumplen los criterios de §16 sobre M5.
7. **Capa IA.**
   *Prompt:* "Escribe en project_template el AGENTS.md del proyecto (§11.8), el CLAUDE.md de una línea, dscard.toml y las 4 skills de §11 siguiendo las reglas de §11.3. Pruébalas de punta a punta sobre M5 y ajusta los prompts donde fallen."
   *Hecho cuando:* en **Claude Code y en Copilot CLI**, `/frame-problem` produce un card válido para M5 en 8 preguntas o menos, las 4 skills corren de punta a punta, ninguna abre archivos de `data/`, y el costo del flujo completo en Copilot queda medido y anotado en §18 (meta de §11.6).
8. **Piloto real.** Corre el flujo completo sobre un problema de tu trabajo, en un repo de la empresa, con el agente que la empresa permita (p. ej. Copilot CLI). Instala `dscard` como dependencia, sin copiar código del framework al repo de la empresa ni datos de la empresa al framework. Anota en `docs/FRICTION.md` cada paso que tuviste que resolver a mano: eso arma el backlog de la v0.2.

---

## 16. Criterios de aceptación de la v0.1

Estado y evidencia de cada criterio: [docs/VALIDATION.md](VALIDATION.md).

- [x] `dscard init`, `dscard validate`, `dscard approve` y `dscard status` funcionan con los cards del Apéndice A.
- [x] `dscard run` sobre ~500 series de M5 (desde `datasetsforecast` o Kaggle) termina en menos de 45 minutos en un laptop con el presupuesto del card de ejemplo, retador incluido.
- [x] `dscard run` se detiene ante un gate pendiente y lo informa.
- [x] `leaderboard.csv` contiene al menos 2 baselines, 3 modelos ML, el ensemble y el retador, con los mismos splits.
- [x] Repetir la corrida con la misma semilla da métricas con una diferencia menor a 0.1 %.
- [x] El holdout solo se evalúa con `--final` y el manifest cuenta sus evaluaciones.
- [x] Cada control de §10 que aplica a forecasting tiene un test.
- [x] Cada artefacto JSON valida contra su esquema de `schemas.py`.
- [x] `model_card.md` y `decision.md` se generan y se entienden sin abrir el código.
- [x] CI en verde, con cobertura de al menos 70 % en `src/dscard/` sin contar los adapters opcionales.
- [x] El repo no contiene datos, nombres ni reglas de ninguna empresa.
- [ ] Las 4 skills corren de punta a punta en Claude Code y en Copilot CLI, con el mismo `AGENTS.md` y la misma carpeta de skills.
- [x] Un test de CI verifica que cada `SKILL.md` cumple §11.3 (frontmatter mínimo, nombre igual a la carpeta, largo máximo, sin campos propios de un agente).
- [x] `dscard approve` y `dscard evaluate --final` no corren sin terminal interactiva salvo con `DSCARD_TEST_MODE=1`, y ese uso queda registrado.

---

## 17. Riesgos

| Riesgo | Mitigación |
| --- | --- |
| Sobreingeniería antes de tener casos reales | Solo forecasting en la v0.1; la interfaz `TaskAdapter` se ajusta cuando entre tabular |
| Sobreajuste a la validación por iterar mucho | Holdout intocable (principio 4) y contador de evaluaciones en el manifest |
| Código o datos de la empresa en un repo personal | Sesión 1 separa lo genérico; ejemplos solo con datos públicos; revisar la política de código de la empresa |
| Dependencias pesadas (AutoGluon, CatBoost) | Extras opcionales; el núcleo instala liviano |
| La IA propone features con fuga | Regla en `AGENTS.md` + control automático en `dscard features` |
| Búsqueda lenta con miles de series | `data.sample` para la búsqueda; entrenamiento final con todas las series |
| Las skills se desactualizan respecto del código | Artefactos con esquema versionado en `schemas.py`; tests de contrato sobre los JSON |
| Quedar atado a un agente (en el trabajo solo se permite Copilot) | Formatos abiertos (`AGENTS.md`, `SKILL.md`), reglas de §11.3, garantías en el motor (§11.4) y prueba en ambos agentes en la sesión 7 |
| Un agente sigue mal una regla del `AGENTS.md` (aprueba un gate, mira el holdout) | `dscard approve` y `dscard evaluate --final` exigen terminal interactiva; el agente no puede ejecutarlos |
| Consumo de créditos de Copilot | La IA lee solo resúmenes (`--json`), modelo según la tarea (§11.6), meta de costo medida en la sesión 7 |
| Datos de la empresa enviados al modelo | La IA no lee `data/`; muestras de filas desactivadas por defecto; columnas sensibles en `dscard.toml` (§11.5) |

---

## 18. Decisiones abiertas y registro

**Abiertas** (resolver antes de la sesión indicada):

- [x] Nombre del paquete y del repo; `dsf` es provisorio (sesión 2). Resuelto: `dscard` (ver registro).
- [ ] Retador por defecto: AutoGluon (mejor desempeño) o FLAML (más liviano) (sesión 6).
- [ ] ¿Se comparte con el equipo desde la v0.1 o después del piloto? (sesión 8).
- [ ] ¿Un mismo repo puede ser plugin de Claude Code y de Copilot CLI, o hacen falta dos empaquetados? (antes de la v0.3).
- [ ] Usar `dscard` en el trabajo: confirmar con la empresa que se puede instalar como dependencia una librería personal (sesión 8).

**Registro:** cada decisión tomada durante la implementación se agrega aquí con fecha, decisión y motivo.

| Fecha | Decisión | Motivo |
| --- | --- | --- |
| 2026-12-13 | Forecasting primero; tabular en v0.2 | Caso de uso diario y código existente para reutilizar |
| 2026-12-13 | Orquestador sobre librerías existentes, no un AutoML nuevo | El valor está en el encuadre, la validación y el registro de decisiones |
| 2026-12-14 | Repo propio `cris-middleton/ds-framework`, no una carpeta de work-utilitaries; paquete `dscard` | §13 describe un repo con su propio pyproject, lock y CI; work-utilitaries mezcla notebooks de trabajo (§17: separar lo de empresa) |
| 2026-12-14 | Sesión 1 (diagnóstico del repo de la empresa) queda pendiente; las sesiones 4 a 6 se implementan desde cero con las librerías del stack | No hay acceso al repo de modelos de la empresa; implementar desde cero también evita arrastrar código de empresa |
| 2026-12-15 | Sesión 1 hecha sobre el notebook personal de Cris (XGBoost + Optuna, regresión tabular): `AUDIT.md` describe patrones y destinos, sin copiar código ni nombres. Lo útil va al TabularAdapter (v0.2); el motor ya implementado no cambia | El repo es público (§0.5); el notebook confirma el diseño (holdout reservado, solución actual como baseline, búsqueda persistida) |
| 2026-12-14 | `dscard validate` aplica las reglas que miran datos (columnas, historia) solo si `data.path` existe; si no, avisa que las omitió | Permite validar el card durante el encuadre, antes de tener los datos |
| 2026-12-14 | Historia mínima en forecasting = horizonte (entrenamiento mínimo) + `step` × (`n_splits` − 1) + horizonte + tamaño del holdout | §7 pide que "alcance"; se fija un mínimo explícito y comprobable |
| 2026-12-14 | En tabular con `time_col`, el tamaño del holdout `last_periods` se declara a mano (no hay default) | El tamaño razonable depende de la frecuencia y del problema |
| 2026-12-14 | `clustering` no lleva target; `anomaly` puede llevar una columna de etiquetas en `target` (opcional) para `precision_at_k` | §7 dice que no llevan target, pero §8 usa precision@k "si hay algunas etiquetas" |
| 2026-12-14 | `known_in_future` debe ser subconjunto de `exogenous`; el target y `predictions_col` no pueden ser features | Consecuencia directa de §7 |
| 2026-12-14 | `acceptance.min_relative_improvement` vale 0 por defecto (basta con mejorar estrictamente al mejor baseline) | §7 no fija default |
| 2026-12-14 | `dscard approve N` exige el Gate N−1 aprobado y vigente; el Gate 1 exige card válido y ruta nativa | §3 y §6 (Gate 1: "ruta nativa, card válido, aprobado") |
| 2026-12-14 | `approvals.json` es append-only; vale la última aprobación de cada gate | Deja el historial de quién aprobó qué |
| 2026-12-14 | Los adapters se construyen con el card y reciben los datos una vez con `prepare(df)`; se agregan `audit`, `eda`, `fit_final` y `use_sample` a la interfaz de §9 | Evita pasar el DataFrame en cada `fit_predict` y deja la parte específica de cada tipo dentro del adapter |
| 2026-12-14 | `splits.json` guarda posiciones sobre el eje de tiempo y fechas (forecasting) en vez de índices de fila; los índices de fila quedan para tabular | Con ~500 series diarias los índices de fila pesarían decenas de MB y no agregan información |
| 2026-12-14 | En forecasting, las exógenas fuera de `known_in_future` entran solo como `<col>_lag<h>` (rezago = horizonte); `features.extra` debe estar en `known_in_future` o `static_features`, si no es bloqueante | Implementa la regla de §7 y el control de §10 por construcción |
| 2026-12-14 | Si `holdout.size` > horizonte, el holdout se evalúa con orígenes sucesivos cada `horizon` períodos | El modelo nunca predice más allá del horizonte para el que se entrenó |
| 2026-12-14 | Los rezagos `auto` se limitan a la mitad de la serie más corta; un trial que falla queda como FAIL y la búsqueda sigue | Evita que una combinación imposible corte toda la búsqueda |
| 2026-12-14 | MASE con escala del naive de un paso (m = 1) en el entrenamiento de cada fold; sesgo = (Σŷ − Σy)/Σ\|y\| | Definiciones estándar (M5 usa m = 1); el sesgo relativo es comparable entre proyectos |
| 2026-12-14 | `weighted_mean` pondera por el inverso del error en CV; `stacking` usa NNLS y se evalúa con pesos ajustados sin el fold evaluado | Stacking honesto en CV; los pesos finales se ajustan con todos los folds |
| 2026-12-14 | El retador no bloquea la aceptación: se compara y se reporta | §3 pide compararse con el AutoML, no necesariamente ganarle |
| 2026-12-14 | `dscard evaluate --final` exige que el mejor candidato cumpla acceptance en CV (o `--force`, que queda registrado) | Principio 4: el holdout no se toca sin aprobación explícita (la confirmación humana es §11.4) |
| 2026-12-14 | Retadores: `flaml` (FLAML AutoML como regresor dentro de mlforecast, mismas features) y `autogluon` (AutoGluon TimeSeries, extra `autogluon`). Default del card: `autogluon` | La decisión abierta de §18 (sesión 6) queda con ambos implementados; AutoGluon instala ~3 GB (torch) y por eso es un extra aparte |
| 2026-12-14 | MLflow con backend SQLite en `mlruns/mlflow.db` (`mlflow-skinny` + sqlalchemy); telemetría de MLflow desactivada | MLflow 3 deja el backend de archivos en mantenimiento; skinny mantiene liviano el núcleo |
| 2026-12-14 | `eda.html` propio (Jinja2) siempre; el reporte de ydata-profiling se agrega solo si está instalado el extra `eda` | ydata-profiling es pesado y no es necesario para los controles |
| 2026-12-14 | Control de "importancia anómala" de §10 no implementado en v0.1; se cubre con correlación > 0.95, nombres sospechosos y agregados globales del target | Requiere un modelo auxiliar; se evalúa en el piloto (FRICTION.md) |
| 2026-12-14 | `report` escribe `decision.md` solo si todavía es el placeholder de `dscard init`; `/decision-memo` lo completa | No pisar texto escrito por una persona |
| 2026-12-14 | Repo público con licencia MIT | Instalar `dscard` en el PC del trabajo sin credenciales personales; deja claro que es una librería propia y abierta |
| 2026-12-14 | Capa IA compatible con Claude Code y GitHub Copilot | En el trabajo solo está habilitado Copilot; el framework no debe depender de un agente |
| 2026-12-14 | `AGENTS.md` como fuente de verdad y `CLAUDE.md` de una línea que lo importa | Copilot lee `AGENTS.md` de forma nativa; Claude Code lo carga con el import |
| 2026-12-14 | Skills solo en `.claude/skills/` | Es la única ubicación que leen ambos agentes; evita mantener dos copias |
| 2026-12-14 | `approve` y `evaluate --final` exigen terminal interactiva | Las garantías no pueden depender de que el agente respete una instrucción |
| 2026-12-14 | La IA no lee datos crudos; muestras de filas desactivadas por defecto | Privacidad de datos de empresa y menor consumo de créditos |
| 2026-12-15 | Nombre del paquete, de la CLI y del import: `dscard` (repo sigue siendo `ds-framework`) | Libre en PyPI, corto de escribir en la terminal y nombra la pieza central (el card); `dsf`, `dsflow` y `dsx` ya existen en PyPI |
| 2026-12-15 | Confirmación humana en `interactive.py`: exige stdin y stdout de terminal y pedir escribir el nombre del proyecto; sin terminal sale con código 2 y "Este paso lo ejecuta una persona en su terminal". Se eliminó `--yes` | §11.4 |
| 2026-12-15 | `DSCARD_TEST_MODE=1` queda en `approvals.json` (`mode`), en `holdout_log.json` y en el manifest (`test_mode`); el model card lo advierte en "Trazabilidad". Esos esquemas suben a v2 y siguen leyendo la v1 | §11.4 pide registrarlo; leer v1 evita romper proyectos existentes |
| 2026-12-15 | Salida `--json`: un único objeto por comando con `ok`; errores con `error` y el detalle (`issues`, `findings`, `gate`, `human_required`). Códigos de salida: 1 inválido, 2 paso humano, 3 gate pendiente | §11.3 regla 5; los códigos distinguen qué tiene que hacer el agente |
| 2026-12-15 | `dscard.toml` se valida con un esquema estricto (`[ai]` con `allow_row_sample` y `sensitive_cols`); `profile --sample` entrega filas solo si se pide y el toml lo permite, sin columnas sensibles. Si el target es sensible, `eda_summary.json` solo guarda su fracción de nulos | §11.5; un error de tipeo en el toml no debe abrir los datos en silencio |
| 2026-12-15 | `tests/test_skills.py` valida cada SKILL.md (frontmatter, nombre, largo, `--json`, sin herramientas de un agente ni lecturas de datos, pasos humanos pedidos a la persona) y tiene un caso que falla por regla | §11.3 y §16 |
| 2026-12-15 | Catálogo curado de herramientas por desafío (`toolbox.yaml`, `dscard tools`, §11.9) | Cris quiere tener mapeada la mejor solución para cada desafío de un DS; vive como datos versionados con licencia y evidencia, y un `pick` exige licencia abierta porque el framework se usa con datos de empresa |

---

## Apéndice A. Cards de ejemplo

**Forecasting (M5, subconjunto):**

```yaml
card_version: 1
project: m5-demo
business:
  question: "¿Cuántas unidades venderá cada producto-tienda en los próximos 28 días?"
  decision: "Cantidad diaria a reponer"
  decision_owner: "Planificación"
  cost_of_error: "Quiebre y sobrestock cuestan parecido"
  current_solution:
    description: "Promedio de los últimos 28 días"
    rule: moving_average_28
task:
  type: forecasting
  subtype: point
  target: sales
  id_cols: [item_id, store_id]
  time_col: date
  freq: D
  horizon: 28
data:
  path: data/raw/m5_subset.parquet
  exogenous: [sell_price, event_name_1, snap]
  known_in_future: [event_name_1, snap]
  static_features: [dept_id, cat_id, state_id]
validation:
  scheme: rolling_origin
  n_splits: 3
  step: 28
  holdout: {kind: last_periods, size: 28}
metrics:
  primary: wape
  secondary: [mase, bias]
acceptance:
  min_relative_improvement: 0.05
  must_beat_current_solution: true
search:
  n_trials: 50
  timeout_minutes: 20
  ensemble: weighted_mean
  challenger: autogluon
constraints:
  seed: 42
```

**Clasificación binaria (adult de OpenML):**

```yaml
card_version: 1
project: adult-demo
business:
  question: "¿Qué personas tienen ingresos sobre 50K?"
  decision: "A quién ofrecer un producto premium"
  decision_owner: "Marketing"
  cost_of_error: "Ofrecer a quien no califica cuesta 1; no ofrecer a quien califica cuesta 5"
task:
  type: classification
  subtype: binary
  target: class
data:
  path: data/raw/adult.parquet
validation:
  scheme: stratified_kfold
  n_splits: 5
  holdout: {kind: fraction, size: 0.2}
metrics:
  primary: roc_auc
  secondary: [brier, log_loss, expected_cost]
  costs: {fp: 1, fn: 5}
  threshold: optimize_cost
acceptance:
  min_relative_improvement: 0.02
search:
  n_trials: 50
  timeout_minutes: 15
  ensemble: weighted_mean
  challenger: flaml
constraints:
  seed: 42
```

---

## Apéndice B. Referencias

- [MLJAR — Open-source AutoML projects in 2026](https://mljar.com/blog/open-source-automl-projects-in-2026/)
- [AMLB benchmark de AutoML (ICLR 2025)](https://arxiv.org/abs/2504.01222)
- [mlforecast — optimización de hiperparámetros (AutoMLForecast)](https://nixtlaverse.nixtla.io/mlforecast/docs/how-to-guides/hyperparameter_optimization.html)
- [AIDE ML](https://github.com/WecoAI/aideml)
- [AutoGluon Assistant / MLZero](https://github.com/autogluon/autogluon-assistant)
- [R&D-Agent — Data Science Agent](https://rdagent.readthedocs.io/en/latest/scens/data_science.html)
- [Anthropic knowledge-work-plugins](https://github.com/anthropics/knowledge-work-plugins)
- [AGENTS.md — formato abierto de instrucciones para agentes](https://github.com/openai/agents.md)
- [GitHub Copilot — cheat sheet de personalización (instrucciones, skills, agentes)](https://docs.github.com/en/copilot/reference/customization-cheat-sheet)
- [GitHub Copilot CLI — agregar skills](https://docs.github.com/en/copilot/how-tos/copilot-cli/customize-copilot/add-skills)
- [GitHub Copilot — modelos y precios (créditos de IA)](https://docs.github.com/en/copilot/reference/copilot-billing/models-and-pricing)
- [Skill data-scientist (claude-skills-library)](https://takusaotome.github.io/claude-skills-library/en/skills/dev/data-scientist/)
- [cookiecutter-data-science v2](https://github.com/drivendataorg/cookiecutter-data-science)
- [PyCaret — estado de la versión 4.0](https://pycaret.org/changelog/)
