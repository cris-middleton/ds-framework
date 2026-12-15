# Model card · m5-demo

`run_id`: `20261214-035907_b754801` · card `b7548015934f` · datos `8ea7ff2de3aa` · commit `HEAD`

## Problema y ruta

- **Pregunta:** ¿Cuántas unidades venderá cada producto-tienda en los próximos 28 días?
- **Decisión que apoya:** Cantidad diaria a reponer (Planificación)
- **Costo del error:** Quiebre y sobrestock cuestan parecido
- **Tipo:** forecasting (point) · ruta native
- **Unidad:** item_id × store_id · frecuencia D · horizonte 28
- **Solución actual:** Promedio de los últimos 28 días

## Datos

- 436500 filas, 500 series, de 2014-01-01 a 2016-05-22.
- Hash de los datos: `8ea7ff2de3aa`.
- Segmentos de demanda: intermitente 70.8 %, irregular 15.6 %, suave 10.4 %, erratica 3.2 %.

## Validación

Esquema `rolling_origin` con 3 ventanas de CV.
- Fold 0: entrena hasta 2016-01-31, valida de 2016-02-01 a 2016-02-28.
- Fold 1: entrena hasta 2016-02-28, valida de 2016-02-29 a 2016-03-27.
- Fold 2: entrena hasta 2016-03-27, valida de 2016-03-28 a 2016-04-24.
- Holdout (intocable durante las iteraciones): 2016-04-25 a 2016-05-22. Evaluado 1 vez en el proyecto.

## Leaderboard en CV

| Modelo | Tipo | wape | mase | bias | 
|---|---|---:|---:|---:|
| challenger_autogluon | challenger | 0.6792 | 0.8732 | -0.274 | 
| xgboost **(elegido)** | ml | 0.7033 | 1.008 | -0.119 | 
| ensemble_weighted_mean | ensemble | 0.7072 | 1.016 | -0.08788 | 
| lightgbm | ml | 0.721 | 0.9821 | -0.1466 | 
| auto_ets | baseline | 0.7249 | 1.022 | -0.04312 | 
| catboost | ml | 0.7256 | 1.079 | 0.003389 | 
| adida | baseline | 0.7276 | 1.026 | -0.03694 | 
| imapa | baseline | 0.7301 | 1.028 | -0.03371 | 
| current_solution | current_solution | 0.7341 | 1.032 | -0.03058 | 
| ridge | ml | 0.7476 | 1.15 | -0.01862 | 
| croston_optimized | baseline | 0.7711 | 1.079 | 0.0008662 | 
| seasonal_naive | baseline | 0.856 | 1.167 | -0.08119 | 
| naive | baseline | 0.9785 | 1.314 | 0.1728 | 

## Resultado

Mejor candidato: **xgboost** (ml), wape en CV = 0.7033.
- Frente a auto_ets: 0.7249 → 0.7033 (mejora 3.0 %, exigida 5.0 %) ✘
- Frente a current_solution: 0.7341 → 0.7033 (mejora 4.2 %) ✔
- Frente a challenger_autogluon: 0.6792 → 0.7033 (mejora -3.5 %) ✘

**Criterios de aceptación en CV:** no cumplidos.
- no supera al mejor baseline (auto_ets) por al menos 5.0% (mejora: 3.0%)
- nota: el retador autogluon es igual o mejor en CV
- evaluación del holdout forzada sin cumplir acceptance

### Holdout

| Modelo | wape | mase | bias | 
|---|---:|---:|---:|
| xgboost **(elegido)** | 0.6757 | 1.018 | -0.1706 | 
| naive | 0.9095 | 1.35 | 0.1722 | 
| seasonal_naive | 0.8095 | 1.194 | -0.08286 | 
| auto_ets | 0.6742 | 1.029 | -0.0782 | 
| croston_optimized | 0.7026 | 1.06 | -0.02822 | 
| adida | 0.6886 | 1.04 | -0.05481 | 
| imapa | 0.6892 | 1.043 | -0.05078 | 
| current_solution | 0.6946 | 1.051 | -0.07451 | 
| challenger_autogluon | 0.6628 | 0.9512 | -0.2335 | 

Cambio de wape entre CV y holdout: -3.9 % (positivo = empeora).
Modelo final reentrenado con todos los datos y registrado en MLflow: `models:/m-d6b96efb2cf84c18862a6d1d0dbd1ebc`.

## Retador AutoML (autogluon)

Mismos splits, 11.02 min. wape en CV = 0.6792; en holdout = 0.6628.

## Análisis de error (holdout)

**Por series** (las de mayor volumen)
| Valor | n | Real | WAPE | Sesgo |
|---|---:|---:|---:|---:|
| HOUSEHOLD_1_110|WI_2 | 28 | 757 | 0.3126 | -0.1676 |
| FOODS_3_714|TX_1 | 28 | 705 | 0.3861 | -0.3513 |
| FOODS_3_454|WI_2 | 28 | 668 | 0.7937 | -0.6612 |
| FOODS_3_711|WI_2 | 28 | 612 | 0.7496 | -0.5722 |
| HOBBIES_1_234|CA_3 | 28 | 561 | 0.9225 | 0.03737 |
| FOODS_3_694|CA_3 | 28 | 506 | 0.183 | 0.01072 |
| FOODS_3_455|TX_3 | 28 | 492 | 0.4254 | -0.3683 |
| FOODS_3_202|CA_1 | 28 | 446 | 0.239 | 0.01207 |

**Por segment**
| Valor | n | Real | WAPE | Sesgo |
|---|---:|---:|---:|---:|
| erratica | 448 | 2613 | 0.7525 | -0.2589 |
| intermitente | 9912 | 7855 | 0.8799 | -0.1107 |
| irregular | 2184 | 4974 | 0.7855 | -0.2503 |
| suave | 1456 | 1.005e+04 | 0.4418 | -0.1551 |

**Por volume_level**
| Valor | n | Real | WAPE | Sesgo |
|---|---:|---:|---:|---:|
| Q1 | 3500 | 722 | 1.519 | -0.1215 |
| Q2 | 3500 | 1948 | 1.144 | -0.1342 |
| Q3 | 3500 | 4167 | 0.8246 | -0.1304 |
| Q4 | 3500 | 1.865e+04 | 0.5609 | -0.1853 |

**Por dept_id**
| Valor | n | Real | WAPE | Sesgo |
|---|---:|---:|---:|---:|
| FOODS_1 | 840 | 1572 | 0.9031 | -0.5265 |
| FOODS_2 | 1428 | 2455 | 0.7079 | -0.04077 |
| FOODS_3 | 3948 | 1.13e+04 | 0.5856 | -0.1941 |
| HOBBIES_1 | 2044 | 2637 | 0.9056 | -0.1309 |
| HOBBIES_2 | 560 | 193 | 1.288 | -0.2704 |
| HOUSEHOLD_1 | 2688 | 5828 | 0.5739 | -0.08058 |
| HOUSEHOLD_2 | 2492 | 1502 | 0.9765 | -0.2401 |

**Por cat_id**
| Valor | n | Real | WAPE | Sesgo |
|---|---:|---:|---:|---:|
| FOODS | 6216 | 1.533e+04 | 0.6377 | -0.2036 |
| HOBBIES | 2604 | 2830 | 0.9317 | -0.1404 |
| HOUSEHOLD | 5180 | 7330 | 0.6564 | -0.1133 |

**Por state_id**
| Valor | n | Real | WAPE | Sesgo |
|---|---:|---:|---:|---:|
| CA | 5656 | 1.036e+04 | 0.6645 | -0.07868 |
| TX | 4508 | 7387 | 0.6934 | -0.2368 |
| WI | 3836 | 7745 | 0.6738 | -0.2304 |

## Limitaciones conocidas

- Las métricas de CV usan `rolling_origin` sobre los datos de desarrollo; el holdout es la única medición no usada para elegir.
- Importancia de variables (SHAP) llega en la v0.2.
