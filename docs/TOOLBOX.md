# Herramientas por desafío

<!-- Generado desde src/dscard/toolbox.yaml con `python scripts/check_toolbox.py --write-docs`. No editar a mano. -->

Revisado: 2026-12-15 · versión del esquema 1 · 20 desafíos.

Consulta desde la terminal o desde un agente: `dscard tools`, `dscard tools <id> --json` o `dscard tools --search <tema> --json`. Cómo se mantiene: SPEC §11.9.

Estados: **recomendada** (pick por defecto), alternativa (mejor en el caso que indica), en observación (nueva, inestable o con licencia por confirmar), evitar.

| Desafío | Recomendada |
| --- | --- |
| [Tracking de experimentos y registro de modelos](#experiment-tracking) | MLflow |
| [Orquestación de pipelines](#orchestration) | Prefect |
| [Servir un modelo (API)](#model-serving) | BentoML |
| [Monitoreo de drift y desempeño en producción](#monitoring) | Evidently |
| [Validación de datos y contratos](#data-validation) | pandera |
| [Procesar datos grandes en un laptop](#local-data) | Polars, DuckDB |
| [Forecasting con modelos estadísticos y ML](#forecasting) | Nixtla statsforecast + mlforecast |
| [Forecasting zero-shot con modelos fundacionales](#forecasting-foundation) | Chronos-2 |
| [ML tabular (regresión y clasificación)](#tabular) | LightGBM / XGBoost / CatBoost, AutoGluon |
| [Búsqueda de hiperparámetros](#hpo) | Optuna |
| [Explicabilidad](#explainability) | SHAP |
| [Inferencia causal y uplift](#causal-inference) | DoWhy + EconML (PyWhy) |
| [Correr un LLM en local](#local-llm) | Ollama |
| [Tracing y evaluación de aplicaciones con LLM](#llm-observability) | MLflow Tracing y GenAI eval |
| [Extracción estructurada y agentes con LLM](#llm-apps) | PydanticAI |
| [Convertir PDFs y documentos a texto o Markdown](#document-parsing) | Docling |
| [Búsqueda vectorial para RAG](#vector-search) | LanceDB |
| [Web scraping y crawling](#web-scraping) | Scrapy, Crawl4AI |
| [Transcribir audio](#speech-to-text) | faster-whisper |
| [Apps, demos y notebooks](#apps-notebooks) | Streamlit |

<a id="experiment-tracking"></a>
## Tracking de experimentos y registro de modelos

`experiment-tracking` · Registrar corridas, parámetros, métricas y artefactos, y versionar el modelo que se entrega.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [MLflow](https://mlflow.org) | **recomendada** (en el framework) | Apache-2.0 | Por defecto. Corre local sin servidor, tiene registro de modelos y, desde la 3.x, tracing y evaluación de LLM en el mismo servidor. [1](https://pypi.org/project/mlflow/) [2](https://www.zenml.io/blog/clearml-vs-mlflow) |  |
| [ClearML](https://clear.ml) | alternativa | Apache-2.0 | Se quiere en una sola plataforma tracking, ejecución remota en workers y gestión de datos, con más infraestructura. [1](https://www.zenml.io/blog/clearml-vs-mlflow) |  |
| [Weights & Biases](https://wandb.ai) | evitar | propietaria (plan gratis) | Solo si el equipo ya lo paga. [1](https://www.zenml.io/blog/mlflow-vs-weights-and-biases) | cerrada, gratuita. Proyectos personales o con datos de empresa sin contrato; el servidor no es abierto. |

<a id="orchestration"></a>
## Orquestación de pipelines

`orchestration` · Correr un pipeline de datos o de reentrenamiento con calendario, reintentos y dependencias.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [Prefect](https://www.prefect.io) | **recomendada** | Apache-2.0 | Un data scientist que quiere programar flujos en Python con poco andamiaje. [1](https://dev.to/datastackx/airflow-vs-prefect-vs-dagster-picking-the-right-orchestrator-in-2026-1ifb) |  |
| [Dagster](https://dagster.io) | alternativa | Apache-2.0 | Una plataforma de datos centrada en assets, con linaje y muchos pipelines que se cruzan. [1](https://www.zenml.io/blog/orchestration-showdown-dagster-vs-prefect-vs-airflow) |  |
| [Apache Airflow](https://airflow.apache.org) | alternativa | Apache-2.0 | La empresa ya lo tiene operando; no conviene montarlo solo para un proyecto. [1](https://dev.to/datastackx/airflow-vs-prefect-vs-dagster-picking-the-right-orchestrator-in-2026-1ifb) |  |
| [Kedro](https://kedro.org) | alternativa | Apache-2.0 | Llevar a producción un modelo cerrado con una estructura de proyecto estándar (puente previsto para la v1.0, §14). [1](https://pypi.org/project/kedro/) |  |

<a id="model-serving"></a>
## Servir un modelo (API)

`model-serving` · Exponer un modelo tabular o de forecasting como servicio HTTP o batch.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [BentoML](https://www.bentoml.com) | **recomendada** | Apache-2.0 | Empaquetar un modelo de Python con su entorno en una imagen y servirlo con batching. [1](https://www.pistack.xyz/posts/2026-04-23-bentoml-vs-seldon-core-vs-triton-vs-ray-serve-ml-model-serving-guide-2026/) |  |
| [LitServe](https://lightning.ai/litserve) | alternativa | Apache-2.0 | Una API mínima sobre FastAPI para un modelo, sin el empaquetado de BentoML. [1](https://pypi.org/project/litserve/) |  |
| [MLflow Models serve](https://mlflow.org/docs/latest/ml/deployment/) | alternativa (en el framework) | Apache-2.0 | Probar rápido el modelo final que ya quedó registrado en MLflow. [1](https://pypi.org/project/mlflow/) |  |

<a id="monitoring"></a>
## Monitoreo de drift y desempeño en producción

`monitoring` · Detectar drift de datos o caída de desempeño de un modelo ya desplegado.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [Evidently](https://www.evidentlyai.com) | **recomendada** | Apache-2.0 | Por defecto; reportes y tests de drift y calidad, la comunidad más activa. [1](https://www.pistack.xyz/posts/2026-04-29-evidently-vs-whylogs-vs-nannyml-self-hosted-model-monitoring-guide-2026/) |  |
| [NannyML](https://www.nannyml.com) | en observación | Apache-2.0 | Estimar desempeño cuando las etiquetas llegan tarde (CBPE/DLE), que Evidently no hace. [1](https://pypi.org/project/nannyml/) | Sin releases desde julio de 2025; confirmar mantenimiento antes de depender de ella. |
| [whylogs](https://github.com/whylabs/whylogs) | evitar | Apache-2.0 | Perfiles estadísticos livianos y privados de datasets muy grandes, si ya está en uso. [1](https://pypi.org/project/whylogs/) | Sin releases desde diciembre de 2024. |

<a id="data-validation"></a>
## Validación de datos y contratos

`data-validation` · Asegurar tipos, rangos y reglas de un dataset antes de entrenar o predecir.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [pandera](https://pandera.readthedocs.io) | **recomendada** (en el framework) | MIT | Esquemas en Python para pandas o polars dentro del código. [1](https://pypi.org/project/pandera/) |  |
| [Great Expectations](https://greatexpectations.io) | alternativa | Apache-2.0 | Un equipo de datos que quiere suites compartidas y documentación de datos generada. [1](https://pypi.org/project/great-expectations/) |  |

<a id="local-data"></a>
## Procesar datos grandes en un laptop

`local-data` · Datasets que no caben cómodos en pandas o consultas SQL sobre archivos Parquet y CSV.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [Polars](https://pola.rs) | **recomendada** | MIT | Transformaciones de dataframes rápidas y con ejecución lazy. [1](https://pypi.org/project/polars/) |  |
| [DuckDB](https://duckdb.org) | **recomendada** | MIT | SQL directo sobre Parquet o CSV, sin servidor. [1](https://pypi.org/project/duckdb/) |  |

<a id="forecasting"></a>
## Forecasting con modelos estadísticos y ML

`forecasting` · Pronosticar muchas series con baselines, modelos estadísticos y gradient boosting.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [Nixtla statsforecast + mlforecast](https://nixtlaverse.nixtla.io) | **recomendada** (en el framework) | Apache-2.0 | Miles de series, baselines rápidos e intermitencia; es lo que usa el framework. [1](https://pypi.org/project/mlforecast/) [2](https://pypi.org/project/statsforecast/) |  |
| [skforecast](https://skforecast.org) | alternativa | BSD-3-Clause | Pocas series con API tipo scikit-learn y buena documentación en español. [1](https://pypi.org/project/skforecast/) |  |
| [Darts](https://unit8co.github.io/darts/) | alternativa | Apache-2.0 | Comparar familias muy distintas (estadísticos, deep learning) con una sola API. [1](https://pypi.org/project/darts/) |  |

<a id="forecasting-foundation"></a>
## Forecasting zero-shot con modelos fundacionales

`forecasting-foundation` · Pronosticar sin entrenar (cold start, pocas observaciones) o tener un retador fuerte rápido.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [Chronos-2](https://github.com/amazon-science/chronos-forecasting) | **recomendada** | Apache-2.0 | Zero-shot con covariables pasadas y futuras y series multivariadas; lidera fev-bench frente a TimesFM-2.5 y TiRex según su paper. [1](https://arxiv.org/pdf/2610.41956) [2](https://pypi.org/project/chronos-forecasting/) |  |
| [TimesFM](https://github.com/google-research/timesfm) | alternativa | Apache-2.0 | Segunda opinión zero-shot univariada con contexto largo. [1](https://pypi.org/project/timesfm/) |  |
| [TiRex](https://huggingface.co/NX-AI/TiRex-2-fevbench) | en observación | por confirmar: el paquete tirex-ts declara NXAI Community License; los pesos TiRex-2 en Hugging Face dicen Apache-2.0 | Benchmarks de investigación; muy competitivo en GIFT-Eval y fev-bench. [1](https://pypi.org/project/tirex-ts/) [2](https://huggingface.co/NX-AI/TiRex-2-fevbench) | licencia con límites: revisar antes de usarla en una empresa. Uso en la empresa hasta confirmar la licencia del paquete. |

<a id="tabular"></a>
## ML tabular (regresión y clasificación)

`tabular` · Ganarle a un baseline en datos tabulares con buen costo de cómputo.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [LightGBM / XGBoost / CatBoost](https://lightgbm.readthedocs.io) | **recomendada** (en el framework) | MIT / Apache-2.0 / Apache-2.0 | Por defecto en tabular mediano y grande. [1](https://pypi.org/project/lightgbm/) |  |
| [AutoGluon](https://auto.gluon.ai) | **recomendada** (en el framework) | Apache-2.0 | Retador AutoML con los mismos splits (§3). [1](https://arxiv.org/abs/2504.01222) |  |
| [FLAML](https://microsoft.github.io/FLAML/) | alternativa | MIT | Un retador AutoML liviano cuando AutoGluon no cabe en el presupuesto. [1](https://pypi.org/project/flaml/) |  |
| [TabPFN-2.5](https://huggingface.co/Prior-Labs/tabpfn_2_5) | en observación | código Apache-2.0; pesos tabpfn-2.5-license-v1.1 (no comercial) | Datasets chicos (hasta ~50 mil filas y 2 mil columnas) en investigación o evaluación interna; muy fuerte sin tuning. [1](https://huggingface.co/Prior-Labs/tabpfn_2_5) [2](https://arxiv.org/abs/2511.08667) | licencia con límites: revisar antes de usarla en una empresa. Decisiones o productos comerciales sin la licencia enterprise de Prior Labs. |

<a id="hpo"></a>
## Búsqueda de hiperparámetros

`hpo` · Ajustar hiperparámetros con un presupuesto fijo y estudios reanudables.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [Optuna](https://optuna.org) | **recomendada** (en el framework) | MIT | Por defecto; es el motor de búsqueda del framework. [1](https://pypi.org/project/optuna/) |  |

<a id="explainability"></a>
## Explicabilidad

`explainability` · Explicar qué variables mueven las predicciones de un modelo.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [SHAP](https://shap.readthedocs.io) | **recomendada** | MIT | Importancias globales y locales en modelos de árboles (TreeExplainer es exacto y rápido). [1](https://pypi.org/project/shap/) |  |

<a id="causal-inference"></a>
## Inferencia causal y uplift

`causal-inference` · Medir el efecto de una acción (precio, campaña) en vez de solo predecir.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [DoWhy + EconML (PyWhy)](https://www.pywhy.org) | **recomendada** | MIT | Modelar supuestos causales explícitos y estimar efectos heterogéneos. [1](https://pypi.org/project/econml/) [2](https://pypi.org/project/dowhy/) |  |
| [CausalML](https://github.com/uber/causalml) | alternativa | Apache-2.0 | Modelos de uplift para segmentar a quién aplicar una campaña. [1](https://pypi.org/project/causalml/) |  |

<a id="local-llm"></a>
## Correr un LLM en local

`local-llm` · Usar un modelo de lenguaje sin enviar datos a una API externa.

> El catálogo mapea runtimes, no modelos; los pesos cambian cada mes. Elegir el modelo según la RAM o VRAM disponible y revisar su licencia.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [Ollama](https://ollama.com) | **recomendada** | MIT | Desarrollo; un comando para instalar y una API compatible con OpenAI en localhost. [1](https://dev.to/starmorph/local-llm-inference-in-2026-the-complete-guide-to-tools-hardware-open-weight-models-2iho) |  |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | alternativa | MIT | Solo CPU o control fino de cuantización; el mejor rendimiento en CPU. [1](https://dev.to/starmorph/local-llm-inference-in-2026-the-complete-guide-to-tools-hardware-open-weight-models-2iho) |  |
| [LM Studio](https://lmstudio.ai) | alternativa | propietaria, gratis también en el trabajo desde julio de 2025 | Interfaz gráfica para probar modelos sin terminal; usa MLX en Mac. [1](https://www.lmstudio.ai/blog/free-for-work) | cerrada, gratuita |
| [vLLM](https://docs.vllm.ai) | alternativa | Apache-2.0 | Servir un modelo a varios usuarios con GPU; es excesivo para un solo usuario. [1](https://www.sitepoint.com/local-llm-deployment-ollama-vs-vllm-vs-lm-studio-compared/) |  |
| [colibrì](https://github.com/JustVugg/colibri) | en observación | Apache-2.0 (cada modelo con su licencia) | Correr un MoE gigante (p. ej. GLM-5.2, 744B) sin GPU, transmitiendo expertos desde un SSD; se cambia velocidad por capacidad. [1](https://raw.githubusercontent.com/JustVugg/colibri/main/README.md) [2](https://ai-tldr.dev/tools/colibri/) | Trabajo interactivo; en un laptop de 25 GB va a 0.05-0.1 tokens/s en frío y el modelo ocupa ~372 GB de disco. Se describe como plataforma de investigación. |

<a id="llm-observability"></a>
## Tracing y evaluación de aplicaciones con LLM

`llm-observability` · Ver qué hace una app o agente con LLM, medir su calidad y detectar regresiones.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [MLflow Tracing y GenAI eval](https://mlflow.org/docs/latest/genai/) | **recomendada** (en el framework) | Apache-2.0 | Ya se usa MLflow; tracing con OpenTelemetry y evaluación en el mismo servidor. [1](https://mlflow.org/articles/best-open-source-llm-tracing-tools-2026/) |  |
| [Langfuse](https://langfuse.com) | alternativa | MIT (núcleo); directorios ee/ con otra licencia | Gestión de prompts y trazas para un equipo; parte de ClickHouse desde enero de 2026. [1](https://mlflow.org/articles/best-open-source-llm-tracing-tools-2026/) | Se quiere algo liviano de autohospedar (necesita Postgres, ClickHouse, Redis y MinIO). |
| [Arize Phoenix](https://phoenix.arize.com) | alternativa | Elastic-2.0 | Un solo proceso local para trazas y evals con OpenInference. [1](https://pypi.org/project/arize-phoenix/) | código visible pero licencia no OSI |
| [promptfoo](https://www.promptfoo.dev) | alternativa | MIT | Tests de regresión de prompts en CI y red teaming. [1](https://www.promptfoo.dev) |  |

<a id="llm-apps"></a>
## Extracción estructurada y agentes con LLM

`llm-apps` · Sacar datos estructurados de texto o armar un agente que usa herramientas.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [PydanticAI](https://ai.pydantic.dev) | **recomendada** | MIT | Agentes y salidas tipadas con pydantic, agnóstico del proveedor (incluye Ollama). [1](https://pypi.org/project/pydantic-ai/) |  |
| [Instructor](https://python.useinstructor.com) | alternativa | MIT | Solo extracción estructurada, sin agentes. [1](https://pypi.org/project/instructor/) |  |
| [DSPy](https://dspy.ai) | alternativa | MIT | Optimizar prompts contra una métrica en vez de escribirlos a mano. [1](https://pypi.org/project/dspy/) |  |
| [LangGraph](https://langchain-ai.github.io/langgraph/) | alternativa | MIT | Agentes con estado, ciclos y pasos humanos complejos. [1](https://pypi.org/project/langgraph/) |  |

<a id="document-parsing"></a>
## Convertir PDFs y documentos a texto o Markdown

`document-parsing` · Sacar texto, tablas y estructura de PDFs para análisis o RAG.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [Docling](https://github.com/docling-project/docling) | **recomendada** | MIT | Por defecto en la empresa; licencia limpia y corre en CPU. Menos preciso en layouts difíciles. [1](https://www.marktechpost.com/2026/07/24/datalab-marker-v2-vs-mineru-docling-and-liteparse-benchmark-breakdown/) |  |
| [Marker 2](https://github.com/datalab-to/marker) | alternativa | código Apache-2.0; pesos OpenRAIL-M modificada (gratis bajo US$5M de ingresos o financiamiento) | Máxima precisión (76% en olmOCR-bench según Datalab) con GPU. [1](https://www.marktechpost.com/2026/07/24/datalab-marker-v2-vs-mineru-docling-and-liteparse-benchmark-breakdown/) | licencia con límites: revisar antes de usarla en una empresa. Empresas sobre el umbral de ingresos sin licencia comercial. |
| [MinerU](https://github.com/opendatalab/MinerU) | alternativa | MinerU Open Source License (Apache-2.0 con condiciones) | Documentos científicos o con fórmulas; buena precisión. [1](https://www.marktechpost.com/2026/07/24/datalab-marker-v2-vs-mineru-docling-and-liteparse-benchmark-breakdown/) | licencia con límites: revisar antes de usarla en una empresa. Servicios en línea que no quieran declarar su uso o empresas sobre los umbrales. |

<a id="vector-search"></a>
## Búsqueda vectorial para RAG

`vector-search` · Guardar embeddings y buscar por similitud.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [LanceDB](https://lancedb.com) | **recomendada** | Apache-2.0 | Embebida, sin servidor, sobre archivos locales; ideal para un proyecto. [1](https://pypi.org/project/lancedb/) |  |
| [Qdrant](https://qdrant.tech) | alternativa | Apache-2.0 | Un servicio compartido con filtros y escala. [1](https://pypi.org/project/qdrant-client/) |  |

<a id="web-scraping"></a>
## Web scraping y crawling

`web-scraping` · Obtener datos de sitios web. Respetar términos de uso, robots.txt y datos personales.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [Scrapy](https://scrapy.org) | **recomendada** | BSD-3-Clause | Crawls grandes y estructurados de sitios estáticos, con colas, reintentos y pipelines. [1](https://geekflare.com/open-source/web-scraping-tools/) |  |
| [Crawl4AI](https://github.com/unclecode/crawl4ai) | **recomendada** | Apache-2.0 | Páginas a Markdown listo para LLM o RAG, autohospedado, con extracción por LLM local opcional. [1](https://dev.to/sharonbull_ca141b00035fd6/crawl4ai-vs-firecrawl-a-practical-decision-guide-for-ai-crawling-in-2026-be8) |  |
| [Playwright](https://playwright.dev/python/) | alternativa | Apache-2.0 | Sitios con JavaScript, login o interacción paso a paso. [1](https://pypi.org/project/playwright/) |  |
| [Scrapling](https://github.com/D4Vinci/Scrapling) | alternativa | BSD-3-Clause | Selectores que se adaptan cuando cambia el HTML; muy activo. [1](https://pypi.org/project/scrapling/) |  |
| [Firecrawl](https://firecrawl.dev) | alternativa | AGPL-3.0 (autohospedado) o SaaS | API administrada sin mantener navegadores ni proxies. [1](https://geekflare.com/open-source/firecrawl/) | Autohospedarlo dentro de un producto (AGPL) o enviar datos sensibles a la nube. |
| [Obscura](https://github.com/h4ckf0r0day/obscura) | en observación | Apache-2.0 | Navegador headless liviano en Rust compatible con CDP (se conecta Playwright o Puppeteer), mucho más rápido que Chrome según el autor. [1](https://raw.githubusercontent.com/h4ckf0r0day/obscura/main/README.md) [2](https://www.sourcepulse.org/projects/29759369) | Producción por ahora; tiene alrededor de dos meses, un solo mantenedor, y difiere de Chromium en CSS y APIs. Su modo stealth evade detección: usarlo solo donde el sitio lo permite. |
| [browser-use](https://github.com/browser-use/browser-use) | alternativa | MIT | Un agente LLM que navega y completa tareas cuando no hay selectores estables. [1](https://pypi.org/project/browser-use/) |  |

<a id="speech-to-text"></a>
## Transcribir audio

`speech-to-text` · Pasar llamadas, entrevistas o reuniones a texto para analizarlas.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | **recomendada** | MIT | Transcripción local en CPU o GPU con Whisper large-v3 (MIT, 99 idiomas, buen español); el ecosistema más maduro. [1](https://www.marktechpost.com/2026/07/23/best-open-speech-recognition-asr-models-in-2026-wer-languages-latency-and-license-compared/) [2](https://pypi.org/project/faster-whisper/) | Sin releases desde octubre de 2025; si se estanca, pasar a whisper.cpp. |
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) | alternativa | MIT | Solo CPU, Apple Silicon o un binario sin Python. [1](https://dev.to/jovan_chan_9500711396d4e6/faster-whisper-vs-whispercpp-vs-whisperx-2026-o29) |  |
| [Qwen3-ASR](https://huggingface.co/Qwen) | en observación | Apache-2.0 | Mejor WER que Whisper en el Open ASR Leaderboard con 52 idiomas. [1](https://www.marktechpost.com/2026/07/23/best-open-speech-recognition-asr-models-in-2026-wer-languages-latency-and-license-compared/) | Su runtime es propio y menos maduro que el de Whisper; medir en audio propio antes de cambiar. |

<a id="apps-notebooks"></a>
## Apps, demos y notebooks

`apps-notebooks` · Mostrar un resultado a negocio o explorar de forma reproducible.

| Herramienta | Estado | Licencia | Cuándo usarla | Ojo |
| --- | --- | --- | --- | --- |
| [Streamlit](https://streamlit.io) | **recomendada** | Apache-2.0 | Una app interna de datos en Python puro. [1](https://pypi.org/project/streamlit/) |  |
| [Gradio](https://www.gradio.app) | alternativa | Apache-2.0 | Demo de un modelo (entrada → salida), sobre todo con LLM, audio o imágenes. [1](https://pypi.org/project/gradio/) |  |
| [marimo](https://marimo.io) | alternativa | Apache-2.0 | Notebooks reactivos guardados como .py (diff limpio en git) que también se publican como app. [1](https://pypi.org/project/marimo/) |  |
