# ds-framework (`dscard`)

Framework de data science: desde una pregunta de negocio y un dataset tabular hasta una
decisión de modelo justificada (modelo elegido o "no hace falta ML", comparado contra
baselines, la solución actual y un AutoML retador, en un holdout intocable).

La especificación completa está en [docs/SPEC.md](docs/SPEC.md). Estado: v0.1 en desarrollo
(forecasting multiserie).

Funciona con Claude Code y con GitHub Copilot (CLI, VS Code y cloud agent): las reglas para
el agente están en [AGENTS.md](AGENTS.md) y la capa IA se describe en la §11 del SPEC.

## Instalación

```bash
uv sync --extra forecast --extra challenger   # núcleo + forecasting + retador FLAML
uv sync --extra autogluon                     # opcional: retador AutoGluon TimeSeries (pesado)
uv run dscard --help
```

## Uso

```bash
dscard init reposicion-quincenal     # estructura + problem card + AGENTS.md + skills
cd reposicion-quincenal
# encuadre: abrir `claude` o `copilot` en la carpeta y usar /frame-problem
dscard validate
dscard approve 1                     # Gate 1 (solo en una terminal interactiva)
dscard run                           # audit + eda; se detiene en el Gate 2 (/review-eda)
dscard approve 2
dscard run                           # features → baselines → búsqueda → ensemble → evaluación (CV)
# iterar con /next-iteration hasta cumplir acceptance
dscard evaluate --final              # holdout, una vez (terminal interactiva); registra el modelo final
dscard report                        # model_card.md + borrador de decision.md (/decision-memo)
dscard approve 3                     # Gate 3
dscard status --json                 # etapa actual y gates pendientes
```

`dscard approve` y `dscard evaluate --final` los corre siempre una persona: piden escribir el
nombre del proyecto y no corren sin terminal, así que un agente no puede aprobar gates ni
mirar el holdout.

## Herramientas por desafío

`dscard tools` responde "¿qué uso para esto?" fuera del flujo del card: scraping, LLM en local,
lectura de PDFs, serving, monitoreo, etc. Es un catálogo curado con licencia, estado y
evidencia de cada herramienta ([docs/TOOLBOX.md](docs/TOOLBOX.md), SPEC §11.9).

```bash
dscard tools                         # desafíos y la herramienta recomendada en cada uno
dscard tools web-scraping            # detalle de un desafío
dscard tools --search pdf --json     # búsqueda, en JSON para agentes
```

Para actualizarlo (por ejemplo con los proyectos de un video nuevo) se usa la skill
`update-toolbox` del repo y `python scripts/check_toolbox.py --write-docs`.

Ejemplos: [`examples/m5`](examples/m5) (forecasting, de punta a punta) y
[`examples/adult`](examples/adult) (card de clasificación; tabular llega en la v0.2).

## Desarrollo

Ver [AGENTS.md](AGENTS.md). `uv run ruff check . && uv run pytest --cov`.
