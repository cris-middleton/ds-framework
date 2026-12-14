# ds-framework (`dsf`)

Framework de data science: desde una pregunta de negocio y un dataset tabular hasta una
decisión de modelo justificada (modelo elegido o "no hace falta ML", comparado contra
baselines, la solución actual y un AutoML retador, en un holdout intocable).

La especificación completa está en [docs/SPEC.md](docs/SPEC.md). Estado: v0.1 en desarrollo
(forecasting multiserie).

## Instalación

```bash
uv sync --extra forecast --extra challenger   # núcleo + forecasting + retador FLAML
uv sync --extra autogluon                     # opcional: retador AutoGluon TimeSeries (pesado)
uv run dsf --help
```

## Uso

```bash
dsf init reposicion-quincenal     # estructura + problem card + skills de Claude Code
cd reposicion-quincenal
# encuadre con /frame-problem en Claude Code, o editando problem_card.yaml
dsf validate && dsf approve 1     # Gate 1
dsf run                           # audit + eda; se detiene en el Gate 2 (/review-eda)
dsf approve 2
dsf run                           # features → baselines → búsqueda → ensemble → evaluación (CV)
# iterar con /next-iteration hasta cumplir acceptance
dsf evaluate --final              # holdout, una vez; reentrena y registra el modelo final
dsf report                        # model_card.md + borrador de decision.md (/decision-memo)
dsf approve 3                     # Gate 3
dsf status                        # etapa actual y gates pendientes
```

Ejemplos: [`examples/m5`](examples/m5) (forecasting, de punta a punta) y
[`examples/adult`](examples/adult) (card de clasificación; tabular llega en la v0.2).

## Desarrollo

Ver [CLAUDE.md](CLAUDE.md). `uv run ruff check . && uv run pytest --cov`.
