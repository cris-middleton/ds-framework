# ds-framework (`dsf`)

Framework de data science: desde una pregunta de negocio y un dataset tabular hasta una
decisión de modelo justificada (modelo elegido o "no hace falta ML", comparado contra
baselines, la solución actual y un AutoML retador, en un holdout intocable).

La especificación completa está en [docs/SPEC.md](docs/SPEC.md).

## Instalación (desarrollo)

```bash
uv sync
uv run dsf --help
```

## Uso

```bash
dsf init reposicion-quincenal     # estructura + problem card + capa de Claude Code
cd reposicion-quincenal
dsf validate                      # valida el card (esquema + reglas §7)
dsf approve 1                     # Gate 1: encuadre
dsf status                        # en qué etapa está el proyecto y qué gate falta
```

Ejemplos de cards en [`examples/`](examples/).
