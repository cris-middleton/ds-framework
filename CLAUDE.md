# ds-framework — reglas para desarrollar el framework

Este archivo es para quien desarrolla `dsf`. El `CLAUDE.md` que reciben los proyectos
creados con `dsf init` vive en `src/dsf/project_template/CLAUDE.md` y es otro.

- `docs/SPEC.md` es la fuente de verdad. Seguir su §0: implementar por sesiones (§15), no
  adelantar funcionalidades de versiones futuras (§14), y ante ambigüedad preguntar y
  registrar la decisión en §18.
- Código tipado y probado. Toda regla nueva lleva un test que la hace fallar.
- Todo artefacto JSON se escribe y se lee a través de `src/dsf/schemas.py`. Un cambio en un
  esquema sube su `schema_version` y actualiza las skills que lo leen.
- Ningún dato, nombre ni regla de empresa. Los ejemplos usan solo datasets públicos.

## Comandos

```bash
uv sync                      # núcleo + dev
uv sync --extra forecast     # + statsforecast, mlforecast, LightGBM, XGBoost, CatBoost
uv run ruff check . && uv run ruff format --check .
uv run pytest --cov
```
