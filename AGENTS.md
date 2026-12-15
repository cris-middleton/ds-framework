# AGENTS.md — desarrollo del framework `dscard`

Estas reglas valen para cualquier agente de código (Claude Code, GitHub Copilot CLI u otro).
El `AGENTS.md` que reciben los proyectos creados con `dscard init` vive en
`src/dscard/project_template/AGENTS.md` y es otro.

- La fuente de verdad es `docs/SPEC.md`. Antes de cada sesión, léelo y sigue su §0.
- Implementa por sesiones, en el orden de §15, sin adelantar funcionalidades de versiones posteriores (§14).
- Si algo del SPEC es ambiguo, contradictorio o inviable, pregunta antes de implementar y registra la decisión en §18.
- Código tipado y probado. Toda regla nueva lleva un test que la hace fallar.
- Todo artefacto JSON se escribe y se lee a través de `src/dscard/schemas.py`; un cambio en un esquema sube su versión y actualiza las skills que lo leen.
- Las skills de `src/dscard/project_template/.claude/skills/` cumplen las reglas de compatibilidad de §11.3 (deben funcionar igual en Claude Code y en Copilot); `tests/test_skills.py` lo verifica.
- Nunca agregues datos, nombres, reglas ni código de una empresa. Los ejemplos usan solo datasets públicos.

## Comandos

```bash
uv sync --extra forecast --extra challenger   # núcleo + forecasting + retador FLAML + dev
uv run ruff check . && uv run ruff format --check .
uv run pytest --cov
```
