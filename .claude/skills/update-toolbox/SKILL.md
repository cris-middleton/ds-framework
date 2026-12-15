---
name: update-toolbox
description: Revisa novedades (releases, benchmarks, listas de proyectos como las descripciones de videos de AI Search) y propone cambios al catálogo de herramientas por desafío de dscard. Usar al mantener el framework, cuando alguien pega links de proyectos nuevos o cuando `dscard tools --json` avisa que el catálogo está viejo.
---

# Actualizar el catálogo de herramientas

Esta skill es para quien mantiene el repo del framework, no para un proyecto. El catálogo vive en
`src/dscard/toolbox.yaml`, su esquema en `src/dscard/schemas.py` (`Toolbox`) y su vista legible
en `docs/TOOLBOX.md`. Las reglas están en `docs/SPEC.md` §11.9.

## 1. Juntar candidatos

- Usar lo que la persona entregue: links, una lista pegada (por ejemplo la descripción de un
  video del canal de YouTube AI Search) o un desafío concreto ("¿qué uso para leer PDFs?").
- Si no entrega nada, revisar el estado actual: `python scripts/check_toolbox.py` lista los
  paquetes sin releases recientes y `dscard tools --json` dice la fecha de revisión.

## 2. Filtrar

Quedarse solo con lo que resuelve un desafío de un data scientist que construye soluciones
(datos, modelos, MLOps, LLM aplicados, scraping, documentos, apps). Descartar generación de
video, imagen, música, 3D o robótica salvo que la persona pida una categoría para eso. Decir en
una línea cuántos links se descartaron y por qué.

## 3. Verificar cada candidato

Con búsqueda web actual, nunca de memoria:

1. Qué es exactamente y qué desafío resuelve.
2. Licencia del código **y** de los pesos o modelos, por separado. Clasificar en `open`,
   `open-core`, `restricted`, `source-available` o `proprietary-free`.
3. Madurez: fecha de la última release (PyPI o GitHub), antigüedad del repo, mantenedores.
4. Evidencia comparativa independiente (benchmark, paper, comparación de terceros). Si la única
   fuente es el autor o un competidor, decirlo.

## 4. Clasificar

- Una herramienta nueva entra como `watch` con su `avoid_when`, salvo evidencia comparativa
  fuerte y licencia `open` u `open-core`.
- Un `pick` cambia solo con evidencia comparativa y licencia `open` u `open-core`.
- `avoid` para lo abandonado (sin releases en más de un año) o con problemas conocidos.
- Si una herramienta no cabe en ningún desafío, proponer el desafío nuevo (id en minúsculas con
  guiones, título y problema) en vez de forzarla.

## 5. Proponer y aplicar

1. Mostrar a la persona una tabla con: herramienta, desafío, estado propuesto, licencia y la
   evidencia. Esperar su confirmación antes de editar.
2. Editar `src/dscard/toolbox.yaml` y poner la fecha de hoy en `reviewed`.
3. Regenerar la vista y validar: `python scripts/check_toolbox.py --write-docs` y
   `uv run pytest tests/test_toolbox.py`.
4. Si cambió un `pick`, agregar una fila al final del registro de §18 de `docs/SPEC.md` con la
   fecha, el cambio y la evidencia.
