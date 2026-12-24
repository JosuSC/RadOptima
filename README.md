# RadOptima
🧠 Harnessing Machine Learning and Mathematical Optimization to revolutionize radiotherapy planning — delivering precision where it matters most, protecting healthy tissues, and pushing the boundaries of personalized cancer treatment. 🧬🎯

## Documentación del proyecto

Toda la especificación está en [`.sdd/`](.sdd/README.md), siguiendo *Spec-Driven Development*: constitución, especificación, arquitectura, contratos, datos, metodología, buenas prácticas, flujo de git, tareas y decisiones.

**Plan de trabajo:** [lista de pendientes](docs/checklist.md) y [reparto de tareas](docs/reparto-de-tareas.md).

## Cómo contribuir

- `main` es la rama estable: **nunca** se hacen commits directos.
- Cada miembro trabaja en su propia rama y abre un pull request a `main` cuando su trabajo está completo y funcionando.
- Solo Josué aprueba y fusiona los pull requests.

Los detalles están en [`.sdd/07-flujo-git.md`](.sdd/07-flujo-git.md).

## Puesta en marcha

Hace falta [uv](https://docs.astral.sh/uv/getting-started/installation/) (en Windows: `winget install astral-sh.uv`) y Python 3.11 o superior.

```bash
uv sync                       # crea el entorno con las versiones exactas
uv run pre-commit install     # activa las comprobaciones antes de cada commit
```

| Para | Comando |
|---|---|
| Ejecutar los tests | `uv run pytest` |
| Revisar el estilo | `uv run ruff check .` y `uv run ruff format .` |
| Comprobar las reglas entre capas | `uv run lint-imports` |
| Ver la configuración de un experimento | `uv run radoptima config seed=1` |
| Ver los experimentos registrados | `uvx mlflow@3.19.0 ui --backend-store-uri sqlite:///mlruns/mlflow.db` |

Los datos de pacientes van en `data/` y nunca se suben a git (ver [`.sdd/04-datos.md`](.sdd/04-datos.md)).

## Calcular en la nube

Los cálculos pesados se hacen en Google Colab, para no descargar los datos por nuestra red ([ADR-015](.sdd/09-decisiones.md#adr-015)):

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JosuSC/RadOptima/blob/josue-feature/notebooks/2026-12-24_josue_t004-nube.ipynb) Mejora de los planes al cambiar los pesos (T-004)
