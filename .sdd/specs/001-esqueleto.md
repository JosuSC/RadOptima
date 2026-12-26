# SPEC-001: esqueleto del repositorio

| Campo | Valor |
|---|---|
| Estado | `implementada` |
| Autor(es) | Josué, Ronald + Claude |
| Fecha | 2026-12-25 |
| Tareas | T-003 |
| Contratos afectados | Ninguno: implementa la interfaz `RunTracker` de C7 |

## 1. Contexto y motivación

El equipo va a programar en paralelo. Hace falta un paquete instalable, con los módulos de la [arquitectura](../02-arquitectura.md) ya marcados y una CI que avise si alguien rompe algo.

## 2. Comportamiento esperado

- `uv sync --extra cpu` deja el mismo entorno en cualquier equipo; con GPU de NVIDIA se usa `--extra cuda`.
- `uv run pytest`, `uv run ruff check .` y `uv run lint-imports` comprueban el código en segundos y sin datos reales.
- `uv run radoptima config seed=1` muestra la configuración completa de Hydra con los cambios pedidos.
- Cada PR a `main` ejecuta lo mismo en Linux y Windows.

## 3. Fuera de alcance

PyTorch y las librerías de las fases (T-006), carga de datos (T-009), red (T-014), entrenamiento (T-015), métricas (T-013 y T-023) y métodos de incertidumbre (T-018 a T-020 y T-024).

## 4. Contratos afectados

Ninguno. Los contratos se validan al crear los objetos: un `PatientSample` mal formado no llega a existir.

## 5. Criterios de aceptación

- [x] CA-1: los tests, el lint y las reglas entre capas pasan en local.
- [x] CA-2: una importación prohibida entre capas hace fallar `lint-imports`.
- [x] CA-3: `RunTracker` guarda configuración, commit, métricas y artefactos en local.
- [x] CA-4: la CI pasa en Linux y Windows (comprobado en el pull request de T-004).

## 6. Plan técnico

- Dependencias del paquete en `dependencies` y herramientas de desarrollo en el grupo `dev` (por defecto).
- MLflow guarda en SQLite dentro de `mlruns/` y se instala en su versión reducida (`mlflow-skinny`). La interfaz web se abre aparte (ver el [README](../../README.md)).

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-003 | Esqueleto | Josué, Ronald + Claude |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| Alguien trabaja sin `pre-commit` | La CI repite las comprobaciones |

## 9. Verificación

Tests de contrato y de integración, y una importación prohibida introducida a propósito para comprobar que la regla la detecta.

## 10. Referencias

[ADR-004](../09-decisiones.md#adr-004), [ADR-005](../09-decisiones.md#adr-005), [ADR-008](../09-decisiones.md#adr-008).
