# SPEC-001: esqueleto del repositorio

| Campo | Valor |
|---|---|
| Estado | `implementada` |
| Autor(es) | Josué + Claude |
| Fecha | 2026-12-23 |
| Tareas | T-006 |
| Contratos afectados | Ninguno: implementa los tipos de C1–C5 y los puertos P1–P6 en la versión v0.2 |

## 1. Contexto y motivación

Cinco personas van a programar en paralelo. Hace falta un paquete instalable, con las capas de la [arquitectura](../02-arquitectura.md) ya marcadas y una CI que avise si alguien rompe algo.

## 2. Comportamiento esperado

- `uv sync` deja el mismo entorno en cualquier equipo.
- `uv run pytest`, `uv run ruff check .` y `uv run lint-imports` comprueban el código en segundos y sin datos reales.
- `uv run radoptima config seed=1` muestra la configuración completa de Hydra con los cambios pedidos.
- Cada PR a `main` ejecuta lo mismo en Linux y Windows.

## 3. Fuera de alcance

Adaptador de datos (T-007), evaluador (T-008), entorno (T-009), solver rápido (T-015), etapas DVC (T-022) y solver de referencia (T-024).

## 4. Contratos afectados

Ninguno. Los contratos se validan al crear los objetos: un `Case` mal formado no llega a existir.

## 5. Criterios de aceptación

- [x] CA-1: los tests, el lint y las reglas entre capas pasan en local.
- [x] CA-2: una importación prohibida entre capas hace fallar `lint-imports`.
- [x] CA-3: `RunTracker` guarda configuración, commit, métricas y artefactos en local.
- [x] CA-4: la CI pasa en Linux y Windows (comprobado en el pull request del 2026-12-24).

## 6. Plan técnico

- Dependencias por grupos: `dev` (por defecto), `data` (DVC) y `feasibility` (PortPy). Así la CI solo instala lo que usa.
- MLflow guarda en SQLite dentro de `mlruns/` y se instala en su versión reducida (`mlflow-skinny`). La interfaz web se abre aparte (ver el [README](../../README.md)).

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-006 | Esqueleto | Josué + Claude |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| Alguien trabaja sin `pre-commit` | La CI repite las comprobaciones |

## 9. Verificación

Tests de contrato y de integración, y una importación prohibida introducida a propósito para comprobar que la regla la detecta.

## 10. Referencias

[ADR-005](../09-decisiones.md#adr-005), [ADR-007](../09-decisiones.md#adr-007), [ADR-012](../09-decisiones.md#adr-012).
