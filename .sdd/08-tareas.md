# Tareas

Fuente única del backlog. Cada pull request cita su tarea (`T-xxx`) y actualiza aquí su estado.

**Estados:** `pendiente` · `en curso` · `bloqueada` · `en revisión` · `hecha`

| ID | Tarea | Estado | Responsable | Depende de | Spec / referencia |
|---|---|---|---|---|---|
| T-001 | Crear la carpeta `.sdd/`, la plantilla de PR y el flujo de ramas | hecha | Josué + Claude | — | [ADR-001](09-decisiones.md#adr-001), [ADR-002](09-decisiones.md#adr-002) |
| T-002 | Tomar las decisiones D1–D6 (falta D4, que depende de T-004) | en curso | Josué + Claude | — | [Decisiones pendientes](09-decisiones.md#decisiones-pendientes) |
| T-003 | Reescribir el «Objetivo preliminar» (Sección 9) del estado del arte para la vía (ii) | en revisión | Josué + Claude | T-002 | [Propuesta de texto](../docs/estado-del-arte-seccion-9.md) |
| T-004 | Prueba de factibilidad: 2–3 pacientes de PortPy y el paquete de Hígado de TROTS; medir el tiempo por optimización y el tamaño real | en revisión | Josué + Claude | — | [SPEC-002](specs/002-factibilidad.md), [Riesgos R-01 y R-02](01-especificacion.md#7-riesgos) |
| T-005 | Protocolo de evaluación: criterios clínicos por sitio y definición de la puntuación `S` | en revisión | Josué + Claude | T-002 | [SPEC-003](specs/003-puntuacion.md), [C2](03-contratos.md#c2-clinicalcriterion), [C5](03-contratos.md#c5-evaluator) |
| T-006 | Esqueleto del repositorio según la arquitectura v1: paquete hexagonal (`src/radoptima/`), Hydra, MLflow, DVC, `.gitignore`, entorno de Python, pre-commit y CI con `import-linter` | en revisión | Josué + Claude | T-002 (D6) | [SPEC-001](specs/001-esqueleto.md), [Estructura del repositorio](02-arquitectura.md#12-estructura-del-repositorio), [ADR-005](09-decisiones.md#adr-005) |
| T-007 | Adaptador del dataset elegido a `Case` y etapas DVC (`fetch`, `canonicalize`, `downsample`, `features`, `splits`) | pendiente | Sin asignar | T-002, T-006 | [C1](03-contratos.md#c1-case), [P1–P2](03-contratos.md#puertos), [Pipeline de datos](02-arquitectura.md#6-vista-del-pipeline-de-datos) |
| T-008 | Solver de referencia (CVXPY) y evaluador clínico | pendiente | Sin asignar | T-005, T-007 | [C4](03-contratos.md#c4-optimizer), [C5](03-contratos.md#c5-evaluator), [ADR-006](09-decisiones.md#adr-006) |
| T-009 | Entorno `PlanningEnv` y entornos vectorizados en multiproceso | pendiente | Sin asignar | T-008 | [C6](03-contratos.md#c6-planningenv), [ADR-008](09-decisiones.md#adr-008) |
| T-010 | Líneas base B0–B3 | pendiente | Sin asignar | T-009 | [Metodología](05-metodologia.md) |
| T-011 | Modelo que predice θ a partir de la anatomía (PI-1) | pendiente | Sin asignar | T-010 | [Metodología](05-metodologia.md) |
| T-012 | Refinar la predicción con pocas reoptimizaciones y compararla con la referencia (PI-2) | pendiente | Sin asignar | T-011 | [Metodología](05-metodologia.md) |
| T-013 | Evaluación final, análisis estadístico y redacción | pendiente | Sin asignar | T-012 | [Protocolo](05-metodologia.md#protocolo) |
| T-014 | Definir la arquitectura v1 (ADR-005 a ADR-008) | hecha | Josué + Claude | — | [02-arquitectura.md](02-arquitectura.md) |
| T-015 | Solver rápido en PyTorch, por lotes en GPU, y tests de equivalencia con la referencia (T-004 confirma que es necesario) | pendiente | Sin asignar | T-004, T-008 | [ADR-006](09-decisiones.md#adr-006), [C4](03-contratos.md#c4-optimizer) |
| T-016 | Proteger los datos con `.gitignore` | hecha | Josué + Claude | — | [P5](00-constitucion.md), [Reglas de datos](04-datos.md#reglas-de-manejo-de-datos) |
| T-017 | Corregir C3 y C4: los objetivos dosis-volumen no son convexos | hecha | Josué + Claude | — | [ADR-013](09-decisiones.md#adr-013), [C3](03-contratos.md#c3-planparameters-θ) |

## Cómo usar este archivo

- Una tarea nueva recibe el siguiente ID libre; los IDs no se reutilizan.
- Quien toma una tarea se pone como responsable y la marca `en curso` en su rama.
- Las tareas grandes se dividen, y cada subtarea recibe su propio ID.
