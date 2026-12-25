# Tareas

Fuente única del backlog. El orden y las fechas están en la [lista de tareas](../docs/Tareas.md). Cada pull request cita su tarea (`T-xxx`) y actualiza aquí su estado.

**Estados:** `pendiente` · `en curso` · `bloqueada` · `en revisión` · `hecha` · `dividida`

| ID | Tarea | Estado | Responsable | Depende de | Spec / referencia |
|---|---|---|---|---|---|
| T-001 | Crear la carpeta `.sdd/`, la plantilla de PR y el flujo de ramas | hecha | Josué + Claude | — | [ADR-001](09-decisiones.md#adr-001), [ADR-002](09-decisiones.md#adr-002) |
| T-002 | Tomar las decisiones D1–D6 (falta D4, que depende de T-004) | en curso | Josué + Claude | — | [Decisiones pendientes](09-decisiones.md#decisiones-pendientes) |
| T-003 | Reescribir el «Objetivo preliminar» (Sección 9) del estado del arte para la vía (ii) | en revisión | Josué + Claude | T-002 | [Propuesta de texto](estado-del-arte-seccion-9.md) |
| T-004 | Prueba de factibilidad: 2–3 pacientes de PortPy y el paquete de Hígado de TROTS; medir el tiempo por optimización y el tamaño real | en revisión | Josué + Claude | — | [SPEC-002](specs/002-factibilidad.md), [Riesgos R-01 y R-02](01-especificacion.md#7-riesgos) |
| T-005 | Protocolo de evaluación: criterios clínicos por sitio y definición de la puntuación `S` | hecha | Josué + Claude | T-002 | [SPEC-003](specs/003-puntuacion.md), [C2](03-contratos.md#c2-clinicalcriterion), [C5](03-contratos.md#c5-evaluator) |
| T-006 | Esqueleto del repositorio según la arquitectura v1: paquete hexagonal (`src/radoptima/`), Hydra, MLflow, DVC, `.gitignore`, entorno de Python, pre-commit y CI con `import-linter` | hecha | Josué + Claude | T-002 (D6) | [SPEC-001](specs/001-esqueleto.md), [Estructura del repositorio](02-arquitectura.md#12-estructura-del-repositorio), [ADR-005](09-decisiones.md#adr-005) |
| T-007 | Adaptador de PortPy a `Case` | pendiente | Sin asignar | T-019 | [C1](03-contratos.md#c1-case), [P1–P2](03-contratos.md#puertos), [Pipeline de datos](02-arquitectura.md#6-vista-del-pipeline-de-datos) |
| T-008 | Evaluador clínico: DVH, métricas y puntuación `S` | pendiente | Sin asignar | T-019 | [SPEC-003](specs/003-puntuacion.md), [C5](03-contratos.md#c5-evaluator) |
| T-009 | Entorno `PlanningEnv`, revisado para aceptar un θ completo | pendiente | Sin asignar | T-008, T-015 | [C6](03-contratos.md#c6-planningenv), [ADR-008](09-decisiones.md#adr-008) |
| T-010 | Líneas base B0 (plantilla) y B1 (reglas) | pendiente | Sin asignar | T-009 | [Metodología](05-metodologia.md) |
| T-011 | Modelo que predice θ a partir de la anatomía (PI-1) | pendiente | Sin asignar | T-028, T-034 | [Metodología](05-metodologia.md) |
| T-012 | Refinar la predicción con pocas reoptimizaciones y compararla con la referencia (PI-2) | pendiente | Sin asignar | T-011, T-026 | [Metodología](05-metodologia.md) |
| T-013 | Evaluación final, análisis estadístico y redacción: dividida en T-029, T-030, T-031 y T-035 | dividida | — | — | [Protocolo](05-metodologia.md#protocolo) |
| T-014 | Definir la arquitectura v1 (ADR-005 a ADR-008) | hecha | Josué + Claude | — | [02-arquitectura.md](02-arquitectura.md) |
| T-015 | Solver rápido en PyTorch, por lotes en GPU (T-004 confirma que es necesario) | pendiente | Sin asignar | T-019 | [ADR-006](09-decisiones.md#adr-006), [C4](03-contratos.md#c4-optimizer) |
| T-016 | Proteger los datos con `.gitignore` | hecha | Josué + Claude | — | [P5](00-constitucion.md), [Reglas de datos](04-datos.md#reglas-de-manejo-de-datos) |
| T-017 | Corregir C3 y C4: los objetivos dosis-volumen no son convexos | hecha | Josué + Claude | — | [ADR-013](09-decisiones.md#adr-013), [C3](03-contratos.md#c3-planparameters-θ) |
| T-018 | Prueba de límites: medir si ajustar los límites de dosis, además de los pesos, mejora más los planes | pendiente | Sin asignar | — | [SPEC-002](specs/002-factibilidad.md#75-cuánto-importan-los-pesos), [C3](03-contratos.md#c3-planparameters-θ) |
| T-019 | Ampliar los contratos: posición de los vóxeles en `Case`, volumen por vóxel y parte calculada en `Structure`, y `optimize_batch` en `Optimizer` | en revisión | Josué + Claude | — | [C1](03-contratos.md#c1-case), [C4](03-contratos.md#c4-optimizer) |
| T-020 | `ExperimentRunner` y comandos de la CLI, con registro en MLflow | pendiente | Sin asignar | T-007, T-008, T-015 | [C8](03-contratos.md#c8-runrecord), [ADR-007](09-decisiones.md#adr-007) |
| T-021 | Almacén de casos en HDF5 | pendiente | Sin asignar | T-019 | [P2](03-contratos.md#puertos) |
| T-022 | Pipeline DVC y división fija de pacientes en entrenamiento, validación y test | pendiente | Sin asignar | T-007, T-021 | [Pipeline de datos](02-arquitectura.md#6-vista-del-pipeline-de-datos) |
| T-023 | Línea base B3: plan de referencia ECHO, con una comparación justa (R-11) | pendiente | Sin asignar | T-007, T-008 | [Líneas base](05-metodologia.md#líneas-base) |
| T-024 | Solver de referencia con CVXPY | pendiente | Sin asignar | T-019 | [C4](03-contratos.md#c4-optimizer), [ADR-006](09-decisiones.md#adr-006) |
| T-025 | Tests de equivalencia entre los dos solvers | pendiente | Sin asignar | T-015, T-024 | [C4](03-contratos.md#c4-optimizer) |
| T-026 | Búsqueda bayesiana de pesos por paciente (B2) | pendiente | Sin asignar | T-019 | [ADR-009](09-decisiones.md#adr-009) |
| T-027 | Cuaderno de Colab para la búsqueda, reanudable por paciente | pendiente | Sin asignar | T-007, T-008, T-015, T-026 | [ADR-015](09-decisiones.md#adr-015) |
| T-028 | Rasgos anatómicos: volúmenes, solapes y distancias | pendiente | Sin asignar | T-019 | [C6](03-contratos.md#c6-planningenv) |
| T-029 | Análisis estadístico: Wilcoxon, Holm y tamaño del efecto | pendiente | Sin asignar | — | [Protocolo](05-metodologia.md#protocolo) |
| T-030 | Tablas y figuras a partir de los registros | pendiente | Sin asignar | T-020 | [Métricas](05-metodologia.md#métricas) |
| T-031 | Ejecución final sobre los pacientes de test, una sola vez | pendiente | Sin asignar | T-010, T-012, T-023 | [Protocolo](05-metodologia.md#protocolo) |
| T-032 | Ablaciones | pendiente | Sin asignar | T-011 | [Protocolo](05-metodologia.md#protocolo) |
| T-033 | Revisar y fusionar los pull requests del equipo | pendiente | Josué | — | [Flujo de git](07-flujo-git.md) |
| T-034 | Búsqueda sobre unos 60 pacientes de entrenamiento | pendiente | Sin asignar | T-022, T-027 | [ADR-009](09-decisiones.md#adr-009), [ADR-015](09-decisiones.md#adr-015) |
| T-035 | Informe final | pendiente | Sin asignar | T-031 | [Lista de tareas](../docs/Tareas.md) |
| T-036 | Presentación | pendiente | Sin asignar | T-035 | [Lista de tareas](../docs/Tareas.md) |

## Cómo usar este archivo

- Una tarea nueva recibe el siguiente ID libre; los IDs no se reutilizan.
- Quien toma una tarea se pone como responsable y la marca `en curso` en su rama.
- Las tareas grandes se dividen, y cada subtarea recibe su propio ID.

## Si vamos con retraso

El 3 de enero se comprueba si las piezas de la fase 1 están listas. Si no, se recorta en este orden, para llegar siempre con un proyecto completo:

1. Ablaciones (T-032).
2. Entorno `PlanningEnv` (T-009): la búsqueda y el modelo no lo necesitan, y B0 y B1 se ejecutarían sin él.
3. Pacientes de la búsqueda (T-034): de 60 a 40.
4. Refinamiento (T-012).

No se recorta el evaluador, el solver, la búsqueda, el modelo, la comparación con ECHO, la evaluación en test ni el informe.
