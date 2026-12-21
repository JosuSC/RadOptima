# Tareas

Fuente única del backlog. Cada pull request cita su tarea (`T-xxx`) y actualiza aquí su estado.

**Estados:** `pendiente` · `en curso` · `bloqueada` · `en revisión` · `hecha`

| ID | Tarea | Estado | Responsable | Depende de | Spec / referencia |
|---|---|---|---|---|---|
| T-001 | Crear la carpeta `.sdd/`, la plantilla de PR y el flujo de ramas | en revisión | Josué + Claude | — | [ADR-001](09-decisiones.md#adr-001), [ADR-002](09-decisiones.md#adr-002) |
| T-002 | Tomar las decisiones D1–D6 | pendiente | Equipo | — | [Decisiones pendientes](09-decisiones.md#decisiones-pendientes) |
| T-003 | Reescribir el «Objetivo preliminar» (Sección 9) del estado del arte para la vía (ii) | pendiente | Sin asignar | T-002 | `Estado_del_Arte_Equipo8.pdf` |
| T-004 | Prueba de factibilidad: 2–3 pacientes de PortPy y el paquete de Hígado de TROTS; medir el tiempo por optimización y el tamaño real | pendiente | Sin asignar | — | [Riesgos R-01 y R-02](01-especificacion.md#7-riesgos) |
| T-005 | Protocolo de evaluación: criterios clínicos por sitio y definición de la puntuación `S` | pendiente | Sin asignar | T-002 | [C2](03-contratos.md#c2-clinicalcriterion), [C5](03-contratos.md#c5-evaluator) |
| T-006 | Esqueleto del repositorio: `src/`, `tests/`, `configs/`, `.gitignore`, entorno de Python, pre-commit y CI | pendiente | Sin asignar | T-002 (D6) | [Estructura del repositorio](02-arquitectura.md#estructura-del-repositorio-propuesta) |
| T-007 | Adaptador del dataset elegido a `Case` | pendiente | Sin asignar | T-002, T-006 | [C1](03-contratos.md#c1-case) |
| T-008 | Optimizador y evaluador | pendiente | Sin asignar | T-005, T-007 | [C4](03-contratos.md#c4-optimizer), [C5](03-contratos.md#c5-evaluator) |
| T-009 | Entorno `PlanningEnv` | pendiente | Sin asignar | T-008 | [C6](03-contratos.md#c6-planningenv) |
| T-010 | Líneas base B0–B3 | pendiente | Sin asignar | T-009 | [Metodología](05-metodologia.md) |
| T-011 | Agente por imitación (PI-1) | pendiente | Sin asignar | T-009 | [Metodología](05-metodologia.md) |
| T-012 | Agente que supera la referencia (PI-2), con refuerzo o búsqueda bayesiana según D1 | pendiente | Sin asignar | T-010, T-011 | [Metodología](05-metodologia.md) |
| T-013 | Evaluación final, análisis estadístico y redacción | pendiente | Sin asignar | T-012 | [Protocolo](05-metodologia.md#protocolo) |

## Cómo usar este archivo

- Una tarea nueva recibe el siguiente ID libre; los IDs no se reutilizan.
- Quien toma una tarea se pone como responsable y la marca `en curso` en su rama.
- Las tareas grandes se dividen, y cada subtarea recibe su propio ID.
