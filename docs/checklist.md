# Lista de pendientes hasta la entrega

> **Punto de partida:** 24 de diciembre de 2026. **Entrega:** entre el 18 y el 23 de enero de 2027. **Meta interna:** todo cerrado el 17 de enero.

- Quién hace cada cosa y en qué orden está en [reparto-de-tareas.md](reparto-de-tareas.md).
- El estado oficial de cada tarea y sus especificaciones están en [08-tareas.md](../.sdd/08-tareas.md).
- **Marca tu casilla en el mismo pull request que termina la tarea.** Toca solo tus líneas, para evitar conflictos.
- Tamaño: **S** pequeña (1 punto), **M** mediana (2), **L** grande (3).

## Ya hecho

Decisiones del proyecto (menos el sitio), arquitectura, esqueleto del código con pruebas automáticas, prueba de factibilidad, fórmula de la puntuación `S` y cuaderno de Colab.

## Fase 0: arranque (24 al 27 de diciembre)

- [ ] **T-002** Elegir el sitio anatómico: pulmón o próstata (decisión D4) — Josué
- [ ] **T-019** Ampliar los contratos: posición y volumen de los vóxeles, y varios planes por llamada al solver — Josué · S
- [ ] Confirmar el día exacto de entrega y qué se entrega: formato del informe, presentación, código — Josué
- [ ] Aceptar la invitación al repositorio, crear la rama propia desde `main` y pasar las pruebas en local — todos
- [ ] Comprobar que Colab da GPU con la cuenta propia — todos
- [ ] Validar en equipo los [criterios de éxito del proyecto](../.sdd/01-especificacion.md#6-criterios-de-aceptación-del-proyecto) — todos

## Fase 1: piezas por separado (28 de diciembre al 3 de enero)

Cada pieza se construye y se prueba con el caso sintético de `tests/conftest.py`, sin esperar a las demás.

- [ ] **T-018** Prueba de límites: ¿mejora más el plan si también se ajustan los límites de dosis? — Josué · S
- [ ] **T-015** Solver rápido en GPU, por lotes — Josué · L
- [ ] **T-007** Adaptador de PortPy: del dataset a un `Case` — Ronald · L
- [ ] **T-021** Almacén de casos en HDF5 — Ronald · M
- [ ] **T-008** Evaluador clínico: DVH, métricas y puntuación `S` — Jery · M
- [ ] **T-024** Solver de referencia con CVXPY — Jery · M
- [ ] **T-026** Búsqueda bayesiana de pesos por paciente (línea base B2) — Alex · L
- [ ] **T-028** Rasgos anatómicos: volúmenes, solapes y distancias — Raidel · M
- [ ] **T-003** Actualizar la sección 9 del estado del arte y pasarla al documento original — Raidel · S

> **Hito 1 (3 de enero):** todas las piezas están en `main` y sus pruebas pasan.

## Fase 2: integración y búsqueda (4 al 9 de enero)

- [ ] **T-020** Lanzador de experimentos y comandos de la CLI — Josué · M
- [ ] **T-022** Pipeline de datos con DVC y división en entrenamiento, validación y test — Ronald · M
- [ ] **T-025** Tests de equivalencia entre los dos solvers — Jery · S
- [ ] **T-027** Cuaderno de Colab para la búsqueda, reanudable por paciente — Alex · S
- [ ] **T-009** Entorno `PlanningEnv` — Alex · M
- [ ] **T-011** Modelo que predice los pesos a partir de la anatomía — Raidel · L

> **Hito 2 (6 de enero):** un paciente real recorre todo el camino, del dataset a la puntuación.

- [ ] **T-034** Búsqueda sobre unos 60 pacientes de entrenamiento, 12 por persona:
  - [ ] Lote 1 — Josué · S
  - [ ] Lote 2 — Ronald · S
  - [ ] Lote 3 — Jery · S
  - [ ] Lote 4 — Alex · S
  - [ ] Lote 5 — Raidel · S

> **Hito 3 (9 de enero):** están los mejores pesos de cada paciente de entrenamiento.

## Fase 3: modelo y resultados (10 al 14 de enero)

- [ ] **T-010** Líneas base B0 (plantilla) y B1 (reglas) — Alex · M
- [ ] **T-023** Línea base B3: plan de referencia ECHO — Ronald · M
- [ ] **T-012** Refinar la predicción con pocas reoptimizaciones — Raidel · M
- [ ] **T-029** Análisis estadístico: Wilcoxon, Holm y tamaño del efecto — Jery · M
- [ ] **T-030** Tablas y figuras a partir de los registros — Jery · M
- [ ] Congelar el modelo y la configuración antes de mirar el test — todos
- [ ] **T-031** Ejecución final sobre los pacientes de test, una sola vez — Alex · S
- [ ] **T-032** Ablaciones: qué aporta cada componente — Raidel · S

> **Hito 4 (14 de enero):** los resultados finales están completos.

## Fase 4: informe y entrega (15 al 17 de enero)

- [ ] **T-035** Informe, una sección por persona:
  - [ ] Introducción, conclusiones y montaje del documento — Josué · M
  - [ ] Datos y preparación — Ronald · M
  - [ ] Evaluación y resultados — Jery · M
  - [ ] Optimización, búsqueda y líneas base — Alex · M
  - [ ] Modelo, ablaciones y limitaciones — Raidel · M
- [ ] **T-036** Presentación, si la piden: cada quien prepara su parte — todos
- [ ] Verificar los planes del informe con la matriz completa y el solver de referencia — Josué y Jery
- [ ] Regenerar todos los resultados desde cero en un equipo distinto — Ronald
- [ ] Revisión cruzada: cada quien lee la sección de otro — todos
- [ ] Comprobar que el repositorio no contiene datos ni claves — Josué
- [ ] Última fusión en `main` y etiqueta de versión `v1.0` — Josué

> **Hito 5 (17 de enero):** proyecto cerrado. Del 18 al 23 queda margen para imprevistos.

## Durante todo el proyecto

- [ ] **T-033** Revisar y fusionar los pull requests en menos de un día — Josué · M

## Si vamos con retraso

Se recorta en este orden, para llegar siempre con un proyecto completo:

1. Ablaciones (T-032).
2. Entorno `PlanningEnv` (T-009): la búsqueda y el modelo no lo necesitan.
3. Pacientes de la búsqueda: de 60 a 40.
4. Refinamiento (T-012).

**No se recorta:** evaluador, solver, búsqueda, modelo, evaluación en test e informe.
