# Tareas

Todo lo que hay que hacer hasta la entrega final, en orden. La entrega es entre el **18 y el 23 de enero de 2027** y la meta es terminar el **17 de enero**. Las fechas de cada fase son orientativas.

- Marca la casilla en el mismo pull request que termina la tarea.
- El detalle de cada tarea (`T-xxx`) está en [08-tareas.md](../.sdd/08-tareas.md). Quien empiece una se anota allí, para que no la hagan dos a la vez.

## Hecho

- [x] Escribir el estado del arte
- [x] **T-001** Crear la documentación del proyecto (`.sdd/`), el flujo de ramas y la plantilla de pull request
- [x] **T-014** Definir la arquitectura
- [x] **T-016** Proteger los datos para que nunca se suban a git
- [x] Decidir el método, el dataset, el alcance, las herramientas y el plazo (parte de T-002)
- [x] **T-006** Crear el esqueleto del código, con pruebas automáticas en Linux y Windows
- [x] **T-017** Corregir los contratos: los objetivos dosis-volumen solo se evalúan
- [x] Redactar el borrador de la nueva sección 9 del estado del arte (parte de T-003)
- [x] Prueba de factibilidad: tiempo por plan, tamaño de los datos y cuánto importan los pesos (parte de T-004)
- [x] **T-005** Definir la puntuación `S` de un plan
- [x] Precisar la hipótesis 2 y decidir cuándo el proyecto es un éxito
- [x] Preparar el cuaderno de Google Colab para medir pacientes
- [x] Medir cinco de los ocho pacientes extra: pulmón 130 y próstata 54, 65, 68 y 103

## Fase 0: cerrar las decisiones (hasta el 27 de diciembre)

- [ ] Confirmar el día exacto de entrega, el formato del informe y la duración de la presentación
- [ ] Preparar el entorno de cada integrante: acceso al repositorio, rama propia, pruebas en local y GPU en Colab
- [ ] **T-004** Terminar la prueba de factibilidad: medir en Colab pulmón 13, 69 y 121, y proponer el sitio anatómico
- [ ] **T-002** Elegir el sitio anatómico: pulmón o próstata
- [ ] Fijar los umbrales numéricos de los [criterios de éxito](../.sdd/01-especificacion.md#6-criterios-de-aceptación-del-proyecto)
- [ ] **T-003** Revisar la nueva sección 9 y pasarla al documento original del estado del arte
- [ ] **T-019** Ampliar los contratos: posición y volumen de los vóxeles, y varios planes por llamada al solver
- [ ] **T-018** Prueba de límites: ver si conviene ajustar también los límites de dosis, además de los pesos

## Fase 1: construir las piezas (28 de diciembre al 3 de enero)

- [ ] **T-007** Adaptador de PortPy: convertir un paciente del dataset en un `Case`
- [ ] **T-021** Almacén de casos en HDF5
- [ ] **T-008** Evaluador clínico: DVH, métricas y puntuación `S`
- [ ] **T-024** Solver de referencia con CVXPY
- [ ] **T-015** Solver rápido en GPU, por lotes
- [ ] **T-025** Comprobar que los dos solvers dan resultados equivalentes
- [ ] **T-026** Búsqueda bayesiana de pesos por paciente (línea base B2)
- [ ] **T-028** Rasgos anatómicos: volúmenes, solapes y distancias
- [ ] Decidir el 3 de enero si hay que [recortar el alcance](../.sdd/08-tareas.md#si-vamos-con-retraso)

## Fase 2: unirlas y buscar los mejores pesos (4 al 9 de enero)

- [ ] **T-020** Lanzador de experimentos y comandos de la CLI, con registro en MLflow
- [ ] **T-022** Pipeline de datos con DVC y división fija en entrenamiento, validación y test
- [ ] **T-027** Cuaderno de Colab para la búsqueda, que se pueda reanudar
- [ ] Probar el camino completo con un paciente real, del dataset a la puntuación
- [ ] **T-034** Ejecutar la búsqueda sobre unos 60 pacientes de entrenamiento

## Fase 3: modelo y resultados (10 al 14 de enero)

- [ ] **T-011** Entrenar el modelo que predice los pesos a partir de la anatomía
- [ ] **T-012** Refinar la predicción con pocas reoptimizaciones
- [ ] **T-032** Ablaciones: medir qué aporta cada componente
- [ ] **T-009** Entorno `PlanningEnv`
- [ ] **T-010** Líneas base B0 (plantilla) y B1 (reglas)
- [ ] **T-023** Línea base B3: plan de referencia ECHO, comparado de forma justa con los nuestros
- [ ] **T-029** Preparar el análisis estadístico: Wilcoxon, Holm y tamaño del efecto
- [ ] **T-030** Preparar las tablas y figuras que salen de los registros
- [ ] Congelar el modelo y la configuración antes de mirar el test
- [ ] **T-031** Ejecución final sobre los pacientes de test, una sola vez y con tres semillas como mínimo
- [ ] Verificar los planes del informe con la matriz completa y el solver de referencia

## Fase 4: informe y entrega (15 al 17 de enero)

- [ ] **T-035** Escribir el informe:
  - [ ] Introducción
  - [ ] Datos y preparación
  - [ ] Optimización, búsqueda y líneas base
  - [ ] Modelo y ablaciones
  - [ ] Evaluación y resultados
  - [ ] Limitaciones y conclusiones
- [ ] Regenerar todos los resultados desde cero en otro equipo
- [ ] Revisar el informe completo entre todos
- [ ] **T-036** Preparar y ensayar la presentación
- [ ] Comprobar que el repositorio no contiene datos de pacientes ni claves
- [ ] **T-033** Revisar y fusionar los últimos pull requests en `main` (se hace durante todo el proyecto)
- [ ] Crear la versión `v1.0`
- [ ] **Entregar el proyecto**
