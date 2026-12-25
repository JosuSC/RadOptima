# Registro de decisiones

Cada decisión importante se registra como un ADR (*Architecture Decision Record*). Los ADR no se editan ni se borran: si una decisión cambia, se crea un ADR nuevo que **reemplaza** al anterior.

**Formato:** contexto, decisión, alternativas consideradas, consecuencias, fecha y estado (`propuesta`, `aceptada` o `reemplazada por ADR-xxx`).

## Decisiones aceptadas

### ADR-001

**Adoptar Spec-Driven Development con la carpeta `.sdd/`**

- **Contexto:** un equipo de cuatro personas y un asistente de IA trabajan en paralelo. Sin acuerdos escritos, el diseño se dispersa.
- **Decisión:** `.sdd/` es la fuente de verdad: especificación, contratos, metodología, prácticas, tareas y decisiones. Toda funcionalidad empieza con una spec.
- **Alternativas:** documentación informal en el README; wiki de GitHub.
- **Consecuencias:** más trabajo de redacción al principio, a cambio de menos retrabajo y menos discusiones repetidas. La documentación viaja con el código.
- **Fecha:** 2026-12-20. **Estado:** aceptada.

### ADR-002

**Flujo de ramas: una rama por miembro, PR a `main` y solo Josué fusiona**

- **Contexto:** varias personas trabajan a la vez y `main` debe funcionar siempre.
- **Decisión:**
  - Cada miembro trabaja en su propia rama: Josué y Claude en `josue-feature`, y cada compañero en la que él mismo cree y nombre.
  - Todo entra a `main` por pull request; solo Josué aprueba y fusiona, con *merge commit*.
  - La regla se cumple por acuerdo y con la plantilla de PR, sin protección de rama en GitHub.
- **Alternativas:** commits directos a `main`; revisión por cualquier compañero; protección de rama en GitHub.
- **Consecuencias:** historial limpio y trazable. Josué es el punto de control, y por eso un posible cuello de botella si se ausenta.
- **Fecha:** 2026-12-20. **Estado:** aceptada. El detalle está en [07-flujo-git.md](07-flujo-git.md).

### ADR-003

**Hipótesis 2: vía (ii), un agente que decide los parámetros del optimizador**

- **Contexto:** el estado del arte identifica tres vías: (i) predecir la dosis, (ii) decidir los parámetros del optimizador y (iii) sustituir el optimizador.
- **Decisión:** el proyecto sigue la vía (ii): pesos, objetivos y ángulos, imitando o superando al planificador.
- **Alternativas:** la vía (i) tiene más datos públicos, pero está muy explorada; la vía (iii) depende más de simuladores físicos.
- **Consecuencias:**
  - Se necesita un entorno con matriz de influencia, no solo planes finales ([04-datos.md](04-datos.md)).
  - Hay que reescribir el «Objetivo preliminar» de la Sección 9 del estado del arte (T-003).
- **Fecha:** 2026-12-20. **Estado:** aceptada.

### ADR-004

**Documentación en español, código en inglés**

- **Contexto:** el equipo trabaja en español, y las librerías del ecosistema usan inglés.
- **Decisión:** `.sdd/`, issues, PR y commits en español; identificadores de código en inglés.
- **Alternativas:** todo en español; todo en inglés.
- **Consecuencias:** el código es coherente con las librerías y la documentación resulta cómoda para el equipo.
- **Fecha:** 2026-12-20. **Estado:** aceptada.

### ADR-005

**Estilo arquitectónico: núcleo hexagonal + pipeline de datos con DVC**

- **Contexto:**
  - El bucle agente → optimizador → evaluador se repite miles de veces y tiene que ser rápido y fácil de testear.
  - El dataset todavía no está elegido (D2).
  - La preparación de datos es cara (descargas de varios GB, matrices de influencia, submuestreos) y debe ser reproducible.
- **Decisión:**
  - Un paquete Python, `radoptima`, con arquitectura hexagonal: capas `domain`, `ports`, `application`, `adapters`, `agents` y `entrypoints`, con la regla de dependencias de [02-arquitectura.md](02-arquitectura.md#regla-de-dependencias).
  - Un pipeline DVC solo para los datos (`fetch`, `canonicalize`, `downsample`, `features`, `splits`).
  - Los casos canónicos se guardan en HDF5.
- **Alternativas:**
  - **A. Monolito modular sin pipeline.** Más simple, pero los datos se preparan con scripts sueltos y se pierde reproducibilidad justo donde más cuesta.
  - **B. Todo el proyecto como pipeline DAG.** Máxima reproducibilidad, pero el entrenamiento queda como una etapa enorme y se itera más lento.
  - **C. Servicio «TPS» desacoplado.** Imita un TPS real y escala a varias máquinas, pero exige infraestructura excesiva para un curso.
- **Consecuencias:** el equipo tiene que aprender DVC; la regla de dependencias se vigila con `import-linter`; y los puertos dejan abierto el camino hacia C.
- **Fecha:** 2026-12-21. **Estado:** aceptada.

### ADR-006

**Optimizador doble: una referencia exacta y una versión rápida**

- **Contexto:** a resolución completa, cada reoptimización tarda minutos en un portátil (R-01), y el aprendizaje por refuerzo necesita miles.
- **Decisión:** el puerto `Optimizer` tiene dos implementaciones:
  - `CvxpyReferenceOptimizer` (CVXPY con Clarabel o SCS): exacto. Es el oráculo de los tests y verifica los planes que se reportan en el informe final.
  - `TorchProjectedGradientOptimizer` (PyTorch con matrices dispersas, en CPU o GPU, con *warm start* y diferenciable): el que se usa para entrenar.
  - Un contrato de equivalencia, con tolerancias ε en `S` y δ en el DVH, obliga a la versión rápida a coincidir con la referencia ([C4](03-contratos.md#c4-optimizer)).
  - Se implementa por fases: primero la referencia (T-008) y después la rápida (T-015), si la prueba de factibilidad (T-004) la justifica.
- **Alternativas:**
  - Solo CVXPY: más simple, pero limita mucho el refuerzo.
  - Reutilizar el optimizador del dataset: arranque rápido, pero ata el núcleo al dataset elegido.
- **Consecuencias:** hay que construir y validar un solver propio. A cambio, el bucle se acelera y se abre la puerta a métodos diferenciables.
- **Seguimiento (2026-12-24):** T-004 justifica la versión rápida. SCS tarda más de 240 s por plan, y la GPU, entre 0,8 y 6 s en lotes de 16 ([SPEC-002](specs/002-factibilidad.md#7-resultados)). El solver de referencia pasa de T-008 a T-024.
- **Fecha:** 2026-12-21. **Estado:** aceptada.

### ADR-007

**Hydra para la configuración y MLflow local para los experimentos**

- **Contexto:** habrá muchos experimentos (agentes, solvers, datasets, semillas) que tienen que ser comparables y reproducibles (C8).
- **Decisión:**
  - Hydra, con grupos de configuración y *multirun*.
  - MLflow con almacenamiento local (`mlruns/`, fuera de git), que implementa `RunRecord` (C8) y el puerto `RunTracker` (P6).
- **Alternativas:**
  - Hydra + Weights & Biases: requiere cuenta y enviar las métricas a su nube.
  - YAML propio + JSON: sin dependencias, pero todo el registro y las comparaciones se programan a mano.
- **Consecuencias:** no hacen falta cuentas ni nube. Como cada máquina guarda sus propias ejecuciones, los experimentos del informe final se lanzan en una sola máquina o se exportan y consolidan.
- **Fecha:** 2026-12-21. **Estado:** aceptada.

### ADR-008

**Paralelismo multiproceso en una sola máquina**

- **Contexto:** el entrenamiento necesita muchos episodios, y cada uno exige varias reoptimizaciones.
- **Decisión:**
  - Entornos vectorizados en subprocesos (Gymnasium o `SubprocVecEnv` de Stable-Baselines3).
  - Cada worker carga su caso desde el Case Store mapeado en memoria.
  - Si hay GPU, el solver rápido resuelve lotes de casos.
- **Alternativas:**
  - Ray distribuido: solo compensa si hay acceso a un clúster.
  - Secuencial: más fácil de depurar, pero demasiado lento.
- **Consecuencias:** se escala solo dentro de una máquina. Si algún día hace falta más, el puerto `Optimizer` permite pasar a un servicio o a Ray sin tocar a los agentes.
- **Fecha:** 2026-12-21. **Estado:** aceptada.

### ADR-009

**Paradigma: buscar y aprender (resuelve D1)**

- **Contexto:** quedan menos de cuatro semanas. No hay pesos humanos públicos, y PortPy trae el plan de referencia pero no los pesos con los que se obtuvo.
- **Decisión:** dos pasos.
  1. **Buscar:** una búsqueda bayesiana encuentra, para cada paciente de entrenamiento, los pesos θ* que maximizan la puntuación `S`.
  2. **Aprender:** un modelo aprende a predecir θ* a partir de la anatomía. Con un paciente nuevo propone θ de una vez y, si hace falta, lo refina con pocas reoptimizaciones.
- **Alternativas:**
  - Refuerzo (DQN o PPO): lo más parecido a Shen 2020, pero exige miles de reoptimizaciones y mucho ajuste de la recompensa.
  - Solo búsqueda bayesiana: no aprende de un paciente a otro.
  - Agente con LLM: no hay que entrenarlo, pero suele depender de una API comercial y es difícil de reproducir.
- **Consecuencias:**
  - La búsqueda es a la vez línea base (B2) y maestra del modelo. Solo genera etiquetas con pacientes de entrenamiento (P7).
  - «Imitar» pasa a significar imitar a la búsqueda, no a un planificador humano, y así se declara al informar.
  - La acción de `PlanningEnv` (C6) está pensada para refuerzo. En T-009 se revisa para aceptar un θ completo.
- **Fecha:** 2026-12-23. **Estado:** aceptada.

### ADR-010

**Dataset: PortPy como único dataset (resuelve D2)**

- **Contexto:** con este plazo no da tiempo a mantener dos adaptadores.
- **Decisión:** PortPy. TROTS se mide en T-004, pero no se integra.
- **Alternativas:** TROTS trae pesos por paciente, pero unos 105 pacientes repartidos en 6 protocolos; OpenKBP-Opt tiene referencias sintéticas; esperar a T-004 retrasaría el adaptador.
- **Consecuencias:**
  - Se trabaja con unas decenas de pacientes, porque los 329 no caben en los equipos disponibles.
  - La licencia CC BY-NC 4.0 limita el uso al ámbito académico y prohíbe redistribuir los datos.
  - Los puertos se mantienen: otro dataset sigue costando solo un adaptador (QA-3).
- **Fecha:** 2026-12-23. **Estado:** aceptada.

### ADR-011

**Plazo y alcance: solo pesos y umbrales, con la arquitectura completa (resuelve D3 y D5)**

- **Contexto:** la entrega es en menos de un mes. El equipo de referencia tiene una GPU de 6 GB, 32 GB de RAM, 8 núcleos y 134 GB libres en disco.
- **Decisión:**
  - El agente decide pesos y umbrales. Los ángulos de haz quedan fuera: usamos los que eligió el planificador.
  - La arquitectura v1 se mantiene completa, con DVC incluido.
- **Alternativas:** incluir los ángulos multiplica por más de cinco la descarga de cada paciente; aligerar la arquitectura (aplazar DVC) ahorraba aprendizaje a costa de reproducibilidad.
- **Consecuencias:** cada fase deja algo que se puede entregar. Aprender DVC en pocas semanas es un riesgo asumido (R-08). Falta la fecha exacta de entrega.
- **Fecha:** 2026-12-23. **Estado:** aceptada.

### ADR-012

**uv como gestor de entornos (resuelve D6)**

- **Contexto:** los resultados deben repetirse en cuatro equipos y en la CI.
- **Decisión:** uv, con las dependencias en `pyproject.toml` y las versiones exactas en `uv.lock`.
- **Alternativas:** venv + pip no requiere instalar nada, pero fijar versiones es manual; conda es más pesado, y las librerías que usamos ya se distribuyen compiladas en PyPI.
- **Consecuencias:** cada miembro instala uv una vez y ejecuta `uv sync`. Stable-Baselines3 deja de hacer falta (ADR-009). Optuna y Typer se confirman al implementarlos.
- **Fecha:** 2026-12-23. **Estado:** aceptada.

### ADR-013

**Los criterios dosis-volumen se evalúan, no se optimizan**

- **Contexto:** el contrato C3 admitía objetivos `dvh`, y C4 prometía el óptimo exacto con CVXPY. Las restricciones dosis-volumen no son convexas, así que esa garantía era falsa.
- **Decisión:** el optimizador solo recibe funciones convexas. Los criterios dosis-volumen se usan para puntuar el plan (C5), y el agente los persigue de forma indirecta, a través de los pesos.
- **Alternativas:**
  - Aproximación convexa (CVaR): da control directo, pero es más estricta que el criterio real. PortPy ya la implementa, así que queda como primera ampliación si hace falta.
  - Admitirlos solo en el solver rápido: se perdería la referencia exacta que lo valida.
- **Consecuencias:** el solver de referencia vuelve a ser un juez fiable. Coincide con las plantillas de PortPy, que optimizan términos cuadráticos y comprueban los criterios dosis-volumen después.
- **Fecha:** 2026-12-23. **Estado:** aceptada.

### ADR-014

**La puntuación `S` mide el porcentaje de dosis permitida que gasta cada órgano (T-005)**

- **Contexto:** la búsqueda necesita una nota que distinga entre planes. En T-004, la tarjeta clínica de PortPy apenas lo hizo (87,3 puntos la plantilla y 87,5 el mejor de 64 planes) y los 64 planes de pulmón cumplieron los 15 criterios.
- **Decisión:** `S` es 100 menos el porcentaje medio del límite que gasta cada órgano, menos un castigo por cada límite incumplido, con todos los planes escalados a la misma dosis en el tumor. La fórmula exacta está en [SPEC-003](specs/003-puntuacion.md).
- **Alternativas:**
  - Tarjeta clínica de PortPy: más fácil de defender, pero se satura y no hay una para nuestra pauta de próstata. Queda como medida secundaria en pulmón.
  - Contar los criterios cumplidos: la más fácil de explicar, pero no distingue cuando se cumplen todos.
- **Consecuencias:** hay que justificar la fórmula en el informe y publicar también los criterios cumplidos y el DVH.
- **Fecha:** 2026-12-24. **Estado:** aceptada.

### ADR-015

**Las descargas y los cálculos pesados se hacen en Google Colab**

- **Contexto:** cada paciente ocupa entre 0,2 y 0,9 GB y nuestra red va de 0,1 a 0,9 MB/s. 60 pacientes (unos 33 GB) serían entre 10 y 90 horas de descarga.
- **Decisión:** un cuaderno en `notebooks/` clona el repositorio en Colab, baja los datos de la fuente oficial y calcula allí con la GPU gratuita. Solo vuelven los resultados, que pesan unos KB. El mismo código funciona en local.
- **Alternativas:**
  - Kaggle: sigue trabajando con el equipo apagado, pero exige verificar un teléfono. Queda como opción para la búsqueda larga.
  - Seguir en local: no depende de terceros, pero la red lo hace inviable para 60 pacientes.
- **Consecuencias:** Colab no garantiza la GPU y sus sesiones duran 12 horas como máximo, así que el trabajo se divide por paciente y se puede reanudar. Los datos no se copian a Drive ni se comparten, por la licencia.
- **Fecha:** 2026-12-24. **Estado:** aceptada.

### ADR-016

**La hipótesis 2 incluye igualar o superar el plan de referencia ECHO**

- **Contexto:** la hipótesis hablaba de imitar o superar «al planificador». No encontramos datos públicos con pesos elegidos por personas: PortPy usa los mismos para todos los pacientes de un protocolo, y los de TROTS vienen de un sistema automático.
- **Decisión:** la hipótesis promete tres cosas: mejorar la plantilla, igualar o superar el plan ECHO y necesitar menos reoptimizaciones que las reglas. Precisa [ADR-003](#adr-003) con lo decidido en [ADR-009](#adr-009) y [ADR-011](#adr-011).
- **Alternativas:**
  - Compararse solo con la plantilla: más seguro, pero deja débil la palabra «superar».
  - Imitar a una persona: no hay datos de sus pesos. Lo único humano en PortPy son los ángulos, que quedan fuera por plazo y descarga.
- **Consecuencias:**
  - La línea base B3 (T-023) pasa a ser imprescindible.
  - Hay que hacer justa la comparación (riesgo R-11).
  - Si el agente no iguala a ECHO, la hipótesis se rechaza en parte y se informa así (P4).
- **Fecha:** 2026-12-24. **Estado:** aceptada.

### ADR-017

**El éxito del proyecto se mide en dos niveles**

- **Contexto:** ECHO es un planificador automático de uso clínico, mucho más difícil de igualar que la plantilla. En los ocho pacientes medidos en T-004, el mejor de 64 planes subió `S` en todos, pero solo redujo los criterios incumplidos en tres.
- **Decisión:** es obligatorio mejorar la `S` de la plantilla sin incumplir más criterios. Igualar o superar a ECHO es una aspiración ([criterios](01-especificacion.md#6-criterios-de-aceptación-del-proyecto)).
- **Alternativas:**
  - Exigir también ECHO: un buen agente podría contar como fracaso.
  - Exigir más criterios cumplidos que la plantilla: en los dos pacientes de pulmón medidos, la plantilla ya no incumplía ninguno.
- **Consecuencias:** el informe da los dos resultados por separado. Los umbrales numéricos se fijan antes de mirar el test.
- **Fecha:** 2026-12-24. **Estado:** aceptada.

## Decisiones pendientes

Vienen del análisis del 2026-12-20. Cada una se convierte en un ADR cuando se decide (T-002). El 2026-12-23 Josué cerró todas menos D4; el equipo las revisa en el pull request.

### D1

**Paradigma de aprendizaje:** resuelta en [ADR-009](#adr-009).

### D2

**Entorno principal (dataset):** resuelta en [ADR-010](#adr-010).

### D3

**Alcance de las acciones:** resuelta en [ADR-011](#adr-011).

### D4

**Sitio anatómico**

Opciones en PortPy:
- **Próstata:** menos órganos de riesgo y comparable con Shen 2020. Proviene de la colección «Prostate-Anatomical-Edge-Cases», así que hay que revisar si son anatomías atípicas.
- **Pulmón:** 200 pacientes y más variabilidad.

**En curso (2026-12-24):** Josué pidió medir cuatro pacientes más por sitio antes de elegir, porque tres no bastan. Se sortearon, con semilla 0, del grupo oficial de entrenamiento: pulmón 13, 69, 121 y 130; próstata 54, 65, 68 y 103 ([SPEC-002](specs/002-factibilidad.md#77-respuestas-y-recomendaciones)).

**Contornos disponibles** en los pacientes de entrenamiento oficiales (sin contorno, ese órgano no se puede proteger ni puntuar):

| | Pulmón | Próstata |
|---|---|---|
| Pacientes con todos los órganos del protocolo | 79 de 159 | 94 de 103 |
| Lo que más falta | Corazón (en 80) y esófago (en 20) | Algún fémur (en 7 como mucho) y recto (en 2) |

### D5

**Recursos y plazo:** resuelta en [ADR-011](#adr-011). La entrega será entre el 18 y el 23 de enero de 2027 y consta de informe, código y presentación; falta el día exacto.

### D6

**Stack y gestor de entornos:** resuelta en [ADR-012](#adr-012).
