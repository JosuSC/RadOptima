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

### ADR-013

**Los criterios dosis-volumen se evalúan, no se optimizan**

- **Contexto:** el contrato C3 admitía objetivos `dvh`, y C4 prometía el óptimo exacto con CVXPY. Las restricciones dosis-volumen no son convexas, así que esa garantía era falsa.
- **Decisión:** el optimizador solo recibe funciones convexas. Los criterios dosis-volumen se usan para puntuar el plan (C5), y el agente los persigue de forma indirecta, a través de los pesos.
- **Alternativas:**
  - Aproximación convexa (CVaR): da control directo, pero es más estricta que el criterio real. PortPy ya la implementa, así que queda como primera ampliación si hace falta.
  - Admitirlos solo en el solver rápido: se perdería la referencia exacta que lo valida.
- **Consecuencias:** el solver de referencia vuelve a ser un juez fiable. Coincide con las plantillas de PortPy, que optimizan términos cuadráticos y comprueban los criterios dosis-volumen después.
- **Fecha:** 2026-12-23. **Estado:** aceptada.

## Decisiones pendientes

Vienen del análisis del 2026-12-20. Cada una se convierte en un ADR cuando se decide (T-002).

### D1

**Paradigma de aprendizaje**

| Opción | A favor | En contra |
|---|---|---|
| Imitar (supervisado) | Barato y estable | No hay pesos humanos públicos: las etiquetas salen de TROTS o de la optimización inversa, y los pesos no son identificables |
| Superar (refuerzo o búsqueda) | No necesita etiquetas; replica a Shen 2020 | Cada paso es una reoptimización, así que miles de episodios resultan caros |
| Híbrido | Cubre «imitar o superar», y la imitación acelera el refuerzo | Más trabajo |
| Agente con LLM | No hay que reentrenar | Depende de una API comercial. En la tarea de OpenGray, un modelo local de 8B acertó entre el 32 y el 44 % frente al 92 % del modelo comercial |

**Recomendación:** el híbrido. Refuerzo solo si T-004 muestra que el bucle es rápido; si no, búsqueda bayesiana.

### D2

**Entorno principal (dataset)**

| Opción | A favor | En contra |
|---|---|---|
| PortPy | Cubre pesos y ángulos, con una decisión humana real y un plan de referencia clínico; 329 pacientes | Descarga pesada; optimización lenta si no se submuestrea |
| OpenKBP-Opt + OpenGray | Menos ingeniería; comparable con un benchmark de 2026 | Sin ángulos; solo cabeza y cuello; referencias sintéticas |
| TROTS | Pesos y prioridades explícitos; CC BY 4.0 | ≈ 105 pacientes repartidos en 6 protocolos; MATLAB/HDF5; sin ángulos |

**Recomendación:** PortPy como dataset principal y TROTS como segundo dominio, con OpenKBP-Opt + OpenGray como plan B. Ver [04-datos.md](04-datos.md).

### D3

**Alcance de las acciones**

**Recomendación:** la fase 1 con pesos y umbrales y la fase 2 con ángulos. Los ángulos multiplican la descarga (72 haces en PortPy) y el espacio de acciones.

### D4

**Sitio anatómico**

Opciones en PortPy:
- **Próstata:** menos órganos de riesgo y comparable con Shen 2020. Proviene de la colección «Prostate-Anatomical-Edge-Cases», así que hay que revisar si son anatomías atípicas.
- **Pulmón:** 200 pacientes y más variabilidad.

**Recomendación:** decidir después de T-004.

### D5

**Recursos y plazo**

Datos necesarios: GPU disponible, disco libre, ancho de banda y fecha de entrega. De ellos dependen cuántos pacientes se descargan y si el refuerzo es viable.

### D6

**Stack y gestor de entornos**

Los ADR-005 a ADR-008 la resuelven en parte (el stack completo está en [02-arquitectura.md](02-arquitectura.md#13-stack)). Falta:
- decidir el gestor de entornos: uv, conda o venv + pip;
- confirmar, al implementarlos, Stable-Baselines3 (refuerzo), Optuna (búsqueda bayesiana) y Typer (CLI).
