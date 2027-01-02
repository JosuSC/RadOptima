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

**Documentación en español, código en inglés**

- **Contexto:** el equipo trabaja en español, y las librerías del ecosistema usan inglés.
- **Decisión:** `.sdd/`, issues, PR y commits en español; identificadores de código en inglés.
- **Alternativas:** todo en español; todo en inglés.
- **Consecuencias:** el código es coherente con las librerías y la documentación resulta cómoda para el equipo.
- **Fecha:** 2026-12-20. **Estado:** aceptada.

### ADR-004

**Hydra para la configuración y MLflow local para los experimentos**

- **Contexto:** habrá muchos experimentos (métodos de incertidumbre, miembros de ensembles, semillas e hiperparámetros) que tienen que ser comparables y reproducibles (C7).
- **Decisión:**
  - Hydra, con grupos de configuración y *multirun*.
  - MLflow con almacenamiento local (`mlruns/`, fuera de git), que implementa `RunRecord` y la interfaz `RunTracker` (C7).
- **Alternativas:**
  - Hydra + Weights & Biases: requiere cuenta y enviar las métricas a su nube.
  - YAML propio + JSON o CSV: sin dependencias, pero todo el registro y las comparaciones se programan a mano.
- **Consecuencias:** no hacen falta cuentas ni nube. Como cada máquina guarda sus propias ejecuciones, los experimentos del informe final se lanzan en una sola máquina o se exportan y consolidan. Cumple lo que pide la guía (§7.4): configuración en archivos y registro de experimentos.
- **Fecha:** 2026-12-21. **Estado:** aceptada.

### ADR-005

**uv como gestor de entornos**

- **Contexto:** los resultados deben repetirse en cuatro equipos y en la CI.
- **Decisión:** uv, con las dependencias en `pyproject.toml` y las versiones exactas en `uv.lock`.
- **Alternativas:** venv + pip no requiere instalar nada, pero fijar versiones es manual; conda es más pesado, y las librerías que usamos ya se distribuyen compiladas en PyPI.
- **Consecuencias:** cada miembro instala uv una vez y ejecuta `uv sync`. PyTorch necesita configurar en uv de dónde se descarga cada variante, CPU o CUDA (T-006).
- **Fecha:** 2026-12-23. **Estado:** aceptada.

### ADR-006

**El proyecto trata la predicción de dosis 3D con estimación de incertidumbre**

- **Contexto:** el estado del arte (Sección 9) identifica cinco brechas: generalización entre sitios y cohortes, cuantificación de la incertidumbre de la predicción, evaluación del pipeline completo, combinación de aprendizaje y optimización, y agentes de decisión eficientes en datos. Su objetivo preliminar pide datos públicos (OpenKBP o GDP-HMM), una línea base reproducible (U-Net 3D) y una mejora concreta en una de esas brechas.
- **Decisión:** el proyecto aborda la **cuantificación de la incertidumbre**: predice la dosis 3D con una U-Net, estima su incertidumbre (MC Dropout, ensembles y TTA) y demuestra con métricas si esa incertidumbre es útil ([especificación](01-especificacion.md)). La [guía](../guia_incertidumbre.md) describe el flujo completo.
- **Alternativas:**
  - **Generalización:** es la frontera actual, pero su recurso público, GDP-HMM, no es accesible ([04-datos.md](04-datos.md#descartados-como-base)).
  - **Evaluación del pipeline completo:** exige matrices de influencia y un optimizador, es decir, mucho trabajo de física fuera del aprendizaje automático.
  - **Aprendizaje con optimización, o agentes de decisión:** necesitan un entorno de planificación y miles de reoptimizaciones; poco viable en el plazo.
- **Consecuencias:**
  - El objetivo preliminar del estado del arte ya describe este proyecto: no hace falta reescribirlo.
  - Basta un dataset público con dosis de referencia, sin motor de dosis.
  - La constitución recoge el principio P10: la incertidumbre se demuestra con métricas.
- **Fecha:** 2026-12-25. **Estado:** aceptada.

### ADR-007

**Dataset: OpenKBP, con su división, su cargador y sus métricas oficiales**

- **Contexto:** el proyecto necesita anatomía, prescripción y dosis de referencia de pacientes públicos, con una división que permita comparar con otros trabajos ([04-datos.md](04-datos.md)).
- **Decisión:** OpenKBP, con la división oficial 200/40/100. Se usan el cargador y el código de métricas del repositorio oficial en lugar de escribirlos desde cero.
- **Alternativas:**
  - GDP-HMM: más pacientes, sitios y técnicas, pero en la revisión del 2026-12-20 su tarjeta pedía no distribuirlo.
  - Una división propia de OpenKBP: los números dejarían de ser comparables con el desafío.
- **Consecuencias:** los resultados son comparables con el desafío OpenKBP, pero cubren un solo sitio y una sola técnica, con planes de referencia generados automáticamente. Hay que declararlo como limitación (R-07).
- **Fecha:** 2026-12-25. **Estado:** aceptada.

### ADR-008

**Arquitectura: paquete modular por etapas, con las predicciones en disco**

- **Contexto:** el flujo es lineal y caro al principio: se entrena una vez, se predice con varios métodos y se evalúa muchas veces. Además, cuatro personas tienen que trabajar en paralelo, cada una en su fase.
- **Decisión:**
  - Un paquete `radoptima` con un módulo por responsabilidad (`contracts`, `data`, `models`, `training`, `uncertainty`, `evaluation`, `reporting`, `tracking`, `entrypoints`) y una regla de dependencias por capas que verifica `import-linter` ([02-arquitectura.md](02-arquitectura.md#regla-de-dependencias)).
  - Las etapas se comunican por disco, y la evaluación solo recibe predicciones guardadas: nunca importa la red.
  - Usa Hydra, MLflow, uv, la CLI y la CI del esqueleto (T-003).
- **Alternativas:**
  - **A. Núcleo hexagonal (puertos y adaptadores).** Pensado para intercambiar datasets y servicios externos; con un solo dataset y ningún servicio externo, es mucha ceremonia sin beneficio.
  - **B. Solo notebooks.** Arranque rápido, pero poco reproducible y difícil de repartir entre cuatro personas.
  - **C. Pipeline DVC para todo.** Máxima reproducibilidad, pero aprender DVC en tres semanas no compensa con un solo dataset que se descarga una vez.
- **Consecuencias:** estructura simple y alineada con las fases de la guía. Cuando se añada PyTorch (T-006), hay que prohibir `torch` en `evaluation` y en `contracts`.
- **Fecha:** 2026-12-25. **Estado:** aceptada el 2026-12-27.

### ADR-009

**Ejes de «ir más allá»: calibración y detección de casos problemáticos (resuelve D1)**

- **Contexto:** la guía (§4.2) propone elegir uno o dos ejes, y el plazo no da para más.
- **Decisión:**
  1. **Calibración** (guía, §4.2.1): medir la cobertura de cada método y recalibrar en validación con escalado de `σ` y con predicción conformal. Es obligatorio (CA-03).
  2. **Detección de casos problemáticos** (guía, §4.2.3): AUROC de los pacientes con error alto y pruebas fuera de distribución con perturbaciones crecientes. El AUROC es obligatorio (CA-02) y las perturbaciones son aspiración (CA-06).
- **Alternativas:**
  - Incertidumbre en métricas DVH: barata y cercana al médico, pero sería un tercer eje.
  - Separar la incertidumbre aleatoria de la epistémica: obliga a cambiar la red y la pérdida, y a reentrenar.
- **Consecuencias:** los dos ejes, junto con la correlación entre error e incertidumbre, cubren las tres propiedades de una incertidumbre útil (guía, §0.4). Los otros dos quedan como trabajo futuro (T-034 y T-035, aplazadas). La red tiene una sola salida y las predicciones guardan solo `μ` y `σ` (C3).
- **Fecha:** 2026-12-25. **Estado:** aceptada.

### ADR-010

**Métodos: MC Dropout, deep ensemble y TTA, con PyTorch (resuelve D2)**

- **Contexto:** la guía (§4.1) describe cuatro métodos. Cada miembro de un ensemble cuesta un entrenamiento completo.
- **Decisión:**
  - Son obligatorios MC Dropout, deep ensemble y TTA (CA-02). Bagging y las combinaciones, solo si sobra cómputo.
  - La U-Net se escribe en PyTorch puro. MONAI se usa solo si ahorra tiempo en las transformaciones 3D.
- **Alternativas:**
  - Bagging como tercer método: exige otros M entrenamientos, y TTA ninguno.
  - La U-Net de MONAI: menos código, pero menos control sobre dónde va el dropout, que aquí es lo que se estudia.
- **Consecuencias:** se comparan tres formas distintas de generar incertidumbre con 1 + M entrenamientos, o con M si la línea base es el primer miembro del ensemble. TTA necesita más transformaciones que el volteo: con dos predicciones, `σ` es muy pobre (T-019).
- **Fecha:** 2026-12-25. **Estado:** aceptada.

### ADR-011

**Calendario: entrega de referencia el 25 de enero y meta interna el 17 (resuelve D6)**

- **Contexto:** la asignatura no ha confirmado el día exacto de la entrega, que consta de informe, código y presentación.
- **Decisión:** se toma el 25 de enero de 2027 como referencia y se mantiene el 17 de enero como meta interna para tenerlo todo terminado.
- **Alternativas:** mover también la meta interna: daría más tiempo a los experimentos, pero dejaría sin margen si la entrega se adelanta.
- **Consecuencias:** queda una semana de margen para imprevistos, repeticiones y ensayos. Si se confirma otra fecha, se registra un ADR nuevo.
- **Fecha:** 2026-12-25. **Estado:** aceptada.

### ADR-012

**El entrenamiento principal se hace en el portátil de Ronald (resuelve D3)**

- **Contexto:** la U-Net 3D necesita una GPU, y el ensemble multiplica los entrenamientos. Ronald tiene el mejor portátil del equipo, con una NVIDIA GeForce RTX 4060 Laptop de 8 GB. Una red de 4 niveles y 16 canales base, con lote de 1 y precisión mixta, debería caber; es una estimación que se comprueba en T-016.
- **Decisión:**
  - Ronald entrena la línea base y genera las predicciones de todos los métodos (T-016, T-025 y T-029).
  - Las redes del ensemble (T-021) las entrena Ronald, y se pueden repartir en Kaggle entre quienes quieran ayudar.
  - Nadie más necesita entrenar en local: los demás trabajan en CPU, con volúmenes sintéticos y con las predicciones guardadas.
- **Alternativas:**
  - **Kaggle como principal:** 16 GB de memoria y nada que instalar, pero con cuota semanal y sesiones limitadas.
  - **Google Colab gratis:** la GPU no está garantizada y la sesión se puede cortar. Queda como reserva.
- **Consecuencias:**
  - Hay que descargar una vez PyTorch con CUDA (2,0 GB) y OpenKBP (536 MB) en ese portátil.
  - Es un punto único de fallo: cada checkpoint se copia fuera del portátil en cuanto termina.
  - Los checkpoints y las predicciones no van a git: se comparten por una carpeta común del equipo.
  - Todas las redes que se comparan usan el mismo commit y la misma configuración; en el ensemble solo cambia la semilla.
- **Fecha:** 2026-12-25. **Estado:** aceptada.

### ADR-013

**Cargador y métricas de OpenKBP propios, comprobados contra los oficiales (precisa ADR-007)**

- **Contexto:** ADR-007 dice que se usan el cargador y el código de métricas oficiales en lugar de escribirlos. Al usarlos se ve que su paquete importa Keras al cargarse, que el cargador entrega lotes pensados para TensorFlow y que las métricas solo leen archivos CSV.
- **Decisión:** leer los CSV con `radoptima.data.openkbp` y calcular las métricas con `radoptima.evaluation.accuracy`, y comprobar que los dos coinciden con el código oficial. La división oficial de ADR-007 no cambia.
- **Alternativas:** usar el código oficial tal cual: obliga a instalar Keras y otras librerías, o a esquivar sus importaciones, y a pasar cada predicción por un CSV en cada época de validación.
- **Consecuencias:** menos dependencias y un solo formato en el proyecto. Los resultados siguen siendo comparables con el desafío: los volúmenes de los 340 pacientes son idénticos, vóxel a vóxel ([SPEC-005](specs/005-cargador.md)), y las métricas de los 40 pacientes de validación difieren como mucho en 4·10⁻⁶ Gy ([SPEC-008](specs/008-metricas-de-exactitud.md)).
- **Fecha:** 2026-12-25. **Estado:** aceptada el 2026-12-27.

### ADR-014

**El ensemble tiene cinco redes (resuelve D4)**

- **Contexto:** la guía pide M = 5, y M = 3 si el cómputo no alcanza. Con la configuración elegida en T-016 ([SPEC-016](specs/016-ajuste-de-la-linea-base.md)), una red tarda 2 h 17 min y usa 1,4 GB en el portátil de Ronald.
- **Decisión:**
  - M = 5, con las semillas 0 a 4. La semilla 0 es la red elegida en T-016, así que faltan cuatro: unas 9 horas.
  - Las cinco se entrenan con el commit `969c91c`, 200 épocas y sin giro: lo mismo que la configuración por defecto desde este ADR.
  - Las entrena Ronald. Kaggle queda de reserva ([ADR-012](#adr-012)).
- **Alternativas:** M = 3, que ahorra 4 h 35 min. Con tan pocas muestras, un método perfecto solo cubriría el 77 % al prometer el 95 %; con cinco, el 85 % ([SPEC-011](specs/011-calidad-de-la-incertidumbre.md)).
- **Consecuencias:** si hay retraso, se puede recortar a tres redes sin repetir nada ([orden de recorte](08-tareas.md#si-vamos-con-retraso)).
- **Fecha:** 2027-01-01. **Estado:** aceptada.

### ADR-015

**Criterios de la evaluación final (resuelve D5)**

- **Contexto:** CA-05 y CA-06 hablan de una cobertura «cercana a la nominal», de un «caso con error alto» y de una puntuación por paciente sin definirlos. Hay que fijarlos antes de mirar el test. El análisis de la validación está en [SPEC-017](specs/017-criterios-de-la-evaluacion-final.md).
- **Decisión:**
  - **Método principal:** el ensemble de cinco redes, recalibrado con `conformal`. Con él se comprueba CA-05.
  - **Cercana a la nominal:** la cobertura media por paciente del intervalo del 95 % está entre el 93 y el 99 % en el cuerpo, y es al menos del 90 % en los PTV y en los órganos.
  - **Error alto:** el 20 % de pacientes con peor *dose score*, calculado con la `μ` del propio método.
  - **Puntuación por paciente:** la `σ` media en la región válida (`body`).
  - **AUROC mayor que 0,5:** el extremo inferior de su intervalo de confianza del 95 % supera 0,5.
  - **`μ` no peor:** ni el *dose score* ni el *DVH score* empeoran con p < 0,05 (Wilcoxon con Holm) frente a la línea base.
  - **CA-06:** el Spearman medio entre `σ` y el nivel tiene su intervalo de confianza del 95 % por encima de 0 en las tres perturbaciones.
  - Todo lo demás se informa, pero no decide.
- **Alternativas:**
  - **Puntuación en los PTV y órganos:** reacciona más a un PTV desplazado, pero ordena peor a los pacientes (Spearman de 0,57 frente a 0,89 con el ensemble).
  - **El 10 o el 30 % peor:** con el 10 % quedan 4 pacientes en validación; con el 30 % el ensemble sale mejor, y cambiar por eso sería elegir el criterio que favorece.
  - **Recalibrar con `scaling`:** da intervalos un 21 % más estrechos y acierta al 95 %, pero promete un 50 % y cubre un 66 %.
  - **MC Dropout o TTA como principal:** cuestan un solo entrenamiento y empatan en AUROC, pero predicen peor la dosis y su `σ` se queda más corta.
- **Consecuencias:**
  - Con `conformal`, lo esperado en el test es un 97 %, no un 95 %: no es un fallo.
  - La dosis media predicha detecta el 20 % peor igual de bien que la `σ` (AUROC de 0,84 en validación). El informe tiene que decirlo y comparar las dos, también en el test.
  - Los modelos, las muestras y la configuración quedan congelados. Si algo falla en el test, se informa; no se vuelve a ajustar.
- **Fecha:** 2027-01-02. **Estado:** aceptada.

## Decisiones pendientes

Todas están resueltas; de D6 solo falta confirmar un detalle. Si surge otra, se anota aquí y se convierte en un ADR al decidirse.

### D1

**Ejes de «ir más allá»:** resuelta en [ADR-009](#adr-009).

### D2

**Métodos obligatorios y librerías:** resuelta en [ADR-010](#adr-010).

### D3

**Dónde entrenar:** resuelta en [ADR-012](#adr-012).

### D4

**Tamaño de los ensembles:** resuelta en [ADR-014](#adr-014).

### D5

**Umbrales de éxito y definiciones de la evaluación:** resuelta en [ADR-015](#adr-015).

### D6

**Calendario de la entrega:** resuelta en [ADR-011](#adr-011). Falta confirmar el formato del informe y la duración de la presentación.
