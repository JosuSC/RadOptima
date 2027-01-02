# Contratos entre módulos

> **Versión v0.11 (borrador), 2027-01-02.** Los identificadores van en inglés y las descripciones en español ([ADR-003](09-decisiones.md#adr-003)).

Un contrato define **qué** intercambian dos módulos, no **cómo** se implementa. Los tests de los contratos están en `tests/contracts/`, y cada implementación nueva añade los suyos.

| ID | Contrato | Lo produce | Lo usa |
|---|---|---|---|
| C1 | `PatientSample` | `data` | `training`, `uncertainty`, `evaluation`, `reporting` |
| C2 | Tensor de entrada y salida de la red | `data` | `models`, `training`, `uncertainty` |
| C3 | `DosePrediction` | `uncertainty` | `evaluation`, `reporting` |
| C4 | `UncertaintyMethod` | `uncertainty` | `entrypoints` |
| C5 | `Recalibrator` | `uncertainty` | `entrypoints` |
| C6 | Métricas | `evaluation` | `reporting`, `training` |
| C7 | `RunRecord` y `RunTracker` | `tracking` | `entrypoints` |

## Convenciones generales

- **Unidades:** dosis en Gy, tamaño de vóxel en mm y volúmenes en cm³. Dentro de la red se trabaja normalizado, pero todo lo que sale de `uncertainty` está en Gy.
- **Rejilla:** todos los volúmenes de un paciente comparten la forma de OpenKBP (128 × 128 × 128) y el orden de ejes de su cargador oficial. El eje **izquierda–derecha es el segundo** (`axis=1`), y la parótida derecha está en los índices menores.
- **Nombres de estructuras:** los de OpenKBP: `PTV70`, `PTV63`, `PTV56`, `Brainstem`, `SpinalCord`, `RightParotid`, `LeftParotid`, `Esophagus`, `Larynx` y `Mandible`, iguales que en su código oficial.
- **Identificadores de paciente:** los de OpenKBP (por ejemplo, `pt_201`).
- **Región válida:** `possible_dose_mask`. Toda pérdida y toda métrica se calcula dentro de ella.
- **Inmutabilidad:** los objetos de contrato no se modifican después de crearlos; se crean copias.
- **Dependencias:** los tipos de C1, C3 y C6 viven en `contracts` y solo usan NumPy ([SPEC-002](specs/002-tipos-compartidos.md)). PyTorch solo aparece en `models`, `training`, `uncertainty` y `seeding`; lo comprueba `import-linter`.

## C1 `PatientSample`

Todo lo que se sabe de un paciente.

| Campo | Tipo | Descripción |
|---|---|---|
| `patient_id` | `str` | Identificador de OpenKBP |
| `split` | `"train" \| "validation" \| "test"` | Partición oficial ([ADR-007](09-decisiones.md#adr-007)) |
| `ct` | `ndarray` `float32` (128³) | TC con los valores originales de OpenKBP: el aire vale 0 y el tejido blando, unos 1000. No son unidades Hounsfield estándar |
| `structures` | `dict[str, ndarray]` (`bool`, 128³) | Máscara de cada estructura **presente** |
| `dose_gy` | `ndarray` `float32` (128³) `\| None` | Dosis del plan de referencia; `None` si no está disponible |
| `possible_dose_mask` | `ndarray` `bool` (128³) | Región donde la dosis es válida |
| `voxel_size_mm` | `tuple[float, float, float]` | Tamaño del vóxel |

**Invariantes**
- Todos los volúmenes tienen la misma forma.
- Los nombres de `structures` son nombres conocidos (ver las convenciones).
- Una estructura que falta **no aparece** en `structures`; nunca se representa con una máscara vacía. `missing_structures` devuelve las que faltan.
- `dose_gy`, si existe, es finita y no negativa.

**En disco:** `save_sample` y `load_sample`, en `data/processed/<split>/<patient_id>.npz`. `load_sample(path, include_dose=False)` deja `dose_gy` en `None` sin leer la dosis; lo usa el análisis exploratorio con los pacientes de test ([P7](00-constitucion.md)).

## C2 Tensor de entrada y salida de la red

Lo construye `data` a partir de un `PatientSample`, como `ndarray` de NumPy; `training` y `uncertainty` lo pasan a PyTorch. Las constantes viven en la configuración (`configs/dataset/openkbp.yaml`), no en el código.

| Canal | Contenido | Normalización |
|---|---|---|
| 1 | TC | Recortada a [0, 4095], como recomienda OpenKBP, y escalada a [0, 1] (`dataset.ct_clip`) |
| 2 | Mapa de PTV | En cada vóxel, la prescripción del PTV que lo contiene (70, 63 o 56 Gy), dividida entre 70; 0 fuera de los PTV. Si dos PTV comparten un vóxel, vale la mayor (en OpenKBP pasa en 3 vóxeles) |
| 3–9 | Una máscara binaria por órgano de riesgo, en el orden de `dataset.oars` | 0 o 1; todo el canal en 0 si el órgano falta |

- **Salida:** la dosis dividida entre 70 Gy (`dataset.dose_scale_gy`). La red no limita su salida ([SPEC-006](specs/006-unet3d.md)): al deshacer la normalización, los valores negativos se ponen a 0, y también todo lo que queda fuera de la región válida, antes de crear una `DosePrediction`.
- **Volteo izquierda–derecha:** invierte el segundo eje espacial (`dataset.mirror_axis`) e intercambia los canales de `RightParotid` y `LeftParotid` (`dataset.mirrored_pairs`), tanto al aumentar datos como en TTA.
- Si cambia el orden o el número de canales, cambian `model.in_channels` y la versión MAJOR de este contrato.

## C3 `DosePrediction`

La salida de cualquier método, con o sin incertidumbre. Es lo único que recibe la evaluación.

| Campo | Tipo | Descripción |
|---|---|---|
| `patient_id` | `str` | Paciente predicho |
| `method` | `str` | `deterministic`, `mc_dropout`, `ensemble` o `tta`; si da tiempo, `bagging` o una combinación (`ensemble+mc_dropout`) |
| `n_samples` | `int` | Número de predicciones combinadas: 1, T, M, K o M × T |
| `mean_gy` | `ndarray` `float32` (128³) | Predicción final `μ` |
| `std_gy` | `ndarray` `\| None` | Desviación entre predicciones `σ`; `None` si `n_samples` es 1 |
| `calibration` | `dict[str, float] \| None` | Recalibración aplicada y sus parámetros (C5); `None` si no se recalibró |

- **Fórmulas** de `μ` y `σ`: las de la guía (§0.3), con `N − 1` en el denominador de `σ`.

**Invariantes**
- Todos los volúmenes tienen la forma de la rejilla, y `σ` es finita y no negativa.
- `std_gy` existe si y solo si `n_samples` es mayor que 1.
- Fuera de `possible_dose_mask`, `μ` y `σ` valen 0. Así el *dose score* oficial, que suma sobre todo el volumen, coincide con el nuestro.

**En disco:** `save_prediction` y `load_prediction`, en `results/predictions/<run_id>/<patient_id>.npz`, con solo los vóxeles de `possible_dose_mask` en `float32` y comprimido; al leer se reconstruyen los volúmenes completos. Así se mitiga el riesgo R-10 de la [especificación](01-especificacion.md#7-riesgos).

## C4 `UncertaintyMethod`

`predict(sample: PatientSample) -> DosePrediction`

| Implementación | Qué hace | Parámetros |
|---|---|---|
| `Deterministic` | Una pasada con el dropout apagado: la línea base | — |
| `MCDropout` | `T` pasadas en modo evaluación con **solo** las capas de dropout activas | `T` (20 a 30) |
| `Ensemble` | Una pasada por miembro; los miembros solo difieren en la semilla | Lista de `M` checkpoints |
| `TTA` | Una pasada por transformación de la entrada, deshaciendo la transformación en la salida | Lista de `K` transformaciones (18): `configs/uncertainty/tta.yaml` |
| `Bagging` (si da tiempo) | Igual que `Ensemble`, con miembros entrenados con muestras con reemplazo | Lista de `M` checkpoints |

**Garantías**
- La normalización (Batch o Instance Norm) nunca está en modo entrenamiento al predecir.
- Con la misma semilla, el resultado es el mismo, salvo el no determinismo documentado de la GPU.
- No modifica el `PatientSample` que recibe.
- Las combinaciones (por ejemplo, ensemble con MC Dropout) también cumplen este contrato.
- Cada predicción se pasa a Gy, con los negativos a 0, antes de calcular `μ` y `σ`.
- El resultado de un paciente no depende de qué otros se predicen ni en qué orden.
- Los miembros de un ensemble comparten configuración y solo difieren en la semilla; si no, `predict` los rechaza.

## C5 `Recalibrator`

- `fit(predictions: Iterable[DosePrediction], samples: Iterable[PatientSample]) -> Recalibrator` devuelve una copia ajustada con pacientes de **validación**. Los lee de uno en uno, para no tenerlos todos en memoria.
- `transform(prediction: DosePrediction, mask: NDArray[bool]) -> DosePrediction` devuelve una copia con `σ` recalibrada y `calibration` rellenado. `mask` es la región válida: fuera de ella, `σ` sigue siendo 0 (C3).

| Implementación | Qué ajusta | Intervalo resultante |
|---|---|---|
| `SigmaScaling` | Un factor `s` tal que `μ ± z·s·(σ + σ₀)` tenga la cobertura nominal en validación, al 95 % | `μ ± z·s·(σ + σ₀)` |
| `Conformal` | Para cada nivel, el cuantil `q` de los residuos normalizados `\|y − μ\| / (σ + σ₀)` en validación, con la corrección por número de pacientes | `μ ± q·(σ + σ₀)` |

- `σ₀` es un margen fijo de 0,1 Gy en la región válida. Sin él, ningún factor cubre los vóxeles con `σ` = 0. No cambia el orden de los vóxeles ni el de los pacientes.
- La cobertura es la media de los pacientes, y todos pesan igual. Con `K` pacientes, el cuantil del nivel `p` busca una cobertura de `p·(K + 1)/K`, así que hacen falta al menos `p/(1 − p)`: 19 para el 95 %.

**Parámetros:** `calibration` guarda `sigma_offset`, que es `σ₀` ya sumado a `σ`, y además `sigma_scale`, con `σ` ya multiplicada por él, o un cuantil por nivel, como `q_95`, sin multiplicar. Con cuantiles, el intervalo de cada nivel usa el suyo.

**Garantías**
- `fit` lanza un error si recibe un paciente que no sea de validación ([P7](00-constitucion.md)), sin dosis de referencia, sin `σ` o ya recalibrado.
- Recalibrar no cambia `μ`, Spearman, `ause` ni AUROC; solo la cobertura y la anchura de los intervalos.
- Con `Conformal`, la cobertura media en pacientes nuevos es al menos la nominal, sin suponer que los errores sean normales ([SPEC-012](specs/012-recalibracion.md)). Es una media: un paciente concreto puede quedar por debajo.
- La garantía de cobertura de la predicción conformal supone intercambiabilidad entre pacientes. Vóxel a vóxel es solo una aproximación, porque los vóxeles no son independientes (guía, §7.2).

## C6 Métricas

Funciones puras en `evaluation`. Reciben un `PatientSample` con dosis y una `DosePrediction`, y solo miran la región válida, salvo las métricas DVH.

### Exactitud (por paciente)

| Métrica | Definición |
|---|---|
| `dose_score` | Error absoluto medio vóxel a vóxel entre `μ` y la dosis real (Gy) |
| `dvh_score` | Error absoluto medio en las métricas DVH de abajo (Gy). En un conjunto de pacientes, la media de todos los errores juntos, no la de sus `dvh_score` |
| Métricas DVH de los OAR | Dosis media (`<OAR>.mean`) y `D0.1cc` (`<OAR>.D0.1cc`) |
| Métricas DVH de los PTV | `D99`, `D95` y `D1` (`<PTV>.D99`, …) |

Las calcula una implementación propia comprobada contra el código oficial de OpenKBP ([SPEC-008](specs/008-metricas-de-exactitud.md)). Las métricas DVH usan la estructura entera, también lo que queda fuera de la región válida, como en el código oficial. Una estructura que falta no se evalúa y no produce un error. Los resultados son `PatientAccuracy` y `CohortAccuracy`, en `contracts`.

### Calidad de la incertidumbre

| Métrica | Nivel | Definición |
|---|---|---|
| `spearman_voxel` | Paciente | Correlación de Spearman entre `σ` y `\|y − μ\|` en los vóxeles válidos |
| `spearman_patient` | Conjunto | Correlación entre la puntuación de incertidumbre de cada paciente y su `dose_score` |
| `coverage_{50, 80, 90, 95}` | Paciente y conjunto | Fracción de vóxeles cuya dosis real cae en el intervalo del nivel, en toda la región válida, en los PTV (`.targets`) y en los OAR (`.oars`) |
| `interval_width_{50, 80, 90, 95}` | Paciente | Anchura media del intervalo, en Gy y en las mismas zonas |
| Curva de rechazo y `ause` | Vóxel y paciente | Error de lo que queda al descartar los casos más inciertos, frente a la curva ideal (ordenar por el error real); `ause` es el área entre ambas, dividida entre el error total. `random_ause` es la de descartar al azar |
| Curva por grupos de `σ` | Vóxel | `σ` y error medios de los vóxeles de un paciente, ordenados por `σ` y repartidos en 20 grupos iguales. Con una `σ` ideal, el error de cada grupo es `σ·√(2/π)` |
| `auroc_high_error` | Conjunto | Capacidad de la puntuación de incertidumbre para separar los pacientes con error alto |
| Respuesta a perturbaciones | Paciente | Correlación de Spearman entre la `σ` media y la intensidad de la perturbación, y cuánto crece `σ` frente a la entrada sin perturbar |

- **Resumen de un conjunto:** la media de los pacientes, con su intervalo de confianza por *bootstrap*. Nunca se juntan los vóxeles de varios pacientes ([SPEC-011](specs/011-calidad-de-la-incertidumbre.md)); la única excepción es `coverage_<nivel>.pooled`, que pondera por el número de vóxeles.
- **Cobertura de referencia:** `reference_coverage` da la de un método perfecto con N muestras. Con pocas queda por debajo de la nominal: el 77 % con N = 3 al 95 %.
- Los resultados de un paciente son un `PatientUncertainty`, con su `RejectionCurve` y su `ReliabilityCurve`, en `contracts`.
- **En disco:** `evaluate` deja en `results/metrics/<run_id>/` `per_patient.csv` y, si hay incertidumbre y la entrada no está perturbada, `rejection.csv` y `reliability.csv`. Con esas tablas se rehacen los agregados sin leer los volúmenes; las usa el informe ([SPEC-015](specs/015-tablas-y-figuras-del-informe.md)).
- La **puntuación de incertidumbre por paciente** es la `σ` media en la región válida (`body`), y un **paciente con error alto**, uno del 20 % con peor `dose_score`. Se fijaron en validación, antes de mirar el test ([ADR-015](09-decisiones.md#adr-015)). La `σ` media en los PTV y OAR (`structures`) se informa junto a las perturbaciones.
- Las pruebas estadísticas están en la [metodología](05-metodologia.md#protocolo).

## C7 `RunRecord` y `RunTracker`

Un registro por ejecución, materializado como una ejecución de MLflow en `mlruns/` ([ADR-004](09-decisiones.md#adr-004)):

| Campo | Descripción | En MLflow |
|---|---|---|
| `run_id` | Identificador único; nombra también las carpetas de checkpoints, predicciones y métricas | ID de la ejecución |
| `git_commit` | Commit exacto del código | Etiqueta `git_commit` |
| `stage` | Etapa del flujo: `train`, `predict`, `calibrate` o `evaluate` | Etiqueta `stage` |
| `parent_runs` | Ejecuciones de las que parte (por ejemplo, los checkpoints que usa una predicción) | Etiqueta `parent_runs` |
| `config` | Configuración completa de Hydra | Parámetros, más `config.yaml` como artefacto |
| `seed` | Semilla | Parámetro |
| `per_patient` | Métricas de cada paciente | Tabla `per_patient.csv` como artefacto; los agregados, como métricas |
| `cost` | Tiempo de entrenamiento, tiempo de inferencia por paciente y memoria de GPU | Métricas |
| `environment` | Versiones de Python, PyTorch, CUDA y las librerías clave | Artefacto `environment.txt` |

`RunTracker` (en `radoptima.tracking.protocol`): `run_id`; `start_run(config, tags)`; `resume_run(run_id, tags)`, que continúa una ejecución cortada; `log_metrics(metrics, step)`; `log_artifact(path)`; `end_run(status)`. Implementación: `MlflowRunTracker`.

## Versionado

- Se usa versionado semántico:
  - **MAJOR:** el cambio rompe a quien usa el contrato.
  - **MINOR:** se añade un campo opcional.
  - **PATCH:** aclaraciones.
- Todo cambio de contrato llega en un pull request que actualiza este archivo, sus tests y el historial.

## Historial

| Versión | Fecha | Cambio |
|---|---|---|
| v0.1 | 2026-12-25 | Borrador inicial (T-004) |
| v0.2 | 2026-12-25 | C1: `ct_hu` pasa a `ct`. C2: recorte de la TC a [0, 4095] y eje del volteo. C3: 0 fuera de la región válida (T-007, [SPEC-002](specs/002-tipos-compartidos.md)) |
| v0.3 | 2026-12-25 | C2: `data` entrega el tensor como `ndarray`; PyTorch no se usa fuera de `models`, `training`, `uncertainty` y `seeding` (T-006) |
| v0.4 | 2026-12-25 | C2: qué valor lleva el mapa de PTV si dos se solapan (T-009), y los valores negativos de la red se ponen a 0 al deshacer la normalización (T-014, [SPEC-006](specs/006-unet3d.md)) |
| v0.5 | 2026-12-25 | C6: tipos de los resultados, vóxeles de las métricas DVH y *DVH score* de un conjunto (T-013, [SPEC-008](specs/008-metricas-de-exactitud.md)). C7: `run_id` y `resume_run` (T-015, [SPEC-009](specs/009-entrenamiento.md)) |
| v0.6 | 2026-12-25 | C4: transformaciones de TTA, garantías de `μ` y `σ` y comprobación de los miembros de un ensemble (T-018 a T-020, [SPEC-010](specs/010-metodos-de-incertidumbre.md)) |
| v0.7 | 2026-12-26 | C5: qué guarda `calibration`. C6: cobertura por zonas, anchura de los intervalos, cobertura de referencia, `ause` normalizada y resumen por pacientes; `coverage@0.95` pasa a `coverage_95`. C7: `per_patient` en CSV (T-023, [SPEC-011](specs/011-calidad-de-la-incertidumbre.md)) |
| v0.8 | 2026-12-26 | C5: margen `sigma_offset`, nivel con el que se ajusta `s`, corrección del cuantil por número de pacientes, entradas que `fit` rechaza y región válida en `transform` (T-024, [SPEC-012](specs/012-recalibracion.md)) |
| v0.9 | 2026-12-27 | C1: `load_sample` puede omitir la dosis con `include_dose=False` (T-011, [SPEC-014](specs/014-analisis-exploratorio.md)) |
| v0.10 | 2026-12-27 | C6: curva del error por grupos de `σ`, y tablas que deja `evaluate`, con la columna `n_samples` (T-028, [SPEC-015](specs/015-tablas-y-figuras-del-informe.md)) |
| v0.11 | 2027-01-02 | C6: la puntuación por paciente y la definición de error alto dejan de ser provisionales (T-027, [ADR-015](09-decisiones.md#adr-015)) |
