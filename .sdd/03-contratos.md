# Contratos entre módulos

> **Versión v0.4 (borrador), 2026-12-24.** No depende del dataset. Los identificadores van en inglés y las descripciones en español ([ADR-004](09-decisiones.md#adr-004)).

Un contrato define **qué** intercambian dos módulos, no **cómo** se implementa. Los tests de los contratos están en `tests/contracts/`, y cada implementación nueva añade los suyos.

## Convenciones generales

- **Unidades:** dosis en Gy, distancias en mm, ángulos en grados (convención IEC 61217) y volúmenes en cm³.
- **Nombres de estructuras:** nomenclatura AAPM TG-263 (por ejemplo, `PTV_70`, `Parotid_L`, `SpinalCord`). Cada adaptador traduce los nombres originales a TG-263 y conserva el original.
- **Identificadores de caso:** `<dataset>:<id_original>` (por ejemplo, `portpy:Lung_Patient_2`).
- **Matrices dispersas:** formato CSR de SciPy.
- **Inmutabilidad:** los objetos de contrato no se modifican después de crearlos; se crean copias.

## Puertos

Los puertos son las interfaces (Protocols de Python) por las que el núcleo se comunica con el exterior ([ADR-005](09-decisiones.md#adr-005)). Toda implementación de un puerto debe pasar sus tests de contrato.

| ID | Puerto | Operaciones | Implementaciones previstas |
|---|---|---|---|
| P1 | `DatasetAdapter` | `list_cases() -> list[str]`; `load(case_id) -> Case` | Una por dataset; de momento, PortPy |
| P2 | `CaseStore` | `save(case, variant)`; `load(case_id, variant="full") -> Case`; `exists(case_id, variant) -> bool` | `Hdf5CaseStore`, mapeado en memoria |
| P3 | `Optimizer` | Ver [C4](#c4-optimizer) | `CvxpyReferenceOptimizer` y `TorchProjectedGradientOptimizer` |
| P4 | `Evaluator` | Ver [C5](#c5-evaluator) | El evaluador clínico, en `domain` |
| P5 | `Agent` | Ver [C7](#c7-agent) | Líneas base B0–B2 y el modelo que predice θ |
| P6 | `RunTracker` | `start_run(config, tags)`; `log_metrics(metrics, step)`; `log_artifact(path)`; `end_run(status)` | `MlflowRunTracker` |

- `variant` indica la resolución del caso: `"full"` o una de las variantes que produce la etapa DVC `downsample` (por ejemplo, `"ds_2x2"`).
- `DatasetAdapter` solo se usa dentro del pipeline de datos, en la etapa `canonicalize`. El resto del sistema lee los casos del `CaseStore`.

## C1 `Case`

Todo lo necesario para optimizar y evaluar un paciente.

| Campo | Tipo | Descripción |
|---|---|---|
| `case_id` | `str` | Identificador único `<dataset>:<id>` |
| `site` | `str` | Sitio anatómico (`lung`, `prostate`, `head_neck`, …) |
| `prescription` | `Prescription` | Dosis total (Gy), número de fracciones y PTV de referencia |
| `structures` | `dict[str, Structure]` | Estructuras por nombre TG-263 (ver abajo) |
| `voxel_positions_mm` | `ndarray` (vóxeles × 3) | Centro de cada vóxel (x, y, z) en mm |
| `influence_matrix` | `csr_matrix` (vóxeles × beamlets) | Dosis por unidad de intensidad de cada beamlet (la matriz `A`) |
| `beams` | `list[Beam]` | Ángulos de gantry, mesa y colimador, y rango de beamlets de cada haz candidato |
| `criteria` | `list[ClinicalCriterion]` | Criterios clínicos del protocolo (C2) |
| `reference_plan` | `Plan \| None` | Plan de referencia, si el dataset lo trae (ECHO en PortPy, la solución en TROTS) |
| `reference_parameters` | `PlanParameters \| None` | θ de referencia, si el dataset lo trae (los pesos de TROTS) |
| `provenance` | `Provenance` | Dataset, versión, licencia y ruta de origen |

**Invariantes**
- `influence_matrix.shape[1]` es igual a la suma de los beamlets de `beams`.
- Todo índice de vóxel de `structures` es menor que `influence_matrix.shape[0]`.
- Toda estructura citada en `criteria` existe en `structures`.
- Todo vóxel tiene una posición finita.

### `Structure`

Todos los campos son obligatorios y se pasan por nombre.

| Campo | Tipo | Descripción |
|---|---|---|
| `name`, `original_name` | `str` | Nombre TG-263 y nombre en el dataset |
| `voxel_indices` | `ndarray` | Vóxeles de optimización que tocan la estructura |
| `voxel_volumes_cc` | `ndarray` | Volumen de cada uno de esos vóxeles **que pertenece a la estructura**. Los del borde le pertenecen solo en parte |
| `volume_cc` | `float` | Volumen total de la estructura |
| `fraction_in_grid` | `float` (0 a 1) | Parte de la estructura que cae dentro de la zona donde se calcula la dosis |

**Invariantes:** hay un volumen positivo por vóxel, y `fraction_in_grid` está entre 0 y 1.

**Por qué hacen falta** (medido con PortPy):
- En el recto de próstata 1, el 38 % de los vóxeles son del borde. Contarlos enteros da 24,6 cm³ en vez de 19,7.
- En pulmón 10, solo el 32 % del corazón está en la zona calculada. El resto no recibe dosis en nuestro cálculo, pero sí cuenta en los porcentajes de volumen.

**Al escribir un adaptador:**
- Recortar a 1 el error de redondeo de `fraction_in_grid`: la vejiga de próstata 54 trae 1,00007.
- Si el dataset no trae las posiciones, como en pulmón 10, se reconstruyen con el mapa de vóxeles. En los siete pacientes donde se pudo comparar, el error fue de 1,6 mm como máximo en cada eje.

## C2 `ClinicalCriterion`

| Campo | Tipo | Descripción |
|---|---|---|
| `structure` | `str` | Nombre TG-263 |
| `metric` | `str` | `Dmax`, `Dmean`, `D{x}%`, `V{y}Gy` o `D{x}cc` |
| `threshold` | `float` | Valor límite (Gy, o % en las métricas de volumen) |
| `direction` | `"<=" \| ">="` | Sentido del límite |
| `kind` | `"hard" \| "soft"` | `hard`: debe cumplirse. `soft`: es deseable |
| `priority` | `int` | 1 es la prioridad máxima |

## C3 `PlanParameters` (θ)

Lo que decide el agente.

| Campo | Tipo | Descripción |
|---|---|---|
| `objectives` | `list[Objective]` | Objetivos del optimizador |
| `beam_ids` | `list[int]` | Haces activos (fase 2). En la fase 1 es fijo |

`Objective`:

| Campo | Tipo | Descripción |
|---|---|---|
| `structure` | `str \| None` | Nombre TG-263; `None` en `smoothness`, que actúa sobre la fluencia |
| `function` | `str` | `quadratic_over`, `quadratic_under`, `quadratic`, `max_dose`, `mean_dose` o `smoothness` |
| `dose` | `float \| None` | Dosis objetivo o umbral (Gy); `None` en `quadratic` y `smoothness` |
| `weight` | `float` (> 0) | Peso en la suma ponderada |
| `priority` | `int \| None` | Prioridad, si el optimizador es lexicográfico |
| `active` | `bool` | Si participa en la optimización |

**Invariantes**
- Los pesos son estrictamente positivos. El agente los ajusta en escala logarítmica (`w ← w·e^Δ`), lo que preserva el signo.
- **Todas las funciones son convexas.** Los criterios dosis-volumen (`D{x}%`, `V{y}Gy`, `D{x}cc`) no lo son: viven en C2, sirven para evaluar el plan (C5) y no se optimizan ([ADR-013](09-decisiones.md#adr-013)).

## C4 `Optimizer`

- `optimize(case: Case, params: PlanParameters, warm_start: Plan | None = None) -> Plan` resuelve un plan.
- `optimize_batch(case: Case, candidates: Sequence[PlanParameters], warm_start: Plan | None = None) -> tuple[Plan, ...]` resuelve varios θ del mismo caso y devuelve un plan por θ, en el mismo orden.

`Plan`:

| Campo | Tipo | Descripción |
|---|---|---|
| `fluence` | `ndarray` (beamlets) | Intensidades `x ≥ 0` |
| `dose` | `ndarray` (vóxeles) | Dosis `d = A·x` (Gy) |
| `status` | `str` | Estado del solver (`optimal`, `inaccurate`, `infeasible`, …) |
| `solve_time_s` | `float` | Tiempo de resolución en segundos |
| `iterations` | `int` | Iteraciones del solver |

**Garantías:** no lanza una excepción cuando el problema es infactible: lo informa en `status`.

**Lotes:** los θ de un lote comparten funciones y estructuras; solo cambian los pesos y las dosis. Así la GPU los resuelve a la vez. El solver de referencia los resuelve uno tras otro.

### Implementaciones y contrato de equivalencia

| Implementación | Uso | Garantías |
|---|---|---|
| `CvxpyReferenceOptimizer` | Tests y verificación de los planes del informe final | Óptimo global dentro de la tolerancia del solver, porque todos los objetivos de C3 son convexos; determinista |
| `TorchProjectedGradientOptimizer` | Entrenamiento | Presupuesto fijo de iteraciones y *warm start*; determinista en CPU. En GPU se documenta su no determinismo (RNF-01) |

**Contrato de equivalencia** ([ADR-006](09-decisiones.md#adr-006)): en los casos sintéticos y de muestra de los tests, la implementación rápida debe cumplir `|S − S_ref| ≤ ε`, y cada punto de su DVH puede diferir como mucho δ Gy del de la referencia. Los valores de ε y δ se fijan en T-015.

## C5 `Evaluator`

`evaluate(case: Case, plan: Plan) -> Evaluation`

`Evaluation`:

| Campo | Tipo | Descripción |
|---|---|---|
| `dvh` | `dict[str, DVHCurve]` | DVH acumulado de cada estructura |
| `metrics` | `dict[str, float]` | Métricas por estructura (`PTV_70.D95`, `Parotid_L.Dmean`, …) |
| `criteria_met` | `dict[str, bool]` | Cumplimiento de cada criterio |
| `hard_violations` | `int` | Número de criterios duros incumplidos |
| `score` | `float` | Puntuación clínica `S`, definida en [SPEC-003](specs/003-puntuacion.md); más alta es mejor y solo compara planes del mismo caso |

**Garantías:** es una función pura: la misma entrada produce siempre la misma salida.

**Porcentajes de volumen:** cada vóxel pesa su `voxel_volumes_cc`, y el resultado se multiplica por `fraction_in_grid`, igual que en PortPy.

## C6 `PlanningEnv`

Entorno con la API de [Gymnasium](https://gymnasium.farama.org/):

- `reset(seed=None, options={"case_id": ...}) -> (observation, info)`
- `step(action) -> (observation, reward, terminated, truncated, info)`

| Elemento | Definición v0 |
|---|---|
| Observación | Rasgos anatómicos por estructura (volúmenes, solapes entre PTV y órganos de riesgo, distancias), métricas DVH y criterios del plan actual, θ actual y paso `t` |
| Acción | Discreta: elegir un objetivo `k` y subir o bajar su peso (`×e^{±Δ}`) o su umbral, o bien `stop` |
| Recompensa | `S(t+1) − S(t) − c`, donde `c` es el coste de cada reoptimización. Los criterios duros se tratan como restricciones |
| Fin | `terminated` si se elige `stop` o se cumplen todos los criterios; `truncated` si se alcanza el máximo de pasos |
| `info` | La `Evaluation` completa, el tiempo de resolución y el estado del solver |

## C7 `Agent`

- `act(observation) -> action`
- `train(env, config) -> None`: opcional, porque las líneas base no se entrenan.
- `save(path)` y `load(path)`: solo para agentes entrenados.

## C8 `RunRecord`

Un registro por ejecución. Se materializa como una ejecución de MLflow guardada en `mlruns/` ([ADR-007](09-decisiones.md#adr-007)):

| Campo | Descripción | En MLflow |
|---|---|---|
| `run_id` | Identificador único | ID de la ejecución |
| `git_commit` | Commit exacto del código | Etiqueta `git_commit` |
| `config` | Configuración completa de Hydra | Parámetros, más `config.yaml` como artefacto |
| `seed` | Semilla | Parámetro |
| `dataset` | Dataset, versión y división usada | Parámetros |
| `per_case` | Métricas, criterios cumplidos, número de reoptimizaciones y tiempo de cada caso | Tabla `per_case.parquet` como artefacto; los agregados, como métricas |
| `environment` | Versiones de Python y de las librerías clave | Artefacto `environment.txt` |

## Versionado

- Se usa versionado semántico:
  - **MAJOR:** el cambio rompe a quien usa el contrato.
  - **MINOR:** se añade un campo opcional.
  - **PATCH:** aclaraciones.
- Todo cambio de contrato llega en un pull request que actualiza este archivo, sus tests y el historial.

## Historial

| Versión | Fecha | Cambio |
|---|---|---|
| v0 | 2026-12-20 | Borrador inicial (T-001) |
| v0.1 | 2026-12-22 | Puertos P1–P6, implementaciones de C4 con su contrato de equivalencia, y C8 en MLflow (T-014) |
| v0.2 | 2026-12-23 | C3 solo admite funciones convexas: se retiran `dvh`, `gEUD` y `volume`, y se añaden `quadratic` y `smoothness` (T-017) |
| v0.3 | 2026-12-24 | C5: `score` queda definida en SPEC-003 (T-005) |
| v0.4 | 2026-12-24 | C1: posición de los vóxeles, volumen de cada vóxel en cada estructura y parte dentro de la zona calculada. C4: `optimize_batch` (T-019) |
