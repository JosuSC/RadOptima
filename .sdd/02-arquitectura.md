# Arquitectura

> **Versión v1, 2026-12-22.** Decidida en los ADR [ADR-005](09-decisiones.md#adr-005) a [ADR-008](09-decisiones.md#adr-008). Sustituye a la propuesta v0.

## 1. Drivers

La arquitectura existe para resolver bien un bucle que se repite miles de veces: **el agente propone unos parámetros θ, el optimizador recalcula el plan y el evaluador lo puntúa** (formulación en [01-especificacion.md](01-especificacion.md)).

### Escenarios de calidad

| ID | Atributo | Escenario medible | Cómo lo garantiza la arquitectura |
|---|---|---|---|
| QA-1 | Rendimiento del bucle | El entrenamiento alcanza las reoptimizaciones por minuto que fije la prueba de factibilidad (T-004) | Solver rápido con *warm start* (ADR-006), datos submuestreados (pipeline DVC) y entornos en paralelo (ADR-008) |
| QA-2 | Reproducibilidad | Desde un commit, `dvc repro` y la configuración Hydra de cada experimento regeneran las tablas y figuras del informe | DVC para los datos, Hydra para la configuración y MLflow con commit y semilla (ADR-007) |
| QA-3 | Independencia del dataset | Añadir un dataset cuesta un adaptador y una etapa DVC, sin tocar `domain` ni `application` | Puertos y adaptadores (ADR-005) |
| QA-4 | Testabilidad | La suite de tests de contrato corre en menos de un minuto y sin datos reales | Puertos sustituibles por dobles de prueba y casos sintéticos |
| QA-5 | Trabajo en paralelo | Cuatro personas trabajan en módulos distintos con pocos conflictos | Fronteras explícitas entre módulos y contratos versionados |
| QA-6 | Portabilidad | Funciona en Windows, en Linux y en un notebook en la nube | Paquete Python puro, dependencias fijadas y rutas por configuración |

### Restricciones

- Plazo de un curso y un equipo de cuatro estudiantes.
- Solo herramientas gratuitas y de código abierto.
- Los datos no pueden ir a git ni redistribuirse (licencias).
- Cómputo y ancho de banda limitados (decisión pendiente [D5](09-decisiones.md#d5)).

## 2. Estilo: híbrido

- **Núcleo hexagonal (puertos y adaptadores).** El bucle agente–optimizador vive en un paquete Python, `radoptima`. El dominio y la aplicación dependen de interfaces (puertos), nunca de un dataset, un solver o una herramienta concretos.
- **Pipeline de datos con DVC.** La preparación de los datos, que es cara y determinista, se declara como etapas con caché: solo se recalcula lo que cambió.

Así se itera rápido donde más se itera (modelos y agentes) y se gana reproducibilidad donde más cuesta (datos). Las alternativas descartadas están en [ADR-005](09-decisiones.md#adr-005).

## 3. Vista de contexto (C4, nivel 1)

```mermaid
flowchart LR
    team["Equipo 8"] -->|"lanza experimentos y lee resultados"| sys["RadOptima"]
    sys -->|"descarga datasets"| src["Fuentes de datos<br/>Hugging Face · Zenodo · GitHub"]
    team -->|"pull requests"| gh["GitHub<br/>repositorio + CI"]
    gh -->|"lint, import-linter y tests"| sys
```

## 4. Vista de contenedores (C4, nivel 2)

```mermaid
flowchart LR
    src["Fuentes de datos"] --> dvc
    subgraph local["Máquina del investigador"]
        dvc["Pipeline de datos<br/>(DVC)"]
        store[("Case Store<br/>data/ · HDF5")]
        pkg["Paquete radoptima<br/>(CLI · notebooks)"]
        mlf[("MLflow<br/>mlruns/")]
        rep["Informe<br/>tablas y figuras"]
    end
    dvc -->|"Case (C1)"| store
    store --> pkg
    pkg -->|"RunRecord (C8)"| mlf
    mlf --> rep
```

| Contenedor | Responsabilidad | Tecnología | Qué va a git |
|---|---|---|---|
| Pipeline de datos | Descargar, canonizar, submuestrear, calcular rasgos y dividir | DVC + funciones del paquete | `dvc.yaml`, `params.yaml` y `dvc.lock`, sin datos |
| Case Store | Casos canónicos listos para optimizar | HDF5 con matrices CSR, mapeado en memoria | Nada |
| Paquete `radoptima` | Entorno, solvers, evaluador, agentes y experimentos | Python | Todo el código |
| MLflow | Registro de ejecuciones, métricas y artefactos | MLflow con almacenamiento local | Nada (`mlruns/`) |
| Informe | Tablas y figuras finales | Módulo `reporting` y notebooks | Solo el código |

## 5. Vista de componentes (C4, nivel 3): el paquete `radoptima`

```mermaid
flowchart TB
    subgraph entry["entrypoints"]
        cli["CLI (Typer)<br/>raíz de composición"]
        nb["notebooks"]
    end
    subgraph agents["agents"]
        ag["B0–B2 · imitación · refuerzo"]
    end
    subgraph app["application"]
        env["PlanningEnv"]
        run["ExperimentRunner"]
        base["BaselineSuite"]
    end
    subgraph adapters["adapters"]
        ds["datasets/"]
        sv["solvers/"]
        st["storage/"]
        tr["tracking/"]
    end
    subgraph ports["ports"]
        p["DatasetAdapter · CaseStore · Optimizer<br/>Evaluator · Agent · RunTracker"]
    end
    subgraph domain["domain"]
        d["contratos C1–C8 · DVH · métricas · puntuación S"]
    end
    entry --> app
    entry --> agents
    entry -->|"compone"| adapters
    agents --> app
    app --> ports
    adapters -.->|"implementan"| ports
    ports --> domain
```

### Regla de dependencias

| Capa | Puede importar | No puede importar |
|---|---|---|
| `domain` | Solo librerías externas (NumPy, SciPy) | Ninguna capa interna |
| `ports` | `domain` | `application`, `adapters`, `agents`, `entrypoints` |
| `application` | `ports`, `domain` | `adapters`, `agents`, `entrypoints` |
| `agents` | `application`, `ports`, `domain` | `adapters`, `entrypoints` |
| `adapters` | `ports`, `domain` | Otros adaptadores, `application`, `agents`, `entrypoints` |
| `entrypoints` | Todas (es la raíz de composición) | — |

- `entrypoints` es el único sitio donde se crean los adaptadores concretos y se inyectan en la aplicación.
- Las implementaciones que viven en `domain` (por ejemplo, el evaluador clínico) cumplen su puerto de forma estructural, porque los Protocols de Python no exigen importarlos.
- `import-linter` hace cumplir esta regla en la CI (ver [§10](#10-funciones-de-aptitud)).

### Módulos

| Módulo | Contenido | Contratos |
|---|---|---|
| `domain` | Tipos de C1–C8, cálculo de DVH, métricas, puntuación `S` y el evaluador clínico | C1–C3, C5, C8 |
| `ports` | Protocols de Python (interfaces) | [P1–P6](03-contratos.md#puertos) |
| `application` | `PlanningEnv`, `ExperimentRunner` y `BaselineSuite` | C6 |
| `adapters/datasets` | Un adaptador por dataset (PortPy, OpenKBP-Opt, TROTS) | P1 |
| `adapters/storage` | `Hdf5CaseStore` | P2 |
| `adapters/solvers` | `CvxpyReferenceOptimizer` y `TorchProjectedGradientOptimizer` | P3 (C4) |
| `adapters/tracking` | `MlflowRunTracker` | P6 |
| `agents` | Líneas base B0–B2, imitación y refuerzo | P5 (C7) |
| `entrypoints` | CLI y raíz de composición | — |

## 6. Vista del pipeline de datos

```mermaid
flowchart LR
    f["fetch<br/>descarga + SHA-256"] --> c["canonicalize<br/>adaptador → Case"]
    c --> d["downsample<br/>vóxeles y beamlets"]
    c --> ft["features<br/>rasgos anatómicos"]
    c --> sp["splits<br/>por paciente"]
    d --> out1[("Case Store")]
    ft --> out2[("features.parquet")]
    sp --> out3[("splits.json")]
```

| Etapa | Entrada | Salida (en `data/`) | Parámetros (`params.yaml`) |
|---|---|---|---|
| `fetch` | Fuente oficial del dataset | `raw/<dataset>/` y su manifiesto de checksums | Dataset, versión o revisión, subconjunto de pacientes |
| `canonicalize` | `raw/<dataset>/` | `cases/<dataset>/<case_id>.h5` | Mapeo de nombres a TG-263 |
| `downsample` | `cases/…` | `cases_ds/<factor>/…` | Factores de submuestreo de vóxeles y beamlets |
| `features` | `cases/…` | `features/<dataset>.parquet` | Lista de rasgos |
| `splits` | `cases/…` | `splits/<dataset>.json` | Semilla, proporciones 70/15/15 y estratificación |

- En git solo van `dvc.yaml`, `params.yaml` y `dvc.lock`, que guarda el hash de cada salida.
- No hay remoto DVC, porque las licencias impiden compartir los datos. Cada miembro descarga de la fuente oficial y ejecuta `dvc repro`; los hashes garantizan que todos obtienen lo mismo.

## 7. Vista de ejecución: el bucle de entrenamiento

```mermaid
sequenceDiagram
    autonumber
    participant A as Agente
    participant E as PlanningEnv
    participant S as Optimizer
    participant V as Evaluator
    participant T as RunTracker
    A->>E: reset(case_id)
    E->>S: optimize(case, θ₀)
    S-->>E: Plan
    E->>V: evaluate(case, Plan)
    V-->>E: Evaluation (S₀)
    E-->>A: observación
    loop hasta stop, todos los criterios cumplidos o máximo de pasos
        A->>E: step(acción)
        E->>E: ajusta θ
        E->>S: optimize(case, θ, warm_start = plan anterior)
        S-->>E: Plan
        E->>V: evaluate(case, Plan)
        V-->>E: Evaluation (S)
        E-->>A: observación y recompensa ΔS − c
    end
    A->>T: métricas del episodio
```

### Paralelismo (ADR-008)

```mermaid
flowchart LR
    L["Proceso principal<br/>agente que aprende"] <-->|"acciones / observaciones"| V["Entorno vectorizado"]
    V --- W1["Worker 1<br/>caso + solver"]
    V --- W2["Worker 2<br/>caso + solver"]
    V --- Wn["Worker n<br/>caso + solver"]
    CS[("Case Store<br/>mapeado en memoria")] -.-> W1
    CS -.-> W2
    CS -.-> Wn
```

- Cada worker abre su caso desde el Case Store mapeado en memoria: entre procesos solo viajan observaciones y acciones, nunca las matrices grandes.
- El número de workers se configura (`env.num_workers`) según los núcleos y la memoria disponibles.
- Si hay GPU, el solver rápido puede resolver lotes de casos a la vez.

## 8. Vista de despliegue

| Entorno | Qué corre | Notas |
|---|---|---|
| Portátil de cada investigador (Windows o Linux) | Todo: pipeline DVC, experimentos e interfaz de MLflow | Entorno de Python fijado; el gestor sigue pendiente en [D6](09-decisiones.md#d6) |
| Notebook en la nube (opcional) | Entrenamientos largos con GPU | Se clona el repo, se instala el paquete y se descargan los datos en la propia sesión; el notebook solo llama a la CLI |
| GitHub Actions | Lint, `import-linter` y tests unitarios, de contrato y de equivalencia | Nunca usa datos reales, solo casos sintéticos |

## 9. Aspectos transversales

| Aspecto | Decisión |
|---|---|
| Configuración | Hydra con los grupos `dataset/`, `solver/`, `agent/`, `env/` y `experiment/`, y *multirun* para semillas y barridos. Nada fijo en el código |
| Registro de experimentos | MLflow local: la configuración como parámetros, el commit como etiqueta, métricas globales y por caso, y artefactos (ADR-007) |
| Semillas | Una función central fija las semillas de Python, NumPy y PyTorch al empezar cada ejecución |
| Logging | Módulo `logging` estándar con un formato común; nada de `print` dentro del paquete |
| Caché | DVC para los datos; en cada worker, caché en memoria de los casos abiertos |
| Errores del solver | Se informan en `Plan.status`, nunca como excepción; el entorno los convierte en una penalización o en el fin del episodio |
| Unidades y nombres | Gy, mm y grados (IEC 61217); estructuras en TG-263 (ver [03-contratos.md](03-contratos.md)) |
| Seguridad | Ni datos, ni credenciales, ni tokens en git; las claves van en variables de entorno |

## 10. Funciones de aptitud

Son comprobaciones automáticas que impiden que la arquitectura se degrade con el tiempo. Todas corren en la CI (T-006):

| Función | Qué protege |
|---|---|
| `import-linter` con la [regla de dependencias](#regla-de-dependencias) | El estilo hexagonal (QA-3, QA-5) |
| Tests de contrato de cada adaptador | Que cualquier dataset, solver o tracker cumpla su puerto (QA-3, QA-4) |
| Tests de equivalencia entre los dos solvers | Que el solver rápido no se aleje de la referencia (ADR-006) |
| Benchmark de reoptimizaciones por minuto | Que el bucle no se vuelva más lento sin que nadie lo note (QA-1) |

## 11. Puntos de extensión

- **Agente con LLM:** las acciones de `PlanningEnv` se pueden exponer como herramientas (*tool calling*), como hace OpenGray, sin cambiar el núcleo.
- **Servicio:** si algún día hace falta distribuir el cálculo, el puerto `Optimizer` se envuelve en un servicio (por ejemplo, con FastAPI) sin tocar a quien lo usa.
- **Dataset nuevo:** un adaptador más una etapa DVC.
- **Solver nuevo:** otra implementación del puerto `Optimizer` que pase los tests de equivalencia.

## 12. Estructura del repositorio

```text
RadOptima/
├── .sdd/                      especificación
├── .github/                   plantilla de PR y CI
├── src/radoptima/
│   ├── domain/                contratos C1–C8, DVH, métricas, puntuación S
│   ├── ports/                 Protocols P1–P6
│   ├── application/           PlanningEnv, ExperimentRunner, BaselineSuite
│   ├── adapters/
│   │   ├── datasets/          portpy/, openkbp_opt/, trots/
│   │   ├── solvers/           cvxpy_reference.py, torch_projected_gradient.py
│   │   ├── storage/           hdf5_case_store.py
│   │   └── tracking/          mlflow_tracker.py
│   ├── agents/                baselines/, imitation/, rl/
│   └── entrypoints/           cli.py (raíz de composición)
├── configs/                   configuración de Hydra por grupos
├── tests/                     unit/, contracts/, integration/
├── notebooks/                 solo exploración
├── dvc.yaml                   etapas del pipeline de datos
├── params.yaml                parámetros de las etapas
├── dvc.lock                   hashes de las salidas
├── data/                      fuera de git
├── mlruns/                    fuera de git
└── results/                   fuera de git
```

## 13. Stack

| Necesidad | Tecnología | Estado |
|---|---|---|
| Lenguaje | Python (se propone ≥ 3.11) | Decidido |
| Pipeline de datos | DVC | Decidido (ADR-005) |
| Almacenamiento de casos | HDF5 (h5py) | Decidido (ADR-005) |
| Cálculo numérico | NumPy y SciPy (matrices CSR) | Decidido |
| Solver de referencia | CVXPY con Clarabel o SCS | Decidido (ADR-006) |
| Solver rápido | PyTorch (matrices dispersas, CPU o GPU) | Decidido (ADR-006) |
| Entorno | Gymnasium | Decidido |
| Configuración | Hydra | Decidido (ADR-007) |
| Experimentos | MLflow local | Decidido (ADR-007) |
| Paralelismo | Entornos vectorizados en multiproceso | Decidido (ADR-008) |
| Calidad | pytest, ruff, import-linter, pre-commit y GitHub Actions | Decidido |
| Aprendizaje por refuerzo | Stable-Baselines3 | Propuesto |
| Búsqueda bayesiana | Optuna | Propuesto |
| CLI | Typer | Propuesto |
| Gestor de entornos | uv, conda o venv + pip | Pendiente ([D6](09-decisiones.md#d6)) |
