# Arquitectura

> **Aceptada el 2026-12-27.** Recogida en [ADR-008](09-decisiones.md#adr-008).

## 1. Drivers

El flujo del proyecto es lineal y caro al principio: **se entrena una red (o varias), se predice cada paciente con varios métodos de incertidumbre y se evalúan las predicciones muchas veces** (guía, §1). La arquitectura existe para que entrenar y predecir se hagan una sola vez y todo lo demás se pueda repetir sin GPU.

### Escenarios de calidad

| ID | Atributo | Escenario medible | Cómo lo garantiza la arquitectura |
|---|---|---|---|
| QA-1 | Reproducibilidad | Desde un commit, la configuración y la semilla de cada ejecución regeneran las tablas y figuras del informe | Hydra para la configuración, MLflow con commit y semilla ([ADR-004](09-decisiones.md#adr-004)) y predicciones guardadas con su ejecución |
| QA-2 | Comparación justa | Todos los métodos se miden con el mismo código, los mismos pacientes y las mismas métricas | Un único módulo `evaluation` que solo recibe predicciones guardadas (C3) y nunca importa la red |
| QA-3 | Evaluar sin recalcular | Repetir toda la Fase 4 no exige GPU ni volver a ejecutar la red | Las predicciones (`μ` y `σ`) se guardan en disco (C3) |
| QA-4 | Resistencia a cortes | Si se corta un entrenamiento, se pierde como mucho el trabajo desde el último checkpoint | Checkpoints frecuentes y predicción por paciente que salta los ya hechos |
| QA-5 | Testabilidad | La suite de tests corre en menos de un minuto, en CPU y sin datos reales | Volúmenes sintéticos diminutos y métricas que son funciones puras de NumPy |
| QA-6 | Trabajo en paralelo | Cada integrante trabaja en su fase con pocos conflictos | Un módulo por fase de la guía y contratos entre módulos ([03-contratos.md](03-contratos.md)) |
| QA-7 | Portabilidad | Funciona en Windows, en Linux y en un notebook en la nube | Paquete Python puro, dependencias fijadas con uv y rutas por configuración |

### Restricciones

- Plazo de un curso: la meta interna es el 17 de enero de 2027 ([ADR-011](09-decisiones.md#adr-011)).
- Solo herramientas gratuitas y de código abierto.
- Los datos no van a git ni se redistribuyen.
- GPU limitada: el entrenamiento principal se hace en una sola GPU de 8 GB ([ADR-012](09-decisiones.md#adr-012)).

## 2. Estilo: paquete modular por etapas

- **Un paquete Python, `radoptima`**, con un módulo por responsabilidad y una regla de dependencias que verifica `import-linter` ([§5](#5-vista-de-componentes-el-paquete-radoptima)).
- **Etapas que se comunican por disco.** Cada etapa lee lo que dejó la anterior (casos preparados, checkpoints, predicciones, métricas) y escribe su salida con el identificador de su ejecución. Así una etapa se repite sin repetir las anteriores.
- **La CLI es la raíz de composición:** es el único sitio que conecta los módulos y lee la configuración.

Las alternativas descartadas (núcleo hexagonal, solo notebooks, pipeline DVC) están en [ADR-008](09-decisiones.md#adr-008).

## 3. Vista de contexto (C4, nivel 1)

```mermaid
flowchart LR
    team["Equipo 8"] -->|"lanza experimentos y lee resultados"| sys["RadOptima"]
    sys -->|"descarga datos, cargador y métricas oficiales"| src["OpenKBP en GitHub"]
    sys -->|"entrena y predice en GPU"| gpu["GPU del portátil de Ronald; Kaggle de apoyo"]
    team -->|"pull requests"| gh["GitHub: repositorio y CI"]
    gh -->|"lint, import-linter y tests"| sys
```

## 4. Vista del flujo de datos

```mermaid
flowchart LR
    f["fetch: clonar OpenKBP en una revisión fija"] --> p["prepare: CSV a PatientSample (C1)"]
    p --> x["analyze: análisis exploratorio"]
    p --> t["train: U-Net 3D"]
    t --> ck[("checkpoints/")]
    ck --> pr["predict: método de incertidumbre (C4)"]
    p --> pr
    pr --> pd[("results/predictions/")]
    pd --> c["calibrate: ajustar en validación (C5)"]
    c --> pd
    pd --> e["evaluate: métricas (C6)"]
    p --> e
    e --> m[("results/metrics/")]
    m --> r["report: tablas y figuras"]
```

| Etapa | Entrada | Salida | Módulo | ¿GPU? |
|---|---|---|---|---|
| `fetch` | Repositorio oficial de OpenKBP | `data/raw/open-kbp/` y la revisión descargada | `data` | No |
| `prepare` | `data/raw/open-kbp/` | `data/processed/<split>/<patient_id>.npz` | `data` | No |
| `analyze` | `data/processed/` | Tablas, figuras e informe en `results/exploratory_analysis/` | `data` y `reporting` | No |
| `train` | Casos preparados de entrenamiento y validación | `checkpoints/<run_id>/` | `training` | Sí |
| `predict` | Casos preparados y uno o varios checkpoints | `results/predictions/<run_id>/<patient_id>.npz` | `uncertainty` | Sí |
| `calibrate` | Predicciones de validación (ajuste) y de test (aplicación) | Predicciones recalibradas, con su propio `run_id` | `uncertainty` | No |
| `evaluate` | Predicciones y dosis reales | `per_patient.csv`, `rejection.csv` y `reliability.csv` en `results/metrics/<run_id>/`, y agregados en MLflow | `evaluation` | No |
| `report` | Métricas de varias evaluaciones, costos de MLflow y, para los cortes y las curvas DVH, los volúmenes de tres pacientes | `report.md`, tablas y figuras en `results/report/<partición>_<fecha y hora>/` | `reporting` | No |

- Todas las carpetas de salida están en `.gitignore` ([04-datos.md](04-datos.md#reglas-de-manejo-de-datos)).
- Cada salida guarda el `run_id` que la produjo, y MLflow guarda la configuración, el commit y la semilla de ese `run_id` (C7).
- La etapa `calibrate` nunca ajusta con pacientes de test ([P7](00-constitucion.md)).

## 5. Vista de componentes: el paquete `radoptima`

```mermaid
flowchart TB
    subgraph entry["entrypoints"]
        cli["CLI con Typer y Hydra: raíz de composición"]
    end
    subgraph top["capa de procesos"]
        tr["training"]
        un["uncertainty"]
        rep["reporting"]
    end
    subgraph mid["capa de piezas"]
        da["data"]
        mo["models"]
        ev["evaluation"]
    end
    co["contracts: C1, C3 y C6"]
    util["seeding y tracking"]
    entry --> top
    entry --> util
    top --> mid
    mid --> co
```

### Regla de dependencias

| Capa | Módulos | Puede importar | No puede importar |
|---|---|---|---|
| 1 | `entrypoints` | Todo (es la raíz de composición) | — |
| 2 | `training`, `uncertainty`, `reporting` | Las capas 3 y 4, y las utilidades | Los otros módulos de su capa, `entrypoints` |
| 3 | `data`, `models`, `evaluation` | La capa 4 | Los otros módulos de su capa y las capas superiores |
| 4 | `contracts` | Solo librerías externas (NumPy) | Ningún módulo del paquete |
| — | `seeding`, `tracking` | Solo librerías externas | Ningún otro módulo del paquete |

Consecuencias que importan:
- `evaluation` no conoce `models` ni `data`: mide igual cualquier predicción, venga del método que venga (QA-2).
- `data` y `models` no se conocen: la red recibe tensores, no pacientes.
- PyTorch solo se usa en `models`, `training`, `uncertainty` y `seeding`. Los datos, las métricas y las figuras trabajan con NumPy.
- `training` y `uncertainty` no se conocen: los checkpoints se guardan y se cargan con funciones de `models`.
- `import-linter` hace cumplir la regla en la CI (ver [§10](#10-funciones-de-aptitud)).

### Módulos

| Módulo | Contenido | Contratos | Fase de la guía |
|---|---|---|---|
| `contracts` | Tipos `PatientSample`, `DosePrediction` y los de las métricas | C1, C3, C6 | — |
| `data` | Descarga y carga de OpenKBP, tensor de entrada y normalización, aumentos con intercambio de parótidas y perturbaciones fuera de distribución | C1, C2 | 1 y 3 |
| `models` | U-Net 3D con dropout, y guardado y carga de checkpoints | C2 | 2 |
| `training` | Bucle de entrenamiento, pérdida L1 en la región válida, precisión mixta, reanudación y selección por el *dose score* de validación | C2, C7 | 2 |
| `uncertainty` | MC Dropout, deep ensemble y TTA; escalado de `σ` y predicción conformal | C3, C4, C5 | 3 |
| `evaluation` | *Dose score*, *DVH score* y error por estructura; correlación, calibración, curvas de rechazo, AUROC, respuesta a perturbaciones y pruebas estadísticas | C6 | 4 |
| `reporting` | Cortes axiales de un paciente, y tablas y figuras del informe (guía, §2.2, §5.4 y §5.5) | C1, C3, C6 | 1 y 4 |
| `seeding` | Fija las semillas de Python, NumPy y PyTorch, y deriva las de cada parte de una ejecución | — | — |
| `tracking` | Interfaz `RunTracker` y su implementación en MLflow | C7 | — |
| `entrypoints` | CLI: un comando por etapa del flujo | — | — |

## 6. Vista de ejecución: predicción con MC Dropout

```mermaid
sequenceDiagram
    autonumber
    participant C as CLI
    participant D as data
    participant U as uncertainty
    participant M as models
    C->>M: cargar checkpoint
    C->>U: MCDropout(modelo, T)
    loop cada paciente sin predicción guardada
        C->>D: cargar PatientSample y construir el tensor
        U->>M: modo evaluación y solo el dropout activo
        loop T pasadas
            U->>M: forward(tensor)
            U->>U: pasar a Gy y guardar los vóxeles válidos
        end
        U->>U: media y desviación de cada vóxel
        U-->>C: DosePrediction (μ, σ)
        C->>C: guardar results/predictions/run_id/patient_id.npz
    end
```

- De cada pasada solo se conservan los vóxeles de la región válida: con T = 30 son unos 30 MB en el paciente mediano y unos 220 MB en el mayor. A disco solo van `μ` y `σ` (R-10).
- La función que reactiva el dropout deja la normalización en modo evaluación; un test lo comprueba (guía, §7.2).

## 7. Formatos en disco

| Qué | Dónde | Formato |
|---|---|---|
| Datos originales | `data/raw/open-kbp/` | CSV del repositorio oficial |
| Casos preparados | `data/processed/<split>/<patient_id>.npz` | Volúmenes de C1, comprimidos |
| Modelos | `checkpoints/<run_id>/` | Pesos, estado del optimizador y época, para reanudar |
| Predicciones | `results/predictions/<run_id>/<patient_id>.npz` | C3: solo los vóxeles de la región válida, en `float32` |
| Métricas | `results/metrics/<run_id>/` | Tabla por paciente y curvas de rechazo en CSV, y agregados en MLflow |
| Informe | `results/report/` | Figuras y tablas |

## 8. Vista de despliegue

| Entorno | Qué corre | Notas |
|---|---|---|
| Portátil de cada integrante (Windows o Linux) | Preparación de datos, tests, evaluación, informe e interfaz de MLflow | Entorno fijado con uv ([ADR-005](09-decisiones.md#adr-005)) |
| Portátil de Ronald, con GPU ([ADR-012](09-decisiones.md#adr-012)) | Entrenamiento principal y predicciones | Cada checkpoint se copia fuera del portátil, y las predicciones se comparten con el equipo |
| Cuaderno de Kaggle, opcional | Redes del ensemble | Clona el repositorio en el commit acordado, instala el paquete, descarga OpenKBP en la propia sesión y solo llama a la CLI |
| GitHub Actions | Lint, `import-linter` y tests | Nunca usa datos reales, solo volúmenes sintéticos |

## 9. Aspectos transversales

| Aspecto | Decisión |
|---|---|
| Configuración | Hydra con los grupos `dataset/`, `model/`, `train/`, `uncertainty/`, `predict/`, `perturbation/` y `experiment/`, y *multirun* para semillas y barridos. Nada fijo en el código |
| Registro de experimentos | MLflow local: la configuración como parámetros, el commit como etiqueta, métricas globales y por paciente, y artefactos ([ADR-004](09-decisiones.md#adr-004)) |
| Semillas | `seed_everything` fija las de Python, NumPy y PyTorch al empezar cada ejecución. Las máscaras de MC Dropout y los remuestreos del bagging dependen de la semilla |
| No determinismo | En GPU se documenta qué operaciones no son deterministas y cuánto varían los resultados |
| Región válida | Toda pérdida y toda métrica se calcula dentro de la región donde la dosis es válida (`possible_dose_mask`) |
| Unidades | Se trabaja normalizado y se reporta siempre en Gy (C2) |
| Logging | Módulo `logging` estándar; nada de `print` dentro del paquete |
| Seguridad | Ni datos, ni credenciales, ni tokens en git; las claves van en variables de entorno |

## 10. Funciones de aptitud

Son comprobaciones automáticas que impiden que la arquitectura se degrade. Corren en la CI:

| Función | Qué protege |
|---|---|
| `import-linter` con la [regla de dependencias](#regla-de-dependencias) | Que la evaluación siga siendo independiente de la red (QA-2) y que los módulos sigan separados (QA-6) |
| Tests de las métricas contra el código oficial de OpenKBP, en casos sintéticos | Que nuestros números sean comparables con el desafío (RNF-06) |
| Test de MC Dropout: el dropout cambia entre pasadas y la normalización no | Que la incertidumbre se genere como dice la guía |
| Test del volteo: al voltear se intercambian las parótidas | Que no se enseñe anatomía incorrecta |
| Test de calibración con datos gaussianos sintéticos: un `σ` correcto cubre la fracción nominal | Que el código de cobertura y de recalibración no esté sesgado |

## 11. Puntos de extensión

- **Método de incertidumbre nuevo:** otra implementación de C4 que produzca una `DosePrediction`; la evaluación no cambia.
- **Recalibrador nuevo:** otra implementación de C5.
- **Dataset nuevo:** otro cargador que produzca `PatientSample` (C1), por ejemplo GDP-HMM si algún día vuelve a ser accesible.
- **Registro distinto:** otra implementación de `RunTracker` (C7), por ejemplo una tabla CSV.

## 12. Estructura del repositorio

Lo que aún no existe llega con su tarea ([lista de tareas](../docs/Tareas.md)).

```text
RadOptima/
├── .sdd/                      especificación
├── .github/                   plantilla de PR y CI
├── docs/                      lista de tareas hasta la entrega
├── main.tex, preamble.tex,    estado del arte (fuente) y su PDF
│   refs.bib, Estado_del_Arte_Equipo8.pdf
├── guia_incertidumbre.md      guía del flujo del proyecto
├── src/radoptima/
│   ├── contracts/             C1, C3 y C6
│   ├── data/                  OpenKBP, tensor de entrada, aumentos, perturbaciones
│   ├── models/                U-Net 3D y checkpoints
│   ├── training/              bucle de entrenamiento y pérdidas
│   ├── uncertainty/           MC Dropout, ensembles, TTA y recalibración
│   ├── evaluation/            métricas y estadística
│   ├── reporting/             tablas y figuras
│   ├── tracking/              RunTracker y MLflow
│   ├── seeding.py             semillas
│   └── entrypoints/           cli.py (raíz de composición)
├── configs/                   configuración de Hydra por grupos
├── tests/                     unit/, contracts/, integration/
├── notebooks/                 exploración y cuaderno de la nube
├── scripts/                   pruebas puntuales, fuera del paquete
├── pyproject.toml, uv.lock    dependencias y versiones exactas
├── data/                      fuera de git
├── checkpoints/               fuera de git
├── mlruns/                    fuera de git
└── results/                   fuera de git
```

## 13. Stack

| Necesidad | Tecnología | Estado |
|---|---|---|
| Lenguaje | Python, de 3.11 a 3.13 | Decidido |
| Redes neuronales | PyTorch 2.14, la misma versión en todos los equipos: `cuda` (CUDA 13.0) donde se entrena y `cpu` en el resto y en la CI | Decidido ([ADR-010](09-decisiones.md#adr-010)) |
| Transformaciones 3D | MONAI | Opcional, solo si ahorra tiempo ([ADR-010](09-decisiones.md#adr-010)) |
| Carga de OpenKBP | Módulo propio con pandas, comprobado contra el oficial | Decidido ([ADR-013](09-decisiones.md#adr-013)) |
| Métricas de OpenKBP | Módulo propio con NumPy, comprobado contra el código oficial | Decidido ([ADR-013](09-decisiones.md#adr-013)) |
| Cálculo numérico y estadística | NumPy y SciPy (Spearman, Wilcoxon) | Decidido |
| AUROC | Fórmula por rangos con SciPy, comprobada contra scikit-learn | En uso (T-023) |
| Figuras | Matplotlib | Instalado (T-006) |
| Configuración | Hydra | Decidido ([ADR-004](09-decisiones.md#adr-004)) |
| Experimentos | MLflow local | Decidido ([ADR-004](09-decisiones.md#adr-004)) |
| Calidad | pytest, ruff, import-linter, pre-commit y GitHub Actions | Decidido |
| CLI | Typer | En uso (T-003) |
| Gestor de entornos | uv | Decidido ([ADR-005](09-decisiones.md#adr-005)) |
