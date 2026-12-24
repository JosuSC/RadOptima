# Reparto de tareas

Quién hace qué, en qué orden y en qué archivos. Las fechas y las casillas están en la [lista de pendientes](checklist.md); el estado oficial, en [08-tareas.md](../.sdd/08-tareas.md).

## Resumen

| Integrante | Bloque | Código | Búsqueda | Informe | Otros | Total |
|---|---|---|---|---|---|---|
| **Josué** | Solver en GPU e integración | 7 | 1 | 2 | 2 | **12** |
| **Ronald** | Datos | 9 | 1 | 2 | 0 | **12** |
| **Jery** | Evaluación y resultados | 9 | 1 | 2 | 0 | **12** |
| **Alex** | Búsqueda y líneas base | 9 | 1 | 2 | 0 | **12** |
| **Raidel** | Modelo | 8 | 1 | 2 | 1 | **12** |

**Cómo se buscó que fuera justo:**
- Todos suman 12 puntos (S = 1, M = 2, L = 3) y tienen una pieza grande, una parte de la búsqueda y una sección del informe.
- Los tamaños son una estimación. Si una tarea resulta mucho mayor, se avisa y se reequilibra.
- El reparto no tiene en cuenta los gustos ni la experiencia de cada uno. Si dos quieren cambiarse, **se cambia el bloque entero**, no tareas sueltas.

## Josué: solver en GPU e integración

Rama: `josue-feature`

| Orden | Tarea | Tamaño | Necesita | Está lista cuando |
|---|---|---|---|---|
| 1 | **T-019** Ampliar los contratos | S | — | `Case` guarda posición y volumen de los vóxeles, y el solver acepta varios planes por llamada |
| 2 | **T-018** Prueba de límites | S | — | Se sabe si conviene ajustar también los límites de dosis |
| 3 | **T-015** Solver rápido en GPU | L | T-019 | Resuelve lotes de planes en 14 s o menos por plan |
| 4 | **T-020** Lanzador de experimentos y CLI | M | T-007, T-008, T-015 | Un comando ejecuta un experimento y lo registra en MLflow |
| 5 | **T-034** Búsqueda, lote 1 | S | T-027 | 12 pacientes con sus mejores pesos |
| 6 | **T-035** Introducción, conclusiones y montaje | M | T-030 | El informe está completo y unificado |
| Siempre | **T-033** Revisar y fusionar pull requests | M | — | Ninguno espera más de un día |

**Sus archivos:** `src/radoptima/domain/contracts.py`, `src/radoptima/ports/`, `src/radoptima/adapters/solvers/torch_projected_gradient.py`, `src/radoptima/application/experiment_runner.py`, `src/radoptima/entrypoints/`, `scripts/`, `tests/conftest.py` y `configs/` (salvo los archivos de los demás).

## Ronald: datos

Rama: `ronald-feature`

| Orden | Tarea | Tamaño | Necesita | Está lista cuando |
|---|---|---|---|---|
| 1 | **T-007** Adaptador de PortPy | L | T-019 | Un paciente real se convierte en un `Case` válido |
| 2 | **T-021** Almacén de casos en HDF5 | M | T-019 | Un caso guardado y vuelto a leer es idéntico |
| 3 | **T-022** Pipeline DVC y división de pacientes | M | T-007, T-021 | `dvc repro` prepara los datos y la división es fija |
| 4 | **T-034** Búsqueda, lote 2 | S | T-027 | 12 pacientes con sus mejores pesos |
| 5 | **T-023** Línea base B3: plan ECHO | M | T-007, T-008 | El plan de referencia de cada paciente de test tiene su puntuación `S` |
| 6 | **T-035** Datos y preparación | M | T-022 | Su sección está revisada por otro |

**Sus archivos:** `src/radoptima/adapters/datasets/`, `src/radoptima/adapters/storage/`, `dvc.yaml`, `params.yaml`, `configs/dataset/`.

**Punto de partida:** `scripts/t004_download.py` ya descarga solo la parte útil de cada paciente, y [SPEC-002](../.sdd/specs/002-factibilidad.md#74-datos) explica los tamaños.

## Jery: evaluación y resultados

Rama: la que cree, por ejemplo `jery-feature`

| Orden | Tarea | Tamaño | Necesita | Está lista cuando |
|---|---|---|---|---|
| 1 | **T-008** Evaluador clínico | M | T-019 | Cumple los cuatro criterios de [SPEC-003](../.sdd/specs/003-puntuacion.md#5-criterios-de-aceptación) |
| 2 | **T-024** Solver de referencia con CVXPY | M | T-019 | Resuelve el caso sintético hasta el óptimo |
| 3 | **T-025** Equivalencia entre solvers | S | T-015, T-024 | La puntuación `S` de los dos difiere en 0,1 puntos o menos |
| 4 | **T-034** Búsqueda, lote 3 | S | T-027 | 12 pacientes con sus mejores pesos |
| 5 | **T-029** Análisis estadístico | M | — (empieza con datos inventados) | Compara dos métodos por paciente, con prueba y tamaño del efecto |
| 6 | **T-030** Tablas y figuras | M | T-020 (empieza con datos inventados) | Un comando genera todas las del informe |
| 7 | **T-035** Evaluación y resultados | M | T-031 | Su sección está revisada por otro |

**Sus archivos:** `src/radoptima/domain/evaluation.py`, `src/radoptima/adapters/solvers/cvxpy_reference.py`, `src/radoptima/reporting/`, `configs/solver/cvxpy_reference.yaml`.

**Punto de partida:** la fórmula de `S` ya está probada en `scripts/t004_score.py`.

## Alex: búsqueda y líneas base

Rama: la que cree, por ejemplo `alex-feature`

| Orden | Tarea | Tamaño | Necesita | Está lista cuando |
|---|---|---|---|---|
| 1 | **T-026** Búsqueda bayesiana de pesos (B2) | L | T-019 (empieza con un solver simulado) | Encuentra mejores pesos que el azar con las mismas evaluaciones |
| 2 | **T-027** Cuaderno de Colab para la búsqueda | S | T-007, T-008, T-015, T-026 | Mide un lote y se reanuda si se corta |
| 3 | **T-034** Búsqueda, lote 4 | S | T-027 | 12 pacientes con sus mejores pesos |
| 4 | **T-009** Entorno `PlanningEnv` | M | T-008, T-015 | Pasa las comprobaciones de Gymnasium y acepta unos pesos completos |
| 5 | **T-010** Líneas base B0 y B1 | M | T-009 | Plantilla y reglas se ejecutan como cualquier otro agente |
| 6 | **T-031** Ejecución final en test | S | T-010, T-012, T-023 | Todos los métodos están medidos en los pacientes de test, una sola vez |
| 7 | **T-035** Optimización, búsqueda y líneas base | M | T-031 | Su sección está revisada por otro |

**Sus archivos:** `src/radoptima/agents/baselines/`, `src/radoptima/application/planning_env.py`, `configs/env/`, `configs/experiment/`, los cuadernos nuevos de `notebooks/`.

**Punto de partida:** el [cuaderno de T-004](../notebooks/2026-12-24_josue_t004-nube.ipynb) ya resuelve la descarga, la GPU y la reanudación.

## Raidel: modelo

Rama: la que cree, por ejemplo `raidel-feature`

| Orden | Tarea | Tamaño | Necesita | Está lista cuando |
|---|---|---|---|---|
| 1 | **T-028** Rasgos anatómicos | M | T-019 | De un `Case` sale una fila con volúmenes, solapes y distancias |
| 2 | **T-003** Sección 9 del estado del arte | S | Opinión del equipo | El texto está en el documento original |
| 3 | **T-011** Modelo que predice los pesos | L | T-028 (empieza con pesos inventados); T-034 para entrenar | Supera a predecir siempre la media, en validación |
| 4 | **T-034** Búsqueda, lote 5 | S | T-027 | 12 pacientes con sus mejores pesos |
| 5 | **T-012** Refinar la predicción | M | T-011, T-026 | Mide cuánto mejora `S` con pocas reoptimizaciones |
| 6 | **T-032** Ablaciones | S | T-011 | Se sabe qué aporta cada grupo de rasgos |
| 7 | **T-035** Modelo, ablaciones y limitaciones | M | T-032 | Su sección está revisada por otro |

**Sus archivos:** `src/radoptima/domain/features.py`, `src/radoptima/agents/imitation/`, `configs/agent/`, `docs/estado-del-arte-seccion-9.md`.

## Quién espera a quién

```mermaid
flowchart LR
    C["T-019 Contratos<br/>Josué"] --> D["T-007 Adaptador<br/>Ronald"]
    C --> E["T-008 Evaluador<br/>Jery"]
    C --> S["T-015 Solver GPU<br/>Josué"]
    C --> B["T-026 Búsqueda<br/>Alex"]
    C --> R["T-028 Rasgos<br/>Raidel"]
    D --> N["T-027 Cuaderno<br/>Alex"]
    E --> N
    S --> N
    B --> N
    N --> L["T-034 Lotes<br/>Todos"]
    L --> M["T-011 Modelo<br/>Raidel"]
    R --> M
    M --> F["T-012 Refinar<br/>Raidel"]
    F --> T["T-031 Test<br/>Alex"]
    T --> I["T-035 Informe<br/>Todos"]
```

**Lo más delicado son T-007, T-008, T-015 y T-026.** Si una se retrasa más allá del 3 de enero, se retrasa la búsqueda y, con ella, el modelo.

## Reglas para no chocar

1. **Cada archivo tiene un solo dueño.** Si necesitas un cambio en el archivo de otro, pídeselo.
2. **Los contratos y los puertos solo los cambia Josué**, después de hablarlo con quien los usa.
3. **Los tests van en archivos propios**, con el nombre de tu módulo: `tests/unit/test_features.py`, por ejemplo.
4. **Trabaja solo en tu rama** y actualízala con `main` antes de empezar cada día ([flujo de git](../.sdd/07-flujo-git.md)).
5. **Pull requests pequeños:** uno por tarea, en cuanto funcione.
6. **Archivos que tocamos todos:**
   - `pyproject.toml` y `uv.lock`: añade dependencias con `uv add`. Si `uv.lock` da conflicto, quédate con el de `main` y ejecuta `uv lock`.
   - `docs/checklist.md` y `.sdd/08-tareas.md`: cambia solo las líneas de tus tareas.
7. **No esperes a los demás.** Los contratos ya definen qué entra y qué sale de cada pieza: usa el caso sintético o datos inventados hasta que llegue la pieza real.
8. **Si te bloqueas más de un día, avisa.** Es mejor mover una tarea que perder tres días.
9. **Los datos de pacientes nunca van a git**, ni se copian a Drive ni se comparten.

## Los lotes de la búsqueda

- Son unos 60 pacientes de entrenamiento; el número definitivo depende del sitio que se elija.
- La lista de cada lote sale de la división fija de T-022, así que nadie repite pacientes.
- Cada quien lo lanza en Colab con su cuenta. En el portátil de Josué, un paciente de próstata con 64 planes tarda entre 6 y 9 minutos; en Colab todavía no está medido.
