# RadOptima
🧠 Predicción de la dosis 3D de radioterapia con estimación de incertidumbre: que el modelo diga, junto a cada predicción, cuánto confía en ella, y marque los casos que necesitan revisión humana. 🧬🎯

## El proyecto

Proyecto de Machine Learning del Equipo 8 (MATCOM): *Optimización de la Planificación de Radioterapia*.

El [estado del arte](Estado_del_Arte_Equipo8.pdf) (fuente en [`main.tex`](main.tex)) identifica como brecha abierta la **cuantificación de la incertidumbre de la predicción de dosis**: las redes predicen la dosis con exactitud, pero responden con la misma seguridad en un caso fácil que en uno raro. Partimos de una U-Net 3D entrenada en OpenKBP y medimos si su incertidumbre (MC Dropout, ensembles y TTA) se relaciona con el error, está calibrada y sirve para decidir qué casos revisar.

| Documento | Para qué sirve |
|---|---|
| [Guía del flujo](guia_incertidumbre.md) | Qué es la incertidumbre y cómo se hace cada fase, paso a paso |
| [Especificación (`.sdd/`)](.sdd/README.md) | Hipótesis, criterios de éxito, arquitectura, contratos, datos, metodología y decisiones |
| [Lista de tareas](docs/Tareas.md) | Qué hay que hacer, en qué orden, qué espera a qué y quién lo hace |

## Cómo contribuir

- `main` es la rama estable: **nunca** se hacen commits directos.
- Cada miembro trabaja en su propia rama y abre un pull request a `main` cuando su trabajo está completo y funcionando.
- Solo Josué aprueba y fusiona los pull requests.

Los detalles están en [`.sdd/07-flujo-git.md`](.sdd/07-flujo-git.md).

## Puesta en marcha

Hace falta [uv](https://docs.astral.sh/uv/getting-started/installation/) (en Windows: `winget install astral-sh.uv`) y Python 3.11, 3.12 o 3.13.

```bash
uv sync --extra cpu           # crea el entorno con las versiones exactas
uv run pre-commit install     # activa las comprobaciones antes de cada commit
```

El extra elige la variante de PyTorch, y hay que repetirlo cada vez que se ejecute `uv sync`; `uv run` no lo necesita:

| Extra | Para quién | Descarga de PyTorch en Windows |
|---|---|---|
| `cpu` | Todo el equipo | 124 MB |
| `cuda` | Solo quien entrena con una GPU de NVIDIA | 2,0 GB |

| Para | Comando |
|---|---|
| Ejecutar los tests | `uv run pytest` |
| Revisar el estilo | `uv run ruff check .` y `uv run ruff format .` |
| Comprobar las reglas entre módulos | `uv run lint-imports` |
| Ver la configuración de un experimento | `uv run radoptima config seed=1 uncertainty=mc_dropout` |
| Descargar OpenKBP (536 MB; si se corta, repetirlo) | `uv run radoptima fetch` |
| Preparar los pacientes descargados (unos minutos, 280 MB) | `uv run radoptima prepare` |
| Analizar estructuras, dosis y volúmenes de PTV | `uv run radoptima analyze` |
| Ver los experimentos registrados | `uvx mlflow@3.19.0 ui --backend-store-uri sqlite:///mlruns/mlflow.db` |

Los datos de OpenKBP van en `data/`, los modelos entrenados en `checkpoints/` y los resultados en `results/`. Nada de eso se sube a git (ver [`.sdd/04-datos.md`](.sdd/04-datos.md)).

`uv run radoptima analyze` guarda el informe en `results/exploratory_analysis/`: `tables/` contiene
los CSV, incluida una fila numérica por paciente, y `figures/` las cinco figuras. Lee los pacientes
de uno en uno. Cuenta estructuras y volúmenes PTV en los 340 pacientes; resume dosis solo en
entrenamiento y validación, sin leer la dosis del conjunto de test.

## Entrenar

Con `uv sync --extra cuda` instalado, esto debe responder `True`:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

```bash
uv run radoptima train seed=0              # empieza un entrenamiento
uv run radoptima train --resume <run_id>   # continúa uno cortado
```

Cada entrenamiento guarda su mejor modelo en `checkpoints/<run_id>/best.pt`. La configuración por defecto es la elegida en validación ([SPEC-016](.sdd/specs/016-ajuste-de-la-linea-base.md)): en una RTX 4060 Laptop tarda unas 2 h 20 min.

El entrenamiento principal y las cinco redes del ensemble los hace Ronald en su portátil; Kaggle queda de reserva ([ADR-012](.sdd/09-decisiones.md#adr-012), [ADR-014](.sdd/09-decisiones.md#adr-014)). El resto del equipo no necesita GPU: los demás módulos se programan y se prueban en CPU, y la evaluación usa las predicciones guardadas.

## Predecir con incertidumbre

```bash
uv run radoptima predict uncertainty=mc_dropout predict.runs=[<run_id>]
uv run radoptima predict uncertainty=tta predict.runs=[<run_id>]
uv run radoptima predict uncertainty=ensemble uncertainty.members=3 predict.runs=[<a>,<b>,<c>]
```

Las predicciones de validación quedan en `results/predictions/<run_id>/`. El test se rechaza: se reserva para la ejecución final.

## Recalibrar la incertidumbre

```bash
uv run radoptima calibrate calibrate.method=conformal calibrate.fit=<run_id de validación> calibrate.apply=<run_id de validación o de test>
```

Corrige el tamaño de `σ` para que los intervalos cubran lo que prometen. Siempre se ajusta con validación, y deja unas predicciones nuevas en `results/predictions/<run_id>/`, que se evalúan como las demás ([SPEC-012](.sdd/specs/012-recalibracion.md)). El otro método es `calibrate.method=scaling`.

## Evaluar

```bash
uv run radoptima evaluate evaluate.run=<run_id de una predicción>
```

Mide la exactitud y la calidad de la incertidumbre de una predicción guardada, sin GPU. Deja una fila por paciente en `results/metrics/<run_id>/per_patient.csv` y los agregados en MLflow ([SPEC-011](.sdd/specs/011-calidad-de-la-incertidumbre.md)).

## Reunir los resultados

```bash
uv run radoptima report
```

Junta todas las evaluaciones de validación en un informe nuevo, `results/report/<partición>_<fecha y hora>/`, con `report.md`, las tablas en CSV y las figuras en PNG y PDF ([SPEC-015](.sdd/specs/015-tablas-y-figuras-del-informe.md)). Necesita la evaluación de la línea base (`uncertainty=deterministic`).

- Si hay dos evaluaciones de lo mismo, se detiene y dice cuáles son: elige con `report.runs=[<a>,<b>]`.
- El costo sale de MLflow, así que quien entrene en otro ordenador tiene que compartir su carpeta `mlruns/`: `report.trackers=[mlruns,<otra>]`.
- Las evaluaciones anteriores a este comando hay que repetirlas con `radoptima evaluate`.
