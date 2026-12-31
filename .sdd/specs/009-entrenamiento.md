# SPEC-009: entrenamiento de la línea base

| Campo | Valor |
|---|---|
| Estado | `en revisión` |
| Autor(es) | Ronald + Claude |
| Fecha | 2026-12-25 |
| Tareas | T-015; `weight_decay`, T-016 |
| Contratos afectados | C7: `RunTracker` puede continuar una ejecución |

## 1. Contexto y motivación

Entrenar cuesta horas en un portátil que se puede suspender, calentar o apagar (R-03). El entrenamiento tiene que poder cortarse en cualquier momento, y lo mismo sirve para la línea base (T-016) y para cada red del ensemble (T-021).

## 2. Comportamiento esperado

```bash
uv run radoptima train train.epochs=100 seed=0    # empieza un entrenamiento
uv run radoptima train --resume <run_id>          # continúa uno cortado
```

- En cada época recorre los pacientes de entrenamiento, evalúa en validación con las métricas oficiales y escribe una línea con la pérdida, el *dose score*, el tiempo y la memoria de GPU.
- Guarda en `checkpoints/<run_id>/`:

| Archivo | Qué es |
|---|---|
| `best.pt` | La red con mejor *dose score* en validación: la que se usa para predecir |
| `last.pt` | La última época completa, con todo lo necesario para continuar |
| `config.yaml` | La configuración, que se usa al reanudar |
| `environment.txt` | Versiones de Python, PyTorch, CUDA y la GPU |

- Registra en MLflow la configuración, el commit, la semilla, las métricas de cada época y el costo (C7). Avisa si hay cambios sin commit, porque el resultado no se podría reproducir.
- Al reanudar se usa la configuración guardada, no la de la línea de comandos, y se continúa la misma ejecución de MLflow.
- Usa la GPU si la hay. Sin ella funciona igual, pero solo sirve para probar el código.

## 3. Fuera de alcance

Elegir los hiperparámetros y el número de épocas (T-016), y predecir con los modelos entrenados (T-018 a T-020 y T-025).

## 4. Contratos afectados

C7: `RunTracker` añade `run_id` y `resume_run(run_id, tags)`.

## 5. Criterios de aceptación

- [x] CA-1: un entrenamiento cortado y reanudado termina con los mismos pesos y la misma mejor puntuación que uno sin cortes, con aumento y dropout activos.
- [x] CA-2: la pérdida solo cuenta los vóxeles de la región válida, y cada paciente pesa lo mismo.
- [x] CA-3: `best.pt` es la época con mejor *dose score* de validación, aunque las siguientes empeoren.
- [x] CA-4: entrenar con un paciente que no es de entrenamiento, o validar con uno que no es de validación, da un error.
- [x] CA-5: el comando deja la ejecución completa en MLflow, y si se corta con Ctrl-C se puede continuar.
- [x] CA-6: con datos reales, la pérdida baja y el *dose score* de validación mejora.
- [x] CA-7: `train.weight_decay` reduce el tamaño de los pesos, y con 0 el entrenamiento es el mismo que sin él.

## 6. Plan técnico

- **Pérdida:** L1 media en la región válida de cada paciente, y después la media entre pacientes. Es el *dose score* sin pasar a Gy: se entrena lo mismo que se mide.
- **Optimizador:** Adam, con la tasa de aprendizaje bajando hasta casi 0 en forma de coseno, un paso por época. `train.weight_decay` añade una penalización L2 a los pesos, para frenar el sobreajuste. Está en 0 hasta que se pruebe en T-016 con el valor de C3D, 1e-4 (Liu *et al.*, 2021).
- **Precisión mixta:** `float16` con escalado de gradientes, solo en GPU. `bfloat16` no necesitaría escalado, pero no todas las GPU de Kaggle lo aceleran.
- **Azar por época:** el orden, el aumento y el dropout salen de la semilla y del número de época. Así no hace falta guardar el estado de los generadores, y el número de procesos que cargan datos no cambia el resultado. Para eso, la carga de datos tiene su propio generador: si usara el global de PyTorch, cambiaría el dropout.
- `fit` va devolviendo un informe por época y no conoce MLflow: el registro lo hace la CLI.
- **Remuestreo (`train.bootstrap`):** cada red de un bagging entrena con una muestra con reemplazo que depende de su semilla.

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-015 | Bucle de entrenamiento y comando `train` | Ronald + Claude |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| La carga de datos frena la GPU | Se cargan en procesos aparte (`train.workers`); el tiempo por época se registra |
| La pérdida deja de ser un número a mitad de la noche | Se detiene con un error claro, y `last.pt` conserva la última época buena |
| En GPU, dos ejecuciones iguales no dan exactamente lo mismo | Se acepta (RNF-01); la variación se mide con las redes del ensemble |

## 9. Verificación

Tests en CPU con redes y pacientes diminutos, y un entrenamiento corto con pacientes reales.

El 2026-12-25, en CPU, con la red completa, 8 pacientes de entrenamiento y 4 de validación, el *dose score* de validación bajó de 19,0 a 11,4 Gy en 8 épocas; predecir siempre la dosis mediana da 22,7 Gy. Con dos procesos de carga, el resultado es idéntico al de cargar sin ellos y al de cortar y reanudar.

**En la RTX 4060 Laptop (8 GB)**, con precisión mixta y volúmenes de 128³:

| Canales base | Lote | Paso de entrenamiento | Memoria máxima | Una pasada al predecir |
|---|---|---|---|---|
| 16 (el actual) | 1 | 0,14 s | 1,5 GB | 37 ms |
| 16 | 2 | 0,28 s | 2,9 GB | 37 ms |
| 24 | 1 | 0,23 s | 2,3 GB | 66 ms |
| 32 | 1 | 0,28 s | 3,1 GB | 84 ms |

Sin precisión mixta, la red actual tarda el doble (0,28 s) y usa 2,7 GB. Una época con los 200 pacientes y la validación tarda 48 s con dos procesos de carga y 43 s con cuatro: **100 épocas son unos 80 minutos**. Se dejan dos procesos porque el portátil tiene poca memoria libre. Tras solo 2 épocas, el *dose score* de validación fue de 5,66 Gy.

## 10. Referencias

Guía, §3.2 y §7.3; [C7](../03-contratos.md#c7-runrecord-y-runtracker); [protocolo](../05-metodologia.md#protocolo). Liu *et al.*, *Medical Physics* 48(9), 2021 ([DOI](https://doi.org/10.1002/mp.15034)).
