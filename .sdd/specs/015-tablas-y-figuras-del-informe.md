# SPEC-015: Tablas y figuras del informe

| Campo | Valor |
|---|---|
| Estado | `implementada` |
| Autor(es) | Josué |
| Fecha | 2026-12-27 |
| Tareas | T-028 |
| Contratos afectados | C6 |

## 1. Contexto y motivación

La [guía](../../guia_incertidumbre.md) pide en §5.3 a §5.5 el costo de cada método, seis figuras y una tabla resumen. Las métricas ya se guardan (T-013, T-023), las pruebas estadísticas están programadas (T-026) y los cortes axiales también (T-012), pero nada lo reúne. Con esta tarea, un solo comando rehace todas las tablas y figuras a partir de lo guardado ([CA-04](../01-especificacion.md#6-criterios-de-aceptación-del-proyecto)).

## 2. Comportamiento esperado

```bash
uv run radoptima report                                  # con las evaluaciones de validación
uv run radoptima report report.split=test                # después de la ejecución final (T-029)
uv run radoptima report 'report.runs=[<a>,<b>]'          # solo con esas evaluaciones
uv run radoptima report 'report.trackers=[mlruns,otra]'  # costos registrados en varios ordenadores
```

**Qué evaluaciones usa.** Las busca en `results/metrics/` y se queda con las de la partición pedida. Se detiene y dice cuáles son si hay dos de lo mismo (método, muestras, recalibración y perturbación), si un modelo se midió limpio, recalibrado o perturbado con redes distintas, si falta la línea base o si no tienen los mismos pacientes, niveles o fracción de error alto. Las que están a medias, o son de una versión anterior de `evaluate`, se saltan con un aviso; si se pidieron con `report.runs`, son un error.

**Qué deja.** Una carpeta nueva por informe, `results/report/<partición>_<fecha y hora>/`, para no mezclar resultados de dos momentos:

- `report.md`: las tablas, las figuras con su explicación, las advertencias que correspondan, y el commit y las evaluaciones que se usaron.
- `tables/`: cada tabla en CSV, sin redondear.
- `figures/`: cada figura en PNG y en PDF.

| Tabla | Contenido |
|---|---|
| `summary` | La de la guía (§5.5): un modelo por fila. *Dose* y *DVH score*, con su desviación entre pacientes; Spearman, cobertura al 95 % y AUROC, con su intervalo de confianza del 95 %; y tiempos. Añade la **cobertura de referencia** |
| `comparison` | Cada método frente a la línea base en *dose* y *DVH score*: diferencia mediana, tamaño del efecto y p-valor de Wilcoxon, corregido con Holm en cada métrica |
| `dvh_errors` | Error de cada métrica DVH, por estructura y modelo (guía, §5.1) |
| `cost` | Horas de entrenamiento, segundos por paciente, memoria y GPU (guía, §5.3) |
| `calibration` | Cobertura y anchura de los intervalos por zona y nivel, antes y después de recalibrar |
| `perturbations` | `σ` media en cada nivel, cuánto crece y su correlación con la intensidad |

| Figura | Contenido |
|---|---|
| `01_patients_<modelo>` | TC y contornos, dosis real, predicha, error y `σ` de tres pacientes |
| `02_error_vs_uncertainty` | Por método: arriba, un punto por paciente; abajo, el error medio de los vóxeles agrupados según su `σ` |
| `03_calibration` | Cobertura prometida y real, por método y zona, antes y después de recalibrar |
| `04_rejection` | Error de lo que queda al descartar los vóxeles más inciertos, con la curva ideal y la de descartar al azar |
| `05_dvh_<modelo>` | Curvas DVH, real y predicha, de los mismos tres pacientes. Sin bandas (ver §3) |
| `06_perturbations` | `σ` media según la intensidad de cada perturbación, por método |

- **Los tres pacientes** se eligen con una regla fija sobre el *dose score* de la línea base, para no escoger los que quedan bien: el **difícil** es el de mayor error; el **típico**, el más cercano a la mediana; y el de **estructuras faltantes**, al que le faltan más (si hay empate, el más cercano a la mediana). Son los mismos en todos los métodos.
- Las figuras 1 y 5 necesitan los volúmenes. Si las predicciones o los datos no están en este ordenador, no se hacen y el informe lo dice; lo demás solo necesita `results/metrics/`.
- Las tablas y figuras que no tienen datos, por ejemplo sin perturbaciones, no aparecen.
- **Advertencias del informe:**
  - Las evaluaciones recalibradas de validación se ajustaron con los mismos pacientes con los que se miden: su cobertura es optimista.
  - Se entrenó o se predijo en GPU distintas: esos tiempos no se comparan.
  - Falta parte de un costo: hay que añadir a `report.trackers` el `mlruns` del ordenador donde se registró.
  - MC Dropout o TTA usan otra red que la línea base: la diferencia no se debe solo al método.

## 3. Fuera de alcance

- **Bandas en las curvas DVH** (T-034, aplazada). Las predicciones guardan `μ` y `σ` de cada vóxel, y con eso no se puede saber cuánto varía una curva: depende de si los errores de los vóxeles vecinos van juntos. En una simulación con `pt_201` y `σ` de 3 Gy por vóxel, la dosis media de la parótida izquierda variaba 0,2 Gy con errores independientes y 2,1 Gy con errores suaves.
- Elegir la puntuación por paciente y los umbrales ([D5](../09-decisiones.md#d5), T-027). `report.score` y `evaluate.high_error_fraction` son provisionales.
- Redactar el informe (T-030).

## 4. Contratos afectados

C6, versión v0.10. Solo se añade:

- `evaluate` guarda `reliability.csv`, con el error medio de los vóxeles de cada paciente agrupados por su `σ`, y la columna `n_samples` en `per_patient.csv`.
- `PatientUncertainty` tiene un campo nuevo, `reliability`, de tipo `ReliabilityCurve`.

## 5. Criterios de aceptación

- [x] CA-1: los números de `summary` son los que `evaluate` guardó en MLflow, y los de `comparison`, los de `compare_to_baseline`.
- [x] CA-2: la curva por grupos de `σ` da los valores calculados a mano, también con empates, y sus grupos promedian el error total.
- [x] CA-3: el tiempo de entrenamiento suma todas las épocas de todas las redes del método, aunque estén en registros distintos. Si falta alguna, el costo aparece como no disponible, nunca a medias.
- [x] CA-4: se rechazan, con un mensaje que dice qué hacer, las evaluaciones repetidas, incompatibles o sin línea base.
- [x] CA-5: los pacientes de las figuras siguen la regla de §2 y no se repiten.
- [x] CA-6: cada figura dibuja los datos de su método, y la cobertura de referencia solo aparece antes de recalibrar.
- [x] CA-7: la curva de una perturbación usa los mismos pacientes en todos sus niveles, también en el 0.
- [x] CA-8: sin volúmenes se hace todo salvo las figuras 1 y 5, y el informe lo dice.
- [x] CA-9: el comando funciona desde las predicciones guardadas hasta el informe, y dos informes nunca se mezclan.

## 6. Plan técnico

- `evaluation`: `reliability_curve`, junto a `rejection_curve`, y `dvh_curve`, junto a las métricas DVH. Los empates de `σ` se reparten por igual entre los grupos, como en la curva de rechazo.
- `tracking`: `MlflowReader`, que lee las métricas de un registro sin escribir en él.
- `reporting`: `results.py` (qué es una evaluación y cómo se ordenan y comprueban), `tables.py`, `figures.py` y `report.py` (el documento). Reciben tablas ya leídas, sin tocar el disco.
- `entrypoints/report.py`: busca las evaluaciones, lee los costos y los volúmenes, y llama a `reporting`.

**Cobertura de referencia.** Un método perfecto con pocas muestras no llega a la cobertura prometida: al 95 %, con 5 redes cubre el 85 % ([C6](../03-contratos.md#c6-métricas)). Sin ese dato, un ensemble pequeño parecería peor de lo que es. Tras recalibrar, la referencia es el propio nivel.

**Línea de una `σ` ideal** (figura 2). Si el error sigue una normal de desviación `σ`, el error absoluto medio es `σ·√(2/π)`, el 80 % de `σ`.

**Alternativas descartadas**

| Alternativa | Por qué no |
|---|---|
| Que `train` y `predict` escriban el costo en un archivo propio | Ya está en MLflow (C7), también el de las redes entrenadas antes de esta tarea |
| Escribir a mano la lista de evaluaciones | Son unas 40, contando perturbaciones |
| Dispersión con todos los vóxeles | Son millones de puntos superpuestos, y juntar pacientes puede inventar una relación ([SPEC-011](011-calidad-de-la-incertidumbre.md)) |
| Leer los agregados de MLflow | Salen iguales de `per_patient.csv`, y así basta con compartir una carpeta pequeña |

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-028 | Tablas y figuras del informe, y el comando `radoptima report` | Josué |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| Mezclar redes o versiones distintas en una tabla | Se detiene si hay dos evaluaciones de lo mismo o si un modelo aparece con redes distintas, avisa si un método usa otra red que la línea base y guarda la lista de las usadas |
| Escoger pacientes que favorecen al modelo | Regla fija, escrita antes de ver resultados |
| Mirar el test antes de tiempo ([P7](../00-constitucion.md)) | La partición por defecto es validación, y `predict` rechaza el test hasta la ejecución final |

## 9. Verificación

- Tests con valores calculados a mano, y otros que miran lo que dibuja cada figura.
- Test del comando completo: predicciones guardadas, `evaluate`, `calibrate` y `report`.
- Errores introducidos a propósito en el código, para comprobar que los tests los detectan.
- Revisión visual con datos inventados y, el 2026-12-29, con las evaluaciones de validación de la primera línea base (MC Dropout y TTA). **Falta** repetirla con el ensemble y las perturbaciones, después de T-025.

## 10. Referencias

- [Guía de incertidumbre, §5](../../guia_incertidumbre.md) y [protocolo](../05-metodologia.md#protocolo).
- [SPEC-004](004-estadistica.md), [SPEC-011](011-calidad-de-la-incertidumbre.md), [SPEC-012](012-recalibracion.md) y [SPEC-013](013-figuras-axiales.md).
