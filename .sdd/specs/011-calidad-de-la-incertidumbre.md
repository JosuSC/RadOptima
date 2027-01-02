# SPEC-011: métricas de calidad de la incertidumbre

| Campo | Valor |
|---|---|
| Estado | `en revisión` |
| Autor(es) | Josué + Claude |
| Fecha | 2026-12-25 |
| Tareas | T-023 |
| Contratos afectados | C6 y C7 (cambian) y C5 (se precisa) |

## 1. Contexto y motivación

Los métodos de incertidumbre ya dan una `σ` por vóxel ([SPEC-010](010-metodos-de-incertidumbre.md)), pero un mapa de `σ` no demuestra nada ([P10](../00-constitucion.md)). Estas métricas responden a las tres preguntas de la [hipótesis](../01-especificacion.md#2-hipótesis-de-trabajo):

| Pregunta | Métricas |
|---|---|
| ¿La duda aparece donde hay error? (PI-1) | Spearman y curva de rechazo |
| ¿Los márgenes se cumplen? (PI-2) | Cobertura y anchura de los intervalos |
| ¿Sirve para señalar pacientes? (PI-3) | AUROC, Spearman por paciente y respuesta a las perturbaciones |

Se pueden programar y comprobar ya, con datos sintéticos, sin esperar a la red entrenada (T-016). Desbloquean T-024, T-027 y T-028.

## 2. Comportamiento esperado

### Por paciente

`evaluate_uncertainty(sample, prediction, levels) -> PatientUncertainty`. Solo mira la región válida.

| Resultado | Definición |
|---|---|
| `dose_score` | Error absoluto medio, el mismo de [SPEC-008](008-metricas-de-exactitud.md) |
| `scores` | Puntuaciones candidatas del paciente, en Gy: `σ` media en la región válida (`body`) y dentro de los PTV y OAR (`structures`). Las estructuras son siempre las del paciente original, también si la entrada se perturbó |
| `spearman_voxel` | Spearman entre `σ` y `\|y − μ\|` |
| `coverage` | Para cada nivel, fracción de vóxeles con `\|y − μ\| ≤ k·σ`, en tres zonas: toda la región válida, los PTV y los OAR |
| `interval_width` | Para cada nivel, anchura media del intervalo, `2·k·σ`, en Gy y en las mismas zonas |
| `rejection` | Curva de rechazo, curva ideal y `ause` |

`k` es el cuantil de la normal (1,96 para el 95 %) o, si la predicción lleva recalibración conformal, su cuantil `q`.

### Por conjunto

- **`summarize_uncertainty(patients, high_error_fraction)`** da cada métrica con su intervalo de confianza por *bootstrap* sobre pacientes ([SPEC-004](004-estadistica.md)): las de arriba, `spearman_patient`, `auroc_high_error` y la `ause` por pacientes, estas tres para cada puntuación candidata.
- **`perturbation_response(levels, scores)`** da, para cada paciente, el Spearman entre la intensidad de la perturbación y su `σ` media, y **cuánto crece**: la `σ` media de cada nivel dividida entre la del nivel 0.
- **`reference_coverage(level, n_samples)`** da la cobertura que tendría un método perfecto con N muestras (ver la sección 6). Es una referencia, no un máximo.

### Comando

```bash
uv run radoptima evaluate evaluate.run=<run_id de una predicción>
```

Lee las predicciones guardadas, sin ejecutar la red (RF-06). En `results/metrics/<run_id>/` guarda `per_patient.csv`, con una fila por paciente, `rejection.csv`, con las curvas de rechazo, y `reliability.csv`, con el error por grupos de `σ` ([SPEC-015](015-tablas-y-figuras-del-informe.md)). Los agregados van a MLflow (C7).
- Si faltan pacientes, da un error: una predicción cortada no se evalúa a medias. Solo se aceptan las ausencias que `drop_oars` deja fuera a propósito.
- Con la línea base, que no tiene `σ`, solo calcula la exactitud.
- Con una entrada perturbada solo guarda las puntuaciones de `σ`: la dosis de referencia ya no corresponde a esa entrada ([SPEC-003](003-perturbaciones.md)).

## 3. Fuera de alcance

- Recalibrar (T-024), elegir la puntuación y los umbrales definitivos (T-027, [SPEC-017](017-criterios-de-la-evaluacion-final.md)) y dibujar las figuras (T-028).
- Comprobar si `σ` aporta algo que no se sepa ya mirando la dosis predicha: podría ser alta solo donde la dosis es alta. Se propone para T-027, repitiendo Spearman con `μ` en lugar de `σ`.

## 4. Contratos afectados

Josué aprobó estas cinco decisiones el 2026-12-26 (contratos v0.7):

| ID | Decisión | Alternativa descartada | Motivo |
|---|---|---|---|
| **a** | T-023 incluye el comando `evaluate` | Solo las funciones | La lista de tareas no lo menciona, SPEC-008 lo deja entre T-023 y T-027, y T-027 lo necesita desde el principio |
| **b** | C6: el valor global de Spearman es la **media de los pacientes**. La cobertura se da de las dos formas | Juntar los vóxeles de todos los pacientes | Juntarlos puede inventar una relación que no existe |
| **c** | C6: añadir `interval_width` y `reference_coverage` | Solo las métricas actuales | Sin la anchura, unos intervalos enormes parecen buenos |
| **d** | C7: `per_patient` se guarda en **CSV** | Parquet, añadiendo `pyarrow` | Parquet no funciona hoy: falta la librería. Son 40 o 100 filas |
| **e** | C6: dar la cobertura también **en los PTV y en los OAR** | Solo en toda la región válida | Una cobertura global buena puede esconder una mala en el tumor |

Además se precisan tres detalles:
- **C6:** la `ause` se divide entre el error total, para poder comparar métodos con distinta exactitud.
- **C6:** los nombres pasan de `coverage@0.95` a `coverage_95`, porque MLflow rechaza la `@`.
- **C5:** `calibration` guarda `sigma_scale` (con `σ` ya multiplicada) o un cuantil por nivel, como `q_95` (con `σ` sin cambiar). Así T-024 podrá recalibrar sin cambiar estas métricas.

## 5. Criterios de aceptación

- [x] CA-1: Spearman coincide con SciPy y AUROC con scikit-learn, también con empates.
- [x] CA-2: la curva de rechazo empieza en el `dose_score`. Si `σ` ordena igual que el error, la `ause` es 0; si es constante, coincide con la del azar.
- [x] CA-3: con vóxeles empatados en `σ`, la curva es la media de todos los órdenes posibles, y no depende del orden de los vóxeles.
- [x] CA-4: si la dosis real sale de `N(μ, σ)`, la cobertura coincide con la nominal en todos los niveles.
- [x] CA-5: `reference_coverage` coincide con una simulación para N = 3, 5, 18 y 30.
- [x] CA-6: multiplicar toda la `σ` por un factor no cambia Spearman, `ause` ni AUROC; solo la cobertura y la anchura.
- [x] CA-7: lo que hay fuera de la región válida no influye.
- [x] CA-8: una predicción sin `σ`, de otro paciente o sin dosis de referencia da un error claro, igual que una métrica que no está definida.
- [x] CA-9: el comando evalúa una carpeta de predicciones, guarda la tabla y las curvas, registra los agregados en MLflow y rechaza una carpeta incompleta.
- [x] CA-10: la respuesta a una perturbación distingue una subida grande de `σ` de una insignificante.
- [x] CA-11: si `σ` está bien en todo el cuerpo salvo en el tumor, la cobertura de los PTV lo muestra.

## 6. Plan técnico

- Módulo `radoptima.evaluation.uncertainty_quality`, con funciones puras de NumPy y SciPy. `PatientUncertainty` y `RejectionCurve` viven en `contracts`.
- Los niveles (50, 80, 90 y 95 %) y la fracción de pacientes con error alto (20 %) van en `configs/evaluate/default.yaml`. Quedaron fijados en [ADR-015](../09-decisiones.md#adr-015).
- **AUROC por rangos.** Da lo mismo que scikit-learn, que se usa en los tests para comprobarlo. Con scikit-learn, el resumen de 40 pacientes tardaba 51 s, y 39 eran del AUROC; por rangos tarda 15 s.
- **El comando mide todo antes de abrir la ejecución:** si un paciente falla, no queda ningún resultado a medias.

Las decisiones de diseño se comprobaron con simulaciones de datos sintéticos (2026-12-25):

- **La unidad es el paciente.** Con 40 pacientes simulados en los que `σ` no informa de nada, la media por paciente da un Spearman de 0,00, pero juntar todos los vóxeles da 0,53. También puede ocultar: una perturbación que sube `σ` un 5 % por nivel da 0,99 por paciente y 0,13 con todo junto.
- **Empates en `σ`.** Los negativos se ponen a 0 en cada pasada, así que puede haber muchos vóxeles con `σ` = 0. Con un 40 % de empates, la `ause` va de 0,15 a 0,53 según cómo se ordenen. Se reparte el error de cada grupo empatado por igual, que equivale a la media de todos los órdenes (0,31).
- **Cobertura con pocas muestras.** Un método perfecto tampoco llega al 95 % con `μ ± 1,96·σ` si `σ` se estima con pocas predicciones:

  | N | 3 | 5 | 18 (TTA) | 30 (MC Dropout) |
  |---|---|---|---|---|
  | Cobertura de referencia al 95 % | 77 % | 85 % | 93 % | 94 % |

  Supone que la dosis real y las N predicciones salen de la misma normal. **No es un máximo:** con N = 3, si las predicciones discrepan el doble de lo que se equivocan, la cobertura sube al 88 %; si discrepan la mitad, baja al 56 %. La fórmula es `2·F(z / √(1 + 1/N)) − 1`, con `F` la distribución t de Student con `N − 1` grados de libertad. Se mantiene el intervalo de C5 y se añade esta referencia, para no confundir un ensemble pequeño con uno mal calibrado.
- **Respuesta a las perturbaciones.** El Spearman solo dice si `σ` sube: da 1,00 tanto si crece un 2 % en total como si se triplica. Por eso se da también cuánto crece.
- **Cobertura por zonas.** Ejemplo: si los PTV son el 10 % de los vóxeles y solo se cubre el 60 % de ellos, con un 99 % en el resto la cobertura global sigue siendo del 95 %.
- **Intervalo del AUROC.** Si el valor real es 0,5, el intervalo del 95 % queda entero por encima el 3,5 % de las veces con 40 pacientes y el 2,5 % con 100. Lo esperado es un 2,5 %, así que el *bootstrap* de SPEC-004 sirve.
- **Costo.** Un paciente sintético con 970 000 vóxeles válidos tarda unos 2 s. No hace falta muestrear vóxeles.

**Descartado:** la correlación de Pearson, porque supone una relación lineal, y las puntuaciones únicas como CRPS, porque mezclan exactitud y calibración, que aquí se quieren ver por separado.

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-023 | Métricas de calidad de la incertidumbre | Josué + Claude |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| **Pocos pacientes para el AUROC.** En validación, el 20 % son 8. En la simulación, un AUROC real de 0,7 se distingue del azar cerca de la mitad de las veces con 40 pacientes, y un 84 % con los 100 de test | Dar siempre el intervalo de confianza y `spearman_patient`, que usa a todos los pacientes. En D5, elegir entre pocas puntuaciones |
| Esperar un Spearman por vóxel cercano a 1 | Ni una `σ` perfecta lo alcanza: en la simulación da entre 0,3 y 0,7, según cuánto varíe `σ`. Se dice en el informe |
| Los vóxeles de un paciente no son independientes (R-06) | Los intervalos de confianza remuestrean pacientes, nunca vóxeles |
| Los vóxeles con `σ` = 0 tienen un intervalo de anchura 0, y dividir entre `σ` no está definido | Aquí cuentan como cubiertos solo si el error es 0. T-024 tiene que tratarlos aparte |

## 9. Verificación

Tests unitarios con el paciente sintético y casos resueltos a mano, comparación con SciPy y scikit-learn, y un test de integración del comando. Con las primeras predicciones reales (T-025), revisión manual de los valores.

## 10. Referencias

- [C6](../03-contratos.md#c6-métricas); guía, §4.2 y §5.2; [protocolo](../05-metodologia.md#protocolo).
- Ilg et al. (2018), *Uncertainty Estimates and Multi-hypotheses Networks for Optical Flow*, ECCV: curva de rechazo y AUSE. [doi:10.1007/978-3-030-01234-2_40](https://doi.org/10.1007/978-3-030-01234-2_40)
- Poggi et al. (2020), *On the Uncertainty of Self-Supervised Monocular Depth Estimation*, CVPR: comparación con el azar. [doi:10.1109/cvpr42600.2020.00329](https://doi.org/10.1109/cvpr42600.2020.00329)
- Gneiting, Balabdaoui y Raftery (2007), *Probabilistic Forecasts, Calibration and Sharpness*, JRSS B 69, 243-268: por qué la cobertura se mira junto con la anchura. [doi:10.1111/j.1467-9868.2007.00587.x](https://doi.org/10.1111/j.1467-9868.2007.00587.x)
