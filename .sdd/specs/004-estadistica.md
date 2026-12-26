# SPEC-004: análisis estadístico

| Campo | Valor |
|---|---|
| Estado | `en revisión` |
| Autor(es) | Ronald + Claude |
| Fecha | 2026-12-25 |
| Tareas | T-026 |
| Contratos afectados | Ninguno |

## 1. Contexto y motivación

El [protocolo](../05-metodologia.md#protocolo) pide comparar los métodos con pruebas estadísticas y dar intervalos de confianza, no solo promedios. Estas funciones reciben números por paciente, así que se pueden programar y comprobar antes de tener ningún modelo.

## 2. Comportamiento esperado

- **`compare_to_baseline(scores, baseline)`** compara cada método con la línea base. `scores` tiene, para cada método, un valor por paciente en el mismo orden (por ejemplo, el *dose score*). De cada comparación devuelve:
  - la mediana de las diferencias, método menos línea base: si es un error, negativa es mejor;
  - el tamaño del efecto, entre −1 y 1, con el mismo signo que la diferencia;
  - el p-valor de Wilcoxon y el p-valor corregido con Holm.
- **`compare_paired(method, baseline)`** hace una sola comparación, sin corregir.
- **`holm(p_values)`** corrige una lista de p-valores.
- **`bootstrap_interval(statistic, *data)`** da el valor de cualquier métrica y su intervalo de confianza, remuestreando **pacientes**. Sirve para Spearman, AUROC y cobertura.

## 3. Fuera de alcance

Calcular las métricas (T-013 y T-023) y presentarlas en tablas y figuras (T-028).

## 4. Contratos afectados

Ninguno.

## 5. Criterios de aceptación

- [x] CA-1: Wilcoxon y Holm coinciden con casos resueltos a mano.
- [x] CA-2: sin diferencias reales, la prueba da un falso positivo en torno al 5 % de las veces.
- [x] CA-3: el intervalo del 95 % contiene el valor verdadero en torno al 95 % de las veces, con 40 pacientes, que son los de validación. En las simulaciones, entre el 92 y el 96 %.
- [x] CA-4: el *bootstrap* remuestrea juntos los datos de cada paciente.
- [x] CA-5: datos de distinta longitud, vacíos o con valores que no son finitos dan un error claro.

## 6. Plan técnico

- Módulo `radoptima.evaluation.statistics`, con NumPy y SciPy.
- **Wilcoxon de rangos con signo, bilateral,** con `scipy.stats.wilcoxon`. Se eligió porque los errores por paciente no siguen una distribución normal.
- **Tamaño del efecto:** correlación biserial por rangos para datos pareados, que es la diferencia entre la suma de rangos a favor y en contra, dividida entre la suma total. Vale 1 si todos los pacientes cambian en el mismo sentido.
- **Holm** en lugar de Bonferroni: controla lo mismo y detecta más diferencias.
- **Bootstrap por percentiles.** Se descarta `scipy.stats.bootstrap`: si en un remuestreo la métrica no está definida (un AUROC sin ningún caso positivo), devuelve un intervalo vacío. Aquí esos remuestreos se descartan, y si son más del 5 % da un error, porque entonces hay muy pocos casos para fiarse.

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-026 | Estadística | Ronald + Claude |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| Remuestrear vóxeles en lugar de pacientes daría intervalos falsamente estrechos | Las funciones trabajan con un valor por paciente, y así se documenta (R-06) |
| Una diferencia significativa puede ser irrelevante en la práctica | Se informa siempre de la mediana de las diferencias y del tamaño del efecto, no solo del p-valor |

## 9. Verificación

Tests unitarios con casos resueltos a mano y simulaciones con semilla fija.

## 10. Referencias

Guía, §5.1; Holm, *A simple sequentially rejective multiple test procedure*, 1979; Kerby, *The simple difference formula*, 2014.
