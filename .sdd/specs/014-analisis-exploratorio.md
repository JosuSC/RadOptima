# SPEC-014: Análisis exploratorio de OpenKBP

| Campo | Valor |
|---|---|
| Estado | `implementada` |
| Autor(es) | Jery y Josué |
| Fecha | 2026-12-27 |
| Tareas | T-011 |
| Contratos afectados | C1 |

## 1. Contexto y motivación

T-011 describe la presencia de estructuras, las dosis de referencia y los volúmenes de los PTV en OpenKBP. Sirve para saber qué estructuras faltan, si las tres particiones se parecen y con cuántos casos se calcula cada métrica.

## 2. Comportamiento esperado

- Leer los pacientes preparados de uno en uno y retener únicamente una fila de métricas numéricas por paciente.
- Contar presencia y ausencia de estructuras y calcular volúmenes físicos de PTV para entrenamiento, validación, test y el conjunto completo.
- Describir dosis de referencia y métricas por estructura solo para entrenamiento y validación. No leer ni resumir dosis del conjunto de test.
- Guardar tablas CSV reproducibles en `results/exploratory_analysis/tables/`, una fila por paciente en `patient_metrics.csv` y figuras resumidas en `figures/`.
- Usar intervalos comunes y porcentajes dentro de cada partición en las comparaciones de histogramas.
- Escribir en el informe las cifras obtenidas de las tablas; limitarlo a cinco figuras sobre presencia de estructuras, volúmenes PTV, estructuras faltantes y dosis.
- Resumir en el informe qué muestran los datos: estructuras poco frecuentes, la que más cambia entre particiones y el rango de tamaños de los PTV. Son descripciones, no pruebas de que haya una diferencia.
- Si no hay pacientes preparados, avisar de que falta `radoptima prepare`, sin crear archivos.
- Citar OpenKBP y distinguir análisis exploratorio de validación clínica.

## 3. Fuera de alcance

- Evaluar predicciones de modelos o realizar validación clínica.
- Ajustar parámetros con los datos de validación.
- Usar la dosis de test, generar métricas de dosis para test o incluir datos de pacientes en git.
- Crear visualizaciones anatómicas adicionales a las tareas de análisis descritas.

## 4. Contratos afectados

C1: `load_sample` acepta `include_dose=False`, que devuelve el paciente con `dose_gy=None` sin leer su dosis. Es un parámetro opcional, así que lo que ya existía no cambia. La salida del análisis son tablas y figuras, no un contrato entre módulos.

## 5. Criterios de aceptación

- [x] CA-1: El comando `radoptima analyze` produce una fila por paciente sin almacenar cohortes de volúmenes en memoria.
- [x] CA-2: Las tablas de presencia y volúmenes incluyen los tres splits; las tablas de dosis solo incluyen train, validation y su agregado.
- [x] CA-3: Los histogramas comparables usan los mismos bordes de intervalos y muestran porcentajes de pacientes.
- [x] CA-4: El informe contiene cinco figuras y las interpretaciones y cifras se generan a partir de las tablas.
- [x] CA-5: Las pruebas comprueban valores conocidos, la omisión de dosis de test y la ejecución del comando.
- [x] CA-6: Las tres particiones se distinguen también con daltonismo, y las figuras y el informe usan los mismos nombres en español que las figuras axiales.
- [x] CA-7: Con `include_dose=False`, un paciente se lee aunque su dosis esté dañada: la prueba de que no se toca.
- [x] CA-8: Sin pacientes preparados, el comando termina con un aviso y no crea archivos.
- [x] CA-9: Los resultados de la ejecución local de 340 pacientes se añaden a `.sdd/04-datos.md`; no se suben archivos derivados.

## 6. Plan técnico

Crear un iterador de muestras preparadas por split, extraer métricas escalares en una pasada y construir todas las tablas y figuras a partir del `DataFrame` resultante. La dosis se extrae únicamente cuando el split es train o validation. Las figuras anatómicas no se repiten aquí: son de T-012 ([SPEC-013](013-figuras-axiales.md)).

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-011 | Analizar presencia de estructuras, dosis y volúmenes PTV | Jery y Josué |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| El procesamiento de dosis conserva inadvertidamente volúmenes del test | No acceder a `dose_gy` si el split es `test` y probar las columnas resultantes |
| Histogramas dan una impresión engañosa por tamaños de split distintos | Compartir bordes y normalizar cada histograma al porcentaje de pacientes |
| Interpretaciones no reflejan las cifras procesadas | Generar los textos numéricos directamente desde las tablas |

## 9. Verificación

- Pruebas unitarias con pacientes pequeños de dosis elegidas a mano: D95, media, máximo, medianas de grupo, porcentajes y lo que dibuja cada figura.
- Prueba del comando `analyze` con pacientes guardados en una carpeta temporal, sin sustituir ninguna función.
- Ejecución de `uv run radoptima analyze` con los 340 pacientes preparados disponibles y validación de los tamaños de las salidas.

## 10. Referencias

- [OpenKBP](https://github.com/ababier/open-kbp) y Babier *et al.*, *Medical Physics* 48(9), 2021.
- [Guía de incertidumbre, §2.2](../../guia_incertidumbre.md).
- [Reglas P2 y P7](../00-constitucion.md).
- [Datos y división oficial](../04-datos.md).
