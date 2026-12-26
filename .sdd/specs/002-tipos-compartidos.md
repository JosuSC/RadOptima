# SPEC-002: tipos de datos compartidos

| Campo | Valor |
|---|---|
| Estado | `en revisión` |
| Autor(es) | Ronald + Claude |
| Fecha | 2026-12-25 |
| Tareas | T-007 |
| Contratos afectados | C1 y C3, que pasan a v0.2 |

## 1. Contexto y motivación

Casi todas las tareas intercambian lo mismo: un paciente o una predicción. Con esos dos tipos y un paciente sintético, cada integrante puede programar y probar su módulo sin esperar a los datos reales ni a la red.

## 2. Comportamiento esperado

- **`PatientSample` (C1) y `DosePrediction` (C3)** se validan al crearse: si algo está mal, dan un error que dice qué campo falla y por qué. Después no se pueden modificar.
- **Guardar y leer.** `save_sample` y `load_sample` para pacientes, `save_prediction` y `load_prediction` para predicciones. Lo que se lee es igual a lo que se guardó.
- **Un corte no deja archivos a medias:** el archivo aparece con su nombre final solo cuando está completo. Así, quien se salta los pacientes ya hechos no confunde uno roto con uno terminado.
- **Paciente sintético** para los tests (`make_sample`): diminuto, con anatomía y dosis verosímiles, y con las estructuras que se quieran quitar.

## 3. Fuera de alcance

Leer los CSV de OpenKBP (T-009), construir el tensor de entrada (T-010) y los tipos de las métricas (C6), que llegan con T-013 y T-023.

## 4. Contratos afectados

[03-contratos.md](../03-contratos.md) pasa a v0.2:

- **C1:** `ct_hu` pasa a llamarse `ct`, porque los valores de OpenKBP no son unidades Hounsfield estándar: el aire vale 0 y se recomienda recortar a [0, 4095].
- **C2:** la TC se recorta a [0, 4095], y no a [−1000, 1500].
- **C3:** fuera de la región válida, `μ` y `σ` valen 0. Guardar una predicción que no lo cumpla es un error.

## 5. Criterios de aceptación

- [x] CA-1: cada invariante de C1 y C3 tiene un test que la incumple y comprueba el error.
- [x] CA-2: un paciente y una predicción guardados y leídos son idénticos, también sin dosis, sin `σ` y con estructuras faltantes.
- [x] CA-3: si falla la escritura, no queda ningún archivo con el nombre final.
- [x] CA-4: los nombres de estructuras del código y de `configs/dataset/openkbp.yaml` coinciden.
- [x] CA-5: `contracts` solo depende de NumPy y de la biblioteca estándar.

## 6. Plan técnico

- Clases de datos inmutables. Los arrays se guardan como vistas de solo lectura, sin copiar.
- Archivos `.npz` comprimidos. De las predicciones se guardan solo los vóxeles de la región válida y la propia máscara, para que el archivo se pueda leer sin el paciente (R-10).
- Se escribe en un archivo temporal de la misma carpeta y se renombra al terminar.
- **Descartado:** pickle, que ejecuta código al leer; HDF5, que añade una dependencia sin ventaja para archivos de unos pocos MB.

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-007 | Tipos, guardado y paciente sintético | Ronald + Claude |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| La validación ralentiza la carga durante el entrenamiento | Solo son comprobaciones de NumPy sobre arrays en memoria; se mide con un paciente real en T-009 |

## 9. Verificación

Tests de contrato en `tests/contracts/`, con el paciente sintético.

## 10. Referencias

`data-description.pdf` y `provided_code/` del [repositorio de OpenKBP](https://github.com/ababier/open-kbp); [C1](../03-contratos.md#c1-patientsample) y [C3](../03-contratos.md#c3-doseprediction).
