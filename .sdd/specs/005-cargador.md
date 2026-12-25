# SPEC-005: cargador de OpenKBP

| Campo | Valor |
|---|---|
| Estado | `en revisión` |
| Autor(es) | Ronald + Claude |
| Fecha | 2026-12-25 |
| Tareas | T-009 |
| Contratos afectados | Ninguno: produce el `PatientSample` de C1 |

## 1. Contexto y motivación

OpenKBP guarda cada volumen en un CSV con los índices de los vóxeles que no son 0. El resto del proyecto trabaja con `PatientSample` (C1) y no debe saber nada de ese formato.

## 2. Comportamiento esperado

- **`load_patient(folder, split, grid) -> PatientSample`** lee la carpeta de un paciente. Las estructuras que no tienen archivo no aparecen en `structures`.
- **`uv run radoptima prepare`** convierte los 340 pacientes y los guarda en `data/processed/<split>/<patient_id>.npz`. Es la etapa `prepare` de la [arquitectura](../02-arquitectura.md#4-vista-del-flujo-de-datos).
  - Salta los pacientes ya preparados: si se corta, se repite el mismo comando. Para rehacerlos se borra `data/processed/`.
  - Si faltan pacientes, lo dice y no empieza.
- Un archivo mal formado da un error que nombra al paciente y dice qué falla.

## 3. Fuera de alcance

El tensor de entrada y los aumentos (T-010), y el análisis exploratorio (T-011).

## 4. Contratos afectados

Ninguno.

## 5. Criterios de aceptación

- [x] CA-1: un paciente escrito en el formato de OpenKBP y leído es idéntico al original, también si le faltan estructuras.
- [x] CA-2: en los 340 pacientes reales, los volúmenes son iguales a los del cargador oficial, vóxel a vóxel.
- [x] CA-3: `prepare` se puede cortar y repetir, y no rehace lo que ya está.
- [x] CA-4: un índice fuera de la rejilla, un valor vacío o un paciente de menos dan un error claro.

## 6. Plan técnico

- Módulo `radoptima.data.openkbp`, con pandas para leer los CSV. Los índices recorren la rejilla en orden C, igual que en el cargador oficial (`np.put`).
- **Por qué no el cargador oficial** ([ADR-013](../09-decisiones.md#adr-013)): devuelve lotes con los canales al final, pensados para TensorFlow, y necesita `more_itertools` y `tqdm`. Aquí basta con leer un paciente, y la igualdad con el oficial se comprueba en los 340.
- **Para qué sirve `prepare`:** no ahorra tiempo, porque leer los CSV de un paciente cuesta menos de una décima de segundo. Sirve para tener un solo formato, comprobar todos los pacientes una vez y reducir los datos, lo que ayuda a llevarlos a Kaggle.

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-009 | Cargador y comando `prepare` | Ronald + Claude |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| Un error de ejes o de orden pasaría desapercibido | Comparación con el cargador oficial en todos los pacientes (CA-2) |
| Quedan casos preparados con una versión antigua del código | Se borra `data/processed/` y se repite `prepare`; tarda unos minutos |

## 9. Verificación

Tests con el paciente sintético escrito en el formato de OpenKBP, y una comparación con el cargador oficial sobre los datos reales. El 2026-12-25 los 340 pacientes salieron idénticos; prepararlos tardó 2 min 20 s y ocupan 278 MB, frente a 2,0 GB en CSV.

## 10. Referencias

`provided_code/data_loader.py` y `provided_code/utils.py` del [repositorio de OpenKBP](https://github.com/ababier/open-kbp); [C1](../03-contratos.md#c1-patientsample); guía, §2.2.
