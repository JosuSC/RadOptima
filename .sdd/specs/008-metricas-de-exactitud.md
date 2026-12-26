# SPEC-008: métricas de exactitud

| Campo | Valor |
|---|---|
| Estado | `en revisión` |
| Autor(es) | Ronald + Claude |
| Fecha | 2026-12-25 |
| Tareas | T-013 |
| Contratos afectados | C6: se precisa qué vóxeles usa cada métrica y cómo se agregan |

## 1. Contexto y motivación

El *dose score* elige el modelo durante el entrenamiento, y junto con el *DVH score* permite comparar con el desafío OpenKBP (RNF-06, CA-01). Tienen que dar lo mismo que el código oficial.

## 2. Comportamiento esperado

- **`evaluate_accuracy(sample, prediction) -> PatientAccuracy`**: el *dose score* de un paciente y el error absoluto de cada métrica DVH, en Gy, con nombres como `LeftParotid.mean` o `PTV70.D95`. Su *DVH score* es la media de esos errores.
- **`summarize_accuracy(patients) -> CohortAccuracy`**: el *dose score* y el *DVH score* de un conjunto, y el error medio de cada métrica, que dice qué estructuras se predicen peor.
- Una estructura que falta no se evalúa y no da error.

| Métrica | Cómo se calcula |
|---|---|
| `<OAR>.mean` | Dosis media de la estructura |
| `<OAR>.D0.1cc` | Percentil que deja por encima los vóxeles que suman 0,1 cm³ (redondeado, y uno como mínimo) |
| `<PTV>.D99`, `D95` y `D1` | Percentiles 1, 5 y 99 de la dosis |

## 3. Fuera de alcance

Las métricas de calidad de la incertidumbre (T-023) y el comando que evalúa predicciones guardadas (T-023 y T-027).

## 4. Contratos afectados

C6 precisa dos detalles del código oficial:
- Las métricas DVH usan la estructura **entera**, también los vóxeles que quedan fuera de la región válida, donde la dosis es 0.
- El *DVH score* de un conjunto es la media de **todos los errores juntos**, no la media de los *DVH scores* de cada paciente: quien tiene más estructuras pesa más.

## 5. Criterios de aceptación

- [x] CA-1: en los 40 pacientes de validación, con una dosis alterada, el *dose score*, el *DVH score* y cada métrica coinciden con el código oficial.
- [x] CA-2: un test repite la comparación en la CI, sin datos reales, con los valores que da el código oficial para el paciente sintético.
- [x] CA-3: una predicción perfecta da 0, y sumar 1 Gy en toda la región válida da un *dose score* de 1.
- [x] CA-4: evaluar una predicción con otro paciente, o un paciente sin dosis, da un error claro.

## 6. Plan técnico

- Módulo `radoptima.evaluation.accuracy`, funciones puras de NumPy. Los tipos de los resultados viven en `contracts`.
- **Por qué no se llama al código oficial:** lee archivos CSV y no arrays, y su paquete importa Keras. Está comprobado contra él, como permite C6.

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-013 | Métricas de exactitud | Ronald + Claude |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| Una diferencia pequeña con el código oficial haría que los números no fueran comparables | Comparación métrica a métrica con datos reales (CA-1) y valores fijados en un test (CA-2) |

## 9. Verificación

Tests unitarios y una comparación con `dose_evaluation_class.py` sobre los pacientes de validación. El 2026-12-25, en 40 pacientes y 748 métricas, la mayor diferencia fue de 4·10⁻⁶ Gy.

## 10. Referencias

`provided_code/dose_evaluation_class.py` del [repositorio de OpenKBP](https://github.com/ababier/open-kbp); [C6](../03-contratos.md#c6-métricas); guía, §3.3.
