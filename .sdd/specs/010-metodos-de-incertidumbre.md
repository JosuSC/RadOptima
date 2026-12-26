# SPEC-010: métodos de incertidumbre y predicción

| Campo | Valor |
|---|---|
| Estado | `en revisión` |
| Autor(es) | Ronald + Claude |
| Fecha | 2026-12-25 |
| Tareas | T-018, T-019 y T-020 |
| Contratos afectados | C4: se precisan las transformaciones de TTA y las comprobaciones del ensemble |

## 1. Contexto y motivación

Los tres métodos hacen lo mismo de tres maneras: obtener varias predicciones del mismo paciente y ver cuánto discrepan (guía, §0.3). Comparten todo lo demás, así que las diferencias en los resultados vienen del método y no del código.

## 2. Comportamiento esperado

Cada método cumple C4: `predict(sample) -> DosePrediction`, con `μ` y `σ` en Gy.

| Método | De dónde salen las predicciones | Cuántas |
|---|---|---|
| `Deterministic` | Una pasada, sin dropout | 1, y sin `σ` |
| `MCDropout` | Pasadas con **solo** el dropout activo | T = 30 |
| `TTA` | La identidad, 2 giros y 6 traslaciones, cada una también volteada | K = 18 |
| `Ensemble` | Una pasada por red. También sirve para el bagging | M |

**Comando:**

```bash
uv run radoptima predict uncertainty=mc_dropout predict.runs=[<run_id>]
uv run radoptima predict uncertainty=ensemble uncertainty.members=3 predict.runs=[<a>,<b>,<c>]
uv run radoptima predict uncertainty=tta predict.runs=[<run_id>] predict.perturbation=ct_noise predict.level=100
uv run radoptima predict --resume <run_id>      # continúa una predicción cortada
```

- Usa el `best.pt` de cada entrenamiento y la normalización con la que se entrenó.
- Guarda una `DosePrediction` por paciente en `results/predictions/<run_id>/` y registra la ejecución en MLflow, con los entrenamientos de los que parte, el tiempo por paciente y la memoria de GPU.
- Por defecto predice validación. **El test se rechaza** salvo con `predict.final_test=true`, que se reserva para la ejecución final (T-029, P7).
- Un ensemble se rechaza si sus redes no se entrenaron con la misma configuración, si repiten semilla o si no son tantas como dice `uncertainty.members`. Si se entrenaron con commits distintos, avisa.
- Con la perturbación `drop_oars`, los pacientes que no llegan al nivel máximo quedan fuera en todos los niveles (SPEC-003), y se dice cuántos son.

## 3. Fuera de alcance

Medir si la incertidumbre es buena (T-023), recalibrarla (T-024) y generar las predicciones del proyecto (T-025).

## 4. Contratos afectados

C4: las transformaciones de TTA son las de `configs/uncertainty/tta.yaml`, y se listan las comprobaciones de los miembros de un ensemble.

## 5. Criterios de aceptación

- [x] CA-1: `μ` y `σ` siguen las fórmulas de la guía, con `N − 1`, y valen 0 fuera de la región válida.
- [x] CA-2: en MC Dropout la salida cambia entre pasadas, la normalización sigue en modo evaluación, y al terminar el dropout vuelve a estar apagado.
- [x] CA-3: el resultado de un paciente solo depende de la semilla, no del orden ni de qué otros se predicen, y las primeras T pasadas son las mismas para cualquier T.
- [x] CA-4: deshacer una transformación de TTA devuelve cada vóxel a su sitio. Si la red respetara exactamente las transformaciones sin interpolación, `σ` sería 0.
- [x] CA-5: el ensemble de redes iguales da `σ` = 0, y con redes distintas coincide con calcular la media y la desviación a mano.
- [x] CA-6: el comando guarda predicciones que se pueden leer, continúa si se corta y rechaza el test y los ensembles mal formados.

## 6. Plan técnico

- Cada método solo dice de dónde salen las dosis; una función común las combina. Así, un ensemble de redes con MC Dropout es un `Ensemble` cuyos miembros son `MCDropout`.
- Los negativos se ponen a 0 en cada predicción, antes de combinarlas: cada una es una dosis posible.
- **TTA, transformaciones de una en una.** El volteo y las traslaciones enteras se deshacen sin error. Los giros no: en la dosis real de validación, girar 5° y volver cambia la dosis en 0,6 Gy de media, solo por interpolar. Por eso son 4 de 18, y no la mayoría.
- **TTA, bordes.** Una traslación puede sacar del volumen el extremo de la región válida. Esos vóxeles se combinan con las predicciones que sí los contienen; la identidad y el volteo los tienen siempre.
- **Descartado:** transformaciones de TTA al azar. Con una lista fija, todos los pacientes reciben las mismas y el resultado no depende de la semilla.

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-018 | MC Dropout y comando `predict` | Ronald + Claude |
| T-019 | TTA | Ronald + Claude |
| T-020 | Ensemble | Ronald + Claude |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| Parte de la `σ` de TTA es error de interpolación, sobre todo donde la dosis cambia rápido | Pocos giros. En validación se puede repetir sin ellos (`uncertainty.rotation_deg=[]`) y comparar |
| Con 30 pasadas `μ` y `σ` no se han estabilizado | Se compara con T menores, que reutilizan las mismas primeras pasadas (protocolo, punto 5) |

## 9. Verificación

Tests en CPU con redes diminutas, y una prueba con pacientes reales.

El 2026-12-25 se probó el recorrido completo en CPU, con dos redes apenas entrenadas y dos pacientes de validación. Las cifras no son resultados, pero la correlación entre `σ` y error salió positiva en los tres métodos. En MC Dropout, `μ` fue 1 Gy peor que la línea base, algo que hay que vigilar (R-05). Cada predicción ocupa menos de 1 MB.

En la RTX 4060, con una red de 2 épocas y los 40 pacientes de validación, esa diferencia desapareció. Tampoco son resultados, pero dan el costo de cada método:

| Método | Tiempo por paciente | *Dose score* | Spearman `σ`–error por vóxel |
|---|---|---|---|
| Determinista | 0,13 s | 5,66 Gy | — |
| MC Dropout (T = 30) | 2,1 s | 5,67 Gy | 0,36 |
| TTA (K = 18) | 2,6 s | 5,58 Gy | 0,40 |

## 10. Referencias

Guía, §0.3 y §4.1; [C4](../03-contratos.md#c4-uncertaintymethod); [ADR-010](../09-decisiones.md#adr-010).
