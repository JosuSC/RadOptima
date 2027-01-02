# SPEC-003: perturbaciones para las pruebas fuera de distribución

| Campo | Valor |
|---|---|
| Estado | `en revisión` |
| Autor(es) | Ronald + Claude |
| Fecha | 2026-12-25 |
| Tareas | T-022 |
| Contratos afectados | Ninguno: recibe y devuelve un `PatientSample` (C1) |

## 1. Contexto y motivación

El eje de detección de casos ([ADR-009](../09-decisiones.md#adr-009)) pregunta si la incertidumbre crece cuando la entrada se aleja de lo que la red vio al entrenar. Para medirlo hacen falta entradas estropeadas de forma controlada, cada vez más (guía, §4.2.3).

## 2. Comportamiento esperado

`perturb(sample, kind, level, seed) -> PatientSample` devuelve una copia del paciente con **solo la entrada** cambiada. La dosis de referencia y la región válida no se tocan.

| Tipo (`kind`) | Qué hace | Unidad de `level` |
|---|---|---|
| `ct_noise` | Suma ruido gaussiano a toda la TC | Desviación típica del ruido, en la escala de la TC |
| `drop_oars` | Borra órganos de riesgo, elegidos al azar entre los que tiene el paciente | Número de órganos |
| `shift_targets` | Desplaza juntos todos los PTV en una dirección al azar del plano axial | Distancia en mm |

- Con `level = 0` el paciente queda igual.
- La misma semilla y el mismo paciente dan siempre el mismo resultado.
- **Los niveles están anidados:** al subir el nivel se repite el mismo ruido más fuerte, se borran los mismos órganos y alguno más, y el PTV se mueve en la misma dirección. Así, la curva de `σ` frente al nivel mide el nivel y no el azar.

## 3. Fuera de alcance

Predecir con las entradas perturbadas (T-025) y analizar los resultados (T-027). La deformación del PTV que menciona la guía: el desplazamiento ya cambia la relación entre el tumor y los órganos, y es más fácil de interpretar.

## 4. Contratos afectados

Ninguno.

## 5. Criterios de aceptación

- [x] CA-1: la dosis, la región válida y lo que la perturbación no toca quedan idénticos.
- [x] CA-2: con `level = 0` no cambia nada, y con la misma semilla el resultado se repite.
- [x] CA-3: los niveles están anidados en los tres tipos.
- [x] CA-4: el desplazamiento medido en mm es el pedido, con un error de medio vóxel como mucho por eje, y tiene en cuenta el tamaño del vóxel de cada paciente.
- [x] CA-5: un nivel imposible (negativo, más órganos de los que hay o un PTV que saldría del cuerpo) da un error claro.

## 6. Plan técnico

- Funciones puras de NumPy en `radoptima.data.perturbations`.
- El generador depende de la semilla y del identificador del paciente: cada paciente recibe un ruido y una dirección distintos.
- El ruido no se recorta a [0, 4095]: eso lo hace después el tensor de entrada (C2).
- El PTV se desplaza por vóxeles enteros y se recorta a la región válida. Donde dos estructuras se crucen no se cambia nada: es parte de la anomalía.
- El plano axial son los dos primeros ejes: el tercero es el de los cortes.
- Los niveles que se prueban van en `configs/perturbation/default.yaml`.

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-022 | Perturbaciones | Ronald + Claude |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| Con el PTV desplazado, la dosis de referencia ya no corresponde a la entrada | Se mide cómo cambia `σ`, no el error frente a la referencia, y se declara en el informe |
| Los niveles elegidos no son realistas | Revisados en validación: la `σ` crece de forma gradual, así que se mantienen ([SPEC-017](017-criterios-de-la-evaluacion-final.md)) |
| Algunos pacientes tienen menos de 3 órganos y no llegan al nivel máximo de `drop_oars`: 3 en entrenamiento, ninguno en validación (mínimo 4) y 2 en test | La curva se calcula con los mismos pacientes en todos los niveles: los que no llegan al máximo quedan fuera de esa curva, y se dice cuántos son |
| Al desplazar mucho el PTV, una parte sale de la región válida y se mide su recorte, no su posición | El máximo es 20 mm. En 25 pacientes reales se pierde de media el 9 % del PTV con 20 mm, y el 16 % (hasta el 40 %) con 30 mm |

## 9. Verificación

Tests unitarios con el paciente sintético y una comprobación con pacientes reales de OpenKBP.

## 10. Referencias

Guía, §4.2.3 y §5.2; [protocolo](../05-metodologia.md#protocolo), punto 8.
