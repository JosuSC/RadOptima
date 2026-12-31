# SPEC-007: tensor de entrada y aumento de datos

| Campo | Valor |
|---|---|
| Estado | `en revisión` |
| Autor(es) | Ronald + Claude |
| Fecha | 2026-12-25 |
| Tareas | T-010; volteo cabeza–pies, T-016 |
| Contratos afectados | C2: se implementa sin cambios |

## 1. Contexto y motivación

La red no ve pacientes, sino el tensor de C2. El entrenamiento, los tres métodos de incertidumbre y las pruebas fuera de distribución lo construyen con el mismo código, para que un paciente se vea siempre igual.

## 2. Comportamiento esperado

**Tensor** (`radoptima.data.tensors`), con las constantes de `configs/dataset/openkbp.yaml` reunidas en un `TensorSpec`:

- `build_input(sample, spec)` devuelve los 9 canales de C2.
- `build_target(sample, spec)` devuelve la dosis normalizada, con un canal.
- `restore_dose(output, sample, spec)` pasa la salida de la red a Gy, con los negativos y lo que queda fuera de la región válida a 0. Es lo que necesita una `DosePrediction`.

**Aumento** (`radoptima.data.augmentation`), solo para entrenar:

| Transformación | Qué hace | Valor inicial |
|---|---|---|
| Volteo izquierda–derecha (`flip_lr`) | Invierte izquierda y derecha, e intercambia las parótidas | Sí |
| Volteo cabeza–pies (`flip_si`) | Invierte el orden de los cortes. No intercambia ningún órgano | No: se prueba en T-016 |
| Giro | Un ángulo al azar en el plano axial, alrededor del centro | Hasta 5° en cada sentido |
| Traslación | Un número entero de vóxeles al azar en cada eje, sin sacar del volumen la región válida | Hasta 5 vóxeles |

Cada una se aplica con probabilidad 0,5. La entrada, la dosis y la región válida se transforman a la vez. Con el mismo generador, el resultado se repite.

## 3. Fuera de alcance

Deshacer las transformaciones en TTA (T-019), que reutiliza estas funciones, y elegir los valores finales, que se hace en validación (T-016).

## 4. Contratos afectados

Ninguno nuevo.

## 5. Criterios de aceptación

- [x] CA-1: cada canal contiene lo que dice C2, también si faltan estructuras o si dos PTV se tocan.
- [x] CA-2: normalizar la dosis y restaurarla devuelve la original.
- [x] CA-3: al voltear, cada parótida aparece en el canal de la otra; voltear dos veces no cambia nada.
- [x] CA-4: la entrada, la dosis y la región válida siguen alineadas tras cualquier transformación, y las máscaras siguen siendo 0 o 1.
- [x] CA-5: el giro coincide con el de SciPy, y la traslación nunca saca del volumen la región válida.
- [x] CA-6: el volteo cabeza–pies invierte los cortes de la entrada, la dosis y la región válida sin cambiar ningún canal, y desactivado no altera el resto del aumento.

## 6. Plan técnico

- Solo NumPy. El giro es el mismo en todos los cortes, así que se calcula una vez de qué vóxel viene cada uno y se aplica a todos los canales de golpe. SciPy lo haría volumen a volumen, mucho más despacio.
- La TC y la dosis se interpolan de forma lineal; las máscaras y el mapa de PTV toman el vóxel más cercano, para no inventar prescripciones intermedias.
- **Volteo cabeza–pies.** El paciente volteado no es anatómicamente posible, pero su dosis sigue siendo coherente: los haces están en el plano axial, que no cambia. Lo usó C3D, el ganador de OpenKBP (Liu *et al.*, 2021).
- **Descartado: girar múltiplos de 40°.** Con 9 haces equiespaciados, esos giros dejarían los haces en su sitio, y C3D los usa. Pero ese patrón no aparece en la dosis de 169 pacientes, y una red ya entrenada no acierta más con esos ángulos que con los vecinos (14 pacientes de validación girados), así que no hay base para usarlo por defecto.

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-010 | Tensor de entrada y aumento | Ronald + Claude |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| El giro cambia la dirección de los haces respecto al paciente, y la dosis girada no es exactamente la que daría un plan | Ángulos pequeños; en validación se compara entrenar con y sin giro (T-016) |
| El volteo cabeza–pies enseña a la red una anatomía que no existe | Está desactivado por defecto y se compara en validación (T-016) |
| El aumento frena el entrenamiento | Se mide con pacientes reales y se reparte entre procesos (T-015) |

## 9. Verificación

Tests con el paciente sintético y una comprobación de tiempo con pacientes reales: leer un paciente cuesta 126 ms; construir el tensor, 22 ms; voltear, 33 ms; girar, 80 ms, y trasladar, 21 ms.

## 10. Referencias

[C2](../03-contratos.md#c2-tensor-de-entrada-y-salida-de-la-red); guía, §2.2 y §3.2. Liu *et al.*, «A cascade 3D U-Net for dose prediction in radiotherapy», *Medical Physics* 48(9), 2021 ([DOI](https://doi.org/10.1002/mp.15034)).
