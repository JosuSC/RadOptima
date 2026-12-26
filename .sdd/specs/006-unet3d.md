# SPEC-006: U-Net 3D y checkpoints

| Campo | Valor |
|---|---|
| Estado | `en revisión` |
| Autor(es) | Ronald + Claude |
| Fecha | 2026-12-25 |
| Tareas | T-014 |
| Contratos afectados | C2 (aclara la salida de la red) |

## 1. Contexto y motivación

La línea base y MC Dropout son **la misma red** (guía, §3.1), así que la U-Net lleva dropout desde el principio. El entrenamiento, los métodos de incertidumbre y el ensemble la crean, la guardan y la cargan siempre igual.

## 2. Comportamiento esperado

- **`UNet3D(in_channels, levels, base_channels, norm, dropout, dropout_in)`** recibe el tensor de C2, `(lote, canales, x, y, z)`, y devuelve la dosis normalizada, `(lote, 1, x, y, z)`. Los parámetros son los de `configs/model/unet3d.yaml`.
- El lado del volumen debe ser múltiplo de `2^levels`; si no, da un error que lo dice.
- En modo evaluación la salida es siempre la misma. Con el dropout activo cambia en cada pasada.
- **`save_checkpoint(path, model, epoch, training_state)`** guarda los pesos, la arquitectura, la época y lo que el entrenamiento necesite para reanudar.
- **`load_checkpoint(path, device) -> Checkpoint`** reconstruye la red sin necesitar la configuración con la que se entrenó, y la devuelve en modo evaluación.

## 3. Fuera de alcance

El bucle de entrenamiento y qué estado guarda (T-015), activar solo el dropout al predecir (T-018) y *gradient checkpointing*, que se añade si la memoria no alcanza (T-016).

## 4. Contratos afectados

C2: la red no limita su salida, que puede ser algo negativa. Al deshacer la normalización, los valores negativos se ponen a 0.

## 5. Criterios de aceptación

- [x] CA-1: con la configuración del proyecto, una entrada de 9 × 128³ da una salida de 1 × 128³.
- [x] CA-2: el dropout está solo donde dice `dropout_in`, y activarlo cambia la salida sin cambiar la normalización.
- [x] CA-3: todos los parámetros reciben gradiente, y la red es capaz de memorizar un paciente sintético.
- [x] CA-4: una red guardada y cargada predice lo mismo, y un entrenamiento reanudado llega a los mismos pesos que uno sin cortes.
- [x] CA-5: si se corta la escritura, el checkpoint anterior sigue intacto.

## 6. Plan técnico

- **Codificador:** `levels` niveles de resolución, cada uno con un bloque y un *max pooling*. Los canales empiezan en `base_channels` y se duplican en cada nivel. Después va el cuello de botella. Con 4 niveles y 16 canales: 16, 32, 64, 128 y 256 en el cuello de botella, a una resolución de 8³.
- **Decodificador:** en cada nivel, una convolución traspuesta duplica la resolución, se une con la salida del codificador y pasa por un bloque.
- **Bloque:** dos veces convolución 3×3×3, normalización y ReLU.
- **Dropout:** de canales completos (`Dropout3d`), como la red de ejemplo de OpenKBP: los vóxeles vecinos se parecen mucho, y apagarlos sueltos apenas cambia nada. Va entre las dos convoluciones del bloque y nunca justo antes de la salida, donde metería ruido directamente en la dosis.
- **Normalización:** `instance` por defecto, porque con lotes de 1 las estadísticas de *batch norm* son poco fiables. `batch` queda como opción.
- **Salida:** una convolución 1×1×1 sin activación. Con una ReLU final, los vóxeles que caen por debajo de 0 dejan de aprender.
- **Checkpoints:** un archivo de PyTorch que se lee con `weights_only=True`, para no ejecutar código al abrir uno ajeno. Se escribe aparte y se renombra al terminar.

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-014 | U-Net 3D y checkpoints | Ronald + Claude |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| No cabe en 8 GB con volúmenes de 128³ (R-01) | Descartado: entrenar usa 1,5 GB, y con 32 canales base, 3,1 GB ([SPEC-009](009-entrenamiento.md#9-verificación)) |
| El dropout de canales empeora la exactitud (R-05) | La tasa y el sitio se cambian en la configuración y se eligen en validación |

## 9. Verificación

Tests en CPU con redes y volúmenes diminutos. La forma con la configuración real se comprueba sin reservar memoria (dispositivo `meta`).

Con la configuración actual, la red tiene 5,65 millones de parámetros, y un checkpoint ocupa 23 MB, o 68 MB con el estado del optimizador. Una pasada de 128³ en la CPU del portátil de Ronald tarda 1,3 s.

## 10. Referencias

Guía, §3.1 y §7.3; [C2](../03-contratos.md#c2-tensor-de-entrada-y-salida-de-la-red); `provided_code/network_architectures.py` del [repositorio de OpenKBP](https://github.com/ababier/open-kbp).
