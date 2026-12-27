# SPEC-013: visualización de cortes axiales

| Campo | Valor |
|---|---|
| Estado | `en revisión` |
| Autor(es) | Alex, Josué + Claude |
| Fecha | 2026-12-26 |
| Tareas | T-012 |
| Contratos afectados | ninguno (usa C1 y C3) |

## 1. Contexto y motivación

Hace falta ver a los pacientes: dónde está el tumor, qué dosis predice la red, dónde se equivoca y dónde dice que puede equivocarse. La guía pide una función reutilizable (§2.2) y una figura con 2 o 3 pacientes para el informe (§5.4). T-028 depende de esta tarea.

Alex hizo la primera versión en el [pull request de T-012](https://github.com/JosuSC/RadOptima/pull/8). Esta especificación parte de ella y la sustituye: el módulo `reporting/visualization.py` y su especificación siguen en el historial de git.

## 2. Comportamiento esperado

Cuatro funciones en `radoptima.reporting.slices`:

| Función | Qué hace |
|---|---|
| `widest_slice(sample)` | Devuelve el corte donde el PTV de mayor dosis ocupa más área (decisión **c**). Si no hay ningún PTV, usa la región válida |
| `draw_anatomy(axes, sample, index)` | Dibuja en un panel la TC y los contornos de las estructuras |
| `draw_map(axes, sample, index, values, top_gy, colors)` | Dibuja en un panel un volumen en Gy: dosis, error o `σ` |
| `patients_figure(cases, slices=None)` | Compone la figura del informe: una fila por paciente |

```python
from radoptima.contracts import load_prediction, load_sample
from radoptima.reporting.slices import patients_figure

figure = patients_figure([(load_sample(sample_path), load_prediction(prediction_path))])
figure.savefig("pt_201.pdf")
```

### La figura

Cada fila tiene cinco paneles: TC y contornos · dosis real · dosis predicha · error absoluto · incertidumbre (`σ`).

- **Orientación:** la derecha del paciente queda a la izquierda de la imagen y la parte de delante, arriba, como en radiología. Lo indican las marcas D e I.
- **Tamaño:** se respeta el tamaño real del vóxel, y todos los paneles abarcan los mismos milímetros. Una marca indica 5 cm. A la izquierda de cada fila van el paciente y el corte.
- **Colores:** cada columna usa una sola escala para todos los pacientes, con su barra en Gy. La dosis va de 0 a 80 Gy. El error y `σ` llegan hasta el percentil 99 de lo que se muestra, redondeado. Si algún valor se sale, la barra termina en flecha.
- **Contornos:** siguen el borde de los vóxeles, sin suavizarlos. Cada PTV tiene su color en la TC; los OAR van en blanco con su nombre. En los mapas solo se marcan el borde de la región válida y el de todos los PTV juntos.
- **Fuera de la región válida** los mapas no pintan nada: ahí `μ` y `σ` valen 0 por contrato, no porque se hayan predicho.

### Datos que faltan

- Una estructura que falta no se dibuja.
- Si ningún paciente tiene dosis de referencia, predicción o `σ`, sus columnas no aparecen. Así, la línea base sale sin la columna de `σ`.
- Si solo le falta a alguno, su panel dice «no disponible».

### Errores

Da un `ValueError` que lo explica si la predicción es de otro paciente, si no coincide su rejilla, si el corte no existe, si no hay un corte por paciente o si no hay pacientes.

## 3. Fuera de alcance

- Elegir qué pacientes salen en el informe, el resto de figuras y tablas, y el comando `report` (T-028).
- Cortes sagitales y coronales, y visores interactivos.
- Curvas DVH con bandas (T-034).

## 4. Contratos afectados

Ninguno. Josué aprobó estas cinco decisiones el 2026-12-26:

| ID | Decisión | Elegida | Alternativas descartadas |
|---|---|---|---|
| **a** | Cómo se pinta la dosis | **Mapa opaco en su propio panel**, con `inferno` | Transparente sobre la TC, con `jet` |
| **b** | Escalas del error y de `σ` | **Una propia para cada uno, con colores distintos** | La misma para los dos |
| **c** | Qué corte se muestra | **El de mayor área del PTV de más dosis**, o el que se pida | El central; o el de mayor error |
| **d** | Organización del código | **Un módulo en `reporting`**, con una sola función para los mapas | Parchear las seis funciones de la primera versión |
| **e** | Comprobación con datos reales | **Con `pt_201`**, de validación, descargado aparte | Esperar a probarlo donde están los datos |

## 5. Criterios de aceptación

- [x] CA-1: la parótida derecha se dibuja a la izquierda de la imagen y la mandíbula, por encima de la médula.
- [x] CA-2: cada panel contiene exactamente los datos que dice su título; el error es `|μ − dosis|`.
- [x] CA-3: fuera de la región válida no se pinta ningún valor.
- [x] CA-4: todos los pacientes comparten la escala de cada columna, y la barra termina en flecha solo si algún valor se sale.
- [x] CA-5: con vóxeles de distinto tamaño, los paneles abarcan los mismos milímetros.
- [x] CA-6: el contorno pasa por el borde de los vóxeles, también en una estructura de un solo vóxel.
- [x] CA-7: `widest_slice` elige el PTV de más dosis que haya, y funciona sin PTV70 y sin ningún PTV.
- [x] CA-8: funciona con estructuras que faltan, sin dosis, sin predicción y sin `σ`, también si le falta solo a un paciente.
- [x] CA-9: rechaza los casos de «Errores» con un mensaje claro.
- [x] CA-10: los nombres de los OAR no se pisan ni se salen del panel, y el de cada fila y la leyenda caben en su sitio, también en cortes anchos y bajos.
- [x] CA-11: importar `radoptima` o su CLI no carga matplotlib, y dibujar no deja figuras abiertas en `pyplot`.

## 6. Plan técnico

- **Módulo:** `radoptima.reporting.slices`, porque la [arquitectura](../02-arquitectura.md) pone ahí las figuras. Usa `matplotlib.figure.Figure` sin `pyplot`, que guarda estado global y obliga a cerrar cada figura.
- **Coordenadas:** los paneles se dibujan en milímetros. Así, el tamaño del vóxel, el recorte y la marca de 5 cm salen solos.
- **Contornos:** `contour` corta en diagonal entre los centros de los vóxeles, y uno suelto se ve como un rombo más pequeño que el vóxel. En su lugar se dibujan los lados que separan un vóxel de dentro de uno de fuera.
- **Presentación:** colores, ventana de la TC y tamaños son constantes con nombre al principio del módulo. No son parámetros experimentales, así que no van en `configs/`.

### Auditoría del diseño

**a. `jet` engaña y la transparencia también.** La luminosidad de un mapa debe crecer siempre con la dosis. La de `inferno` lo hace (de 0 a 98) y la de `jet` sube y baja, lo que inventa bordes (Crameri et al., 2020). Además, al mezclarse con la TC, un color deja de coincidir con el de la barra.

**b. Con una sola escala, una `σ` pequeña no se ve.** Sin recalibrar, `σ` suele ser mucho menor que el error. En una prueba con `σ` diez veces menor, su panel quedaba casi negro. Con escalas propias se ve **dónde** duda la red, y los colores distintos evitan comparar los dos paneles tono a tono. Cuánto debería valer `σ` lo dicen las curvas de calibración, no esta figura ([P10](../00-constitucion.md)).

**c. El corte central puede no tener tumor**, y elegir el de mayor error sería escoger el peor caso y presentarlo como normal.

**e. El paciente real corrigió el diseño.** Con `pt_201` se confirmó la orientación (la mandíbula está en índices menores que la médula en el primer eje) y que la ventana de la TC, de 840 a 1240, distingue bien los tejidos. También se vio que:
- los PTV63 y PTV56 pueden ser anillos de un vóxel alrededor del PTV70, porque OpenKBP no solapa los PTV. Por eso en los mapas se dibuja el contorno de todos juntos;
- los vóxeles miden 5,4 mm en el plano: la imagen se ve en bloques, y suavizarla daría una resolución que no existe.

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-012 | Visualización de cortes axiales | Alex y Josué |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| Se toma un mapa bonito como prueba de que `σ` es buena | La figura siempre acompaña a las métricas (P10), y T-028 elige a los pacientes con una regla |
| Se dibujan pacientes de test antes de tiempo ([P7](../00-constitucion.md)) | `predict` no genera predicciones de test sin `predict.final_test=true` |
| Algún paciente tiene otra orientación | Se comprobó en 151 pacientes ([datos](../04-datos.md)), y las marcas D e I permiten verlo en cada figura |

## 9. Verificación

- Tests unitarios con pacientes sintéticos, que comprueban los datos de cada panel y no solo que se dibuje algo. Para probarlos a ellos se metieron 29 errores a propósito en el código, como girar la imagen o sumar el error en vez de restarlo: los detectan todos.
- El paciente sintético de los tests tenía las parótidas separadas en el primer eje, y no en el segundo, como dice C1. Se corrige en `tests/conftest.py`.
- Revisión visual de `pt_201` en varios cortes. La figura no se sube a git ([P5](../00-constitucion.md)).

## 10. Referencias

- F. Crameri, G. E. Shephard y P. J. Heron, «The misuse of colour in science communication», *Nature Communications* 11, 5444 (2020). [doi:10.1038/s41467-020-19160-7](https://doi.org/10.1038/s41467-020-19160-7)
- Guía, §2.2 y §5.4.
- [Contratos C1 y C3](../03-contratos.md).
