# SPEC-012: recalibración de la incertidumbre

| Campo | Valor |
|---|---|
| Estado | `en revisión` |
| Autor(es) | Josué + Claude |
| Fecha | 2026-12-26 |
| Tareas | T-024 |
| Contratos afectados | C5 (cambia) |

## 1. Contexto y motivación

Cuando la red dice «±1,96·σ», la dosis real debería caer dentro el 95 % de las veces. Con MC Dropout o con pocas redes casi nunca se cumple: `σ` suele quedarse corta. **Recalibrar** es corregir el tamaño de esos márgenes con pacientes de validación, sin volver a entrenar (guía, §4.2.1).

Se puede programar y comprobar ya, con datos sintéticos. T-027 la necesita para analizar la validación.

## 2. Comportamiento esperado

### Los dos métodos

Ambos parten del **residuo normalizado** de cada vóxel válido, `r = |y − μ| / (σ + σ₀)`: cuántas veces mayor que `σ` fue el error. `σ₀` es un margen fijo de 0,1 Gy (decisión **c**).

| Método | Qué ajusta en validación | Qué devuelve `transform` | `calibration` |
|---|---|---|---|
| `SigmaScaling` | Un solo factor `s`, para que `μ ± 1,96·s·(σ + σ₀)` cubra el 95 % | `σ` pasa a ser `s·(σ + σ₀)` | `sigma_scale`, `sigma_offset` |
| `Conformal` | Un cuantil `q` por nivel (50, 80, 90 y 95 %), con la corrección por número de pacientes (decisión **a**) | `σ` pasa a ser `σ + σ₀` | `q_50`, `q_80`, `q_90`, `q_95`, `sigma_offset` |

- `transform(prediction, mask)` recibe la región válida: fuera de ella `σ` sigue siendo 0, como exige [C3](../03-contratos.md#c3-doseprediction).
- La cobertura se calcula en cada paciente y después se promedia: todos pesan igual, tengan los vóxeles que tengan, como en [SPEC-011](011-calidad-de-la-incertidumbre.md).
- `μ` no cambia. Tampoco el orden de los vóxeles ni el de los pacientes, así que Spearman, `ause` y AUROC quedan igual. Cambian la cobertura y la anchura.
- `fit` da un error claro si recibe un paciente que no es de validación ([P7](../00-constitucion.md)), sin dosis de referencia, sin `σ` o ya recalibrado, o si hay menos pacientes de los que exige el nivel (19 para el 95 %).

### Comando

```bash
uv run radoptima calibrate calibrate.method=conformal calibrate.fit=<run_id de validación> calibrate.apply=<run_id de validación o de test>
```

Ajusta con la primera predicción, aplica el resultado a la segunda y guarda las predicciones recalibradas en `results/predictions/<run_id nuevo>/`, con el mismo formato que `predict`. Así, `evaluate` las mide sin saber que están recalibradas. No usa la red ni la GPU.
- Las dos predicciones tienen que venir de las mismas redes, el mismo método y el mismo número de muestras. Si no, da un error.
- No admite predicciones incompletas, de la línea base ni de entradas perturbadas.
- Los factores, la fracción de vóxeles con `σ` = 0 y los `run_id` de origen van a MLflow.
- Aplicarla a test no mira la dosis de test. Aun así, se hace cuando los modelos estén congelados (T-027).

## 3. Fuera de alcance

- Elegir el método definitivo y mirar la calibración real (T-027), y dibujar las curvas (T-028).
- Un factor distinto por zona o por estructura (decisión **e**).
- Recalibrar las métricas DVH (guía, §4.2.2).

## 4. Contratos afectados

Josué aprobó estas cinco decisiones el 2026-12-26 (contratos v0.8):

| ID | Decisión | Elegida | Alternativas descartadas |
|---|---|---|---|
| **a** | Cómo se calcula el cuantil conformal | **Con corrección por número de pacientes**: se busca una cobertura de `nivel·(K + 1)/K`, con K = 40 pacientes | Sin corrección; o garantizarla para el 90 % de los pacientes |
| **b** | Con qué nivel se ajusta `s` | **Solo con el 95 %** | Con los cuatro niveles a la vez |
| **c** | Qué hacer donde `σ` = 0 | **Sumar un margen fijo** `σ₀` = 0,1 Gy a toda la `σ` | Contarlos como fallo; o excluirlos del ajuste |
| **d** | Cómo se mide en validación | **Con los mismos 40 pacientes**, sin presentar la cobertura del nivel ajustado como prueba | Dejar un paciente fuera cada vez; o partir los 40 en dos grupos |
| **e** | Un factor o uno por zona | **Uno global**, vigilando la cobertura en los PTV y los OAR | Un factor por zona |

**Cambios en C5:** el margen `sigma_offset`, el nivel con el que se ajusta `s`, la corrección del cuantil y las entradas que `fit` rechaza. Con cuantiles, `σ` pasa a ser `σ + σ₀`; antes no cambiaba.

Al programarlo se precisaron dos detalles de C5 que no estaban en el diseño aprobado:
- **`transform` recibe también la región válida.** Sin ella, el margen quedaría sumado fuera del cuerpo, donde C3 exige un 0, y no se podría guardar la predicción.
- **`fit` acepta cualquier iterable**, para leer los pacientes de uno en uno. Con los 40 a la vez harían falta unos 2 GB.

## 5. Criterios de aceptación

- [x] CA-1: `fit` rechaza pacientes que no son de validación, sin dosis, sin `σ`, ya recalibrados o emparejados con la predicción de otro paciente.
- [x] CA-2: con `SigmaScaling`, la cobertura media de los pacientes del ajuste es del 95 %.
- [x] CA-3: los cuantiles de `Conformal` coinciden con un caso resuelto a mano y con el cálculo directo que ordena todos los vóxeles.
- [x] CA-4: en pacientes sintéticos nuevos, la cobertura media de `Conformal` no baja de la nominal en ningún nivel, también con N = 3. Con el código final y 300 rondas da 51, 82, 92 y 97 %; el test usa 5 rondas y una tolerancia de 2 puntos, salvo al 95 %, donde exige más del 96 %.
- [x] CA-5: un paciente con diez veces más vóxeles pesa igual que los demás.
- [x] CA-6: con un 10 % de vóxeles con `σ` = 0 los factores son finitos. Si se pone `σ₀` = 0 y el nivel es inalcanzable, el error lo explica.
- [x] CA-7: recalibrar no cambia `μ`, Spearman, `ause` ni AUROC, salvo el redondeo, y no modifica la predicción que recibe.
- [x] CA-8: con menos pacientes de los que exige el nivel, da un error que dice cuántos hacen falta.
- [x] CA-9: `evaluate` mide una carpeta recalibrada sin cambios en las métricas, y `per_patient.csv` dice con qué método se recalibró.
- [x] CA-10: el comando rechaza dos predicciones de redes, métodos o números de muestras distintos.
- [x] CA-11: una recalibración cortada no se puede evaluar ni completar con `predict --resume`, porque mezclaría predicciones con y sin recalibrar.

## 6. Plan técnico

- **Módulo:** `radoptima.uncertainty.recalibration`, como fija la [arquitectura](../02-arquitectura.md), con funciones puras de NumPy. Puede importar de `evaluation`, que está en una capa inferior. Importar `uncertainty` carga PyTorch sin necesitarlo; se acepta, porque registrar la ejecución ya lo carga para anotar su versión.
- **Cálculo del cuantil:** se ordenan los residuos de cada paciente y se busca por bisección el menor factor cuya cobertura media llega al objetivo. Con 40 pacientes de 300 000 a 970 000 vóxeles tarda unos 4 s, ocupa 100 MB y coincide con el cálculo directo.
- **Comando:** `radoptima.entrypoints.calibration`, con el mismo esquema que `evaluate`: comprueba y ajusta todo antes de abrir la ejecución. Las opciones van en `configs/calibrate/default.yaml`.
- **Cambios en lo que ya existe:** una columna `calibration` en `per_patient.csv`, y los avisos de CA-11 en `evaluate` y `predict --resume`. Las métricas de T-023 no se tocan.
- **Espacio:** hasta 5 MB por paciente, unos 0,7 GB por cada método recalibrado en validación y test. Se puede borrar y regenerar.

### Auditoría del diseño

Simulaciones del 2026-12-26: 40 pacientes para ajustar y otros nuevos para medir, con errores normales, una `σ` que se queda corta (1,5 veces de media) y más en unos pacientes que en otros.

**a. La corrección cubre siempre, a cambio de intervalos más anchos.** Cobertura real en pacientes nuevos cuando se pide el 95 %:

| Forma de calcular el cuantil | N = 3 | N = 5 | N = 30 | N = 30, pacientes muy distintos |
|---|---|---|---|---|
| Sin corrección | 95,0 % | 94,9 % | 94,9 % | 94,8 % |
| **Con corrección** | 97,3 % | 97,3 % | 97,3 % | 97,2 % |
| Para el 90 % de los pacientes | 96,8 % | 97,5 % | 98,2 % | 98,2 % |
| Juntando todos los vóxeles, si los pacientes grandes fallan más | 95,8 % | 96,3 % | 96,8 % | 98,7 % |

- Con corrección, el intervalo es entre un 18 % y un 41 % más ancho. A cambio hay una garantía: de media, la fracción de vóxeles cubiertos de un paciente nuevo es al menos la pedida, sin suponer que los errores sean normales. Es *conformal risk control*, con el paciente como unidad. **Un 97 % donde se pide un 95 % es lo esperado, no un fallo.**
- Sin corrección, al 95 % `Conformal` daría lo mismo que `SigmaScaling`, y compararlos no diría nada.
- La garantía es una media: un paciente concreto puede quedar por debajo.

**b. Ajustar `s` al 95 % no deja ningún nivel corto.** Cobertura real a los niveles 50 / 80 / 90 / 95 %:

| Ajuste | N = 3 | N = 30 |
|---|---|---|
| **Al 95 %** | 74 / 90 / 93 / 95 | 55 / 83 / 91 / 95 |
| A los cuatro niveles | 57 / 79 / 86 / 89 | 52 / 80 / 89 / 93 |

Con pocas predicciones, un solo factor no puede acertar en todos los niveles, porque los errores no tienen forma de campana. Eso lo arregla `Conformal`, con un cuantil por nivel.

**c. Los vóxeles con `σ` = 0 pueden hacer imposible el 95 %.** Aparecen donde todas las pasadas dan dosis negativa y se recortan a 0. Ningún factor los cubre si la dosis real no es 0. Con la corrección y 40 pacientes, basta un 2,6 %:

| Vóxeles con `σ` = 0 y error | Contarlos como fallo | Excluirlos | **Sumar 0,1 Gy** |
|---|---|---|---|
| 1 % | `q` = 6,8 | cubre el 96,4 % | `q` = 5,2; cubre el 97,4 % |
| 2,5 % | `q` = 14,2: intervalos 2,5 veces más anchos | cubre el 94,9 % | `q` = 5,3; cubre el 97,3 % |
| 5 % | imposible | cubre el 92,4 % | `q` = 5,4; cubre el 97,3 % |
| 10 % | imposible | cubre el 87,5 % | `q` = 5,5; cubre el 97,3 % |

- Sumar lo mismo a todos los vóxeles conserva el orden; un mínimo (`max(σ, 0,1)`) crearía empates. 0,1 Gy es el 0,14 % de los 70 Gy del tumor.
- La tabla supone errores de unos 0,3 Gy en esos vóxeles. Cuántos hay de verdad no se sabe hasta tener predicciones reales, y por eso el comando registra la fracción.

**d. La cobertura medida en validación no demuestra nada, ni siquiera dejando un paciente fuera.** Tras ajustar al 95 %:

| Caso (sin corrección) | Mismos pacientes | Dejando uno fuera | Real, en pacientes nuevos |
|---|---|---|---|
| N = 5 | 95,0 % (± 0,0) | 95,0 % (± 0,0) | 94,9 % (± 0,6) |
| N = 30, pacientes muy distintos | 95,0 % (± 0,0) | 94,7 % (± 0,1) | 94,5 % (± 1,7) |

- Entre paréntesis, cuánto varía según los pacientes que toquen. Las dos primeras columnas dan casi siempre 95 % por construcción, aunque la cobertura real oscile. El optimismo es de medio punto como mucho, porque solo se ajusta un número con 40 pacientes.
- Dejar uno fuera complica el código y no informa más. **La prueba es el test, una sola vez.**
- En validación sí informan los demás niveles de `SigmaScaling`, la cobertura en los PTV y los OAR, la diferencia entre pacientes y la anchura.

**e. Un factor global puede dejar corto el tumor.** Si el tumor es el 5 % de los vóxeles y `σ` se queda allí 1,5 veces más corta que en el resto, su cobertura es del 92,6 %; si 2 veces, del 87,1 %, con el cuerpo entero en el 97,3 %. Un factor por zona lo corrige, pero `transform` necesitaría las estructuras (cambia C5) y habría que decidir qué pasa donde dos se solapan. `evaluate` ya mide la cobertura por zonas: se decide en T-027 con datos reales.

**Descartado:** ajustar `s` por máxima verosimilitud (`s² = media de r²`), porque unos pocos vóxeles con `σ` casi 0 lo dominan y no busca la cobertura.

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-024 | Recalibración: escalado de `σ` y predicción conformal, y el comando `calibrate` | Josué + Claude |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| **Validación no es del todo «nueva» para la red.** Si se usa para elegir cuándo parar el entrenamiento, sus errores pueden ser algo menores que en test, y la recalibración se quedaría corta | Decirlo en el informe y comparar la cobertura de validación con la de test |
| Tomar la garantía por más de lo que es | Vale de media entre pacientes parecidos a los de validación. No vale para un paciente concreto, para el tumor ni para entradas perturbadas |
| Errores grandes donde `σ` = 0 | El margen de 0,1 Gy no bastaría y `q` crecería. Se detecta con la fracción registrada y la anchura; `σ₀` está en la configuración |
| Tras recalibrar, todos los métodos cubren lo mismo | Es lo esperado: entonces se comparan por la anchura de sus intervalos |
| Simulaciones más sencillas que la realidad: los vóxeles vecinos se parecen y los errores no son normales | Repetir la revisión con las primeras predicciones reales (T-025) |

## 9. Verificación

Tests unitarios con casos resueltos a mano y pacientes sintéticos, y un test de integración que encadena `calibrate` y `evaluate`. Con las primeras predicciones reales, revisión manual de los factores y de la fracción de `σ` = 0.

## 10. Referencias

- [C5](../03-contratos.md#c5-recalibrator); [SPEC-011](011-calidad-de-la-incertidumbre.md); guía, §4.2.1 y §7.2.
- Angelopoulos, Bates, Fisch, Lei y Schuster (2024), *Conformal Risk Control*, ICLR: la corrección de la decisión **a**. [arXiv:2208.02814](https://arxiv.org/abs/2208.02814)
- Dunn, Wasserman y Ramdas (2023), *Distribution-Free Prediction Sets for Two-Layer Hierarchical Models*, JASA 118, 2491-2502: datos agrupados, como los vóxeles de un paciente. [doi:10.1080/01621459.2022.2060112](https://doi.org/10.1080/01621459.2022.2060112)
- Laves et al. (2020), *Well-Calibrated Regression Uncertainty in Medical Imaging with Deep Learning*, MIDL, PMLR 121, 393-412: escalado de `σ` con MC Dropout. [PMLR](https://proceedings.mlr.press/v121/laves20a.html)
- Löfström et al. (2023), PMLR 204: residuo normalizado con un margen fijo, `|y − μ| / (σ + β)`. [PDF](https://proceedings.mlr.press/v204/lofstrom23a/lofstrom23a.pdf)
