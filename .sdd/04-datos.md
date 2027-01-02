# Datos

> **Dataset elegido: OpenKBP** ([ADR-007](09-decisiones.md#adr-007)). Lo que falta verificar por nosotros está marcado como **por verificar** y se comprueba al descargar (T-008).

## Qué necesita el proyecto

Para predecir la dosis y medir la incertidumbre, cada paciente debe aportar:

1. La anatomía: TC y contornos de los volúmenes blanco y de los órganos de riesgo.
2. La prescripción de cada volumen blanco.
3. La dosis de un plan de referencia, que hace de etiqueta.
4. Una división en entrenamiento, validación y test que permita comparar con otros trabajos.

No hace falta la matriz de influencia ni ningún motor de dosis: el proyecto no optimiza planes.

## OpenKBP

| Aspecto | Contenido |
|---|---|
| Fuente | Repositorio oficial: <https://github.com/ababier/open-kbp>, con los datos, el cargador y el código de las métricas |
| Artículo | Babier *et al.*, «OpenKBP: The open-access knowledge-based planning grand challenge and dataset», *Medical Physics* 48(9), 2021 (`babier2021openkbp` en `refs.bib`) |
| Pacientes | 340 de cáncer de cabeza y cuello tratados con IMRT de 9 haces equiespaciados |
| División oficial | 200 de entrenamiento, 40 de validación y 100 de test |
| Rejilla | Cada paciente está remuestreado a 128 × 128 × 128 vóxeles |
| Por paciente | TC; máscaras de PTV70, PTV63 y PTV56; máscaras de tronco encefálico, médula espinal, parótidas derecha e izquierda, laringe, esófago y mandíbula; dosis del plan de referencia; tamaño del vóxel; región donde la dosis es válida |
| Formato | Un CSV por volumen y paciente (`ct.csv`, `dose.csv`, `possible_dose_mask.csv`, `voxel_dimensions.csv` y uno por estructura presente), en `provided-data/{train,validation,test}-pats/pt_<n>/` |
| Métricas oficiales | *Dose score* y *DVH score* (ver [C6](03-contratos.md#c6-métricas)) |
| Tamaño | 536 MB de descarga y 2,1 GB en disco (consultado en GitHub el 2026-12-25) |
| Revisión | `ce625e62` (2024-11-21), la última; fijada en `configs/dataset/openkbp.yaml` |
| Licencia | MIT, según GitHub. **Por verificar** si el artículo pone condiciones aparte para los datos |

### Lo que hay que tener en cuenta

- **Las dosis no son clínicas.** Vienen de planes generados por un método automático entrenado con planes clínicos (estado del arte, Tabla 1). Los resultados no se pueden presentar como una validación clínica (riesgo R-07).
- **La TC no está en unidades Hounsfield estándar.** El aire vale 0 y el tejido blando, unos 1000. Hay imágenes de 12 y de 16 bits, y OpenKBP recomienda recortarlas a [0, 4095].
- **El eje izquierda–derecha es el segundo** (`axis=1`). Se comprobó con la posición de las parótidas en todos los pacientes que tienen las dos.
- **Los otros dos ejes:** en el primero, los índices bajos son la parte de delante del paciente; en el tercero, el de los cortes, son la cabeza. Se comprobó en entrenamiento y validación con la mandíbula y la médula (151 pacientes) y con el tronco encefálico y la laringe (109). Un corte `volumen[:, :, k]` dibujado con `imshow`, sin trasponer, sale con la parte de delante arriba y la derecha del paciente a la izquierda, como en radiología.
- **La región válida es pequeña y muy variable:** el 6 % del volumen en el paciente mediano y entre el 1 y el 15 % en casi todos. Los extremos son `pt_143` (0,4 %) y `pt_38` (43 %, casi la mitad con dosis 0), los dos de entrenamiento. Fuera de ella la dosis es siempre 0.
- **Los PTV casi no se solapan:** solo comparten 2 vóxeles en `pt_117` y 1 en `pt_272`. PTV70 está siempre; a 148 pacientes les falta PTV63 y a otros 33, PTV63 y PTV56.
- **Faltan estructuras.** No todos los pacientes tienen todos los órganos. El canal del que falta va en cero (C2), el código de métricas no debe fallar y los pacientes con estructuras faltantes sirven como casos raros naturales en las pruebas fuera de distribución (guía, §4.2.3).
- **Un solo sitio y una sola técnica:** cabeza y cuello con IMRT. La generalización a otros sitios queda fuera de alcance.
- **El análisis exploratorio** (T-011) cuenta estructuras y volúmenes PTV en los 340 pacientes; la dosis de referencia se describe solo en entrenamiento y validación. Ver [SPEC-014](specs/014-analisis-exploratorio.md).

### Dos pacientes con la médula anómala

En `pt_215` y `pt_216`, los dos de validación, la máscara de `SpinalCord` mide 478 y 543 cm³. En entrenamiento, la mediana es de 26 cm³ y el máximo, de 57. Viene así en los datos originales; no se sabe por qué. En el test no se ha mirado.

- **Engaña a la red.** La primera línea base (T-016) predice una media de 55 y 54 Gy en el PTV70, y la dosis real es de 72. Si solo se borra el canal de la médula, predice 72. Mover al paciente, voltearlo o cambiar la TC no lo arregla.
- **Mueve las medias de validación.** Son 2 de 40 pacientes, pero en la primera línea base tienen el peor *dose score* (7,4 y 7,0 Gy; el resto, menos de 4,6). Conviene mirar los resultados con ellos y sin ellos ([SPEC-016](specs/016-ajuste-de-la-linea-base.md)).
- **No se corrigen ni se quitan.** Son casos fuera de distribución naturales, justo lo que la incertidumbre debería marcar (guía, §4.2.3).
- **La `σ` no siempre los marca.** Con las dos primeras redes, los dos están entre los tres pacientes con más `σ`, con MC Dropout y con TTA. Con la red elegida, que falla menos en ellos, ya no: `pt_216` es el segundo con más error y el 21.º por `σ` con MC Dropout (24.º con TTA); `pt_215`, el quinto por error, 15.º y 2.º. El ensemble de cinco redes sí los marca: son el 2.º y el 3.º por `σ`, aunque ya no están entre los de más error (12.º y 9.º). Es un límite de usar una sola red, y hay que contarlo en el informe.

### Resultados T-011

Ejecución local de `uv run radoptima analyze` con la configuración predeterminada (`configs/config.yaml` y `configs/dataset/openkbp.yaml`) y los 340 pacientes preparados (200 train, 40 validation, 100 test), el 2026-12-27. El análisis es determinista y no usa semilla; la dosis del test no se leyó. Los volúmenes son medianas en cm³ y usan el tamaño de vóxel de cada paciente.

| Estructura | Presentes / 340 |
|---|---:|
| PTV70 | 340 |
| PTV63 | 159 |
| PTV56 | 307 |
| Brainstem | 306 |
| SpinalCord | 314 |
| RightParotid | 331 |
| LeftParotid | 329 |
| Esophagus | 141 |
| Larynx | 175 |
| Mandible | 236 |

| PTV | Train (n; mediana) | Validation (n; mediana) | Test (n; mediana) | Total (n; mediana) |
|---|---:|---:|---:|---:|
| PTV70 | 200; 291.15 | 40; 290.22 | 100; 291.75 | 340; 291.15 |
| PTV63 | 91; 134.26 | 26; 111.80 | 42; 107.03 | 159; 130.60 |
| PTV56 | 178; 225.69 | 38; 268.53 | 91; 214.09 | 307; 224.85 |

| Dosis de referencia por paciente | Train (n; mediana Gy) | Validation (n; mediana Gy) |
|---|---:|---:|
| Media en la región válida | 200; 24.42 | 40; 24.50 |
| Máximo en la región válida | 200; 74.32 | 40; 74.71 |

**Qué muestran:**
- **Dos estructuras faltan en más de la mitad de los pacientes:** PTV63 (la tiene el 47 %) y el esófago (41 %). Sus métricas DVH se calculan con menos casos.
- **PTV63 es más frecuente en validación:** la tiene el 65 %, frente al 45,5 % de entrenamiento y el 42 % de test (prueba exacta de Fisher: p = 0,037 y p = 0,016). Es una observación, no una prueba: al mirar diez estructuras, alguna diferencia así puede salir por casualidad. Aun así, la recalibración se ajusta con validación y supone que se parece al test ([SPEC-012](specs/012-recalibracion.md)), así que conviene mirar aparte la cobertura en PTV63.
- **La dosis de referencia es casi igual** en entrenamiento y validación, y la mediana del volumen de PTV70 también lo es en las tres particiones.

El informe completo y sus tablas reproducibles se generan en `results/exploratory_analysis/`, fuera de git (regla 1). Los histogramas usan intervalos compartidos entre particiones y porcentajes de pacientes.

## Descartados como base

| Dataset | Motivo |
|---|---|
| GDP-HMM / HMM-RT (AAPM 2025) | Es la frontera de la generalización según el estado del arte, pero en la revisión del equipo del 2026-12-20 su tarjeta de Hugging Face (11/2026) pedía no distribuirlo y borrar las copias locales de quien no tenga acceso vía TCIA/dbGaP |
| Colecciones de radioterapia de TCIA (HNC-IMRT-70-33, HNSCC, …) | Acceso controlado vía dbGaP desde el 8 de julio de 2025, y el sitio de TCIA no respondió en las pruebas del 2026-12-20 |

## Reglas de manejo de datos

1. Los datos viven solo en `data/`: el repositorio de OpenKBP se clona en `data/raw/open-kbp/` y los casos preparados van a `data/processed/`. Los checkpoints van a `checkpoints/` y los resultados a `results/`. Las tres carpetas están en `.gitignore` y **nunca** se suben al repositorio, ni siquiera como muestras.
2. OpenKBP se descarga con `uv run radoptima fetch`, en la revisión fijada en `configs/dataset/openkbp.yaml`. Va paciente a paciente: si se corta, se repite el mismo comando y continúa. Al terminar comprueba que no falta ni ha cambiado ningún archivo. Después, `uv run radoptima prepare` guarda los casos preparados (unos minutos y 280 MB).
3. Se usa la **división oficial** 200/40/100. El test no se toca hasta la evaluación final, y todo ajuste se hace en validación ([P7](00-constitucion.md)).
4. Los volúmenes son los del cargador oficial, comprobados vóxel a vóxel en los 340 pacientes ([ADR-013](09-decisiones.md#adr-013)), y se usan las métricas oficiales, para que los números sean comparables con el desafío.
5. Se respeta la licencia de OpenKBP y no se redistribuyen datos ni derivados.
6. Todo informe que use OpenKBP cita el dataset y su artículo.
7. No se usan datos identificables de pacientes, solo los identificadores del dataset.
