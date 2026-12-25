# SPEC-002: prueba de factibilidad

| Campo | Valor |
|---|---|
| Estado | `en revisión` |
| Autor(es) | Josué + Claude |
| Fecha | 2026-12-23 |
| Tareas | T-004 |
| Contratos afectados | Ninguno |

## 1. Contexto y motivación

La búsqueda de pesos ([ADR-009](../09-decisiones.md#adr-009)) optimiza el mismo paciente decenas de veces. Antes de construirla hay que saber cuánto cuesta cada optimización en nuestros equipos ([R-01](../01-especificacion.md#7-riesgos)) y cuánto ocupan los datos (R-02).

## 2. Preguntas

1. ¿Cuánto tarda y cuánta memoria usa una optimización con el solver de referencia y con uno de gradiente?
2. ¿Cuánto se gana reduciendo vóxeles y beamlets, y cuánto empeora el plan?
3. ¿Cuánto ahorra partir de la solución anterior cuando solo cambian los pesos?
4. ¿Cuánto acelera la GPU, con un candidato y con 16 a la vez?
5. ¿Cuántos pacientes y evaluaciones caben en el plazo?

## 3. Fuera de alcance

La búsqueda de pesos, la definición de `S` (T-005) y los solvers definitivos (T-015 y T-024). Los programas de esta prueba son desechables y no forman parte del paquete.

## 4. Método

- **Casos:** dos pacientes de próstata y uno de pulmón de PortPy, con los haces del planificador. De TROTS solo se miden la carga y el tamaño.
- **Problema:** la plantilla de PortPy para cada protocolo, sin cambios. En el solver de gradiente, los límites de dosis máxima son una penalización.
- **Comparación justa:** todo plan se evalúa sobre la matriz completa, aunque se haya optimizado con una reducida.
- **Equipo:** portátil con i5-13420H (8 núcleos), 32 GB de RAM y RTX 3050 de 6 GB.

**Reglas fijadas antes de medir:**

| Si… | Entonces… |
|---|---|
| Una evaluación cuesta 14 s o menos | Caben 60 pacientes × 100 evaluaciones en 24 h de cómputo: la búsqueda es viable tal como está planteada |
| Cuesta más | Se reducen pacientes o evaluaciones, o se reparte entre equipos |
| El solver de referencia supera esos 14 s y el de gradiente no | El solver rápido (T-015) pasa a ser necesario |
| La reducción empeora el D95 del tumor en más de un 1 % | No se usa esa reducción para los resultados finales |

## 5. Criterios de aceptación

- [x] CA-1: hay medidas de los tres pacientes de PortPy con ambos solvers. En próstata 2, SCS solo con vóxeles agrupados.
- [x] CA-2: se comparan la resolución completa y al menos una reducida.
- [ ] CA-3: los resultados responden a las cinco preguntas y proponen un sitio anatómico (D4). Las preguntas están respondidas; el sitio no, porque tres pacientes no bastan (7.7).
- [x] CA-4: los programas se pueden volver a ejecutar desde `scripts/`.

## 6. Programas

| Programa | Qué hace |
|---|---|
| `scripts/t004_download.py` | Descarga los datos, con reanudación; de cada haz omite la matriz completa |
| `scripts/t004_feasibility.py` | Mide un paciente con varios solvers y resoluciones |
| `scripts/t004_gpu.py` | Resuelve lotes de candidatos en la GPU |
| `scripts/t004_score.py` | Mide cuánto cambia la calidad del plan al cambiar los pesos |
| `scripts/t004_run.py` | Encadena todo para varios pacientes; lo usa el cuaderno de Colab |
| [`notebooks/2026-12-24_josue_t004-nube.ipynb`](../../notebooks/2026-12-24_josue_t004-nube.ipynb) | Lo mismo en la nube, sin descargar los datos al equipo |

## 7. Resultados

Medidos el 2026-12-24. Las medidas en bruto quedan en `results/t004/`, fuera de git.

### 7.1 Tiempo por plan, a resolución completa

| | Próstata 1 | Pulmón 10 | Próstata 2 |
|---|---|---|---|
| Haces / beamlets | 9 / 1965 | 7 / 3524 | 9 / 2091 |
| Vóxeles | 225 565 | 470 485 | 566 445 |
| Elementos no nulos de `A` | 7,3 M | 8,8 M | 16,9 M |
| SCS, solo resolver | 247 s | 271 s | No medido |
| SCS, con la construcción del problema en CVXPY | 447 s | 867 s | No medido |
| Gradiente en CPU (L-BFGS-B) | 22 s | 49 s | 146 s |
| GPU, un solo plan | 5,4 s | 5,6 s | 16,1 s |
| **GPU, por plan en lotes de 16** | 0,8 s | 1,5 s | 6,0 s |
| GPU, por plan en lotes de 64 | 0,6 s | 1,2 s | 5,2 s |

- **Clarabel** no sirve a resolución completa: con solo 3 haces no terminó ninguna iteración en 120 s.
- **Memoria:** hasta 7,7 GB con SCS y menos de 0,4 GB con el solver de gradiente.
- **Equivalencia:** el objetivo del solver de gradiente tiende al de SCS al subir la penalización. En pulmón es 68,80 frente a 68,81. En próstata 1 es 562,5 y 568,6 (penalización 1e9 y 1e10) frente a 567,1, y el D95 es el mismo.
- **Lotes:** en próstata 1, los 16 candidatos del lote quedan a un 0,11 % o menos de su óptimo. En los tres pacientes, la GPU se detiene cuando la plantilla está a un 0,1 % del óptimo de L-BFGS-B.
- **Próstata 2 es el caso lento:** necesita 1650 iteraciones, frente a unas 525 de los otros dos, y tiene el doble de elementos no nulos.
- **SCS en próstata 2** solo se midió con vóxeles agrupados: 92 s, y 181 s con la construcción.

### 7.2 Resolución reducida

| Reducción | Caso | D95 del tumor | Dosis máxima en el tumor |
|---|---|---|---|
| Ninguna → vóxeles 2 × 2 × 1 | Próstata 1 | 98,3 % → 93,8 % | 110 % → 126 % |
| Ninguna → vóxeles 2 × 2 × 1 | Pulmón 10 | 99,5 % → 99,1 % | 106,5 % → 115,6 % |
| Ninguna → vóxeles 2 × 2 × 1 | Próstata 2 | 99,2 % → 98,4 % | 107,0 % → 108,7 % |
| Ninguna → beamlets × 2 | Próstata 1 | 98,3 % → 97,8 % | 110 % → 110,6 % |

Con la regla fijada, agrupar vóxeles queda descartado: en próstata 1 pierde 4,5 puntos.

### 7.3 Partir de la solución anterior

Al triplicar los pesos de recto, vejiga, esófago y corazón, ahorra un 58 % en próstata 1 (8,7 s frente a 20,5 s) y un 28 % en próstata 2, pero nada en pulmón (40,8 s frente a 36,7 s). No conviene contar con ello.

### 7.4 Datos

- La matriz completa ocupa el 85 % de cada archivo de haz y no se usa. Sin ella, el paciente de pulmón ocupa 185 MB y el segundo de próstata 390 MB. En ocho pacientes más, elegidos al azar, la estimación va de 0,2 a 0,9 GB, con una media de 0,54 GB: 60 pacientes serían unos 33 GB.
- Preparar un paciente (anillos y matriz) tarda entre 35 y 135 s, una sola vez.
- **TROTS, hígado:** 10 casos en 1,9 GB (1,7 GB comprimido). Un caso carga en 3 s y tiene 961 beamlets, 120 000 filas y 37 millones de elementos no nulos, muchos en matrices densas.
- La red es el límite real: unos 100 a 900 KB/s, con cortes.

### 7.5 Cuánto importan los pesos

64 planes por paciente. El peso de cada órgano y anillo se multiplica por un factor al azar entre 0,1 y 10, y cada plan se escala a D95 = 100 %.

| | Pulmón 10 | Próstata 1 | Próstata 2 |
|---|---|---|---|
| Criterios incumplidos (plantilla) | 0 de 15 | 5 de 11 | 6 de 11 (el mejor, 4) |
| Media de los órganos, % del límite: plantilla → mejor | 45,9 → 44,6 | 69,5 → 68,9 | 90,2 → 83,8 |
| Puntuación `S` ([SPEC-003](003-puntuacion.md)): plantilla → mejor | 45,9 → 48,0 | 20,0 → 21,1 | 0,0 → 7,6 |
| Órgano que más cambia | Médula: del 56 % al 94 % | Fémur izquierdo: del 49 % al 65 % | Vejiga (D50): del 69 % al 115 % |
| Tarjeta clínica de PortPy: plantilla → mejor (peor) | 87,3 → 87,5 (81,8) | No hay para esta pauta | No hay para esta pauta |

- **Los pesos reparten la dosis entre órganos**, pero la mejora conjunta sobre la plantilla depende mucho del paciente: un 1 % en próstata 1, un 3 % en pulmón y un 7 % en próstata 2, con 64 pruebas al azar. En próstata 2, además, evita dos criterios incumplidos.
- **Comprobado con planes bien resueltos:** con un número fijo de 1000 iteraciones, la plantilla de próstata 2 quedaba a un 0,7 % de su óptimo. Ahora el lote para cuando ningún plan mejora más de un 0,05 % en 200 iteraciones, y la plantilla queda a un 0,03 % o menos de L-BFGS-B en los tres pacientes.
- **La tarjeta clínica está saturada** en este paciente: da la nota máxima en cuanto se cumple el límite, así que no premia bajar más la dosis.
- **En próstata 1 mandan los límites duros** de la plantilla (recto, dosis máxima), no los pesos.

**Pacientes medidos después**, de los ocho sorteados para elegir el sitio. Mismo método, con 64 planes por paciente:

| Paciente | `S`: plantilla → mejor | Mejora | Criterios incumplidos |
|---|---|---|---|
| Pulmón 130 (sin contorno de corazón ni esófago) | 38,4 → 41,1 | 2,8 | 0 → 0 de 9 |
| Próstata 54 | 34,0 → 35,2 | 1,3 | 2 → 1 de 11 |
| Próstata 65 | 16,7 → 18,7 | 2,0 | 5 → 5 de 11 |
| Próstata 68 | 19,5 → 22,7 | 3,2 | 5 → 4 de 11 |
| Próstata 103 | 49,3 → 54,2 | 4,8 | 1 → 1 de 7 |

Faltan pulmón 13, 69 y 121.

### 7.6 Precio de la matriz dispersa

En próstata 1 con 7 haces, la matriz dispersa subestima el D95 del tumor en 11,7 puntos (99,7 % frente a 111,4 %). Reescalado al mismo D95, el plan cumple 7 criterios de 11 en vez de 8. Los planes del informe final deben evaluarse con la matriz completa.

### 7.7 Respuestas y recomendaciones

1. **Tiempo:** el solver de referencia supera los 14 s fijados y el de GPU no. La búsqueda es viable y el solver rápido (T-015) pasa a ser necesario.
2. **Resolución:** se trabaja con la completa.
3. **Solución anterior:** se puede usar, pero sin contar con su ahorro.
4. **GPU:** los lotes son lo que hace viable la búsqueda.
5. **Capacidad:** 60 pacientes con 100 evaluaciones cada uno costarían entre 1,5 y 10 horas de GPU, según a cuál de los tres casos se parezcan. El límite pasa a ser la descarga.

**Recomendaciones para las decisiones pendientes:**
- **Puntuación `S`** (T-005): una medida continua, el porcentaje del límite de cada criterio con el plan escalado a D95 = 100 %. La tarjeta clínica queda como medida secundaria en pulmón.
- **Sitio** (D4): tres pacientes no bastan para elegir. Conviene repetir la medida de 7.5 en cuatro pacientes más por sitio, sin frenar las demás tareas.
- **Qué mueve la búsqueda:** los pesos y también los umbrales y límites de dosis, que ya forman parte de θ ([C3](../03-contratos.md#c3-planparameters-θ)). Es una hipótesis a partir de próstata 1, donde mandan los límites; no está medida.

### 7.8 Límites de esta prueba

- Son tres pacientes: las cifras orientan, no representan a la población.
- Los tiempos se midieron con el portátil en uso y varían de una ejecución a otra.
- El margen de mejora se midió con pesos al azar; una búsqueda guiada debería encontrar algo más.
