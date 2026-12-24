# SPEC-002: prueba de factibilidad

| Campo | Valor |
|---|---|
| Estado | `borrador` |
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

La búsqueda de pesos, la definición de `S` (T-005) y el solver definitivo (T-008 y T-015). Los programas de esta prueba son desechables y no forman parte del paquete.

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

- [ ] CA-1: hay medidas de los tres pacientes de PortPy con ambos solvers.
- [ ] CA-2: se comparan la resolución completa y al menos una reducida.
- [ ] CA-3: los resultados responden a las cinco preguntas y proponen un sitio anatómico (D4).
- [ ] CA-4: los programas se pueden volver a ejecutar desde `scripts/`.

## 6. Programas

| Programa | Qué hace |
|---|---|
| `scripts/t004_download.py` | Descarga los datos, con reanudación y sumas de comprobación |
| `scripts/t004_feasibility.py` | Mide un paciente, una resolución y un solver |
| `scripts/t004_gpu.py` | Mide el coste de un gradiente en CPU y GPU |

## 7. Resultados

Pendientes.
