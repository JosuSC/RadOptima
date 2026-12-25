# Especificación del proyecto

## 1. Contexto

La planificación inversa de radioterapia (IMRT/VMAT) resuelve, para cada paciente, un problema de optimización multiobjetivo. El optimizador es automático, pero **su formulación no**: el planificador elige objetivos, pesos, prioridades y geometría de haces por ensayo y error. Esto cuesta horas y produce variabilidad entre planificadores y entre centros (estado del arte, `Estado_del_Arte_Equipo8.pdf`, secciones 1 y 2).

El estado del arte identifica tres puntos donde puede entrar el aprendizaje automático:
- (i) predecir la dosis alcanzable;
- (ii) **decidir los parámetros del optimizador**;
- (iii) sustituir o acelerar el optimizador.

El equipo eligió la vía (ii) (ver [ADR-003](09-decisiones.md#adr-003)).

## 2. Hipótesis de trabajo (Hipótesis 2)

> **Enunciado:** un agente de aprendizaje automático puede **decidir los pesos y umbrales del optimizador** a partir de la anatomía de cada paciente. Sus planes **mejoran los de la plantilla**, **igualan o superan el plan de referencia (ECHO)** y necesitan **menos reoptimizaciones** que el ajuste por reglas.

Es la vía (ii) del estado del arte, «imitando o superando al planificador», aplicada a los datos disponibles: no encontramos datos públicos con pesos elegidos por personas, así que el agente aprende de una búsqueda automática y se compara con ECHO, el planificador automático que MSK usa en la clínica ([ADR-016](09-decisiones.md#adr-016)).

### Formulación como problema de dos niveles

- **Nivel interno (fijo, no se aprende).** Dado un caso y unos parámetros θ, el optimizador calcula la fluencia

  `x*(θ) = argmin_{x ≥ 0} Σ_k w_k · f_k(A·x)`, sujeta a las restricciones duras,

  donde `A` es la matriz de influencia de dosis y `f_k` son las funciones objetivo de cada estructura.
- **Nivel externo (lo que aprende el agente).** Elegir θ = (pesos `w`, umbrales) para maximizar la puntuación clínica `S` del plan resultante, de una sola vez o de forma iterativa.
- **Imitar** significa acercarse, en el espacio de dosis y DVH, al plan que encuentra la búsqueda. **Superar** significa obtener una `S` mayor que el plan de referencia.

## 3. Objetivos

**General.** Diseñar, implementar y evaluar, sobre datos públicos, un agente que ajuste los parámetros del optimizador de planificación inversa a partir de la anatomía del paciente y del estado del plan.

**Específicos.**

| ID | Objetivo |
|---|---|
| OE1 | Construir un entorno de planificación reproducible e independiente del dataset ([contratos C1–C6](03-contratos.md)). |
| OE2 | Implementar las líneas base: plantilla del protocolo, controlador por reglas, búsqueda bayesiana y plan de referencia. |
| OE3 | Entrenar un modelo que prediga θ a partir de la anatomía, con los θ que encuentra la búsqueda bayesiana, y evaluarlo en el espacio de DVH ([ADR-009](09-decisiones.md#adr-009)). |
| OE4 | Refinar esa predicción con pocas reoptimizaciones para igualar o superar la referencia. |
| OE5 | Evaluar con las métricas estándar y pruebas estadísticas, incluida la generalización a pacientes no vistos. |

## 4. Alcance

| Fase | Contenido |
|---|---|
| **Fase 1** | Ajuste de pesos y umbrales de los objetivos, con geometría de haces fija |
| **Aplazado** | Selección de ángulos de haz: queda como trabajo futuro ([ADR-011](09-decisiones.md#adr-011)) |
| **Fuera de alcance** | Predicción de dosis 3D (vía i); generación directa de fluencias o posiciones del MLC (vía iii); secuenciación de láminas; uso clínico |

## 5. Requisitos

### Funcionales

| ID | Requisito |
|---|---|
| RF-01 | Cargar un caso de cualquier dataset soportado y convertirlo al contrato `Case` (C1). |
| RF-02 | Optimizar un plan a partir de un caso y unos parámetros θ (C4). |
| RF-03 | Evaluar un plan: DVH, criterios clínicos cumplidos y puntuación `S` (C5). |
| RF-04 | Exponer el ciclo «ajustar θ → reoptimizar → evaluar» como entorno tipo Gymnasium (C6). |
| RF-05 | Ejecutar cualquier agente, sea línea base o aprendido, con la misma interfaz (C7). |
| RF-06 | Registrar cada ejecución con configuración, commit, semilla y métricas por paciente (C8). |
| RF-07 | Generar tablas y figuras comparativas a partir de los registros. |

### No funcionales

| ID | Requisito |
|---|---|
| RNF-01 | **Reproducibilidad:** con la misma configuración, semilla y commit se obtienen los mismos resultados, salvo el no determinismo documentado del solver. |
| RNF-02 | **Rendimiento:** el tiempo por reoptimización debe permitir entrenar en el hardware del equipo. Objetivo: 14 s o menos por plan a resolución completa, lo que permite 60 pacientes con 100 evaluaciones en 24 h. En T-004 se midieron entre 0,8 y 6 s, en lotes de 16 y con una RTX 3050. |
| RNF-03 | **Portabilidad:** funciona en Windows y Linux con un entorno de Python declarado. |
| RNF-04 | **Calidad:** tests de los contratos, lint sin errores y CI en verde antes de integrar. |
| RNF-05 | **Licencias:** no se redistribuye ningún dato y se cumple la licencia de cada dataset. |

## 6. Criterios de aceptación del proyecto

Hay dos niveles ([ADR-017](09-decisiones.md#adr-017)). Todo se mide en el conjunto de test y con varias semillas.

**Obligatorio.** El proyecto es un éxito si cumple los tres:

- **CA-01:** el agente obtiene una puntuación `S` **mayor que la plantilla** del protocolo, con diferencia estadísticamente significativa, y no incumple más criterios clínicos que ella.
- **CA-02:** el agente llega a un plan aceptable con **menos reoptimizaciones** que el controlador por reglas.
- **CA-03:** todos los resultados del informe se pueden regenerar desde el repositorio (RNF-01).

**Aspiración.** Si no se alcanza, el proyecto sigue siendo un éxito, pero la hipótesis se cumple solo en parte:

- **CA-04:** el agente **iguala o supera el plan de referencia ECHO** en una comparación justa (R-11).

Falta fijar, antes de mirar el test, qué se considera «aceptable» en CA-02 e «igualar» en CA-04. Se registrará como ADR.

## 7. Riesgos

| ID | Riesgo | Impacto | Mitigación |
|---|---|---|---|
| R-01 | Cada paso del agente exige una reoptimización, que tarda minutos en un portátil | Alto | Solver rápido por lotes en GPU ([ADR-006](09-decisiones.md#adr-006)), que baja a entre 0,8 y 6 s por plan ([SPEC-002](specs/002-factibilidad.md#71-tiempo-por-plan-a-resolución-completa)), y un límite de reoptimizaciones por paciente en la búsqueda. Agrupar vóxeles queda descartado para los resultados finales |
| R-02 | Descargas grandes (entre 1,4 y 3,5 GB por paciente en los cuatro de PortPy que comprobamos) y red lenta | Medio | Bajar solo la matriz dispersa de cada haz: entre 0,2 y 0,9 GB por paciente ([SPEC-002](specs/002-factibilidad.md#74-datos)), y hacerlo desde Colab ([ADR-015](09-decisiones.md#adr-015)) |
| R-03 | Los pesos no son identificables: muchos θ producen el mismo plan | Medio | Evaluar en el espacio de dosis y DVH, no por el error en los pesos |
| R-04 | Los planes de fluencia no son entregables sin secuenciar el MLC | Medio | Declararlo como limitación y medir la complejidad de la fluencia |
| R-05 | Licencias no comerciales o de acceso controlado | Medio | Solo uso académico y sin redistribución (ver [04-datos.md](04-datos.md)) |
| R-06 | Fuentes inaccesibles desde nuestra red (TCIA no respondió en las pruebas del 2026-12-20) | Medio | Priorizar datasets alojados en Hugging Face, Zenodo o GitHub |
| R-07 | Las etiquetas de imitación provienen de una búsqueda automática, no de planificadores humanos | Bajo | Declararlo de forma explícita al reportar los resultados |
| R-08 | Plazo de menos de un mes con varias herramientas nuevas para el equipo | Alto | Fases entregables por sí solas, un solo dataset y sin ángulos ([ADR-011](09-decisiones.md#adr-011)) |
| R-09 | La matriz dispersa subestima la dosis (11,7 puntos de D95 en el paciente medido) | Medio | Comparar siempre planes calculados con la misma matriz y evaluar los del informe final con la completa ([SPEC-002](specs/002-factibilidad.md#76-precio-de-la-matriz-dispersa)) |
| R-10 | Los pesos cambian poco la puntuación en algunos pacientes | Alto | Medir el margen en más pacientes antes de fijar el sitio, usar una puntuación que no se sature y buscar también umbrales y límites |
| R-11 | El plan ECHO no se puede comparar directamente con los nuestros: su dosis la calculó Eclipse para un plan ejecutable, y la nuestra sale de una fluencia ideal, lo que nos favorece | Alto | Definir en T-023 una comparación justa antes de ver resultados, por ejemplo pasando el plan ECHO por nuestra misma matriz, y declarar la diferencia que quede |
