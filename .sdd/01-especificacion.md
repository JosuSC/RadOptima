# Especificación del proyecto

> **2026-12-25.** El tema se decidió en [ADR-006](09-decisiones.md#adr-006). La guía de trabajo es [`guia_incertidumbre.md`](../guia_incertidumbre.md); este documento fija lo que se promete y cómo se mide.

## 1. Contexto

La planificación de radioterapia de intensidad modulada exige resolver, para cada paciente, un problema de optimización cuyos parámetros se ajustan por ensayo y error. El estado del arte (`Estado_del_Arte_Equipo8.pdf`, fuente en `main.tex`) identifica tres puntos donde entra el aprendizaje automático. El primero es **predecir qué dosis es alcanzable** para la anatomía del paciente (Sección 2.2), y es la tarea más estudiada: la predicción de dosis 3D con redes tipo U-Net (Sección 5.1).

Según el propio estado del arte, la exactitud ya es alta en conjuntos de un solo centro, y los problemas abiertos son la generalización, **la incertidumbre de la predicción** y la conexión con un plan entregable (Sección 5.1). El análisis crítico pide mecanismos que detecten cuándo la predicción no es fiable (Sección 8), y la Sección 9 recoge la brecha que aborda este proyecto:

> **Cuantificación de la incertidumbre de la predicción.** Pocos trabajos estiman cuándo la dosis predicha no es fiable, pese a ser un requisito señalado para el uso clínico.

Una red que predice la dosis responde con la misma seguridad en un caso fácil que en uno raro, así que el médico no sabe cuándo confiar en ella (guía, §0.1). El proyecto sigue el «objetivo preliminar» del estado del arte: datos públicos (OpenKBP), una línea base reproducible (U-Net 3D) y una mejora concreta en una de las brechas, evaluada con las métricas estándar.

## 2. Hipótesis de trabajo

> **Enunciado:** una U-Net 3D que predice la dosis puede acompañar cada predicción de una **incertidumbre útil**, que (1) se relaciona con el error, (2) está calibrada, después de una recalibración en validación si hace falta, y (3) permite marcar los pacientes con error alto mejor que el azar. Todo ello **sin empeorar la exactitud** de la línea base.

### Formulación

- Para el paciente `p` se obtienen `N` predicciones distintas de la dosis, `d̂_1, …, d̂_N` (N = T pasadas de MC Dropout, M miembros de un ensemble o K transformaciones de TTA).
- En cada vóxel `v` de la región válida, la predicción es la media `μ_v` y la incertidumbre es la desviación típica `σ_v` (con `N − 1` en el denominador). Las fórmulas están en la guía (§0.3).
- La incertidumbre es **útil** si:
  - **(1) Relación con el error:** la correlación de Spearman entre `σ` y `|y − μ|` es positiva, por vóxel y por paciente, y la curva de rechazo baja al descartar los casos más inciertos.
  - **(2) Calibración:** el intervalo `μ ± z·σ` contiene la dosis real en una fracción cercana a la nominal (50, 80, 90 y 95 %).
  - **(3) Utilidad para actuar:** una puntuación de incertidumbre por paciente separa los pacientes con error alto con un AUROC mayor que 0,5.

## 3. Objetivos

**General.** Diseñar, implementar y evaluar, sobre OpenKBP, un método de estimación de incertidumbre para la predicción de dosis 3D, y demostrar con métricas si esa incertidumbre es útil.

**Específicos.**

| ID | Objetivo | Fase de la guía |
|---|---|---|
| OE1 | Construir un flujo de datos reproducible sobre OpenKBP, con la división y las métricas oficiales | Fase 1 |
| OE2 | Entrenar una línea base U-Net 3D con dropout y reportar su *dose score* y su *DVH score* | Fase 2 |
| OE3 | Generar incertidumbre con MC Dropout, un deep ensemble y TTA ([ADR-010](09-decisiones.md#adr-010)) | Fase 3.1 |
| OE4 | Ir más allá de la incertidumbre básica en dos ejes: calibración, y detección de casos problemáticos con pruebas fuera de distribución ([ADR-009](09-decisiones.md#adr-009)) | Fase 3.2 |
| OE5 | Evaluar exactitud, calidad de la incertidumbre y costo de todos los métodos con el mismo protocolo y pruebas estadísticas | Fase 4 |

## 4. Alcance

| Categoría | Contenido |
|---|---|
| **Dentro** | Predicción de dosis 3D en OpenKBP con U-Net 3D; MC Dropout, deep ensemble y TTA; recalibración; detección de casos problemáticos y pruebas fuera de distribución; métricas de exactitud y de calidad de la incertidumbre; costo computacional |
| **Según el tiempo** | Bagging y combinaciones de métodos |
| **Trabajo futuro** ([ADR-009](09-decisiones.md#adr-009)) | Incertidumbre en métricas DVH; separación entre incertidumbre aleatoria y epistémica |
| **Fuera de alcance** | Convertir la dosis predicha en un plan entregable (*dose mimicking*); decidir los parámetros del optimizador; otros sitios, técnicas o datasets; segmentación; cualquier uso clínico |

## 5. Requisitos

### Funcionales

| ID | Requisito |
|---|---|
| RF-01 | Cargar un paciente de OpenKBP y convertirlo en un `PatientSample` (C1), aunque le falten estructuras. |
| RF-02 | Construir el tensor de entrada y la dosis normalizada (C2), y aumentar los datos intercambiando las parótidas al voltear. |
| RF-03 | Entrenar la U-Net con pérdida L1 dentro de la región válida, con checkpoints que permitan reanudar y selección por el *dose score* de validación. |
| RF-04 | Generar, para cada paciente y método, una `DosePrediction` (C3) con `μ` y `σ`, y guardarla en disco. |
| RF-05 | Recalibrar `σ` con los pacientes de validación (C5). |
| RF-06 | Calcular las métricas de exactitud oficiales y las de calidad de la incertidumbre (C6) a partir de las predicciones guardadas, sin volver a ejecutar la red. |
| RF-07 | Registrar cada ejecución con su configuración, commit, semilla y métricas por paciente (C7). |
| RF-08 | Generar las tablas y figuras del informe (guía, §5.4 y §5.5). |
| RF-09 | Aplicar perturbaciones de intensidad creciente a la entrada para las pruebas fuera de distribución. |

### No funcionales

| ID | Requisito |
|---|---|
| RNF-01 | **Reproducibilidad:** con la misma configuración, semilla y commit se obtienen los mismos resultados, salvo el no determinismo documentado de la GPU. |
| RNF-02 | **Cómputo:** la U-Net 3D sobre volúmenes de 128³ se entrena con lotes de 1 o 2, precisión mixta y, si hace falta, *gradient checkpointing*, en una GPU de 8 GB ([ADR-012](09-decisiones.md#adr-012)). Todo entrenamiento se puede reanudar después de un corte. |
| RNF-03 | **Portabilidad:** funciona en Windows, en Linux y en un notebook en la nube. |
| RNF-04 | **Calidad:** tests, lint sin errores y CI en verde antes de integrar. |
| RNF-05 | **Licencias:** no se redistribuye ningún dato y se cumple la licencia de OpenKBP. |
| RNF-06 | **Comparabilidad:** la exactitud se mide con las métricas oficiales de OpenKBP, comprobadas contra su código, para que los números se puedan comparar con el desafío. |

## 6. Criterios de aceptación del proyecto

Hay dos niveles, como en cualquier hipótesis que puede no cumplirse. Todo se mide en el conjunto de test, que no se usa hasta la evaluación final.

**Obligatorio.** El proyecto es un éxito si cumple los cuatro:

- **CA-01:** la línea base U-Net 3D reporta el *dose score* y el *DVH score*, en total y por estructura, en validación y en test, con las métricas oficiales.
- **CA-02:** MC Dropout, un deep ensemble y TTA se evalúan con el mismo protocolo: exactitud de `μ`, correlación entre error e incertidumbre, curva de calibración, curva de rechazo, AUROC de detección y costo.
- **CA-03:** el eje de calibración queda completo: cobertura de los tres métodos antes y después de recalibrar, con escalado de `σ` y con predicción conformal ([ADR-009](09-decisiones.md#adr-009)).
- **CA-04:** todos los resultados del informe se pueden regenerar desde el repositorio (RNF-01).

Un resultado negativo bien medido, por ejemplo una incertidumbre mal calibrada que no mejora al recalibrar, también cumple estos criterios: se informa como tal ([P4](00-constitucion.md)).

**Aspiración.** Si no se alcanza, el proyecto sigue siendo un éxito, pero la hipótesis se cumple solo en parte:

- **CA-05:** el mejor método, recalibrado en validación, logra en test una cobertura del intervalo del 95 % cercana a la nominal y un AUROC de detección significativamente mayor que 0,5, sin que su `μ` sea significativamente peor que la línea base.
- **CA-06:** el eje de detección de casos queda completo: además del AUROC de CA-02, la `σ` media crece con la intensidad de cada perturbación en las pruebas fuera de distribución.

Qué se considera «cercana a la nominal», qué es un caso con error alto, qué puntuación por paciente se usa y cuál es el método principal está fijado en [ADR-015](09-decisiones.md#adr-015), antes de mirar el test.

## 7. Riesgos

| ID | Riesgo | Impacto | Mitigación |
|---|---|---|---|
| R-01 | La U-Net 3D sobre 128³ no cabe en la memoria de la GPU | Alto | Lotes de 1 o 2, precisión mixta, menos canales base y *gradient checkpointing* (guía, §7.3) |
| R-02 | Los ensembles multiplican el costo: 5 redes son 5 entrenamientos | Alto | Medido: una red tarda 2 h 17 min, así que se entrenan 5 ([ADR-014](09-decisiones.md#adr-014)); si hace falta, se reparten en Kaggle |
| R-03 | Un entrenamiento se corta: límite de sesión en la nube, o suspensión y calor en un portátil | Medio | Checkpoints frecuentes y copiados fuera del portátil, entrenamiento reanudable y predicciones guardadas por paciente |
| R-04 | MC Dropout suele subestimar la incertidumbre: `σ` no está calibrada por defecto | Medio | Medir la calibración y recalibrar con escalado de `σ` o predicción conformal, siempre en validación |
| R-05 | La tasa de dropout cambia a la vez la exactitud y la incertidumbre | Medio | Elegirla en validación mirando las dos cosas |
| R-06 | Los vóxeles no son independientes, así que las garantías de cobertura vóxel a vóxel engañan | Medio | Reportar la cobertura por paciente, no solo la global, y declararlo |
| R-07 | Las dosis de OpenKBP vienen de planes generados automáticamente, de un solo sitio y una sola técnica | Medio | Declararlo como limitación: los resultados no son una validación clínica |
| R-08 | Ajustar algo con el test (factor de recalibración, cuantil conformal, umbrales) invalidaría los resultados | Alto | Todo ajuste se hace en validación ([P7](00-constitucion.md)) y la configuración se congela antes de la ejecución final |
| R-09 | Plazo corto: meta interna el 17 de enero y entrega de referencia el 25 ([ADR-011](09-decisiones.md#adr-011)) | Alto | La línea base va primero, los métodos básicos antes que los ejes de «ir más allá» y hay un orden de recorte ([08-tareas.md](08-tareas.md#si-vamos-con-retraso)) |
| R-10 | Guardar todas las predicciones de cada paciente y método ocupa muchos GB | Medio | Guardar solo `μ` y `σ` en la región válida, en `float32` y comprimido, y no las muestras (C3) |
| R-11 | El artículo de OpenKBP podría poner condiciones aparte para los datos: el repositorio declara licencia MIT | Bajo | Confirmarlo al descargar (T-008) y registrarlo en [04-datos.md](04-datos.md) |
