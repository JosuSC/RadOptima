# Flujo completo del proyecto
## Predicción de dosis 3D con estimación de incertidumbre
**Optimización de la Planificación de Radioterapia · Equipo # 8**

---

## 0. Qué es la incertidumbre y por qué importa

### 0.1 El problema
Una red neuronal que predice la dosis siempre devuelve **un número por vóxel**, aunque el paciente tenga una anatomía que nunca vio en el entrenamiento. Responde con la misma "seguridad" en un caso fácil que en uno raro. En medicina eso es peligroso: el médico no sabe cuándo puede confiar en la predicción y cuándo no.

Por eso la **estimación de incertidumbre** busca que el modelo diga dos cosas:

1. **Su predicción:** "en este vóxel la dosis es 50 Gy".
2. **Cuánto confía en ella:** "pero podría estar entre 47 y 53 Gy".

Una analogía: un estudiante que responde un examen y, al lado de cada respuesta, anota "seguro" o "no estoy seguro". Si sus "no estoy seguro" coinciden con las respuestas que tiene mal, su autoevaluación es **útil**. Eso es lo que hay que conseguir y demostrar.

### 0.2 Los dos tipos de incertidumbre
| Tipo | Qué es | Ejemplo en radioterapia | ¿Se reduce con más datos? |
|---|---|---|---|
| **Epistémica** (del modelo) | El modelo no sabe porque vio pocos casos parecidos | Paciente con un tumor de forma inusual o un órgano faltante | Sí |
| **Aleatoria** (de los datos) | Ruido o ambigüedad propia de los datos | Dos planificadores harían planes distintos para la misma anatomía; bordes de dosis muy pronunciados | No |

Los métodos de este proyecto (MC Dropout, ensembles) capturan sobre todo la **epistémica**. La aleatoria se puede estimar como extensión (Sección 3.2.4).

### 0.3 Cómo se obtiene, en la práctica
La idea común a todos los métodos es **obtener varias predicciones distintas para el mismo paciente y ver cuánto discrepan**:

- Si todas las predicciones coinciden → el modelo está seguro → **incertidumbre baja**.
- Si difieren mucho → el modelo duda → **incertidumbre alta**.

Con $T$ predicciones $\hat{d}_1, \dots, \hat{d}_T$ del vóxel $v$:

$$
\mu_v = \frac{1}{T}\sum_{t=1}^{T} \hat{d}_t(v) \quad \text{(predicción final)}
\qquad
\sigma_v = \sqrt{\frac{1}{T-1}\sum_{t=1}^{T} \big(\hat{d}_t(v) - \mu_v\big)^2} \quad \text{(incertidumbre)}
$$

El resultado por paciente son **dos volúmenes 3D**: el **mapa de dosis** ($\mu$) y el **mapa de incertidumbre** ($\sigma$), ambos en Gy.

Las tres formas de generar esas predicciones distintas:

- **MC Dropout:** el dropout normalmente se apaga al predecir. Si se deja **encendido**, cada pasada apaga neuronas distintas y la red da una respuesta algo diferente. Se repite 20–30 veces. Solo requiere **un entrenamiento**.
- **Ensemble / Bagging:** se entrenan varias redes (3–5) con semillas distintas y, en el bagging, con muestras con reemplazo del conjunto de entrenamiento. Cada una predice una vez. Es más caro, pero suele dar mejor incertidumbre y además mejora la exactitud.
- **Test-Time Augmentation (TTA):** se predice sobre versiones transformadas de la entrada (volteos, pequeñas rotaciones), se deshace la transformación y se mide la variación. No requiere reentrenar.

### 0.4 Qué hace "buena" a una incertidumbre
No basta con producir un mapa bonito. Una incertidumbre útil cumple tres cosas:
1. **Está relacionada con el error:** donde dice "dudo", el error es realmente mayor.
2. **Está calibrada:** si promete un intervalo del 95 %, la dosis real cae dentro cerca del 95 % de las veces.
3. **Permite actuar:** sirve para marcar automáticamente los pacientes o las regiones que necesitan revisión humana.

Todo el proyecto gira alrededor de **producir** esa incertidumbre (Fase 3) y **demostrar** que cumple estas tres propiedades (Fase 4).

---

## 1. Visión general del flujo

```
┌──────────────────────────────────────────────────────────────────────┐
│ FASE 1 · DATOS                                                         │
│ OpenKBP (340 pacientes) → tensores de entrada (TC + máscaras) y dosis │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ FASE 2 · LÍNEA BASE                                                    │
│ U-Net 3D (con dropout) → dosis predicha → dose score / DVH score      │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ FASE 3 · INCERTIDUMBRE                                                 │
│ 3.1 Generarla: MC Dropout · Ensemble/Bagging · TTA                     │
│ 3.2 Ir más allá: calibración · incertidumbre en métricas DVH ·         │
│     detección de casos problemáticos · aleatoria vs. epistémica        │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ FASE 4 · EVALUACIÓN                                                    │
│ Exactitud · relación error–incertidumbre · calibración ·               │
│ curvas de rechazo · AUROC · pruebas fuera de distribución · costo     │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ▼
                  Informe final: tablas, figuras y conclusiones
```

---

## 2. Fase 1: Datos (OpenKBP)

### 2.1 Qué contiene el dataset
- **340 pacientes** de cáncer de cabeza y cuello tratados con IMRT, ya divididos en **entrenamiento (200), validación (40) y prueba (100)**.
- Cada paciente viene remuestreado a un volumen de **128 × 128 × 128 vóxeles**, con:
  - **TC** del paciente.
  - **Máscaras de los blancos:** PTV70, PTV63 y PTV56 (prescripciones de 70, 63 y 56 Gy).
  - **Máscaras de los órganos de riesgo (OAR):** tronco encefálico, médula espinal, parótida derecha, parótida izquierda, laringe, esófago y mandíbula.
  - **Distribución de dosis** del plan de referencia (IMRT con 9 haces equiespaciados).
  - **Tamaño del vóxel** e información de la región donde la dosis es válida.
- **Ojo:** no todos los pacientes tienen todas las estructuras. Lo habitual es que falten algunas. Esto hay que manejarlo (canal en cero) y además es útil para la Fase 3.2.3.

### 2.2 Pasos
1. **Clonar el repositorio oficial de OpenKBP** (`github.com/ababier/open-kbp`) y descargar los datos. Usar su **cargador de datos y su código de métricas** en lugar de escribirlos desde cero: así los números son comparables con el desafío.
2. **Construir el tensor de entrada** de cada paciente. Una opción estándar:

   | Canal | Contenido |
   |---|---|
   | 1 | TC normalizada (recortar a [0, 4095], como recomienda OpenKBP, y escalar a [0, 1]; en sus datos el aire vale 0 y no −1000) |
   | 2 | Mapa de PTV con el valor de su prescripción (70, 63 o 56) normalizado |
   | 3–9 | Una máscara binaria por cada OAR (en cero si falta) |

   La **salida esperada** es el volumen de dosis (normalizarlo, p. ej., dividiendo entre 70 Gy, y deshacerlo al evaluar).
3. **Respetar la división oficial** 200/40/100. El conjunto de **prueba no se toca** hasta la evaluación final.
4. **Análisis exploratorio:** cuántos pacientes tienen cada estructura, distribución de dosis, volúmenes de los PTV. Esto ayuda a interpretar luego qué pacientes son "raros".
5. **Visualización:** función que muestre un corte axial con la TC, los contornos superpuestos y la dosis en mapa de color. Se reutiliza durante todo el proyecto.

### 2.3 Entregables de la fase
- Pipeline de carga y preprocesamiento funcionando.
- Notebook de análisis exploratorio con figuras.
- Funciones de visualización reutilizables.

---

## 3. Fase 2: Línea base (U-Net 3D)

### 3.1 Arquitectura
- **U-Net 3D** clásica: un codificador que reduce la resolución, un decodificador que la recupera, y conexiones directas (*skip connections*) entre niveles del mismo tamaño.
- Para 128³: 4 niveles de profundidad, 16–32 canales en el primer nivel (duplicando en cada nivel), convoluciones 3×3×3, normalización (Batch o Instance Norm) y ReLU.
- **Incluir capas de dropout desde el principio** (p. ej., tasa 0,1–0,3 en los bloques del cuello de botella y del decodificador). La línea base y el MC Dropout serán **la misma red**, lo que hace la comparación justa.

### 3.2 Entrenamiento
- **Pérdida:** MAE (L1) entre la dosis predicha y la real, calculada solo sobre los vóxeles válidos (dentro del cuerpo).
- **Optimizador:** Adam, learning rate inicial ~1e-3 a 1e-4, con reducción progresiva (*cosine* o *step*).
- **Aumento de datos:** volteo izquierda–derecha (intercambiando las máscaras de las parótidas izquierda/derecha), pequeñas rotaciones y traslaciones. *En nuestros datos, las rotaciones empeoraron la red y se quitaron ([SPEC-016](.sdd/specs/016-ajuste-de-la-linea-base.md)).*
- **Batch:** 1–2 volúmenes por la memoria de GPU; usar **precisión mixta**.
- **Selección del modelo:** guardar el checkpoint con mejor *dose score* en validación.
- **Reproducibilidad:** fijar semillas y registrar todos los hiperparámetros.

### 3.3 Métricas de exactitud (oficiales del desafío)
- **Dose score:** error absoluto medio vóxel a vóxel entre la dosis predicha y la real (en Gy), dentro de la región válida.
- **DVH score:** error absoluto medio en las métricas clínicas del DVH:
  - **OAR:** dosis media y $D_{0.1cc}$ (dosis máxima en el 0,1 cm³ más irradiado).
  - **PTV:** $D_{99}$, $D_{95}$ y $D_{1}$.
- Reportar también el error **por estructura** (qué órganos se predicen peor).

### 3.4 Entregables de la fase
- Modelo entrenado y reproducible.
- Tabla con *dose score* y *DVH score* en validación y prueba.
- Figuras: dosis real vs. predicha vs. mapa de error para varios pacientes; curvas de entrenamiento.

---

## 4. Fase 3: Estimación de incertidumbre

### 4.1 Generar la incertidumbre (métodos base)

#### 4.1.1 MC Dropout
1. Tomar la U-Net ya entrenada.
2. En inferencia, poner el modelo en modo evaluación **pero reactivar solo las capas de dropout** (la normalización debe seguir en modo evaluación).
3. Predecir $T$ veces el mismo paciente ($T$ = 20–30; comprobar que los resultados se estabilizan).
4. Calcular $\mu$ (predicción) y $\sigma$ (incertidumbre) por vóxel.

#### 4.1.2 Ensemble / Bagging
1. Entrenar $M$ = 3–5 U-Nets idénticas:
   - **Deep ensemble:** mismas imágenes, distinta semilla de inicialización.
   - **Bagging:** cada red con una muestra **con reemplazo** de los 200 pacientes de entrenamiento.
2. Cada red predice una vez; calcular $\mu$ y $\sigma$ sobre las $M$ predicciones.
3. Opcional: combinar ensemble + MC Dropout ($M \times T$ predicciones).

#### 4.1.3 Test-Time Augmentation (TTA)
1. Aplicar a la entrada $K$ transformaciones (volteo, rotaciones pequeñas).
2. Predecir cada versión y **deshacer la transformación** en la salida.
3. Calcular $\mu$ y $\sigma$.

#### 4.1.4 Salidas de esta subfase
Por cada paciente y método: **volumen de dosis media** + **volumen de incertidumbre**, guardados en disco para no recalcular.

### 4.2 Ir más allá de la incertidumbre básica
Elegir **uno o dos** de estos ejes según el tiempo disponible. Son los que convierten el proyecto de "aplicar una técnica" en un estudio con resultados propios.

#### 4.2.1 Calibración
**Pregunta:** cuando el modelo dice "±2σ", ¿la dosis real cae dentro el ~95 % de las veces?

1. **Medir** la cobertura real para varios niveles (50 %, 80 %, 90 %, 95 %) y dibujar la curva de calibración (cobertura prometida vs. real).
2. **Recalibrar** si hace falta:
   - **Escalado de σ:** buscar en validación un factor $s$ tal que los intervalos $\mu \pm z\,s\,\sigma$ tengan la cobertura correcta; aplicarlo a prueba.
   - **Predicción conformal:** usar los residuos normalizados $|y-\mu|/\sigma$ en validación para obtener un cuantil $q$; los intervalos $\mu \pm q\,\sigma$ tienen cobertura garantizada estadísticamente (bajo intercambiabilidad entre pacientes).
3. Comparar la calibración **antes y después**, y entre métodos.

#### 4.2.2 Incertidumbre en métricas clínicas (DVH)
**Pregunta:** ¿cuánta incertidumbre hay en lo que le importa al médico?

1. Para cada una de las $T$ (o $M$) predicciones, calcular las métricas del DVH (dosis media de cada parótida, $D_{0.1cc}$ de la médula, $D_{95}$ del PTV, etc.).
2. Obtener una distribución por métrica → reportar **media ± desviación** o un intervalo (p. ej., "parótida izquierda: 24,1 ± 2,8 Gy").
3. Dibujar **bandas de incertidumbre sobre las curvas DVH**.
4. Evaluar si el valor real de cada métrica cae dentro del intervalo (cobertura a nivel clínico).

#### 4.2.3 Detección de casos problemáticos
**Pregunta:** ¿la incertidumbre permite marcar automáticamente los pacientes donde el modelo falla?

1. Definir una **puntuación de incertidumbre por paciente** (p. ej., σ media dentro del cuerpo, o dentro de PTV y OAR).
2. Definir "caso con error alto" (p. ej., el 20 % de pacientes con peor *dose score*).
3. Medir con **AUROC** qué tan bien la puntuación separa esos casos.
4. **Pruebas fuera de distribución** (casos raros simulados), aplicando perturbaciones de intensidad creciente a pacientes de prueba:
   - Ruido gaussiano en la TC.
   - Borrar la máscara de un OAR.
   - Desplazar o deformar el PTV.
   - Usar pacientes con estructuras faltantes (casos raros naturales).

   Resultado esperado: la incertidumbre **aumenta** a medida que la perturbación crece.

#### 4.2.4 Separar incertidumbre aleatoria y epistémica
1. Modificar la U-Net para que tenga **dos salidas**: la dosis $\mu$ y la log-varianza $\log \sigma^2_{\text{ale}}$ por vóxel.
2. Entrenar con **pérdida de verosimilitud gaussiana** (o Laplace, coherente con L1) en lugar de MAE.
3. Combinar con MC Dropout o ensemble: la varianza **total** = media de las varianzas aleatorias + varianza entre predicciones (epistémica).
4. Analizar **dónde** domina cada una (se espera aleatoria en los bordes de alto gradiente y epistémica en anatomías raras).

#### 4.2.5 Comparación sistemática de métodos
Con **el mismo protocolo, datos y métricas**: MC Dropout vs. Ensemble vs. Bagging vs. TTA (y combinaciones). Comparar exactitud, calidad de la incertidumbre y costo computacional.

### 4.3 Entregables de la fase
- Implementaciones de los métodos elegidos.
- Volúmenes de dosis e incertidumbre para todos los pacientes de prueba.
- Código para los ejes de "ir más allá" elegidos.

---

## 5. Fase 4: Evaluación

### 5.1 Exactitud de la predicción
- *Dose score* y *DVH score* de la línea base y de cada método (usando $\mu$ como predicción).
- Error por estructura.
- **Pruebas estadísticas** pareadas entre métodos (p. ej., Wilcoxon sobre los errores por paciente).

### 5.2 Calidad de la incertidumbre
| Análisis | Qué mide | Cómo se interpreta |
|---|---|---|
| **Correlación error–incertidumbre** | Spearman entre σ y error absoluto (por vóxel y por paciente) | Más alta = la incertidumbre señala bien dónde se falla |
| **Curva de calibración** | Cobertura prometida vs. real de los intervalos | Cerca de la diagonal = calibrada |
| **Curva de rechazo** (*sparsification*) | Error de los casos restantes al descartar progresivamente los más inciertos | Debe bajar rápido; comparar con la curva ideal (ordenar por error real) mediante el área entre ambas |
| **AUROC de detección** | Capacidad de identificar casos con error alto | 0,5 = azar; cercano a 1 = excelente |
| **Pruebas fuera de distribución** | Respuesta de σ a perturbaciones crecientes | Debe crecer de forma monótona |
| **Cobertura en métricas DVH** | Si el valor real de cada métrica cae en su intervalo | Debe acercarse al nivel nominal |

### 5.3 Costo computacional
- Tiempo de entrenamiento total por método.
- Tiempo de inferencia por paciente.
- Memoria de GPU requerida.

### 5.4 Figuras clave para el informe
1. Para 2–3 pacientes (uno típico, uno difícil, uno con estructuras faltantes), una fila con: TC + contornos · dosis real · dosis predicha · error absoluto · incertidumbre.
2. Diagrama de dispersión de error vs. incertidumbre.
3. Curvas de calibración por método (antes y después de recalibrar).
4. Curvas de rechazo por método.
5. Curvas DVH con bandas de incertidumbre.
6. Incertidumbre media vs. intensidad de la perturbación.

### 5.5 Tabla resumen final
| Modelo | Dose score (Gy) | DVH score (Gy) | Spearman error–σ | Cobertura 95 % | AUROC | Entrenamiento | Inferencia |
|---|---|---|---|---|---|---|---|
| U-Net base | | | — | — | — | | |
| MC Dropout | | | | | | | |
| Ensemble (M=5) | | | | | | | |
| Bagging (M=5) | | | | | | | |
| TTA | | | | | | | |
| Mejor método + recalibración | | | | | | | |

---

## 6. Organización del equipo

### 6.1 Reparto sugerido
| Integrante | Responsabilidad principal | Apoyo en |
|---|---|---|
| 1 | Fase 1: datos, preprocesamiento, visualización | Figuras finales |
| 2 | Fase 2: U-Net línea base y entrenamiento | Ensembles (comparte el código de entrenamiento) |
| 3 | Fase 3: métodos de incertidumbre y ejes de "ir más allá" | Calibración |
| 4 | Fase 4: métricas de evaluación, análisis estadístico, redacción | Pruebas fuera de distribución |

### 6.2 Orden y dependencias
```
Semanas 1–2   Fase 1 (datos)                ── bloquea todo lo demás
Semanas 2–4   Fase 2 (línea base)           ── bloquea la Fase 3
Semanas 3–4   Código de métricas (Fase 4)   ── en paralelo con la Fase 2
Semanas 5–7   Fase 3 (incertidumbre + ir más allá)
Semanas 7–8   Fase 4 (evaluación completa)
Semanas 8–9   Redacción del informe y presentación
```
Ajustar las semanas al calendario real de la asignatura. **La prioridad absoluta es tener la línea base funcionando cuanto antes.**

---

## 7. Cosas importantes a tener en cuenta

### 7.1 Datos y metodología
- **No tocar el conjunto de prueba** hasta el final. Todo ajuste (hiperparámetros, tasa de dropout, factor de recalibración, cuantil conformal, umbrales) se hace en **validación**. Usar prueba para decidir algo invalida los resultados.
- **Usar las métricas oficiales** del repositorio de OpenKBP para que los números sean comparables con otros trabajos.
- **Calcular todo dentro de la región válida** (cuerpo del paciente). Incluir el aire fuera del cuerpo infla artificialmente las métricas.
- **Estructuras faltantes:** canal en cero, y verificar que el código de métricas no falla cuando un órgano no existe.
- **Al voltear izquierda–derecha**, intercambiar las máscaras de las parótidas; si no, se le enseña anatomía incorrecta al modelo.
- **Las dosis de OpenKBP vienen de planes generados automáticamente** a partir de planes clínicos, y son de un solo sitio (cabeza y cuello) y una sola técnica (IMRT). Los resultados no se pueden presentar como validación clínica; hay que mencionarlo como limitación.
- **Unidades:** trabajar normalizado, pero reportar siempre en **Gy**.

### 7.2 Incertidumbre
- **σ no está calibrada por defecto.** MC Dropout suele subestimar la incertidumbre; no asumir que "±2σ = 95 %" sin medirlo.
- **La tasa de dropout influye en la incertidumbre:** muy baja → casi no hay variación; muy alta → peor exactitud. Elegirla en validación mirando exactitud y calibración a la vez.
- **En MC Dropout, solo el dropout va activado** en inferencia; la normalización (BatchNorm) debe quedarse en modo evaluación.
- **Número de muestras:** comprobar que $\mu$ y $\sigma$ se estabilizan con el $T$ elegido (graficar σ media vs. $T$).
- **Los vóxeles no son independientes:** las garantías de cobertura (sobre todo la conformal) se interpretan mejor a nivel de **paciente** o de **métrica DVH** que vóxel a vóxel.
- **Un mapa de incertidumbre bonito no demuestra nada.** Siempre acompañarlo de las métricas de la Sección 5.2.
- **Incertidumbre alta no es lo mismo que error alto en cada caso:** es una relación estadística. Reportar correlaciones y AUROC, no ejemplos elegidos a mano.

### 7.3 Cómputo
- **Memoria de GPU:** volúmenes de 128³ en una U-Net 3D llenan rápido la GPU. Usar batch 1–2, precisión mixta, menos canales base y, si hace falta, *gradient checkpointing*.
- **Los ensembles multiplican el costo:** 5 redes = 5 entrenamientos. Planificarlo desde el inicio, y si el tiempo no alcanza, usar M = 3.
- **Colab/Kaggle cortan las sesiones:** guardar checkpoints a menudo y poder reanudar el entrenamiento.
- **Guardar las predicciones** (μ y σ) en disco una vez calculadas; las evaluaciones posteriores no deberían requerir volver a correr la red.

### 7.4 Reproducibilidad y organización
- **Fijar semillas** y registrar versiones de librerías.
- **Control de versiones (Git)** con un repositorio compartido y ramas por fase.
- **Registro de experimentos** (TensorBoard, Weights & Biases o una simple tabla CSV): hiperparámetros, métricas y ruta del checkpoint de cada corrida.
- **Configuración en archivos** (YAML/JSON) en lugar de valores escritos en el código, para poder repetir cualquier experimento.

### 7.5 Informe y presentación
- Presentar siempre **comparaciones contra la línea base**: el valor del proyecto está en la diferencia.
- Reportar **media ± desviación** y pruebas estadísticas, no solo promedios.
- Incluir los **casos donde el método falla**: muestran comprensión del problema.
- Ser explícitos con las **limitaciones**: un dataset, un sitio anatómico, planes de referencia generados automáticamente, sin evaluación clínica.
- Conectar las conclusiones con la utilidad clínica: **¿ayudaría esta incertidumbre a decidir qué planes revisar?**
