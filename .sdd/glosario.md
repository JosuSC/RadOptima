# Glosario

## Términos clínicos y físicos

| Término | Definición |
|---|---|
| **GTV / CTV / PTV** | Volumen tumoral macroscópico; volumen blanco clínico, que incluye la enfermedad microscópica; y volumen blanco de planificación, que es el CTV más un margen por incertidumbres. En OpenKBP hay tres PTV: PTV70, PTV63 y PTV56, según su prescripción en Gy |
| **OAR** | Órgano de riesgo: tejido sano cuya dosis debe limitarse. En OpenKBP: tronco encefálico, médula espinal, parótidas, laringe, esófago y mandíbula |
| **Prescripción** | Dosis total indicada para un volumen blanco |
| **DVH** | Histograma dosis-volumen: la fracción del volumen de una estructura que recibe al menos cada nivel de dosis |
| **Dx% (por ejemplo, D95)** | Dosis mínima que recibe el x % más irradiado del volumen |
| **D0.1cc** | Dosis mínima que recibe el 0,1 cm³ más irradiado: una dosis máxima robusta |
| **VyGy (por ejemplo, V20)** | Fracción del volumen que recibe al menos y Gy |
| **Dmedia / Dmáx** | Dosis media y dosis máxima de una estructura |
| **IMRT / VMAT** | Radioterapia de intensidad modulada y terapia volumétrica modulada en arco |
| **Planificación inversa** | Se especifican objetivos de dosis y un optimizador calcula las intensidades de los haces |
| **KBP** | Planificación basada en conocimiento: usa planes previos para predecir qué dosis es alcanzable |
| **Predicción de dosis 3D** | Estimar, vóxel a vóxel, la dosis que tendría un buen plan para la anatomía del paciente |
| **Región válida** (`possible_dose_mask`) | Vóxeles donde la dosis es válida en OpenKBP, dentro del cuerpo; toda métrica se calcula en ella |
| **TPS** | Sistema de planificación de tratamientos |
| **Análisis gamma** | Compara dos distribuciones de dosis con tolerancias de dosis y de distancia (por ejemplo, 3 %/2 mm) |

## Predicción de dosis y aprendizaje profundo

| Término | Definición |
|---|---|
| **U-Net 3D** | Red convolucional con un codificador que reduce la resolución, un decodificador que la recupera y conexiones directas entre niveles del mismo tamaño |
| **Dropout** | Apagar neuronas al azar durante el entrenamiento para regularizar la red |
| **Batch / Instance Norm** | Capas de normalización. En MC Dropout deben quedarse en modo evaluación |
| **Dose score** | Error absoluto medio vóxel a vóxel entre la dosis predicha y la real, en Gy, dentro de la región válida (OpenKBP) |
| **DVH score** | Error absoluto medio en las métricas DVH clínicas: dosis media y D0.1cc de los OAR, y D99, D95 y D1 de los PTV (OpenKBP) |
| **Precisión mixta** | Entrenar con números de 16 bits donde se puede, para ahorrar memoria y tiempo de GPU |
| **Gradient checkpointing** | Recalcular activaciones durante la retropropagación en lugar de guardarlas, para ahorrar memoria |
| **Checkpoint** | Copia de los pesos y del estado del entrenamiento que permite reanudarlo o reutilizar el modelo |
| **Fuga de datos** | Información del test que contamina el entrenamiento o los ajustes y hace sobrestimar el rendimiento |

## Incertidumbre

| Término | Definición |
|---|---|
| **Incertidumbre epistémica** | La del modelo: no sabe porque vio pocos casos parecidos. Se reduce con más datos |
| **Incertidumbre aleatoria** | La de los datos: ruido o ambigüedad propia, como dos planificadores que harían planes distintos para la misma anatomía. No se reduce con más datos |
| **`μ` / `σ`** | Media y desviación típica de varias predicciones del mismo vóxel: la predicción final y su incertidumbre |
| **MC Dropout** | Dejar el dropout activo al predecir y repetir la predicción T veces; la variación entre pasadas mide la incertidumbre |
| **Deep ensemble** | Varias redes idénticas entrenadas con semillas distintas; la variación entre ellas mide la incertidumbre |
| **Bagging** | Ensemble en el que cada red se entrena con una muestra con reemplazo del conjunto de entrenamiento |
| **TTA** | *Test-Time Augmentation*: predecir sobre versiones transformadas de la entrada y deshacer la transformación en la salida |
| **Calibración** | Una incertidumbre está calibrada si sus intervalos contienen el valor real con la frecuencia prometida |
| **Cobertura** | Fracción de casos en que el valor real cae dentro del intervalo |
| **Anchura del intervalo** | Cuántos Gy abarca un intervalo. Entre dos métodos con la misma cobertura es mejor el más estrecho |
| **Cobertura de referencia** | La que tendría un método perfecto con N predicciones: con pocas queda por debajo de la nominal |
| **Escalado de `σ`** | Recalibrar multiplicando `σ` por un factor ajustado en validación |
| **Predicción conformal** | Recalibrar con el cuantil de los residuos normalizados en validación; da cobertura garantizada si los casos son intercambiables |
| **Intercambiabilidad** | Supuesto de que el orden de los casos no importa, como si fueran del mismo origen; los pacientes lo cumplen mejor que los vóxeles |
| **Curva de rechazo** (*sparsification*) | Error de los casos restantes al descartar progresivamente los más inciertos; se compara con la curva ideal, que descarta por el error real |
| **AUSE** | Área entre la curva de rechazo del método y la ideal: más pequeña es mejor |
| **AUROC** | Área bajo la curva ROC: 0,5 es el azar y 1 es una separación perfecta |
| **Fuera de distribución (OOD)** | Entradas distintas de las vistas en el entrenamiento, como anatomías raras o perturbadas |

## Estadística

| Término | Definición |
|---|---|
| **Correlación de Spearman** | Correlación entre los rangos de dos variables: mide si una crece cuando crece la otra |
| **Prueba de Wilcoxon** | Prueba no paramétrica para comparar dos métodos con datos pareados, aquí por paciente |
| **Corrección de Holm** | Ajusta los p-valores cuando se hacen varias comparaciones a la vez |
| **Bootstrap** | Remuestrear con reemplazo para estimar la variabilidad de una métrica e intervalos de confianza |

## Arquitectura y herramientas

| Término | Definición |
|---|---|
| **Raíz de composición** | El único lugar (`entrypoints`) donde se conectan los módulos y se lee la configuración |
| **Modelo C4** | Forma de describir una arquitectura por niveles: contexto, contenedores, componentes y código |
| **ADR** | *Architecture Decision Record*: registro breve de una decisión, sus alternativas y sus consecuencias |
| **Función de aptitud** | Comprobación automática de que el sistema sigue cumpliendo una propiedad de la arquitectura |
| **Hydra** | Librería para componer configuraciones YAML y lanzar barridos de experimentos |
| **MLflow** | Plataforma para registrar ejecuciones de experimentos: parámetros, métricas y artefactos |
| **import-linter** | Herramienta que comprueba en la CI que los módulos solo importan lo que permite la arquitectura |
| **uv** | Gestor de entornos y dependencias de Python que fija versiones exactas en `uv.lock` |
