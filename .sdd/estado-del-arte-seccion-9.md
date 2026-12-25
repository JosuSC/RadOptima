# Propuesta para el estado del arte (T-003)

> **Borrador para revisión del equipo.** El repositorio solo tiene el PDF, así que quien guarde la fuente debe pasar estos textos. Los números entre corchetes son los de la bibliografía actual.

## Por qué hay que cambiarlo

- La Sección 9 ordena las brechas «de mayor a menor viabilidad» y deja los agentes de decisión en último lugar, pero el proyecto va por ahí.
- El objetivo preliminar promete una U-Net 3D que predice dosis, con OpenKBP o GDP-HMM. Ya no es el plan.
- La Tabla 1 presenta GDP-HMM como recurso público, y su página de Hugging Face avisa desde noviembre de 2026 de que está retirado.

## 1. Frase que introduce las brechas (Sección 9)

**Sustituir** «ordenadas de mayor a menor viabilidad para un proyecto académico de aprendizaje automático» **por:**

> De la revisión se desprenden las siguientes brechas:

## 2. Brecha de generalización (Sección 9)

**Sustituir por:**

> **Generalización entre sitios, técnicas y cohortes.** Es la frontera actual de la predicción de dosis [18]. Su principal recurso público, GDP-HMM [39], está retirado desde noviembre de 2026, lo que hoy limita su viabilidad en un proyecto académico.

## 3. Objetivo del proyecto (Sección 9)

**Sustituir el párrafo «Objetivo preliminar del proyecto» por:**

> **Objetivo del proyecto.** El equipo se propone diseñar y evaluar un agente de aprendizaje automático que decida los parámetros del optimizador de planificación inversa, es decir, los pesos y umbrales de sus objetivos, a partir de la anatomía de cada paciente. Corresponde a la vía (ii) de la Sección 2.2 y a los agentes de decisión de la Sección 5.3.
>
> Los agentes publicados dependen de sistemas de planificación comerciales o de datos privados [24, 29], o de modelos de lenguaje con evaluación todavía limitada [27]. Hoy existe un entorno abierto que permite abordar el problema sin esas dependencias: PortPy publica, para 329 pacientes de pulmón y próstata, la matriz de influencia de dosis, los criterios clínicos y un plan de referencia. Sus plantillas de optimización usan los mismos pesos para todos los pacientes de un protocolo. Nuestra hipótesis es que adaptarlos a cada anatomía mejora esos planes e iguala o supera el plan de referencia.
>
> El método tiene dos pasos. Primero, una búsqueda bayesiana encuentra los pesos que maximizan una puntuación clínica en cada paciente de entrenamiento. Después, un modelo aprende a predecir esos pesos a partir de la anatomía, de modo que un paciente nuevo necesite pocas reoptimizaciones. Como el plan final lo calcula siempre el optimizador, se conservan sus garantías, en la línea de los enfoques híbridos [33, 34], y se evalúa el plan completo y no solo una predicción [20].
>
> El agente se comparará con la plantilla del protocolo sin ajustar, un controlador por reglas, la búsqueda bayesiana de cada paciente y el plan de referencia. Se usarán las métricas de calidad dosimétrica de la Sección 6.2 y pacientes no vistos durante el entrenamiento. Quedan fuera del alcance la selección de ángulos de haz, la secuenciación del MLC y cualquier uso clínico.

## 4. Tabla 1 (Sección 6.1)

- **Añadir una fila:** PortPy, 2026. «200 pacientes de pulmón y 129 de próstata (IMRT): TC, contornos, matrices de influencia calculadas en Eclipse, haces elegidos por un experto, criterios clínicos y planes de referencia automáticos (ECHO). Licencia CC BY-NC 4.0.»
- **Añadir a la fila de GDP-HMM:** «Retirado (aviso de noviembre de 2026).»

## 5. Referencia nueva

> PortPy Project, «PortPy.AI: A Benchmark for AI and Optimization in Cancer Radiotherapy Planning», NeurIPS 2026, Evaluations and Datasets Track (preprint). Datos: <https://huggingface.co/datasets/PortPy-Project/PortPy_Dataset>

Falta completar los autores a partir del artículo.

## Qué conviene revisar

- **«Dependen de sistemas comerciales o de datos privados»:** es nuestra lectura de [24] y [29]. Compruébenlo en los artículos antes de publicarlo.
- **Imitar al planificador:** el modelo imita a una búsqueda automática, no a una persona. El texto evita decir lo contrario.
- **La hipótesis** todavía no está demostrada, y así está redactada.
