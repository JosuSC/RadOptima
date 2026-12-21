# Glosario

## Términos clínicos y físicos

| Término | Definición |
|---|---|
| **GTV / CTV / PTV** | Volumen tumoral macroscópico; volumen blanco clínico, que incluye la enfermedad microscópica; y volumen blanco de planificación, que es el CTV más un margen por incertidumbres |
| **OAR** | Órgano de riesgo: tejido sano cuya dosis debe limitarse |
| **Prescripción** | Dosis total y número de fracciones indicados para el PTV |
| **DVH** | Histograma dosis-volumen: la fracción del volumen de una estructura que recibe al menos cada nivel de dosis |
| **Dx% (por ejemplo, D95)** | Dosis mínima que recibe el x % más irradiado del volumen |
| **VyGy (por ejemplo, V20)** | Fracción del volumen que recibe al menos y Gy |
| **Dmedia / Dmáx** | Dosis media y dosis máxima de una estructura |
| **IMRT / VMAT / IMPT** | Radioterapia de intensidad modulada, terapia volumétrica modulada en arco y terapia de protones de intensidad modulada |
| **MLC** | Colimador multiláminas: da forma al haz |
| **MU** | Unidades de monitor: la cantidad de radiación que entrega la máquina |
| **Fluencia** | Intensidad del haz en cada punto de su sección |
| **Beamlet** | Cada elemento en que se discretiza un haz; su intensidad es una variable de decisión |
| **Matriz de influencia (`A`, dij)** | Dosis que deposita cada beamlet en cada vóxel; la dosis es `d = A·x` |
| **TPS** | Sistema de planificación de tratamientos |
| **Planificación inversa** | Se especifican objetivos de dosis y un optimizador calcula las intensidades |
| **KBP** | Planificación basada en conocimiento: usa planes previos para predecir qué dosis es alcanzable |
| **MCO** | Optimización multicriterio: genera un frente de Pareto de planes |
| **Wish-list** | Lista priorizada de objetivos de un protocolo de planificación automática (Erasmus-iCycle) |
| **ECHO** | Planificador automático jerárquico que MSK usa en la clínica; genera los planes de referencia de PortPy |
| **Análisis gamma** | Compara dos distribuciones de dosis con tolerancias de dosis y de distancia (por ejemplo, 3 %/2 mm) |
| **TG-263** | Informe de la AAPM que estandariza los nombres de las estructuras |

## Términos de aprendizaje automático y optimización

| Término | Definición |
|---|---|
| **Aprendizaje por imitación** | Aprender una política a partir de ejemplos de un experto; aquí, parámetros de referencia |
| **Aprendizaje por refuerzo (RL)** | Aprender una política por ensayo y error, maximizando una recompensa |
| **MDP** | Proceso de decisión de Markov: estados, acciones, transiciones y recompensas |
| **PPO / DQN** | Algoritmos de refuerzo: optimización de política proximal y red Q profunda |
| **Búsqueda bayesiana** | Optimiza funciones costosas con un modelo sustituto y una función de adquisición |
| **Optimización inversa** | Inferir los parámetros (por ejemplo, los pesos) bajo los cuales una solución dada es óptima |
| **Problema de dos niveles** | Problema de optimización cuyas restricciones incluyen la solución de otro problema de optimización |
| **No identificabilidad** | Parámetros distintos producen el mismo resultado, así que no se pueden recuperar de forma única |
| **Fuga de datos** | Información del test que contamina el entrenamiento y hace sobrestimar el rendimiento |
| **Warm start** | Arrancar el optimizador desde una solución previa para que converja antes |
