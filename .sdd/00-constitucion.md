# Constitución del proyecto

Estos son los principios no negociables. Cualquier excepción necesita un ADR en [09-decisiones.md](09-decisiones.md).

| ID | Principio | Qué implica en la práctica |
|---|---|---|
| P1 | **El equipo decide.** | Toda propuesta, incluidas las de asistentes de IA, llega con opciones, contexto y una recomendación. Nadie elige en silencio por el equipo. |
| P2 | **La spec va antes que el código, y los contratos antes que la implementación.** | Ninguna funcionalidad se programa sin su spec. Ninguna interfaz cambia sin actualizar [03-contratos.md](03-contratos.md). |
| P3 | **Reproducibilidad.** | Todo resultado se puede regenerar a partir de un commit, una configuración y una semilla, que se guardan junto al resultado. |
| P4 | **Honestidad científica.** | Se distinguen las etiquetas reales de las inferidas, y lo verificado de lo no verificado. También se reportan los resultados negativos. |
| P5 | **Los datos no van a git.** | Ningún dato de pacientes, ni sus derivados, se sube al repositorio. Se respeta la licencia de cada dataset; por ejemplo, CC BY-NC permite solo uso académico y prohíbe redistribuir. |
| P6 | **`main` siempre funciona.** | Solo recibe cambios por pull request aprobado; nunca commits directos. |
| P7 | **Evaluación sin fuga de datos.** | Los datos se dividen por paciente y el conjunto de test no se usa hasta la evaluación final. |
| P8 | **Uso exclusivo para investigación.** | RadOptima no es un dispositivo médico. Sus planes no deben usarse para tratar pacientes. |
| P9 | **Calidad profesional.** | Toda tarea, por pequeña que sea, se hace con rigor de ingeniería de software: diseño claro, tests, revisión y documentación. |
