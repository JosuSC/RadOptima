# Metodología

## Parte A: metodología de desarrollo

### Spec-Driven Development

Seguimos el ciclo del [README](README.md#ciclo-sdd): especificar, revisar contratos, planificar, implementar, verificar e integrar. Cada funcionalidad tiene su spec en `specs/`.

### Iteraciones

- Iteraciones cortas, de una a dos semanas, cada una con un objetivo verificable.
- Al empezar una iteración se eligen tareas de [08-tareas.md](08-tareas.md); al terminar se revisa qué se cumplió y se actualiza el backlog.
- Primero va lo que bloquea a otros: contratos, entorno y evaluador.

### Definición de «listo para empezar» (DoR)

Una tarea puede empezar cuando:
- tiene una spec con criterios de aceptación, o es tan pequeña que no la necesita y así se indica;
- sus dependencias están resueltas;
- tiene responsable.

### Definición de «hecho» (DoD)

Una tarea está hecha cuando:
- cumple los criterios de aceptación de su spec;
- tiene tests y pasan, incluidos los de los contratos afectados;
- el lint no da errores;
- la documentación de `.sdd/` está actualizada;
- está integrada en `main` mediante un pull request aprobado.

## Parte B: metodología experimental

### Preguntas de investigación

- **PI-1 (imitar):** ¿puede un modelo predecir, a partir de la anatomía, unos parámetros θ cuyo plan se acerque al que encuentra la búsqueda bayesiana?
- **PI-2 (superar):** ¿puede un agente ajustar θ para cumplir más criterios clínicos que la referencia y las líneas base, o los mismos con menos reoptimizaciones?
- **PI-3 (generalizar):** ¿se mantiene el rendimiento en pacientes no vistos y, si da tiempo, en otro sitio anatómico o dataset?

### Líneas base

| ID | Línea base | Qué representa |
|---|---|---|
| B0 | Plantilla del protocolo, sin ajustar | El punto de partida |
| B1 | Controlador por reglas (heurísticas de dosimetrista) | La automatización clásica |
| B2 | Búsqueda bayesiana para cada paciente | El techo práctico sin aprender entre pacientes, y la fuente de etiquetas del modelo ([ADR-009](09-decisiones.md#adr-009)) |
| B3 | Plan de referencia del dataset (ECHO, solución de TROTS…) | La referencia de calidad |

### Métricas

Alineadas con la Sección 6.2 del estado del arte:

| Nivel | Métricas |
|---|---|
| Principal | Puntuación `S` y su diferencia con la plantilla, `ΔS` ([SPEC-003](specs/003-puntuacion.md)) |
| Calidad dosimétrica | % de criterios clínicos cumplidos; D95 y D98 del PTV; Dmedia y Dmáx de los órganos de riesgo; índices de conformidad y homogeneidad |
| Fidelidad a la referencia (PI-1) | Error en los puntos del DVH respecto a la referencia |
| Eficiencia | Reoptimizaciones y tiempo hasta un plan aceptable |
| Entregabilidad (aproximación) | Complejidad y suavidad de la fluencia |

### Protocolo

1. **La prueba de factibilidad va primero** (T-004): medir el tiempo por optimización antes de fijar cuántos pacientes y cuántas evaluaciones por paciente admite la búsqueda.
2. **División por paciente:** 70/15/15 para entrenamiento, validación y test, estratificada por protocolo cuando aplique. Nunca por plan ni por vóxel.
3. **El test no se toca** hasta la evaluación final; los modelos se seleccionan con validación. La búsqueda que genera etiquetas solo usa pacientes de entrenamiento.
4. **Semillas:** al menos tres por configuración; se reportan la media y la desviación.
5. **Estadística:** prueba de Wilcoxon de rangos con signo, pareada por paciente; corrección de Holm si hay comparaciones múltiples; tamaño del efecto.
6. **Ablaciones:** medir qué aporta cada componente (rasgos de entrada, número de evaluaciones de la búsqueda, refinamiento posterior).
7. **Trazabilidad:** todo experimento se lanza desde una configuración versionada y produce un `RunRecord` (C8).
