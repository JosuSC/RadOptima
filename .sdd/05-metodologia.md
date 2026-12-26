# Metodología

## Parte A: metodología de desarrollo

### Spec-Driven Development

Seguimos el ciclo del [README](README.md#ciclo-sdd): especificar, revisar contratos, planificar, implementar, verificar e integrar. Cada funcionalidad tiene su spec en `specs/`; la [guía](../guia_incertidumbre.md) sirve de punto de partida para escribirlas.

### Iteraciones

- Iteraciones cortas, de una semana como mucho, cada una con un objetivo verificable.
- Al empezar una iteración se eligen tareas de la [lista de tareas](../docs/Tareas.md); al terminar se revisa qué se cumplió y se actualiza.
- Primero va lo que bloquea a otros: los datos, la línea base y el código de las métricas.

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

Corresponden a las tres propiedades de una incertidumbre útil ([especificación](01-especificacion.md#2-hipótesis-de-trabajo)) y a la comparación entre métodos:

- **PI-1 (relación con el error):** ¿la incertidumbre es mayor donde el error es mayor, por vóxel y por paciente?
- **PI-2 (calibración):** ¿los intervalos cubren la fracción prometida? Si no, ¿la recalibración en validación lo corrige en test?
- **PI-3 (utilidad para actuar):** ¿una puntuación de incertidumbre por paciente detecta los casos con error alto? ¿Crece la incertidumbre cuando la entrada se aleja de lo visto en el entrenamiento?
- **PI-4 (comparación):** ¿qué método da la mejor relación entre exactitud, calidad de la incertidumbre y costo?

### Métodos comparados

| ID | Método | Qué representa |
|---|---|---|
| B0 | U-Net 3D determinista | La línea base de exactitud, sin incertidumbre |
| M1 | MC Dropout (T = 20 a 30) | La incertidumbre más barata: un solo entrenamiento |
| M2 | Deep ensemble (M = 3 a 5) | Suele dar mejor incertidumbre y mejor exactitud, a cambio de M entrenamientos |
| M3 | TTA (K transformaciones) | Incertidumbre sin reentrenar |
| M4 | Bagging o combinaciones (por ejemplo, ensemble con MC Dropout) | Solo si da tiempo |
| — | Cada método, recalibrado en validación (C5) | El efecto de la recalibración |

B0 y M1 a M3 son obligatorios ([ADR-010](09-decisiones.md#adr-010)). Las referencias para la incertidumbre son el azar (AUROC de 0,5) y el orden ideal por el error real (curva de rechazo ideal).

### Métricas

Alineadas con la Sección 6.2 del estado del arte y con la Fase 4 de la guía. Las definiciones están en [C6](03-contratos.md#c6-métricas).

| Nivel | Métricas |
|---|---|
| Exactitud | *Dose score* y *DVH score* oficiales, y error por estructura |
| Relación con el error | Spearman entre error e incertidumbre, por vóxel y por paciente; curvas de rechazo y área entre la curva del método y la ideal |
| Calibración | Cobertura real frente a la nominal (50, 80, 90 y 95 %) en todo el cuerpo, en los PTV y en los OAR, y anchura de los intervalos, antes y después de recalibrar |
| Utilidad para actuar | AUROC de detección de pacientes con error alto; respuesta de `σ` a perturbaciones crecientes |
| Costo | Tiempo de entrenamiento, tiempo de inferencia por paciente y memoria de GPU |

### Protocolo

1. **La línea base va primero.** Ningún método de incertidumbre empieza hasta que B0 tenga un *dose score* razonable en validación.
2. **División oficial de OpenKBP:** 200/40/100. Nunca por vóxel ni por corte.
3. **El test no se toca** hasta la ejecución final. Todo ajuste se hace en validación: hiperparámetros, tasa de dropout, número de muestras, factor de recalibración, cuantil conformal, puntuación por paciente y umbrales ([P7](00-constitucion.md)).
4. **Selección del modelo:** el checkpoint con mejor *dose score* en validación.
5. **Número de muestras:** se comprueba que `μ` y `σ` se estabilizan con el `T` elegido (gráfica de `σ` media frente a `T`).
6. **Semillas:** cada configuración se fija con su semilla. Los miembros de un ensemble dan, además, la variabilidad entre semillas de la línea base.
7. **Estadística:**
   - Exactitud entre métodos: prueba de Wilcoxon de rangos con signo, pareada por paciente, con corrección de Holm si hay comparaciones múltiples, y tamaño del efecto.
   - Spearman, AUROC y cobertura: intervalos de confianza por *bootstrap* sobre pacientes.
   - Se reporta media ± desviación, no solo promedios.
8. **Pruebas fuera de distribución:** perturbaciones de intensidad creciente sobre los pacientes de test (ruido en la TC, borrar un órgano, desplazar o deformar un PTV) y pacientes con estructuras faltantes.
9. **Congelar antes del test:** la configuración y los checkpoints finales se fijan en un commit antes de la ejecución final, que se hace una sola vez.
10. **Trazabilidad:** todo experimento se lanza desde una configuración versionada y produce un `RunRecord` (C7).
11. **Honestidad:** se muestran los casos donde el método falla y se declaran las limitaciones: un dataset, un sitio, planes de referencia automáticos y ninguna evaluación clínica ([P4](00-constitucion.md)).
