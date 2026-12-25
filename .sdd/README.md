# `.sdd/`: especificación del proyecto RadOptima

Esta carpeta es la **fuente de verdad** de qué construimos en RadOptima y cómo lo hacemos. Seguimos *Spec-Driven Development* (SDD): primero se especifica y se acuerda, después se programa.

> **Proyecto:** *Optimización de la Planificación de Radioterapia*, Equipo 8, Machine Learning (MATCOM).
> **Estado:** decisiones principales tomadas y dataset elegido (PortPy). Empieza la construcción (ver las [tareas](08-tareas.md)).

## Orden de lectura

| # | Documento | Para qué sirve |
|---|---|---|
| 0 | [Constitución](00-constitucion.md) | Principios no negociables del proyecto |
| 1 | [Especificación](01-especificacion.md) | Problema, hipótesis, objetivos, alcance, requisitos y riesgos |
| 2 | [Arquitectura](02-arquitectura.md) | Estilo, vistas C4, pipeline de datos, stack y estructura del repositorio |
| 3 | [Contratos](03-contratos.md) | Interfaces entre módulos, independientes del dataset |
| 4 | [Datos](04-datos.md) | Catálogo de datasets, licencias y reglas de manejo |
| 5 | [Metodología](05-metodologia.md) | Cómo desarrollamos y cómo experimentamos |
| 6 | [Buenas prácticas](06-buenas-practicas.md) | Código, tests, reproducibilidad, commits y revisión |
| 7 | [Flujo de git](07-flujo-git.md) | Ramas, pull requests y sincronización |
| 8 | [Tareas](08-tareas.md) | Backlog del proyecto |
| 9 | [Decisiones](09-decisiones.md) | Registro de decisiones (ADR) y decisiones pendientes |
| — | [Sección 9 del estado del arte](estado-del-arte-seccion-9.md) | Borrador del nuevo objetivo, pendiente de revisión (T-003) |
| — | [Glosario](glosario.md) | Términos clínicos y de aprendizaje automático |
| — | [Plantilla de spec](specs/_plantilla.md) | Punto de partida de cada funcionalidad nueva |

## Ciclo SDD

Toda funcionalidad pasa por este ciclo:

1. **Especificar.** Copiar [`specs/_plantilla.md`](specs/_plantilla.md) a `specs/NNN-nombre-corto.md` y describir el qué y el porqué, con criterios de aceptación verificables.
2. **Revisar los contratos.** Si la funcionalidad toca una interfaz, se actualiza primero [03-contratos.md](03-contratos.md).
3. **Planificar.** Completar el plan técnico y las tareas en la spec, y registrar las tareas en [08-tareas.md](08-tareas.md).
4. **Implementar** en la rama propia (ver [07-flujo-git.md](07-flujo-git.md)).
5. **Verificar** contra los criterios de aceptación con tests, métricas y revisión.
6. **Integrar** mediante un pull request a `main`.

**Regla de oro:** la spec y el código nunca se contradicen. Si al implementar se descubre que la spec estaba mal, se corrige en el mismo pull request.

## Cómo mantener esta carpeta

- Los cambios en `.sdd/` siguen el mismo flujo que el código: rama propia y pull request.
- Las decisiones importantes se registran como ADR en [09-decisiones.md](09-decisiones.md). Un ADR no se borra: se reemplaza por uno nuevo.
- Las specs se numeran en orden de creación: `specs/001-adaptador-datos.md`, `specs/002-…`.
