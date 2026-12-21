## Resumen

<!-- Qué cambia y por qué, en dos o tres líneas. -->

## Tarea y spec

- Tarea: T-xxx
- Spec: `.sdd/specs/NNN-….md` (o «no aplica»)

## Tipo de cambio

- [ ] `feat`: funcionalidad nueva
- [ ] `fix`: corrección de un error
- [ ] `docs`: documentación o `.sdd/`
- [ ] `refactor`: sin cambio de comportamiento
- [ ] `test` / `ci` / `chore`

## Checklist

- [ ] La rama está actualizada con `main` (`git merge origin/main`).
- [ ] La spec y los contratos (`.sdd/03-contratos.md`) están actualizados, si el cambio los toca.
- [ ] Los tests pasan y el lint está limpio.
- [ ] No se suben datos, resultados pesados ni credenciales.
- [ ] Los resultados son reproducibles: la configuración y la semilla quedan registradas.
- [ ] `.sdd/08-tareas.md` refleja el nuevo estado de la tarea.

## Cómo probarlo

<!-- Comandos o pasos para verificar el cambio. -->

## Notas para la revisión

<!-- Decisiones, dudas o puntos que conviene mirar con cuidado. -->

> Solo Josué aprueba y fusiona los PR a `main`, con merge commit. Ver `.sdd/07-flujo-git.md`.
