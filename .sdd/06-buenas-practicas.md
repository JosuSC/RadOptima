# Buenas prácticas

Somos científicos de la computación: hagamos lo que hagamos, lo hacemos con rigor profesional ([P9](00-constitucion.md)).

## Idioma

- Documentación, issues, pull requests y mensajes de commit: **español**.
- Identificadores de código (módulos, clases, funciones, variables): **inglés**.
- Docstrings y comentarios: en español, salvo términos técnicos que lo exijan, y de forma consistente dentro de cada módulo.

## Código

- Estilo **PEP 8**, verificado con **ruff** (lint y formato).
- **Type hints** en toda función pública, y docstrings en toda función, clase y módulo públicos.
- **Principios de diseño:**
  - responsabilidad única;
  - bajo acoplamiento a través de los [contratos](03-contratos.md);
  - composición antes que herencia;
  - funciones puras cuando sea posible.
- Respetar la [regla de dependencias entre capas](02-arquitectura.md#regla-de-dependencias); `import-linter` la verifica en la CI.
- Ningún valor mágico en el código: todo parámetro experimental va en la configuración.
- **No optimizar sin medir:** primero se perfila y después se optimiza lo que de verdad cuesta.
- Errores explícitos: excepciones con un mensaje claro y nunca silenciadas.

## Tests

Se usa **pytest**, en tres niveles:
- **Unitarios:** lógica aislada.
- **De contrato:** cada implementación cumple su contrato (C1–C8).
- **De integración:** el ciclo completo con un caso sintético pequeño.

Además:
- Los tests deben tardar segundos y no depender de datos reales: se usan casos sintéticos o *fixtures* diminutos.
- Toda corrección de un error incluye un test que lo reproduce.

## Configuración y reproducibilidad

- Las configuraciones de los experimentos van en **YAML**, dentro de `configs/`.
- Semillas explícitas en todo lo aleatorio (Python, NumPy y PyTorch).
- Versiones de las dependencias **fijadas** con un archivo de bloqueo.
- Cada resultado guarda el commit, la configuración y la semilla ([C8](03-contratos.md#c8-runrecord)).

## Notebooks

- Solo para exploración y figuras; **la lógica vive en `src/`**.
- Las salidas se limpian antes de hacer commit.
- El nombre lleva fecha, autor y tema: `AAAA-MM-DD_autor_tema.ipynb`.

## Datos y secretos

- Nunca se suben datos, resultados pesados, credenciales ni tokens (ver [04-datos.md](04-datos.md)).
- Las claves de API, si se usan, van en variables de entorno o en un `.env` que git ignora.

## Commits

- Pequeños y atómicos: un cambio lógico por commit.
- Formato **Conventional Commits** en español, citando la tarea:

  ```text
  feat(env): añade la recompensa por criterios clínicos (T-009)
  fix(evaluation): corrige el cálculo de D95 en estructuras pequeñas (T-008)
  docs(sdd): actualiza el contrato C3 a v0.2 (T-007)
  ```

- Tipos permitidos: `feat`, `fix`, `docs`, `refactor`, `test`, `perf`, `chore` y `ci`.

## Revisión de código

Quien revisa comprueba que:
- [ ] el cambio cumple la spec y sus criterios de aceptación;
- [ ] respeta los contratos, o los actualiza junto con su versión;
- [ ] tiene tests, los tests pasan y el lint está limpio;
- [ ] es legible: nombres claros, funciones cortas y nada de código muerto;
- [ ] no incluye datos, secretos ni archivos grandes;
- [ ] la documentación de `.sdd/` está al día.

## Automatización (llega con T-006)

- **pre-commit:** ruff, limpieza de notebooks y bloqueo de archivos grandes y de rutas de datos.
- **CI con GitHub Actions** en cada pull request:
  - lint con ruff;
  - `import-linter`, que verifica la regla de dependencias de la arquitectura;
  - tests unitarios, de contrato y de equivalencia entre solvers ([ADR-006](09-decisiones.md#adr-006)).
- Un PR con la CI en rojo no se integra.

## Uso de asistentes de IA

- Claude trabaja únicamente en la rama `josue-feature`, junto con Josué.
- Todo lo que genera la IA pasa por un pull request revisado por una persona.
- Los commits asistidos llevan el trailer `Co-Authored-By`.
- La IA propone con opciones y una recomendación; el equipo decide ([P1](00-constitucion.md)).
