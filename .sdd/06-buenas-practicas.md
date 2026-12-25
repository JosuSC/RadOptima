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
- **De contrato:** cada implementación cumple su contrato (C1–C7).
- **De integración:** el flujo completo, de los datos a las métricas, con un paciente sintético pequeño.

Además:
- Los tests deben tardar segundos y no depender de datos reales: se usan volúmenes sintéticos diminutos (por ejemplo, 16³) y redes de pocos canales, en CPU.
- Toda corrección de un error incluye un test que lo reproduce.

## Configuración y reproducibilidad

- Las configuraciones de los experimentos van en **YAML**, dentro de `configs/`.
- Semillas explícitas en todo lo aleatorio (Python, NumPy y PyTorch), incluidas las máscaras de MC Dropout y los remuestreos del bagging.
- Versiones de las dependencias **fijadas** con un archivo de bloqueo.
- Cada resultado guarda el commit, la configuración y la semilla ([C7](03-contratos.md#c7-runrecord-y-runtracker)).
- Los entrenamientos guardan checkpoints a menudo y se pueden reanudar; las predicciones se guardan en disco para no volver a ejecutar la red.

## Notebooks

- Solo para exploración y figuras; **la lógica vive en `src/`**. El cuaderno de la nube solo clona, instala, descarga los datos y llama a la CLI.
- Las salidas se limpian antes de hacer commit.
- El nombre lleva fecha, autor y tema: `AAAA-MM-DD_autor_tema.ipynb`.

## Datos y secretos

- Nunca se suben datos, checkpoints, predicciones, resultados pesados, credenciales ni tokens (ver [04-datos.md](04-datos.md)).
- Las claves de API, si se usan, van en variables de entorno o en un `.env` que git ignora.

## Commits

- Pequeños y atómicos: un cambio lógico por commit.
- Formato **Conventional Commits** en español, citando la tarea:

  ```text
  feat(data): construye el tensor de entrada de OpenKBP (T-010)
  fix(uncertainty): deja la normalización en modo evaluación en MC Dropout (T-018)
  docs(sdd): actualiza el contrato C3 a v0.2 (T-007)
  ```

- Tipos permitidos: `feat`, `fix`, `docs`, `refactor`, `test`, `perf`, `chore` y `ci`.

## Revisión de código

Quien revisa comprueba que:
- [ ] el cambio cumple la spec y sus criterios de aceptación;
- [ ] respeta los contratos, o los actualiza junto con su versión;
- [ ] tiene tests, los tests pasan y el lint está limpio;
- [ ] es legible: nombres claros, funciones cortas y nada de código muerto;
- [ ] no incluye datos, checkpoints, secretos ni archivos grandes;
- [ ] no usa el conjunto de test para ajustar nada;
- [ ] la documentación de `.sdd/` está al día.

## Automatización

- **pre-commit:** ruff, limpieza de notebooks y bloqueo de archivos grandes y de rutas de datos.
- **CI con GitHub Actions** en cada pull request:
  - lint con ruff;
  - `import-linter`, que verifica la regla de dependencias de la arquitectura;
  - tests unitarios, de contrato y de integración.
- Un PR con la CI en rojo no se integra.

## Uso de asistentes de IA

- Claude trabaja únicamente en la rama `josue-feature`, junto con Josué.
- Todo lo que genera la IA pasa por un pull request revisado por una persona.
- Los commits asistidos llevan el trailer `Co-Authored-By`.
- La IA propone con opciones y una recomendación; el equipo decide ([P1](00-constitucion.md)).
