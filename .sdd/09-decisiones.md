# Registro de decisiones

Cada decisión importante se registra como un ADR (*Architecture Decision Record*). Los ADR no se editan ni se borran: si una decisión cambia, se crea un ADR nuevo que **reemplaza** al anterior.

**Formato:** contexto, decisión, alternativas consideradas, consecuencias, fecha y estado (`propuesta`, `aceptada` o `reemplazada por ADR-xxx`).

## Decisiones aceptadas

### ADR-001

**Adoptar Spec-Driven Development con la carpeta `.sdd/`**

- **Contexto:** un equipo de cuatro personas y un asistente de IA trabajan en paralelo. Sin acuerdos escritos, el diseño se dispersa.
- **Decisión:** `.sdd/` es la fuente de verdad: especificación, contratos, metodología, prácticas, tareas y decisiones. Toda funcionalidad empieza con una spec.
- **Alternativas:** documentación informal en el README; wiki de GitHub.
- **Consecuencias:** más trabajo de redacción al principio, a cambio de menos retrabajo y menos discusiones repetidas. La documentación viaja con el código.
- **Fecha:** 2026-12-20. **Estado:** aceptada.

### ADR-002

**Flujo de ramas: una rama por miembro, PR a `main` y solo Josué fusiona**

- **Contexto:** varias personas trabajan a la vez y `main` debe funcionar siempre.
- **Decisión:**
  - Cada miembro trabaja en su propia rama: Josué y Claude en `josue-feature`, y cada compañero en la que él mismo cree y nombre.
  - Todo entra a `main` por pull request; solo Josué aprueba y fusiona, con *merge commit*.
  - La regla se cumple por acuerdo y con la plantilla de PR, sin protección de rama en GitHub.
- **Alternativas:** commits directos a `main`; revisión por cualquier compañero; protección de rama en GitHub.
- **Consecuencias:** historial limpio y trazable. Josué es el punto de control, y por eso un posible cuello de botella si se ausenta.
- **Fecha:** 2026-12-20. **Estado:** aceptada. El detalle está en [07-flujo-git.md](07-flujo-git.md).

### ADR-003

**Hipótesis 2: vía (ii), un agente que decide los parámetros del optimizador**

- **Contexto:** el estado del arte identifica tres vías: (i) predecir la dosis, (ii) decidir los parámetros del optimizador y (iii) sustituir el optimizador.
- **Decisión:** el proyecto sigue la vía (ii): pesos, objetivos y ángulos, imitando o superando al planificador.
- **Alternativas:** la vía (i) tiene más datos públicos, pero está muy explorada; la vía (iii) depende más de simuladores físicos.
- **Consecuencias:**
  - Se necesita un entorno con matriz de influencia, no solo planes finales ([04-datos.md](04-datos.md)).
  - Hay que reescribir el «Objetivo preliminar» de la Sección 9 del estado del arte (T-003).
- **Fecha:** 2026-12-20. **Estado:** aceptada.

### ADR-004

**Documentación en español, código en inglés**

- **Contexto:** el equipo trabaja en español, y las librerías del ecosistema usan inglés.
- **Decisión:** `.sdd/`, issues, PR y commits en español; identificadores de código en inglés.
- **Alternativas:** todo en español; todo en inglés.
- **Consecuencias:** el código es coherente con las librerías y la documentación resulta cómoda para el equipo.
- **Fecha:** 2026-12-20. **Estado:** aceptada.

## Decisiones pendientes

Vienen del análisis del 2026-12-20. Cada una se convierte en un ADR cuando se decide (T-002).

### D1

**Paradigma de aprendizaje**

| Opción | A favor | En contra |
|---|---|---|
| Imitar (supervisado) | Barato y estable | No hay pesos humanos públicos: las etiquetas salen de TROTS o de la optimización inversa, y los pesos no son identificables |
| Superar (refuerzo o búsqueda) | No necesita etiquetas; replica a Shen 2020 | Cada paso es una reoptimización, así que miles de episodios resultan caros |
| Híbrido | Cubre «imitar o superar», y la imitación acelera el refuerzo | Más trabajo |
| Agente con LLM | No hay que reentrenar | Depende de una API comercial. En la tarea de OpenGray, un modelo local de 8B acertó entre el 32 y el 44 % frente al 92 % del modelo comercial |

**Recomendación:** el híbrido. Refuerzo solo si T-004 muestra que el bucle es rápido; si no, búsqueda bayesiana.

### D2

**Entorno principal (dataset)**

| Opción | A favor | En contra |
|---|---|---|
| PortPy | Cubre pesos y ángulos, con una decisión humana real y un plan de referencia clínico; 329 pacientes | Descarga pesada; optimización lenta si no se submuestrea |
| OpenKBP-Opt + OpenGray | Menos ingeniería; comparable con un benchmark de 2026 | Sin ángulos; solo cabeza y cuello; referencias sintéticas |
| TROTS | Pesos y prioridades explícitos; CC BY 4.0 | ≈ 105 pacientes repartidos en 6 protocolos; MATLAB/HDF5; sin ángulos |

**Recomendación:** PortPy como dataset principal y TROTS como segundo dominio, con OpenKBP-Opt + OpenGray como plan B. Ver [04-datos.md](04-datos.md).

### D3

**Alcance de las acciones**

**Recomendación:** la fase 1 con pesos y umbrales y la fase 2 con ángulos. Los ángulos multiplican la descarga (72 haces en PortPy) y el espacio de acciones.

### D4

**Sitio anatómico**

Opciones en PortPy:
- **Próstata:** menos órganos de riesgo y comparable con Shen 2020. Proviene de la colección «Prostate-Anatomical-Edge-Cases», así que hay que revisar si son anatomías atípicas.
- **Pulmón:** 200 pacientes y más variabilidad.

**Recomendación:** decidir después de T-004.

### D5

**Recursos y plazo**

Datos necesarios: GPU disponible, disco libre, ancho de banda y fecha de entrega. De ellos dependen cuántos pacientes se descargan y si el refuerzo es viable.

### D6

**Stack y gestor de entornos**

La propuesta está en [02-arquitectura.md](02-arquitectura.md#stack-propuesto). Falta decidir el gestor de entornos (uv, conda o venv + pip) y la librería de búsqueda bayesiana.
