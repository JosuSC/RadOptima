# Tareas

Todo lo que hay que hacer hasta la entrega, **en orden**. El número de cada tarea es también su posición: ninguna depende de otra con un número mayor.

- **Meta interna:** 17 de enero de 2027. **Entrega de referencia:** 25 de enero ([ADR-011](../.sdd/09-decisiones.md#adr-011)). Las fechas de cada fase son orientativas.
- **Lo más urgente:** la ejecución final sobre el test (T-029), porque los resultados del informe (T-030) dependen de ella.

## Cómo usar esta lista

1. **Antes de tu primera tarea:** cuando T-004 esté en `main`, actualiza tu rama, instala uv y comprueba que pasan los tests ([README](../README.md#puesta-en-marcha)).
2. **Mira la columna «Espera a».** Puedes empezar una tarea cuando todas las que aparecen ahí estén en estado `hecha`, es decir, fusionadas en `main`. Solo se listan las dependencias directas.
3. **Pon tu nombre en «Quién»** y cambia el estado a `en curso`, para que no la hagan dos a la vez.
4. **Al terminar,** cambia el estado a `hecha` en el mismo pull request.

**Estados:** `pendiente` · `en curso` · `en revisión` · `hecha` · `aplazada`

**Quién entrena:** el entrenamiento principal y las predicciones los hace **Ronald**, que tiene el portátil con mejor GPU ([ADR-012](../.sdd/09-decisiones.md#adr-012)). Las tareas que necesitan GPU están marcadas con 🖥️. El resto del equipo **no necesita GPU**: las demás tareas se programan y se prueban en CPU, con volúmenes sintéticos pequeños.

## Fase 0: preparación (hasta el 28 de diciembre)

| Estado | ID | Tarea | Espera a | Quién | Más información |
|---|---|---|---|---|---|
| hecha | T-001 | Documentación del proyecto (`.sdd/`), flujo de ramas y plantilla de pull request | — | Josué | [ADR-001](../.sdd/09-decisiones.md#adr-001), [ADR-002](../.sdd/09-decisiones.md#adr-002) |
| hecha | T-002 | Proteger los datos para que nunca se suban a git | — | Josué | [Reglas de datos](../.sdd/04-datos.md#reglas-de-manejo-de-datos) |
| hecha | T-003 | Esqueleto del código, con tests, lint y CI | — | Josué y Ronald | [SPEC-001](../.sdd/specs/001-esqueleto.md) |
| hecha | T-004 | Especificación del proyecto: revisarla entre todos en el [pull request](https://github.com/JosuSC/RadOptima/pull/5) y fusionarla. **Hasta que esté en `main`, nadie más empieza a programar** | — | Ronald; la revisan todos | [`.sdd/`](../.sdd/README.md) |
| hecha | T-005 | Decidir los ejes, los métodos, dónde se entrena y el calendario | — | Ronald | [Decisiones](../.sdd/09-decisiones.md) |
| hecha | T-006 | Añadir PyTorch y las demás librerías (pandas, scikit-learn, Matplotlib). En la CI y en los equipos sin GPU, la versión de CPU | T-004 | Ronald | [Stack](../.sdd/02-arquitectura.md#13-stack), [README](../README.md#puesta-en-marcha) |
| hecha | T-007 | Tipos de datos compartidos: `PatientSample` y `DosePrediction`, con su guardado en disco, y un paciente sintético para los tests | T-004 | Ronald | [SPEC-002](../.sdd/specs/002-tipos-compartidos.md), [C1](../.sdd/03-contratos.md#c1-patientsample), [C3](../.sdd/03-contratos.md#c3-doseprediction) |

## Fase 1: datos (28 al 31 de diciembre)

| Estado | ID | Tarea | Espera a | Quién | Más información |
|---|---|---|---|---|---|
| hecha | T-008 | Descargar OpenKBP (536 MB) y comprobar que están los 340 pacientes, con `uv run radoptima fetch` | — | Ronald, y quien necesite los datos | [Datos](../.sdd/04-datos.md) |
| hecha | T-009 | Cargador: convertir cada paciente en un `PatientSample`, aunque le falten estructuras, y guardarlos con `uv run radoptima prepare` | T-006, T-007, T-008 | Ronald | [SPEC-005](../.sdd/specs/005-cargador.md), guía §2.2 |
| hecha | T-010 | Tensor de entrada, normalización y aumento de datos (al voltear se intercambian las parótidas) | T-006, T-007 | Ronald | [SPEC-007](../.sdd/specs/007-tensor-de-entrada.md), [C2](../.sdd/03-contratos.md#c2-tensor-de-entrada-y-salida-de-la-red), guía §2.2 |
| hecha | T-011 | Análisis exploratorio: estructuras por paciente, dosis y volúmenes de los PTV | T-009 | Jery y Josué | [SPEC-014](../.sdd/specs/014-analisis-exploratorio.md), guía §2.2 |
| hecha | T-012 | Visualización: corte axial con TC, contornos, dosis, error e incertidumbre | T-006, T-007 | Alex y Josué | [SPEC-013](../.sdd/specs/013-figuras-axiales.md), guía §2.2 y §5.4 |

## Fase 2: línea base (29 de diciembre al 5 de enero)

| Estado | ID | Tarea | Espera a | Quién | Más información |
|---|---|---|---|---|---|
| hecha | T-013 | Métricas de exactitud: *dose score*, *DVH score* y error por estructura, comprobadas contra el código oficial | T-006, T-007, T-008 | Ronald | [SPEC-008](../.sdd/specs/008-metricas-de-exactitud.md), [C6](../.sdd/03-contratos.md#c6-métricas), guía §3.3 |
| hecha | T-014 | U-Net 3D con dropout, y guardado y carga de checkpoints | T-006 | Ronald | [SPEC-006](../.sdd/specs/006-unet3d.md), guía §3.1 |
| hecha | T-015 | Bucle de entrenamiento: pérdida, precisión mixta, reanudación, selección en validación y registro en MLflow | T-010, T-013, T-014 | Ronald | [SPEC-009](../.sdd/specs/009-entrenamiento.md), guía §3.2, [C7](../.sdd/03-contratos.md#c7-runrecord-y-runtracker) |
| hecha | T-016 | 🖥️ **Entrenamiento principal:** entrenar la línea base, ajustarla en validación y medir su tiempo y su memoria. Con esa medida se decidió que el ensemble tiene 5 redes ([ADR-014](../.sdd/09-decisiones.md#adr-014)) | T-009, T-015 | **Ronald** (mejor portátil) | [SPEC-016](../.sdd/specs/016-ajuste-de-la-linea-base.md), guía §3.4 |
| hecha | T-017 | Cuaderno de Kaggle, para que otros puedan entrenar redes del ensemble desde el navegador | T-009, T-015 | Alex y Josué | [Despliegue](../.sdd/02-arquitectura.md#8-vista-de-despliegue) |

## Fase 3: incertidumbre (2 al 10 de enero)

| Estado | ID | Tarea | Espera a | Quién | Más información |
|---|---|---|---|---|---|
| hecha | T-018 | Programar MC Dropout, con solo el dropout activo al predecir, y el comando `radoptima predict` | T-007, T-014 | Ronald | [SPEC-010](../.sdd/specs/010-metodos-de-incertidumbre.md), [C4](../.sdd/03-contratos.md#c4-uncertaintymethod), guía §4.1.1 |
| hecha | T-019 | Programar TTA: volteo, rotaciones y traslaciones pequeñas, deshechas en la salida | T-010, T-014 | Ronald | [SPEC-010](../.sdd/specs/010-metodos-de-incertidumbre.md), [C4](../.sdd/03-contratos.md#c4-uncertaintymethod), guía §4.1.3 |
| hecha | T-020 | Programar la combinación de las redes del ensemble | T-007, T-014 | Ronald | [SPEC-010](../.sdd/specs/010-metodos-de-incertidumbre.md), [C4](../.sdd/03-contratos.md#c4-uncertaintymethod), guía §4.1.2 |
| hecha | T-021 | 🖥️ Entrenar las redes del ensemble, todas con el mismo commit y la misma configuración: solo cambia la semilla | T-016; en Kaggle, también T-017 | **Ronald** | [ADR-014](../.sdd/09-decisiones.md#adr-014), [SPEC-016](../.sdd/specs/016-ajuste-de-la-linea-base.md), guía §4.1.2 |
| hecha | T-022 | Programar las perturbaciones para las pruebas fuera de distribución: ruido en la TC, borrar órganos y desplazar los PTV | T-007 | Ronald | [SPEC-003](../.sdd/specs/003-perturbaciones.md), guía §4.2.3 |
| hecha | T-023 | Métricas de calidad de la incertidumbre: Spearman, cobertura, curvas de rechazo y AUROC, y el comando `radoptima evaluate` | T-006, T-007 | Josué | [SPEC-011](../.sdd/specs/011-calidad-de-la-incertidumbre.md), [C6](../.sdd/03-contratos.md#c6-métricas), guía §5.2 |
| hecha | T-024 | Programar la recalibración: escalado de `σ` y predicción conformal, y el comando `radoptima calibrate` | T-023 | Josué | [SPEC-012](../.sdd/specs/012-recalibracion.md), [C5](../.sdd/03-contratos.md#c5-recalibrator), guía §4.2.1 |
| en curso | T-025 | 🖥️ Generar y compartir las predicciones de validación con los tres métodos, también con perturbaciones. Generadas el 2027-01-02; falta compartirlas | T-016, T-018, T-019, T-020, T-021, T-022 | **Ronald** | Guía §4.1.4 |

## Fase 4: evaluación (8 al 13 de enero)

| Estado | ID | Tarea | Espera a | Quién | Más información |
|---|---|---|---|---|---|
| hecha | T-026 | Programar el análisis estadístico: Wilcoxon, Holm, tamaño del efecto e intervalos por *bootstrap* | T-004 | Ronald | [SPEC-004](../.sdd/specs/004-estadistica.md), [protocolo](../.sdd/05-metodologia.md#protocolo) |
| hecha | T-027 | Analizar la validación: recalibrar, detectar los casos con error alto, fijar los umbrales ([ADR-015](../.sdd/09-decisiones.md#adr-015)) y **congelar** modelos y configuración | T-024, T-025 | Ronald | [SPEC-017](../.sdd/specs/017-criterios-de-la-evaluacion-final.md), guía §4.2.1 y §4.2.3 |
| hecha | T-028 | Programar las tablas y figuras del informe, incluido el costo de cada método, y el comando `radoptima report` | T-012, T-023 | Josué | [SPEC-015](../.sdd/specs/015-tablas-y-figuras-del-informe.md), [C6](../.sdd/03-contratos.md#c6-métricas), guía §5.3 a §5.5 |
| pendiente | T-029 | 🖥️ Ejecución final sobre los pacientes de test, **una sola vez** | T-026, T-027 | **Ronald** | [Protocolo](../.sdd/05-metodologia.md#protocolo) |

## Fase 5: informe y entrega (13 al 17 de enero)

| Estado | ID | Tarea | Espera a | Quién | Más información |
|---|---|---|---|---|---|
| pendiente | T-030 | Informe. La introducción, los datos y los métodos se pueden escribir antes; los resultados esperan a T-029 | T-028, T-029 | Todos | Guía §7.5 |
| pendiente | T-031 | Presentación: prepararla y ensayarla | T-030 | Todos | — |
| pendiente | T-032 | Revisión final: regenerar los resultados, comprobar que no hay datos ni claves en el repositorio, crear la versión `v1.0` y **entregar** | T-030, T-031 | Todos | [CA-04](../.sdd/01-especificacion.md#6-criterios-de-aceptación-del-proyecto) |

**Durante todo el proyecto:**

| Estado | ID | Tarea | Espera a | Quién | Más información |
|---|---|---|---|---|---|
| en curso | T-033 | Revisar y fusionar los pull requests del equipo | — | Josué | [Flujo de git](../.sdd/07-flujo-git.md) |

## Qué se puede hacer a la vez

Las tareas de una misma tanda no dependen entre sí, así que se pueden repartir. Cada una puede empezar en cuanto estén hechas las suyas de «Espera a», sin esperar a que termine toda la tanda anterior.

| Tanda | Tareas |
|---|---|
| 1 | T-004 (bloquea casi todo) · T-008 |
| 2 | T-006 · T-007 · T-026 |
| 3 | T-009 · T-010 · T-012 · T-013 · T-014 · T-022 · T-023 |
| 4 | T-011 · T-015 · T-018 · T-019 · T-020 · T-024 · T-028 |
| 5 | T-016 🖥️ · T-017 |
| 6 | T-021 🖥️ |
| 7 | T-025 🖥️ |
| 8 | T-027 |
| 9 | T-029 🖥️ |
| 10 | T-030 |
| 11 | T-031 |
| 12 | T-032 |

**Camino crítico:** un retraso en cualquiera de estas tareas retrasa la entrega. En naranja, las que hace Ronald con su GPU.

```mermaid
flowchart LR
    T004["T-004<br/>Especificación"] --> T006["T-006<br/>Librerías"]
    T004 --> T007["T-007<br/>Tipos de datos"]
    T006 --> P["T-009, T-010, T-013 y T-014<br/>Cargador, tensor, métricas y U-Net"]
    T007 --> P
    P --> T015["T-015<br/>Bucle de entrenamiento"]
    T015 --> T016["T-016<br/>Entrenamiento principal<br/>RONALD"]
    T016 --> T021["T-021<br/>Ensemble<br/>RONALD y Kaggle"]
    T021 --> T025["T-025<br/>Predicciones<br/>RONALD"]
    T025 --> T027["T-027<br/>Análisis en validación"]
    T027 --> T029["T-029<br/>Test final<br/>RONALD"]
    T029 --> T030["T-030<br/>Informe"]
    T030 --> T031["T-031<br/>Presentación"]
    T031 --> T032["T-032<br/>Entrega"]
    classDef gpu fill:#ffe0b3,stroke:#cc7a00,color:#000
    class T016,T021,T025,T029 gpu
```

Si vamos con retraso, el orden de recorte está en [08-tareas.md](../.sdd/08-tareas.md#si-vamos-con-retraso).

## Aplazadas

Quedan como trabajo futuro ([ADR-009](../.sdd/09-decisiones.md#adr-009)).

| Estado | ID | Tarea | Espera a | Quién | Más información |
|---|---|---|---|---|---|
| aplazada | T-034 | Incertidumbre en métricas DVH, con bandas sobre las curvas | T-013, T-025 | — | Guía §4.2.2 |
| aplazada | T-035 | Separar la incertidumbre aleatoria de la epistémica | T-016 | — | Guía §4.2.4 |
