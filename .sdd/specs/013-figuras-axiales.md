# SPEC-013: figuras de cortes axiales

| Campo | Valor |
|---|---|
| Estado | `en revisión` |
| Autor(es) | Alex y Josué |
| Fecha | 2026-12-27 |
| Tareas | T-012 |
| Contratos afectados | Ninguno: usa C1 (`PatientSample`) y C3 (`DosePrediction`) sin cambios |

## 1. Contexto y motivación

La [guía](../../guia_incertidumbre.md) pide, en §2.2 y §5.4, figuras reutilizables de cortes axiales con la TC, los contornos de las estructuras, la dosis real, la dosis predicha, el error absoluto y la incertidumbre. Se usan durante el análisis exploratorio y se reutilizan en el informe final (T-028).

La tarea no necesita datos reales ni red entrenada: se programa y se comprueba con pacientes sintéticos pequeños ([P9](../00-constitucion.md)). El módulo vive en `radoptima.reporting`, la capa que la [arquitectura](../02-arquitectura.md) destina a tablas y figuras.

## 2. Comportamiento esperado

El módulo `radoptima.reporting.visualization` trabaja con NumPy y Matplotlib, sin PyTorch y sin importarse desde `radoptima.__init__` (la CLI no debe cargar Matplotlib si no dibuja nada). Expone:

- `plot_axial_tc_with_contours(sample, slice_idx, ...)`: TC en escala de grises con los contornos de las estructuras presentes en el corte. Los PTV se dibujan con línea sólida y más gruesa; los OAR, con línea discontinua. Los PTV de menor dosis van encima, porque en OpenKBP pueden ser un anillo de un vóxel alrededor del PTV70. Marca la derecha (D) y la izquierda (I) del paciente y una barra de 5 cm. Los contornos llevan un halo blanco para separarse de la TC y la paleta, derivada de Okabe-Ito, tiene contraste suficiente sobre blanco. La leyenda solo muestra las estructuras que aparecen en el corte y queda dentro de la figura aunque haya ocho o más estructuras.
- `plot_axial_dose(dose, mask, slice_idx, ...)`: dosis en Gy con el mapa `inferno`, un máximo por defecto de 77 Gy (110 % de 70 Gy) para que el PTV70 no se sature y un fondo gris neutro fuera de la región válida, distinto de la dosis. Acepta un `title` para distinguir «Dosis real» de «Dosis predicha».
- `plot_axial_error(dose_real, dose_pred, mask, slice_idx, ...)`: error absoluto `|real − predicha|` en Gy.
- `plot_axial_uncertainty(std, mask, slice_idx, ...)`: desviación estándar σ en Gy; si no se da `vmax`, usa el percentil 99 de los vóxeles válidos.
- `plot_axial_comparison(sample, prediction=None, slice_idx=None, ...)`: fila de paneles con TC + contornos · dosis real · dosis predicha · error · incertidumbre, omitiendo los paneles que no tienen datos. Comprueba que `prediction.patient_id` coincide con `sample.patient_id` y que las formas de la predicción coinciden con las del paciente; lanza `ValueError` si no.
- `plot_axial_patients(cases, slices=None)`: la figura del informe (guía, §5.4), con una fila por paciente y los mismos paneles. Todas las filas abarcan los mismos milímetros y comparten la escala de cada columna. No aparecen las columnas que no tiene ningún paciente; si un dato solo le falta a alguno, su panel dice «no disponible».
- `show()`: muestra las figuras abiertas.

Detalles comunes:

- **Orientación:** el corte axial se toma sobre `axis=2`; las filas son el eje 0 y las columnas el eje 1, sin transponer y con el origen arriba. La parótida derecha (eje 1 en índices menores) queda a la izquierda de la imagen, como en radiología, y la parte anterior queda arriba (confirmado con pacientes reales de validación: mandíbula en índices menores del eje 0 que la médula espinal). `axis=0` y `axis=1` permiten otros planos con la misma convención de imagen y sin transponer.
- **Encuadre y tamaño:** cada panel muestra la región válida con dos vóxeles de margen, porque el paciente ocupa una parte pequeña de la rejilla. Respeta las proporciones del vóxel, que en OpenKBP no es cúbico.
- **Contornos:** siguen el borde de los vóxeles. En los mapas se marca el de todos los PTV juntos.
- **Barras de color:** los paneles de dosis, error e incertidumbre llevan barra de color con su unidad (Gy). Si algún valor visible se sale de la escala, la barra termina en flecha: el error se corta en 10 Gy, y sin ese aviso uno de 40 Gy parecería de 10.
- **Nombres:** las estructuras aparecen en español en la leyenda.
- **Títulos:** cada panel lleva un título corto; el paciente, el corte y el eje van en el título general de la figura (`«<patient_id> — corte <slice_idx> (eje <axis>)»`), sin llamar «axial» a otros planos.
- **Validación:** antes de crear ninguna figura se comprueba que todos los volúmenes son 3D y tienen la misma forma, que `axis` es un entero 0, 1 o 2 y que `slice_idx` es un entero dentro del eje. Un desajuste lanza `ValueError` con un mensaje en español y no deja figuras abiertas en `pyplot`.
- **Corte por defecto:** si `slice_idx` es `None`, se elige el corte con más área del PTV de mayor dosis presente (`PTV70`, `PTV63` o `PTV56`, en ese orden); si no hay PTV, el corte central.
- **Leyenda:** en figuras independientes se usa `constrained_layout` para que la leyenda de estructuras no se recorte por abajo.
- Todos los axes son opcionales, para componer figuras propias.

## 3. Fuera de alcance

- Tablas, diagramas de dispersión, curvas de calibración, de rechazo, DVH o de perturbaciones (T-028).
- Un comando `radoptima report` y la generación automática de todas las figuras del informe.
- Mapas en 3D o cortes sagitales y coronales con convenciones propias.
- Cambios en C1 o C3.

## 4. Contratos afectados

Ninguno. El módulo consume `PatientSample` (C1) y `DosePrediction` (C3) sin modificar sus campos ni sus invariantes.

## 5. Criterios de aceptación

- [x] CA-1: el corte axial no se transpone; la parótida derecha queda a la izquierda de la imagen y la anterior arriba. La leyenda identifica las estructuras dibujadas.
- [x] CA-2: la dosis usa `inferno` con `vmax > 70` Gy y un fondo distinguible; dosis, error e incertidumbre llevan barra de color en Gy.
- [x] CA-3: el panel de error dibuja `|real − predicha|` y el de incertidumbre dibuja σ; los datos de cada panel coinciden con los volúmenes de entrada.
- [x] CA-4: la comparación omite paneles sin datos, distingue «Dosis real» de «Dosis predicha», lanza `ValueError` si la predicción es de otro paciente y elige el corte por defecto por área del PTV de mayor dosis.
- [x] CA-5: el módulo está en `radoptima.reporting`; `import radoptima` no carga Matplotlib (comprobado en un test en subproceso) e `import-linter` pasa.
- [x] CA-6: los tests unitarios comprueban datos y orientación, no solo que se dibuja; `ruff` y los tests están limpios.
- [x] CA-7: formas incompatibles, ejes o cortes inválidos y predicciones de otro paciente lanzan `ValueError` antes de crear la figura, sin dejar figuras abiertas.
- [x] CA-8: el paciente llena el panel, las proporciones del vóxel son las reales en los tres planos y la barra de 5 cm mide lo que dice.
- [x] CA-9: el contorno sigue el borde de los vóxeles, también en una estructura de un solo vóxel, y PTV70 no tapa a PTV63 ni a PTV56.
- [x] CA-10: la barra termina en flecha solo si algún valor de la región válida se sale de la escala.
- [x] CA-11: `plot_axial_patients` dibuja en cada fila los datos de su paciente, con escalas y milímetros comunes, y sus textos caben también en cortes anchos y bajos.

## 6. Plan técnico

- Un módulo `reporting/visualization.py` con funciones puras sobre un `Axes` opcional. Un auxiliar `_show_map` aplica la máscara (NaN fuera) y un color `bad` distinto del fondo; `_add_colorbar` añade la barra con unidad; `_default_slice` calcula el corte por área del PTV.
- La validación se centraliza en `_validate_axis`, `_validate_volumes`, `_validate_slice_idx` y `_prepare_slice`, que se ejecutan antes de `plt.subplots` para no dejar figuras huérfanas ante errores.
- Se descartan: dejar el módulo en la raíz del paquete (rompe la arquitectura y hace que la CLI cargue Matplotlib), transponer el corte (`origin="lower"` dejaba el eje izquierda–derecha en vertical), el mapa `hot` con `vmax=70` (el PTV70 se confundía con el fondo) y un corte central fijo (puede no contener el tumor).
- Para que el contorno siga el borde, cada vóxel se divide en partes antes de llamar a `contour`, que por sí solo une los centros en diagonal.
- Se usa una paleta accesible para daltonismo derivada de Okabe-Ito y oscurecida para superar 4,4:1 de contraste sobre blanco, con halo blanco en los contornos y estilos de línea distintos para PTV y OAR. Las figuras independientes usan `layout="constrained"` para que la leyenda no se recorte.

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-012 | Visualización: corte axial con TC, contornos, dosis, error e incertidumbre | Alex y Josué |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| Las convenciones de orientación de OpenKBP se interpretan al revés | Tests con parótidas sintéticas a ambos lados, rejilla no cuadrada y comprobación con pacientes reales de validación |
| Los títulos o leyendas se cortan en figuras de 5 paneles | Tamaño de figura escalado con el número de paneles, `constrained_layout`, layout restringido en figuras independientes y títulos cortos |
| Colores de contorno indistinguibles | Paleta accesible con contraste ≥ 4,4:1, halo blanco, estilos de línea por tipo de estructura y leyenda con nombres |
| Formas incompatibles entre paciente, predicción y máscara dibujan cortes mezclados sin aviso | Validación de formas y de `axis`/`slice_idx` antes de crear la figura, con tests de desajuste en el eje cortado y en el plano |

## 9. Verificación

- `tests/unit/test_visualization.py`: datos de cada panel en rejillas no cuadradas, orientación de la imagen y coordenadas de los contornos, leyenda (incluida su caja dentro de la figura con ocho estructuras), barras de color y unidades, validación de `patient_id`, formas, eje y corte sin figuras huérfanas, percentil 99 exacto de σ, corte por defecto, paneles opcionales, extracción correcta por eje, contraste de la paleta y `import radoptima` en subproceso sin Matplotlib.
- `uv run ruff check` y `uv run ruff format --check`: limpios.
- `uv run lint-imports`: contratos de capas cumplidos; `import radoptima` no carga Matplotlib.
- Comprobación manual con un paciente real de validación (`pt_201`): la figura se genera sin errores, la mandíbula queda por encima de la médula espinal y la leyenda no se recorta en un corte con ocho estructuras.

## 10. Referencias

- [Guía del flujo](../../guia_incertidumbre.md), §2.2 y §5.4.
- [Arquitectura](../02-arquitectura.md), §5 (módulo `reporting`).
- [Contratos](../03-contratos.md), C1 y C3.
- Pull requests: [primera versión](https://github.com/JosuSC/RadOptima/pull/8) y [mejoras](https://github.com/JosuSC/RadOptima/pull/12).
