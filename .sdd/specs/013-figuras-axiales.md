# SPEC-013: figuras de cortes axiales

| Campo | Valor |
|---|---|
| Estado | `en revisión` |
| Autor(es) | Alexby9511 |
| Fecha | 2026-12-27 |
| Tareas | T-012 |
| Contratos afectados | Ninguno: usa C1 (`PatientSample`) y C3 (`DosePrediction`) sin cambios |

## 1. Contexto y motivación

La [guía](../../guia_incertidumbre.md) pide, en §2.2 y §5.4, figuras reutilizables de cortes axiales con la TC, los contornos de las estructuras, la dosis real, la dosis predicha, el error absoluto y la incertidumbre. Se usan durante el análisis exploratorio y se reutilizan en el informe final (T-028).

La tarea no necesita datos reales ni red entrenada: se programa y se comprueba con pacientes sintéticos pequeños ([P9](../00-constitucion.md)). El módulo vive en `radoptima.reporting`, la capa que la [arquitectura](../02-arquitectura.md) destina a tablas y figuras.

## 2. Comportamiento esperado

El módulo `radoptima.reporting.visualization` trabaja con NumPy y Matplotlib, sin PyTorch y sin importarse desde `radoptima.__init__` (la CLI no debe cargar Matplotlib si no dibuja nada). Expone:

- `plot_axial_tc_with_contours(sample, slice_idx, ...)`: TC en escala de grises con los contornos de las estructuras presentes en el corte. Los PTV se dibujan con línea sólida y más gruesa; los OAR, con línea discontinua. La leyenda solo muestra las estructuras que aparecen en el corte.
- `plot_axial_dose(dose, mask, slice_idx, ...)`: dosis en Gy con el mapa `inferno`, un máximo por defecto de 77 Gy (110 % de 70 Gy) para que el PTV70 no se sature y un fondo gris neutro fuera de la región válida, distinto de la dosis. Acepta un `title` para distinguir «Dosis real» de «Dosis predicha».
- `plot_axial_error(dose_real, dose_pred, mask, slice_idx, ...)`: error absoluto `|real − predicha|` en Gy.
- `plot_axial_uncertainty(std, mask, slice_idx, ...)`: desviación estándar σ en Gy; si no se da `vmax`, usa el percentil 99 de los vóxeles válidos.
- `plot_axial_comparison(sample, prediction=None, slice_idx=None, ...)`: fila de paneles con TC + contornos · dosis real · dosis predicha · error · incertidumbre, omitiendo los paneles que no tienen datos. Comprueba que `prediction.patient_id` coincide con `sample.patient_id` y lanza `ValueError` si no.
- `show()`: muestra las figuras abiertas.

Detalles comunes:

- **Orientación:** el corte axial se toma sobre `axis=2`; las filas son el eje 0 y las columnas el eje 1, sin transponer y con el origen arriba. La parótida derecha (eje 1 en índices menores) queda a la izquierda de la imagen, como en radiología, y la parte anterior queda arriba (confirmado con pacientes reales de validación: mandíbula en índices menores del eje 0 que la médula espinal).
- **Barras de color:** los paneles de dosis, error e incertidumbre llevan barra de color con su unidad (Gy).
- **Títulos:** cada panel lleva un título corto; el paciente, el corte y el eje van en el título general de la figura.
- **Corte por defecto:** si `slice_idx` es `None`, se elige el corte con más área del PTV de mayor dosis presente (`PTV70`, `PTV63` o `PTV56`, en ese orden); si no hay PTV, el corte central.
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
- [x] CA-5: el módulo está en `radoptima.reporting`; `import radoptima` no carga Matplotlib e `import-linter` pasa.
- [x] CA-6: los tests unitarios comprueban datos y orientación, no solo que se dibuja; `ruff` y los tests están limpios.

## 6. Plan técnico

- Un módulo `reporting/visualization.py` con funciones puras sobre un `Axes` opcional. Un auxiliar `_show_map` aplica la máscara (NaN fuera) y un color `bad` distinto del fondo; `_add_colorbar` añade la barra con unidad; `_default_slice` calcula el corte por área del PTV.
- Se descartan: dejar el módulo en la raíz del paquete (rompe la arquitectura y hace que la CLI cargue Matplotlib), transponer el corte (`origin="lower"` dejaba el eje izquierda–derecha en vertical), el mapa `hot` con `vmax=70` (el PTV70 se confundía con el fondo) y un corte central fijo (puede no contener el tumor).
- Se usa la paleta Okabe-Ito para los contornos, accesible para daltonismo, junto con estilos de línea distintos para PTV y OAR.

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-012 | Visualización: corte axial con TC, contornos, dosis, error e incertidumbre | Alexby9511 |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| Las convenciones de orientación de OpenKBP se interpretan al revés | Tests con parótidas sintéticas a ambos lados y comprobación con pacientes reales de validación |
| Los títulos o leyendas se cortan en figuras de 5 paneles | Tamaño de figura escalado con el número de paneles, `constrained_layout` y títulos cortos |
| Colores de contorno indistinguibles | Paleta accesible, estilos de línea por tipo de estructura y leyenda con nombres |

## 9. Verificación

- `tests/unit/test_visualization.py`: datos de cada panel, orientación de la imagen y los contornos, leyenda, barras de color y unidades, validación de `patient_id`, corte por defecto y paneles opcionales.
- `uv run ruff check` y `uv run ruff format --check`: limpios.
- `uv run lint-imports`: contratos de capas cumplidos; `import radoptima` no carga Matplotlib.
- Comprobación manual con un paciente real de validación (`pt_201`): la figura se genera sin errores y la mandíbula queda por encima de la médula espinal.

## 10. Referencias

- [Guía del flujo](../../guia_incertidumbre.md), §2.2 y §5.4.
- [Arquitectura](../02-arquitectura.md), §5 (módulo `reporting`).
- [Contratos](../03-contratos.md), C1 y C3.
- Pull request: <https://github.com/JosuSC/RadOptima/pull/8>.
