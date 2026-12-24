# Datos

> Catálogo verificado el 2026-12-20 contra las fuentes oficiales. Tamaños de PortPy y TROTS revisados el 2026-12-23. **Dataset elegido: PortPy** ([ADR-010](09-decisiones.md#adr-010)).

## Qué necesita la vía (ii)

Un agente que cambia parámetros tiene que **reoptimizar** para ver el efecto. Por eso un dataset útil debe aportar un *entorno*, no solo planes finales:

1. Anatomía (estructuras) y prescripción.
2. **Matriz de influencia de dosis** (`A`).
3. Criterios clínicos.
4. Idealmente, un plan de referencia, parámetros de referencia, o ambos.

Un DICOM con el plan final (RTPLAN/RTDOSE) sirve para validar, pero sin un motor de dosis no permite evaluar decisiones nuevas.

## Candidatos

| Dataset | Pacientes | Matriz `A` | Ángulos | Referencia | Tamaño | Licencia | Acceso |
|---|---|---|---|---|---|---|---|
| [PortPy](https://huggingface.co/datasets/PortPy-Project/PortPy_Dataset) (MSK) | 329 (200 de pulmón, 129 de próstata) | ✔ (Eclipse) | ✔ 72 candidatos + los haces del planificador | Plan ECHO-IMRT (DICOM) y criterios clínicos | 1,4–3,5 GB por paciente con los haces del planificador y 8–35 GB con los 72 (medido en 4 pacientes). Con la matriz dispersa y los haces del planificador, 0,2–0,4 GB ([SPEC-002](specs/002-factibilidad.md#74-datos)) | Datos CC BY-NC 4.0; código Apache 2.0 + Commons Clause | Hugging Face, sin formulario visible |
| [OpenKBP-Opt](https://github.com/ababier/open-kbp-opt) + [OpenGray](https://github.com/hnusrat1/opengray) | 100 de cabeza y cuello | ✔ | ✘ 9 haces fijos | Dosis de referencia (sintética) y ~19 predicciones | 10,19 GB obligatorios | Código MIT; OpenGray Apache-2.0; licencia de los datos no explícita en el README | OneDrive (enlaces del README) |
| [TROTS](https://zenodo.org/records/2708302) (Erasmus MC) | 120 problemas, ≈ 105 pacientes en 6 protocolos | ✔ | ✘ geometría fija | Solución de iCycle y `Weight`/`Priority`/`Objective` explícitos | 49,8 GB en total, descargable por sitio: Hígado 1,7 GB; Protones 2,3 GB; Cabeza y cuello 7,0 GB; Próstata CK 7,5 GB; Próstata VMAT 14,4 GB | CC BY 4.0 | Zenodo, abierto |
| [CORT](https://doi.org/10.5524/100110) | 3 pacientes y el fantoma TG-119 | ✔ | ✔ cientos de combinaciones | Formulaciones de ejemplo | Variable según el caso | CC0 | GigaDB, abierto |

### Notas sobre cada candidato

- **PortPy:** los haces que eligió el planificador clínico (`PlannerBeams.json`) son una decisión humana real, útil para imitar la selección de ángulos. Las plantillas de optimización se definen por protocolo: los pesos son los mismos para todos los pacientes, y ese es justo el margen de mejora del agente. Publica divisiones oficiales por paciente, 80/10/10; usarlas o no se decide en T-007. Usa solvers libres y, según su documentación, cada optimización tarda minutos en un portátil.
- **OpenKBP-Opt + OpenGray:** OpenGray ([arXiv 2610.37081](https://arxiv.org/abs/2610.37081), Nusrat y Thind, 2026) añade un entorno de agente con nueve herramientas tipo TPS, un optimizador propio que no necesita Gurobi y un controlador por reglas. Los planes de referencia son sintéticos.
- **TROTS:** su artículo ([Data in Brief, 2017](https://doi.org/10.1016/j.dib.2017.03.037)) explica el origen de cada campo:
  - `Priority`, `Objective` y `Sufficient` vienen de la configuración del protocolo de planificación automática.
  - `Weight` se calculó reescribiendo la solución del planificador automático (Erasmus-iCycle) como una suma ponderada equivalente.

  Por tanto, son pesos por paciente, pero **de un planificador automático, no humano**, y las soluciones no fueron verificadas por médicos. Los archivos son MATLAB v7.3 (HDF5), que se leen con `h5py`.
- **CORT:** con solo cuatro casos, sirve para probar la selección de ángulos, no para entrenar.

## Descartados como base

| Dataset | Motivo |
|---|---|
| GDP-HMM / HMM-RT (AAPM 2025) | Retirado. La tarjeta de Hugging Face (11/2026) pide no distribuirlo y borrar las copias locales de quien no tenga acceso vía TCIA/dbGaP |
| Colecciones de TCIA con datos de radioterapia (HNC-IMRT-70-33, HNSCC, …) | Acceso controlado vía dbGaP desde el 8-jul-2025, y solo traen planes finales, sin matriz `A`. Además, el sitio de TCIA no respondió en nuestras pruebas |
| OpenKBP (original) | No trae matriz de influencia: está orientado a la predicción de dosis (vía i) |
| SPARK (TROG 15.01) | Ocupa 3,6 TB y requiere solicitar acceso (dato no verificado por nosotros) |

## Reglas de manejo de datos

1. Los datos viven solo en `data/` y los resultados en `results/`, y ambas carpetas están en `.gitignore`. **Nunca** se suben al repositorio, ni siquiera como muestras.
2. La etapa `fetch` del [pipeline](02-arquitectura.md#6-vista-del-pipeline-de-datos) descarga cada dataset, verifica las sumas de comprobación y registra la versión o revisión descargada.
3. Cada adaptador registra la procedencia en `Case.provenance` (C1).
4. Con licencias no comerciales (CC BY-NC): solo uso académico y sin redistribuir datos ni derivados.
5. Todo informe que use un dataset cita el dataset y su artículo.
6. No se usan datos identificables de pacientes, solo los identificadores del dataset.
