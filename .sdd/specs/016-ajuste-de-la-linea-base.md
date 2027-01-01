# SPEC-016: ajuste de la línea base

| Campo | Valor |
|---|---|
| Estado | `implementada` |
| Autor(es) | Ronald + Claude |
| Fecha | 2027-01-01 |
| Tareas | T-016 |
| Contratos afectados | Ninguno |

## 1. Contexto y motivación

La primera línea base sobreajusta desde la época 70 u 80: al final, su error es de 2,2 Gy en entrenamiento y de 3,1 Gy en validación. Todas las redes del ensemble (T-021) usan la misma configuración, así que hay que elegirla antes de entrenarlas.

## 2. Comportamiento esperado

La configuración elegida es la de `configs/train/default.yaml` y `configs/model/unet3d.yaml`: **16 canales base, sin giro en el aumento, tasa de 1e-3 y 200 épocas**. Con eso, entrenar una red del ensemble solo pide la semilla:

```bash
uv run radoptima train seed=1
```

## 3. Fuera de alcance

- Otras tasas de dropout, otros tamaños de lote y otras semillas: cada prueba ocupa la GPU más de dos horas, y cuantas más se comparen con los mismos 40 pacientes, más optimista sale la validación.
- El test: no se ha mirado ([P7](../00-constitucion.md)).

## 4. Contratos afectados

Ninguno.

## 5. Criterios de aceptación

- [x] CA-1: cada prueba se compara en validación con la mejor red hasta ese momento, paciente a paciente.
- [x] CA-2: cada entrenamiento queda ligado a un commit sin cambios pendientes y a su configuración.
- [x] CA-3: se mide el tiempo y la memoria de un entrenamiento, para decidir el tamaño del ensemble ([ADR-014](../09-decisiones.md#adr-014)).
- [x] CA-4: la regla para adoptar la última prueba se fija antes de ver su resultado.

## 6. Plan técnico

Cinco entrenamientos de 200 épocas, todos con la semilla 0, en una RTX 4060 Laptop. Se comparan con la prueba de Wilcoxon y con un intervalo de confianza del 95 % por *bootstrap* ([SPEC-004](004-estadistica.md)).

| # | Prueba | Cambio | Mejor época | *Dose score* (Gy) | *DVH score* (Gy) | AUROC, MC Dropout / TTA | Tiempo | Memoria |
|---|---|---|---|---|---|---|---|---|
| 1 | Línea base inicial | — | 138 | 3,013 | 2,637 | 0,93 / 0,88 | 2 h 17 min | 1,4 GB |
| 2 | Más aumento | Probabilidad 0,8 y traslación de hasta 10 vóxeles | 153 | 2,999 | 2,301 | 0,95 / 0,91 | 2 h 38 min | 1,4 GB |
| **3** | **Sin giro** | **`rotation_deg=0`** | **171** | **2,756** | **2,052** | **0,87 / 0,86** | **2 h 17 min** | **1,4 GB** |
| 4 | Red más ancha | La 3, con 32 canales base | 113 | 2,856 | 2,176 | 0,88 / 0,88 | 3 h 51 min | 3,0 GB |
| 5 | Piezas de C3D | La 3, con volteo cabeza–pies, *weight decay* de 1e-4 y tasa de 3e-4 | 176 | 2,921 | 2,236 | 0,85 / 0,89 | 2 h 18 min | 1,4 GB |

**Diferencia de *dose score*, paciente a paciente** (negativa si mejora):

| Comparación | 40 pacientes | p | Mejora en | Sin `pt_215` ni `pt_216` | p | Mejora en |
|---|---|---|---|---|---|---|
| 2 frente a 1 | −0,014 [−0,151, +0,085] | 0,23 | 16 de 40 | +0,057 [+0,004, +0,112] | 0,061 | 14 de 38 |
| **3 frente a 1** | **−0,257 [−0,527, −0,054]** | **0,004** | **32 de 40** | **−0,095 [−0,191, +0,009]** | **0,011** | **30 de 38** |
| 4 frente a 3 | +0,099 [+0,003, +0,182] | 0,002 | 11 de 40 | +0,131 [+0,065, +0,199] | < 0,001 | 10 de 38 |
| 5 frente a 3 | +0,165 [+0,063, +0,271] | 0,001 | 8 de 40 | +0,197 [+0,105, +0,298] | < 0,001 | 6 de 38 |

Las columnas de la derecha quitan a dos pacientes con una médula anómala ([datos](../04-datos.md#dos-pacientes-con-la-médula-anómala)), que por sí solos mueven la media. Es un análisis añadido después de ver los resultados.

- **Girar empeora la red,** incluso con ángulos pequeños. No se sabe si es porque la dosis girada ya no corresponde a los ángulos de los haces o porque interpolarla la suaviza.
- **Más canales no ayudan:** la red de 32 no llega a un error menor en entrenamiento y sobreajusta antes.
- **Las piezas de C3D,** el ganador de OpenKBP, frenan el sobreajuste (2,5 Gy en entrenamiento), pero la red aprende más despacio. C3D entrena con cuatro veces más casos. Con más épocas quizá mejoren; no se ha comprobado, porque cada red costaría unas 9 horas.
- **La regla de la última prueba** era adoptarla solo si bajaba de 2,756 Gy con p < 0,05. No bajó.

**Alternativas descartadas**

| Alternativa | Por qué no |
|---|---|
| Girar múltiplos de 40°, como C3D | Con 9 haces equiespaciados, los haces quedarían en su sitio. Pero ese patrón no aparece en la dosis ([SPEC-007](007-tensor-de-entrada.md)), y al girar a 14 pacientes de validación la red 3 no acierta más en esos ángulos que en los vecinos |
| Dos redes en cascada, como C3D | Serían más de 20 horas por red, y el ensemble necesita cinco |
| Probabilidad de aumento 1 | Es la misma para todas las transformaciones: voltearía a todos los pacientes, y la red no vería a ninguno en su orientación real |
| Quitar los giros de TTA | Con la red 3 da lo mismo: 2,722 Gy sin ellos y 2,723 Gy con ellos (p = 0,29) |

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-016 | Entrenar la línea base, ajustarla y medir su costo | Ronald |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| Hay una sola semilla por configuración: parte de las diferencias puede ser azar | Las redes del ensemble dan la variabilidad entre semillas de la configuración elegida |
| Elegir entre cinco configuraciones con los mismos 40 pacientes hace optimista la validación | No se hacen más pruebas, y el resultado que cuenta es el del test (T-029) |
| La configuración se elige por exactitud y el AUROC baja un poco | Con 40 pacientes, los intervalos de los AUROC se solapan. Se compara de nuevo con el ensemble (T-027) |

## 9. Verificación

Cada red se predijo con los tres métodos disponibles, se recalibró y se evaluó con `radoptima evaluate`; las cifras de este documento salen de esas tablas.

| # | `run_id` del entrenamiento | Commit |
|---|---|---|
| 1 | `bc690acb2af74fdbad20956c65ec0b5b` | `6e49ba0` |
| 2 | `2593ed4339a845ee82cda7fbace7850e` | `969c91c` |
| 3 | `1d9e7aea3a914eedb5793f138c043dac` | `969c91c` |
| 4 | `145daae2cfff4123b596767b5f950bec` | `969c91c` |
| 5 | `daa19209abda4a8593b03e75f5ee844c` | `4a64c3b`, revertido después |

Entre `6e49ba0` y `969c91c` no cambió el código de entrenamiento, así que las cinco son comparables.

## 10. Referencias

- [SPEC-007](007-tensor-de-entrada.md), [SPEC-009](009-entrenamiento.md) y [protocolo](../05-metodologia.md#protocolo).
- Liu *et al.*, «A cascade 3D U-Net for dose prediction in radiotherapy», *Medical Physics* 48(9), 5574-5582, 2021 ([DOI](https://doi.org/10.1002/mp.15034)).
