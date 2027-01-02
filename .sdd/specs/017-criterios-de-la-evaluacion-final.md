# SPEC-017: análisis de la validación y criterios de la evaluación final

| Campo | Valor |
|---|---|
| Estado | `implementada` |
| Autor(es) | Ronald + Claude |
| Fecha | 2027-01-02 |
| Tareas | T-027 |
| Contratos afectados | C6 |

## 1. Contexto y motivación

El test se usa una sola vez (T-029). Antes hay que dejar por escrito qué se va a medir, con qué umbrales y con qué modelos, para no elegir después lo que mejor quede ([P7](../00-constitucion.md)). Este documento analiza la validación, justifica [ADR-015](../09-decisiones.md#adr-015) y congela la configuración.

## 2. Comportamiento esperado

### Criterios para el test

| Qué se decide | Criterio |
|---|---|
| Método principal, con el que se comprueba CA-05 | **Ensemble de cinco redes, recalibrado con `conformal`** |
| Cobertura «cercana a la nominal» | La del intervalo del 95 %, media entre pacientes: **entre el 93 y el 99 %** en el cuerpo, y **al menos el 90 %** en los PTV y en los órganos |
| Paciente con error alto | El **20 % con peor *dose score***, calculado con la `μ` del propio método: 20 de los 100 de test |
| Puntuación de incertidumbre por paciente | La **`σ` media en la región válida** (`body`) |
| AUROC «significativamente mayor que 0,5» | El extremo inferior de su intervalo de confianza del 95 % es **mayor que 0,5** |
| `μ` «no significativamente peor» | Ni el *dose score* ni el *DVH score* empeoran con p < 0,05 (Wilcoxon, corregido con Holm) frente a la línea base |
| `σ` «crece con la perturbación» (CA-06) | En las tres perturbaciones, el Spearman medio entre `σ` y el nivel tiene un intervalo de confianza del 95 % por encima de 0 |

Los otros métodos, la recalibración `scaling` y la puntuación `structures` se informan siempre, pero no deciden si se cumple CA-05.

### Lo que queda congelado

| Qué | Valor |
|---|---|
| Línea base, MC Dropout y TTA | Semilla 0: `1d9e7aea3a914eedb5793f138c043dac` |
| Ensemble | Semillas 0 a 4, en [SPEC-016](016-ajuste-de-la-linea-base.md) |
| Muestras | T = 30, K = 18 y M = 5 |
| Predicción de validación con la que se recalibra | MC Dropout, `ef817abef3914bb287012ebb4e5ebdae`; TTA, `512c96fe76ae4ccf8bfd1097f6aa9e53`; ensemble, `f383b4f4f2234254b5d2473dbff7bca5` |
| Recalibración | `conformal` y `scaling`, con `sigma_offset` = 0,1 Gy |
| Perturbaciones | Los 11 niveles de `configs/perturbation/default.yaml` |
| Resto | Los valores por defecto de `configs/` en el commit que fusione este documento |

### Ejecución final (T-029)

```bash
uv run radoptima predict predict.split=test predict.final_test=true uncertainty=ensemble predict.runs=[<las cinco>]
uv run radoptima calibrate calibrate.method=conformal calibrate.fit=<la de validación> calibrate.apply=<la de test>
uv run radoptima evaluate evaluate.run=<cada predicción de test>
uv run radoptima report report.split=test
```

Lo mismo con `deterministic`, `mc_dropout` y `tta`, con `calibrate.method=scaling` y con cada perturbación.

## 3. Fuera de alcance

- Mirar el test: no se ha leído ninguna dosis ni predicción de sus pacientes.
- Ajustar algo más en validación. Si en el test sale mal, se informa así ([P4](../00-constitucion.md)).
- Un umbral de `σ` para usarlo en la práctica: con 40 pacientes no se puede fijar con garantías, y el proyecto no tiene uso clínico.

## 4. Contratos afectados

C6, versión v0.11: la puntuación por paciente y la definición de error alto dejan de ser provisionales. No cambia ningún tipo ni archivo.

## 5. Criterios de aceptación

- [x] CA-1: los tres métodos se analizan en validación con las mismas métricas, limpios, recalibrados y perturbados.
- [x] CA-2: la cobertura se comprueba también en pacientes que no se usaron para recalibrar.
- [x] CA-3: D5 queda resuelta en un ADR, con las alternativas y sus números.
- [x] CA-4: se comprueba que `μ` y `σ` se estabilizan con el número de pasadas elegido (protocolo, punto 5).
- [x] CA-5: los modelos, las muestras, las recalibraciones y los umbrales quedan escritos antes de mirar el test.

## 6. Plan técnico

Todo está medido en los 40 pacientes de validación.

### Los tres métodos

| | Línea base | MC Dropout | TTA | Ensemble |
|---|---|---|---|---|
| *Dose score* (Gy) | 2,756 | 2,754 | 2,723 | **2,630** |
| *DVH score* (Gy) | 2,052 | 2,033 | 2,059 | 2,047 |
| Spearman `σ`–error, por vóxel | — | **0,59** [0,53, 0,65] | 0,57 [0,51, 0,64] | 0,57 [0,50, 0,64] |
| Spearman `σ`–error, por paciente | — | 0,83 [0,65, 0,91] | 0,85 [0,68, 0,93] | **0,89** [0,78, 0,94] |
| AUROC del 20 % peor | — | 0,87 [0,72, 0,98] | 0,86 [0,69, 0,97] | 0,84 [0,70, 0,95] |
| Cobertura al 95 %, sin recalibrar | — | 40 % | 41 % | **61 %** |
| La que tendría un método perfecto | — | 94 % | 93 % | 85 % |

- El ensemble mejora el *dose score* de la línea base en 33 de 40 pacientes (−0,127 Gy [−0,201, −0,063], p < 0,001). El *DVH score* no cambia con ningún método.
- La línea base es la mejor de las cinco semillas (media, 2,819 Gy), así que el ensemble compite con ventaja para ella.
- La `σ` de los tres se queda corta: hay que recalibrar.

### Recalibración en pacientes nuevos

La cobertura que da `evaluate` en validación es optimista, porque se ajusta y se mide con los mismos pacientes. Aquí cada paciente se mide con un factor ajustado con los otros 39. Cobertura en el cuerpo / PTV / órganos, en %:

| Método | Recalibración | 50 % | 80 % | 90 % | 95 % | Anchura al 95 % |
|---|---|---|---|---|---|---|
| MC Dropout | `conformal` | 51 / 44 / 44 | 82 / 79 / 79 | 92 / 91 / 92 | 97 / 97 / 98 | 18,0 Gy |
| | `scaling` | 63 / 58 / 57 | 85 / 82 / 83 | 92 / 90 / 91 | 95 / 94 / 95 | 14,9 Gy |
| TTA | `conformal` | 51 / 39 / 40 | 82 / 76 / 75 | 92 / 89 / 89 | 97 / 97 / 96 | 23,2 Gy |
| | `scaling` | 67 / 58 / 57 | 87 / 82 / 82 | 92 / 89 / 89 | 95 / 93 / 93 | 18,4 Gy |
| **Ensemble** | **`conformal`** | **51 / 49 / 45** | **82 / 86 / 80** | **92 / 95 / 92** | **97 / 99 / 98** | **21,3 Gy** |
| | `scaling` | 66 / 68 / 61 | 87 / 91 / 86 | 92 / 95 / 92 | 95 / 97 / 95 | 16,8 Gy |

- **Las dos recalibraciones funcionan al 95 %.** `conformal` acierta también en los demás niveles; `scaling` da un 66 % donde promete un 50 %, a cambio de intervalos un 21 % más estrechos.
- **Un 97 % es lo esperado con `conformal`,** por su corrección por número de pacientes ([SPEC-012](012-recalibracion.md)).
- Con el ensemble y `conformal`, ningún paciente queda por debajo del 90 %: el peor tiene un 94 %.
- **De dónde sale el margen de 93 a 99 %:** se simuló ajustar con 40 pacientes y medir en otros 100. Entre los tres métodos y las dos recalibraciones, el 95 % de las veces la cobertura cae entre el 92 y el 98,7 %; con el ensemble y `conformal`, entre el 96,4 y el 98,1 %.
- **Los intervalos son anchos:** unos ±10 Gy. Cubren lo que prometen, pero eso también dice cuánto se equivoca la red en algunos vóxeles.

### Qué puntuación y qué es error alto

AUROC según la definición de error alto:

| Método | Puntuación | 10 % peor | **20 % peor** | 30 % peor | Spearman con el *dose score* |
|---|---|---|---|---|---|
| MC Dropout | **Cuerpo** | 0,84 | **0,87** | 0,83 | 0,83 |
| | PTV y órganos | 0,81 | 0,89 | 0,71 | 0,53 |
| TTA | **Cuerpo** | 0,82 | **0,86** | 0,90 | 0,85 |
| | PTV y órganos | 0,83 | 0,83 | 0,73 | 0,66 |
| Ensemble | **Cuerpo** | 0,83 | **0,84** | 0,95 | 0,89 |
| | PTV y órganos | 0,66 | 0,62 | 0,79 | 0,57 |

- **La del cuerpo** ordena mejor a los pacientes con los tres métodos y es coherente con el *dose score*, que se mide en la misma zona.
- **La de los PTV y órganos** reacciona más cuando se desplaza un PTV (×1,29 frente a ×1,17 con el ensemble), así que se informa junto a las perturbaciones.
- **Se mantiene el 20 %,** el valor que proponía la guía antes de ver resultados. Con el 30 %, el ensemble saldría mejor; cambiarlo por eso sería elegir el criterio que favorece.

### Respuesta a las perturbaciones

Con la puntuación del cuerpo, cuánto crece la `σ` en el nivel máximo y su Spearman con el nivel:

| Perturbación | MC Dropout | TTA | Ensemble |
|---|---|---|---|
| Ruido en la TC | ×1,20 · 0,87 [0,77, 0,94] | ×1,37 · 0,97 [0,92, 1,00] | ×1,47 · 0,94 [0,87, 0,98] |
| Órganos borrados | ×1,14 · 0,75 [0,61, 0,87] | ×1,19 · 0,75 [0,61, 0,86] | ×1,51 · 0,91 [0,85, 0,95] |
| PTV desplazados | ×1,03 · 0,32 [0,08, 0,54] | ×1,08 · 0,59 [0,40, 0,76] | ×1,17 · 0,81 [0,66, 0,94] |

Los niveles se mantienen: la `σ` crece de forma gradual en todos.

### Número de pasadas de MC Dropout

| T | `σ` media (Gy) | Cambio medio por paciente frente a T = 30 | Spearman por paciente | AUROC |
|---|---|---|---|---|
| 5 | 0,629 | 8,2 % | 0,69 | 0,75 |
| 10 | 0,646 | 5,4 % | 0,78 | 0,84 |
| 20 | 0,660 | 2,0 % | 0,82 | 0,87 |
| **30** | **0,663** | — | **0,83** | **0,87** |
| 50 | 0,666 | 1,9 % | 0,83 | 0,88 |

A partir de 20 pasadas casi no cambia nada, así que se mantiene T = 30. El *dose score* es de 2,75 a 2,77 Gy en todos los casos.

### Por qué el ensemble como método principal

Es el que mejor predice la dosis, el que menos se equivoca en el tamaño de `σ`, el que mejor ordena a los pacientes por error y el que más reacciona a las perturbaciones. También es el único que pone a los dos pacientes con la médula anómala ([datos](../04-datos.md#dos-pacientes-con-la-médula-anómala)) entre los tres de más `σ`. En el AUROC los tres empatan. Cuesta cinco entrenamientos, 11,4 horas.

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-027 | Analizar la validación, fijar los umbrales y congelar | Ronald |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| **Un indicador trivial detecta igual de bien el 20 % peor.** La dosis media predicha, sin ninguna `σ`, da un AUROC de 0,84, como el ensemble | Se declara. La `σ` sí aporta al ordenar a todos los pacientes: su Spearman es de 0,89 frente a 0,63, y sigue en 0,82 al descontar la dosis media. Un AUROC mayor que 0,5 no basta para decir que la `σ` sea útil |
| Con 8 pacientes de error alto, el AUROC de validación es muy impreciso | En el test son 20. Se da siempre con su intervalo y junto al Spearman |
| La configuración y los umbrales se eligen con los mismos 40 pacientes | Los umbrales son valores redondos, fijados de antemano o con simulación, y no los que dan mejor resultado |
| La garantía de `conformal` supone que los pacientes de validación y de test se parecen, y PTV63 es más frecuente en validación ([datos](../04-datos.md#resultados-t-011)) | El criterio exige también un mínimo en los PTV |

## 9. Verificación

**La validación cumple todos los criterios** con el ensemble y `conformal`: cobertura del 97,4 % en el cuerpo, 98,9 % en los PTV y 97,9 % en los órganos, en pacientes que no se usaron para ajustar; AUROC de 0,84 [0,70, 0,95]; *dose score* mejor que la línea base y *DVH score* sin diferencia; y `σ` creciente con las tres perturbaciones. No es una prueba de que el test los vaya a cumplir.

| Evaluación | `run_id` |
|---|---|
| Línea base | `3abb015566214c6783e7a5621f18b01b` |
| MC Dropout | `ed2db68255d143fd914f71856b051b5b` |
| TTA | `afecef8648f0473a91a7b86a7a304a84` |
| Ensemble | `8e2e01891d3846468caf73c0ddffd569` |
| Ensemble con `conformal` | `99de60e677c84d398140181974e2b6ac` |
| Ensemble con `scaling` | `ec77ff192e974f039e253845265b90f2` |

Las tablas salen de `radoptima evaluate` y `radoptima report`, salvo la cobertura en pacientes nuevos, la simulación y los indicadores triviales, que se calcularon aparte con las mismas predicciones.

## 10. Referencias

- [ADR-009](../09-decisiones.md#adr-009), [ADR-014](../09-decisiones.md#adr-014) y [ADR-015](../09-decisiones.md#adr-015).
- [SPEC-003](003-perturbaciones.md), [SPEC-011](011-calidad-de-la-incertidumbre.md), [SPEC-012](012-recalibracion.md) y [SPEC-016](016-ajuste-de-la-linea-base.md).
- Guía, §4.2.1, §4.2.3 y §5.
