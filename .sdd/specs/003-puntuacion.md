# SPEC-003: Puntuación `S` de un plan

| Campo | Valor |
|---|---|
| Estado | `en revisión` |
| Autor(es) | Josué + Claude |
| Fecha | 2026-12-24 |
| Tareas | T-005 (definición), T-008 (implementación) |
| Contratos afectados | C5 |

## 1. Contexto y motivación

La búsqueda de pesos necesita una sola nota por plan para decidir cuál es mejor. Josué eligió medir cuánto gasta cada órgano de su dosis permitida ([ADR-014](../09-decisiones.md#adr-014)). Esta especificación fija la fórmula exacta.

## 2. Comportamiento esperado

**Entrada:** un caso (C1) con sus criterios clínicos (C2) y la dosis de un plan (C4). **Salida:** un número; más alto es mejor.

1. **Igualar la dosis en el tumor.** La dosis del plan se multiplica por un factor para que el 95 % del PTV reciba la prescripción (D95 = 100 %). Así, un plan no gana por irradiar menos el tumor.
2. **Medir cada criterio.** Para cada criterio `j` con límite, `u_j = 100 · valor_j / límite_j`. Un valor de 100 está justo en el límite; más de 100 lo incumple.
3. **Promediar por órgano.** `U_o` es la media de los `u_j` del órgano `o`. Después se promedian los órganos, para que uno con cuatro criterios no pese más que otro con uno.
4. **Castigar los incumplimientos.** Se suma el exceso de todos los criterios, incluidos los del tumor.

**S = 100 − media(U_o) − λ · Σ_j máx(0, u_j − 100,1), con λ = 1**

El margen de 0,1 puntos evita castigar el error numérico del solver.

**Ejemplo:** el recto tiene dos criterios, al 60 % y al 104 % de su límite, y la vejiga uno, al 50 %. La media por órgano es (82 + 50) / 2 = 66, el exceso es 3,9 y S = 100 − 66 − 3,9 = 30,1.

**Reglas de uso:**
- `S` solo compara planes del mismo paciente. Entre pacientes se compara la diferencia con la plantilla, `ΔS = S − S(plantilla)`.
- Los planes que se comparan deben calcularse con la misma matriz de influencia ([SPEC-002, 7.6](002-factibilidad.md#76-precio-de-la-matriz-dispersa)).
- `S` puede ser negativa: indica un plan con muchos incumplimientos.

### Criterios por sitio

Los límites (`limit`) de los criterios clínicos que PortPy asigna a cada protocolo; los objetivos deseables (`goal`) no se usan. Se omiten los criterios de estructuras que el paciente no tiene.

| Sitio | Protocolo de PortPy | Prescripción |
|---|---|---|
| Pulmón | `Lung_2Gy_30Fx` | 60 Gy en 30 fracciones |
| Próstata | `Prostate_26Fx` | 70,2 Gy en 26 fracciones |

## 3. Fuera de alcance

- La implementación, que corresponde a T-008.
- La complejidad de la fluencia, que se informa aparte.

## 4. Contratos afectados

[C5](../03-contratos.md#c5-evaluator) pasa a la v0.3: `score` queda definida por esta especificación.

## 5. Criterios de aceptación

- [ ] CA-1: el ejemplo de la sección 2 es un test y da 30,1.
- [ ] CA-2: multiplicar la dosis de un plan por una constante no cambia `S`.
- [ ] CA-3: aumentar la dosis en un órgano sin tocar el tumor nunca mejora `S`.
- [ ] CA-4: sobre los tres pacientes de T-004, el evaluador coincide con `scripts/t004_score.py` en cada criterio (diferencia menor que 0,1 puntos).

## 6. Plan técnico

Función pura en `domain`, sin dependencias de PortPy.

**Comprobado con los 192 planes de T-004** (64 por paciente):

| | Pulmón 10 | Próstata 1 | Próstata 2 |
|---|---|---|---|
| `S` de la plantilla | 45,9 | 20,0 | 0,0 |
| `S` del mejor plan | 48,0 | 21,1 | 7,6 |
| Desviación entre planes | 1,3 | 0,9 | 5,1 |
| Orden de los planes con λ = 0,5 y con λ = 2, frente a λ = 1 (Spearman) | 1,00 y 1,00 | 0,96 y 0,95 | 0,93 y 0,98 |

- **λ = 1** es estable: entre 0,5 y 2, el orden casi no cambia. Sin castigo sí cambia mucho (0,64 y 0,15 en próstata) y en próstata 2 ganaría un plan con 7 incumplimientos en vez de 4.
- **Promediar por órgano o por criterio no da lo mismo:** en pulmón, la correlación entre los dos órdenes es solo 0,74.

**Alternativas descartadas** ([ADR-014](../09-decisiones.md#adr-014)): la tarjeta clínica de PortPy, que se informa como medida secundaria en pulmón, y contar los criterios cumplidos.

## 7. Tareas

| ID | Tarea | Responsable |
|---|---|---|
| T-008 | Implementar el evaluador y sus tests | Sin asignar |
| T-025 | Comprobar ε en `S`; se propone 0,1 puntos | Sin asignar |

## 8. Riesgos

| Riesgo | Mitigación |
|---|---|
| La fórmula es nuestra y puede discutirse | Informar también de los criterios cumplidos, el DVH y, en pulmón, la tarjeta clínica |
| Un plan mal resuelto parece mejor o peor de lo que es: en próstata 2, quedarse a un 0,7 % del óptimo movió la media de los criterios 0,5 puntos | Exigir al solver rápido un error en `S` de 0,1 puntos o menos |
| Los criterios que tocan el tumor siempre están cerca de 100 y diluyen la mejora | Informar de `ΔS` y del detalle por órgano, no solo del total |

## 9. Verificación

Los tests CA-1 a CA-4 y la revisión del equipo en el pull request.

## 10. Referencias

- [SPEC-002](002-factibilidad.md), secciones 7.5 y 7.6.
- Criterios clínicos de [PortPy](https://github.com/PortPy-Project/PortPy).
