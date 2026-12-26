"""Análisis estadístico (T-026, SPEC-004): pruebas pareadas e intervalos de confianza.

Todas las funciones trabajan con **un valor por paciente**. Los vóxeles de un paciente no son
independientes: con un valor por vóxel, los intervalos saldrían falsamente estrechos.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import rankdata, wilcoxon

MAX_UNDEFINED_RESAMPLES = 0.05


@dataclass(frozen=True)
class PairedComparison:
    """Comparación de un método con la línea base. Las diferencias son método menos línea base."""

    n_patients: int
    median_difference: float
    effect_size: float
    p_value: float
    p_adjusted: float


@dataclass(frozen=True)
class Interval:
    """Valor de una métrica y su intervalo de confianza."""

    estimate: float
    low: float
    high: float
    level: float


def compare_to_baseline(
    scores: Mapping[str, ArrayLike], baseline: str
) -> dict[str, PairedComparison]:
    """Compara cada método con `baseline` y corrige los p-valores con Holm."""
    comparisons = {
        name: compare_paired(values, scores[baseline])
        for name, values in scores.items()
        if name != baseline
    }
    adjusted = holm([comparison.p_value for comparison in comparisons.values()])
    return {
        name: replace(comparison, p_adjusted=float(p_value))
        for (name, comparison), p_value in zip(comparisons.items(), adjusted, strict=True)
    }


def compare_paired(method: ArrayLike, baseline: ArrayLike) -> PairedComparison:
    """Prueba de Wilcoxon bilateral, pareada por paciente, y tamaño del efecto."""
    first, second = _paired(method, baseline)
    difference = first - second
    changed = difference[difference != 0]
    if changed.size == 0:
        effect_size, p_value = 0.0, 1.0
    else:
        ranks = rankdata(np.abs(changed))
        effect_size = float(np.sum(ranks * np.sign(changed)) / ranks.sum())
        p_value = float(wilcoxon(changed).pvalue)
    return PairedComparison(
        n_patients=difference.size,
        median_difference=float(np.median(difference)),
        effect_size=effect_size,
        p_value=p_value,
        p_adjusted=p_value,
    )


def holm(p_values: Sequence[float]) -> NDArray[np.float64]:
    """Corrige p-valores por comparaciones múltiples con el método de Holm."""
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    factors = values.size - np.arange(values.size)
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(factors * values[order]))
    return adjusted


def bootstrap_interval(
    statistic: Callable[..., float],
    *data: ArrayLike,
    level: float = 0.95,
    n_resamples: int = 5000,
    seed: int = 0,
) -> Interval:
    """Intervalo de confianza de `statistic(*data)`, remuestreando pacientes con reemplazo.

    Cada elemento de `data` tiene un valor por paciente, todos en el mismo orden.
    """
    if not 0 < level < 1:
        raise ValueError(f"level: {level} no está entre 0 y 1")
    arrays = _paired(*data)
    n_patients = arrays[0].size
    generator = np.random.default_rng(seed)
    resamples = np.empty(n_resamples)
    for index in range(n_resamples):
        chosen = generator.integers(n_patients, size=n_patients)
        resamples[index] = statistic(*(array[chosen] for array in arrays))

    # En un remuestreo la métrica puede no existir: por ejemplo, un AUROC sin casos positivos
    defined = np.isfinite(resamples)
    if 1 - defined.mean() > MAX_UNDEFINED_RESAMPLES:
        raise ValueError(
            f"La métrica no está definida en el {100 * (1 - defined.mean()):.0f} % de los "
            "remuestreos: hay muy pocos casos para dar un intervalo"
        )
    tail = (1 - level) / 2
    low, high = np.quantile(resamples[defined], [tail, 1 - tail])
    return Interval(float(statistic(*arrays)), float(low), float(high), level)


def _paired(*data: ArrayLike) -> tuple[NDArray[np.float64], ...]:
    arrays = tuple(np.asarray(values, dtype=float) for values in data)
    if not arrays or any(array.ndim != 1 or array.size == 0 for array in arrays):
        raise ValueError("Cada dato debe ser una lista no vacía, con un valor por paciente")
    if len({array.size for array in arrays}) > 1:
        raise ValueError(f"Hay distinto número de pacientes: {[array.size for array in arrays]}")
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("Hay valores que no son finitos")
    return arrays
