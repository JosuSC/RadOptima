"""Calidad de la incertidumbre (C6, T-023, SPEC-011): ¿`σ` avisa de dónde y cuándo falla `μ`?

Las métricas de vóxeles se calculan paciente a paciente y después se resumen: juntar los vóxeles
de todos puede inventar una relación que ningún paciente tiene, u ocultar la que sí hay.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm, rankdata, t

from radoptima.contracts import (
    OARS,
    TARGETS,
    DosePrediction,
    PatientSample,
    PatientUncertainty,
    RejectionCurve,
    ReliabilityCurve,
    percent,
)
from radoptima.evaluation.accuracy import require_reference
from radoptima.evaluation.statistics import Interval, bootstrap_interval

REJECTED = np.linspace(0, 0.99, 100)  # puntos de la curva de rechazo; descartar todo no tiene error
GROUPS = 20  # grupos de la curva de fiabilidad: cada uno, el 5 % de los vóxeles


@dataclass(frozen=True, eq=False)
class PerturbationResponse:
    """Cómo cambia `σ` en cada paciente (fila) al subir el nivel de una perturbación (columna)."""

    spearman: NDArray[np.float64]
    growth: NDArray[np.float64]


def evaluate_uncertainty(
    sample: PatientSample, prediction: DosePrediction, levels: Sequence[float]
) -> PatientUncertainty:
    """Mide la incertidumbre de una predicción en la región válida de su paciente."""
    require_reference(sample, prediction)
    scores = uncertainty_scores(sample, prediction)
    factors = {level: interval_factor(prediction, level) for level in levels}
    region = sample.possible_dose_mask
    std = prediction.std_gy[region].astype(np.float64)
    error = np.abs(sample.dose_gy[region].astype(np.float64) - prediction.mean_gy[region])
    correlation = spearman(std, error)
    if np.isnan(correlation):
        raise ValueError(
            f"{sample.patient_id}: Spearman no está definido, porque la incertidumbre o el error "
            "valen lo mismo en todos los vóxeles"
        )
    zones = _zones(sample)
    return PatientUncertainty(
        patient_id=sample.patient_id,
        n_voxels=error.size,
        dose_score=float(error.mean()),
        scores=scores,
        spearman_voxel=correlation,
        coverage={
            zone: {k: float(np.mean(error[mask] <= factors[k] * std[mask])) for k in levels}
            for zone, mask in zones.items()
        },
        interval_width={
            zone: {k: float(2 * factors[k] * std[mask].mean()) for k in levels}
            for zone, mask in zones.items()
        },
        rejection=rejection_curve(std, error),
        reliability=reliability_curve(std, error),
    )


def uncertainty_scores(sample: PatientSample, prediction: DosePrediction) -> dict[str, float]:
    """Puntuaciones del paciente: `σ` media en el cuerpo y en sus estructuras, en Gy.

    No usan la dosis de referencia, así que también valen para una entrada perturbada. En ese caso,
    `sample` es el paciente **original**: las zonas tienen que ser las mismas en todos los niveles.
    """
    if prediction.std_gy is None:
        raise ValueError(f"{sample.patient_id}: {prediction.method} no tiene incertidumbre")
    std = prediction.std_gy[sample.possible_dose_mask].astype(np.float64)
    scores = {"body": float(std.mean())}
    structures = _union(sample, TARGETS + OARS)
    if structures.any():
        scores["structures"] = float(std[structures].mean())
    return scores


def summarize_uncertainty(
    patients: Sequence[PatientUncertainty], high_error_fraction: float, resamples: int = 5000
) -> dict[str, Interval]:
    """Cada métrica en un conjunto de pacientes, con su intervalo de confianza del 95 %.

    `high_error_fraction` es la fracción de pacientes, los de peor *dose score*, que se quiere
    detectar. Las zonas y puntuaciones que faltan en un paciente se resumen con los demás.
    """
    if not patients:
        raise ValueError("No hay pacientes que resumir")
    values: dict[str, list[float]] = {}
    for patient in patients:
        for name, value in patient.metrics.items():
            values.setdefault(name, []).append(value)
    summary = {
        name: bootstrap_interval(np.mean, column, n_resamples=resamples)
        for name, column in values.items()
    }
    voxels = [patient.n_voxels for patient in patients]
    for level in patients[0].coverage["body"]:
        summary[f"coverage_{percent(level)}.pooled"] = bootstrap_interval(
            lambda coverage, weights: np.average(coverage, weights=weights),
            [patient.coverage["body"][level] for patient in patients],
            voxels,
            n_resamples=resamples,
        )
    for name in sorted({name for patient in patients for name in patient.scores}):
        scored = [patient for patient in patients if name in patient.scores]
        scores = [patient.scores[name] for patient in scored]
        errors = [patient.dose_score for patient in scored]
        summary |= {
            f"spearman_patient.{name}": bootstrap_interval(
                spearman, scores, errors, n_resamples=resamples
            ),
            f"auroc_high_error.{name}": bootstrap_interval(
                auroc, scores, high_error(errors, high_error_fraction), n_resamples=resamples
            ),
            f"ause_patient.{name}": bootstrap_interval(
                lambda score, error: rejection_curve(score, error).ause,
                scores,
                errors,
                n_resamples=resamples,
            ),
        }
    return summary


def interval_factor(prediction: DosePrediction, level: float) -> float:
    """El `k` del intervalo `μ ± k·σ`: el cuantil conformal, si lo hay, o el de la normal (C5)."""
    if not 0 < level < 1:
        raise ValueError(f"El nivel {level} no está entre 0 y 1")
    quantiles = {
        name: value
        for name, value in (prediction.calibration or {}).items()
        if name.startswith("q_")
    }
    if not quantiles:
        return float(norm.ppf((1 + level) / 2))
    name = f"q_{percent(level)}"
    if name not in quantiles:
        raise ValueError(f"{prediction.patient_id}: la recalibración no tiene {name}")
    return quantiles[name]


def reference_coverage(level: float, n_samples: int) -> float:
    """Cobertura de `μ ± z·σ` si la dosis real y las `n_samples` predicciones son equiparables.

    Con pocas predicciones queda por debajo de `level`, porque `μ` y `σ` se estiman mal. Supone que
    todas salen de la misma normal. Es una referencia, no un máximo: si las predicciones discrepan
    más de lo que se equivocan, la cobertura es mayor.
    """
    if n_samples < 2:
        raise ValueError("Hacen falta al menos 2 muestras")
    margin = norm.ppf((1 + level) / 2) / np.sqrt(1 + 1 / n_samples)
    return float(2 * t.cdf(margin, n_samples - 1) - 1)


def perturbation_response(levels: ArrayLike, scores: ArrayLike) -> PerturbationResponse:
    """Dice si `σ` sube con el nivel de una perturbación (`spearman`) y cuánto (`growth`).

    `scores` tiene una fila por paciente y una columna por nivel. `growth` es la puntuación de cada
    nivel dividida entre la del nivel 0, que es la entrada sin perturbar.
    """
    levels, scores = np.asarray(levels, dtype=float), np.asarray(scores, dtype=float)
    if scores.ndim != 2 or scores.shape[1] != levels.size:
        raise ValueError(f"scores: tiene forma {scores.shape} y hay {levels.size} niveles")
    if np.count_nonzero(levels == 0) != 1:
        raise ValueError("Falta el nivel 0, el de la entrada sin perturbar")
    clean = scores[:, levels == 0]
    if not (clean > 0).all():
        raise ValueError("La incertidumbre sin perturbar debe ser mayor que 0")
    return PerturbationResponse(
        spearman=np.array([spearman(levels, row) for row in scores]), growth=scores / clean
    )


def rejection_curve(uncertainty: ArrayLike, error: ArrayLike) -> RejectionCurve:
    """Error medio de lo que queda al descartar los casos, vóxeles o pacientes, más inciertos."""
    uncertainty, error = _checked_cases(uncertainty, error)
    if not error.any():
        raise ValueError("El error es 0 en todos los casos: no hay nada que ordenar")
    return RejectionCurve(
        fractions=REJECTED,
        error=_error_of_the_kept(uncertainty, error),
        ideal=_error_of_the_kept(error, error),
    )


def reliability_curve(
    uncertainty: ArrayLike, error: ArrayLike, groups: int = GROUPS
) -> ReliabilityCurve:
    """`σ` y error medios de los casos, ordenados por `σ` y repartidos en `groups` grupos iguales.

    Si `σ` acierta, los grupos con más `σ` tienen más error; y si además tiene el tamaño correcto
    y el error es normal, el error medio de cada grupo es `σ·√(2/π)`.
    """
    uncertainty, error = _checked_cases(uncertainty, error)
    edges = np.linspace(0, error.size, groups + 1)
    return ReliabilityCurve(
        std=np.diff(_accumulated(uncertainty, uncertainty, edges)) * groups / error.size,
        error=np.diff(_accumulated(uncertainty, error, edges)) * groups / error.size,
    )


def spearman(first: ArrayLike, second: ArrayLike) -> float:
    """Correlación de Spearman. `NaN` si uno de los dos es constante."""
    ranks = [rankdata(values) for values in (first, second)]
    if any(np.ptp(rank) == 0 for rank in ranks):
        return float("nan")
    return float(np.corrcoef(*ranks)[0, 1])


def auroc(score: ArrayLike, positive: ArrayLike) -> float:
    """Capacidad de `score` para separar los casos positivos. `NaN` si falta una de las clases.

    Es la fracción de pares positivo-negativo bien ordenados, contada con rangos: da lo mismo que
    scikit-learn y es mucho más rápido, y el *bootstrap* la repite miles de veces.
    """
    positive = np.asarray(positive, dtype=bool)
    n_positive = np.count_nonzero(positive)
    n_pairs = n_positive * (positive.size - n_positive)
    if n_pairs == 0:
        return float("nan")
    ranks = rankdata(score)[positive].sum() - n_positive * (n_positive + 1) / 2
    return float(ranks / n_pairs)


def high_error(errors: ArrayLike, fraction: float) -> NDArray[np.bool_]:
    """Marca la fracción de pacientes con mayor error; uno como mínimo."""
    if not 0 < fraction < 1:
        raise ValueError(f"La fracción {fraction} no está entre 0 y 1")
    errors = np.asarray(errors, dtype=float)
    worst = np.argsort(-errors, kind="stable")[: max(1, round(fraction * errors.size))]
    marked = np.zeros(errors.size, dtype=bool)
    marked[worst] = True
    return marked


def _error_of_the_kept(
    order_by: NDArray[np.float64], error: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Error medio de los casos con menor `order_by`, para cada fracción descartada."""
    kept = (1 - REJECTED) * error.size
    return _accumulated(order_by, error, kept) / kept


def _accumulated(
    order_by: NDArray[np.float64], values: NDArray[np.float64], counts: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Suma de `values` en los primeros casos según `order_by`, para cada número de casos.

    Los empates se reparten por igual, que es la media de todos los órdenes posibles. Hay muchos:
    `σ` es 0 donde todas las predicciones eran negativas y se recortaron.
    """
    order = np.argsort(order_by, kind="stable")
    accumulated = np.concatenate([[0], np.cumsum(values[order])])
    group_ends = np.flatnonzero(np.diff(order_by[order])) + 1
    known = np.concatenate([[0], group_ends, [values.size]])
    return np.interp(counts, known, accumulated[known])


def _checked_cases(
    uncertainty: ArrayLike, error: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    uncertainty, error = np.asarray(uncertainty, dtype=float), np.asarray(error, dtype=float)
    if uncertainty.shape != error.shape:
        raise ValueError(f"Hay distinto número de casos: {uncertainty.shape} y {error.shape}")
    if error.ndim != 1 or error.size == 0:
        raise ValueError("Hace falta una lista no vacía de casos")
    if not (np.isfinite(uncertainty).all() and np.isfinite(error).all()):
        raise ValueError("Hay valores que no son finitos")
    return uncertainty, error


def _zones(sample: PatientSample) -> Mapping[str, NDArray[np.bool_]]:
    """Las zonas en las que se mide la cobertura, dentro de la región válida."""
    zones = {
        "body": np.ones(np.count_nonzero(sample.possible_dose_mask), dtype=bool),
        "targets": _union(sample, TARGETS),
        "oars": _union(sample, OARS),
    }
    return {name: mask for name, mask in zones.items() if mask.any()}


def _union(sample: PatientSample, names: Sequence[str]) -> NDArray[np.bool_]:
    """Vóxeles de la región válida que están en alguna de esas estructuras."""
    region = sample.possible_dose_mask
    union = np.zeros(np.count_nonzero(region), dtype=bool)
    for name in names:
        if name in sample.structures:
            union |= sample.structures[name][region]
    return union
