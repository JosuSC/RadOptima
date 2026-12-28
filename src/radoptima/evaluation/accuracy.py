"""Métricas oficiales de OpenKBP: *dose score* y *DVH score* (C6, T-013, SPEC-008)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from radoptima.contracts import (
    TARGETS,
    CohortAccuracy,
    DosePrediction,
    PatientAccuracy,
    PatientSample,
)

HOTTEST_VOLUME_MM3 = 100  # 0,1 cm³
TARGET_PERCENTILES = {"D99": 1, "D95": 5, "D1": 99}


def evaluate_accuracy(sample: PatientSample, prediction: DosePrediction) -> PatientAccuracy:
    """Compara una predicción con la dosis de referencia de su paciente."""
    require_reference(sample, prediction)
    region = sample.possible_dose_mask
    reference = sample.dose_gy.astype(np.float64)
    predicted = prediction.mean_gy.astype(np.float64)
    expected, obtained = dvh_metrics(reference, sample), dvh_metrics(predicted, sample)
    return PatientAccuracy(
        patient_id=sample.patient_id,
        dose_score=float(np.abs(reference - predicted)[region].mean()),
        dvh_errors={name: abs(expected[name] - obtained[name]) for name in expected},
    )


def require_reference(sample: PatientSample, prediction: DosePrediction) -> None:
    """Da un error si la predicción es de otro paciente o no hay dosis con la que compararla."""
    if prediction.patient_id != sample.patient_id:
        raise ValueError(f"La predicción es de {prediction.patient_id}, no de {sample.patient_id}")
    if sample.dose_gy is None:
        raise ValueError(f"{sample.patient_id} no tiene dosis de referencia")


def dvh_metrics(dose_gy: NDArray, sample: PatientSample) -> dict[str, float]:
    """Métricas DVH de cada estructura presente, en Gy.

    Como en el código oficial, se usa la estructura entera, también si una parte queda fuera de la
    región válida.
    """
    metrics = {}
    hottest_voxels = max(1, np.round(HOTTEST_VOLUME_MM3 / np.prod(sample.voxel_size_mm)))
    for structure, mask in sample.structures.items():
        dose = dose_gy[mask]
        if structure in TARGETS:
            for name, percentile in TARGET_PERCENTILES.items():
                metrics[f"{structure}.{name}"] = float(np.percentile(dose, percentile))
        else:
            metrics[f"{structure}.mean"] = float(dose.mean())
            hottest = max(0, 100 - hottest_voxels / dose.size * 100)
            metrics[f"{structure}.D0.1cc"] = float(np.percentile(dose, hottest))
    return metrics


def dvh_curve(dose_gy: NDArray, mask: NDArray[np.bool_], doses: NDArray) -> NDArray[np.float64]:
    """Curva DVH: porcentaje del volumen de la estructura que recibe al menos cada dosis."""
    values = np.sort(dose_gy[mask])
    if values.size == 0:
        raise ValueError("La estructura no tiene vóxeles")
    return 100 * (1 - np.searchsorted(values, doses, side="left") / values.size)


def summarize_accuracy(patients: Sequence[PatientAccuracy]) -> CohortAccuracy:
    """Resume un conjunto. El *DVH score* oficial promedia los errores de todos juntos."""
    if not patients:
        raise ValueError("No hay pacientes que resumir")
    errors: dict[str, list[float]] = {}
    for patient in patients:
        for name, error in patient.dvh_errors.items():
            errors.setdefault(name, []).append(error)
    return CohortAccuracy(
        n_patients=len(patients),
        dose_score=float(np.mean([patient.dose_score for patient in patients])),
        dvh_score=float(np.mean(np.concatenate(list(errors.values())))),
        dvh_errors={name: float(np.mean(values)) for name, values in errors.items()},
    )
