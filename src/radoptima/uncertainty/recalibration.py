"""Recalibración de `σ` (C5, T-024, SPEC-012): que un intervalo del 95 % cubra el 95 %.

Se parte del residuo normalizado, `|y − μ| / (σ + σ₀)`: cuántas veces mayor que `σ` fue el error. El
factor que cubre un nivel es un cuantil de esos residuos, con todos los pacientes pesando igual.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import ceil
from typing import Self

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from radoptima.contracts import DosePrediction, PatientSample, percent
from radoptima.evaluation.accuracy import require_reference

ROUNDING = 1e-9  # para no exigir un paciente o un vóxel de más por el redondeo


@dataclass(frozen=True, kw_only=True)
class Recalibrator(ABC):
    """Contrato C5. `fit` devuelve una copia ajustada; el original no cambia.

    `sigma_offset` es el margen `σ₀`, en Gy, que se suma a `σ` en la región válida. Sin él, ningún
    factor cubre los vóxeles con `σ` = 0. Al ser igual en todos, no cambia su orden.
    """

    sigma_offset: float
    calibration: Mapping[str, float] | None = None
    zero_std_fraction: float | None = None  # vóxeles con `σ` = 0 en los pacientes del ajuste

    def __post_init__(self) -> None:
        if self.sigma_offset < 0:
            raise ValueError(f"sigma_offset: {self.sigma_offset} es negativo")

    def fit(self, predictions: Iterable[DosePrediction], samples: Iterable[PatientSample]) -> Self:
        """Ajusta con pacientes de validación. Los lee de uno en uno: caben en memoria."""
        residuals, zeros = [], []
        for prediction, sample in zip(predictions, samples, strict=True):
            _require_validation(sample, prediction)
            region = sample.possible_dose_mask
            std = prediction.std_gy[region].astype(np.float64)
            error = np.abs(sample.dose_gy[region].astype(np.float64) - prediction.mean_gy[region])
            residuals.append(_normalized(error, std + self.sigma_offset))
            zeros.append(np.mean(std == 0))
        if not residuals:
            raise ValueError("No hay pacientes con los que ajustar")
        calibration = {**self._factors(residuals), "sigma_offset": self.sigma_offset}
        return replace(self, calibration=calibration, zero_std_fraction=float(np.mean(zeros)))

    def transform(self, prediction: DosePrediction, mask: NDArray[np.bool_]) -> DosePrediction:
        """Copia de la predicción con `σ` recalibrada. `mask` es la región válida del paciente."""
        if self.calibration is None:
            raise ValueError("La recalibración no está ajustada: llama antes a fit")
        _require_raw_uncertainty(prediction)
        scale = self.calibration.get("sigma_scale", 1.0)
        std = scale * (prediction.std_gy + self.sigma_offset) * mask  # fuera de la región, 0 (C3)
        return replace(prediction, std_gy=std, calibration=self.calibration)

    @abstractmethod
    def _factors(self, residuals: Sequence[NDArray[np.float32]]) -> dict[str, float]:
        """Lo que se guarda en `calibration`, a partir de los residuos de cada paciente."""


@dataclass(frozen=True, kw_only=True)
class SigmaScaling(Recalibrator):
    """Un solo factor para `σ`, con el que `μ ± z·σ` cubre `level` en validación.

    Los demás niveles solo quedan bien si los errores siguen una normal.
    """

    level: float

    def __post_init__(self) -> None:
        super().__post_init__()
        _require_level(self.level)

    def _factors(self, residuals: Sequence[NDArray[np.float32]]) -> dict[str, float]:
        normal_factor = norm.ppf((1 + self.level) / 2)
        return {"sigma_scale": float(covering_factor(residuals, self.level) / normal_factor)}


@dataclass(frozen=True, kw_only=True)
class Conformal(Recalibrator):
    """Un cuantil por nivel, sin suponer que los errores sigan una normal.

    En validación se busca algo más que el nivel, `level·(K + 1)/K` con `K` pacientes. Así, la
    cobertura media de un paciente nuevo es al menos `level` (*conformal risk control*).
    """

    levels: Sequence[float]

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.levels:
            raise ValueError("Faltan los niveles de los intervalos")
        for level in self.levels:
            _require_level(level)

    def _factors(self, residuals: Sequence[NDArray[np.float32]]) -> dict[str, float]:
        patients, highest = len(residuals), max(self.levels)
        needed = ceil(highest / (1 - highest) - ROUNDING)
        if patients < needed:
            raise ValueError(
                f"Para el nivel {highest} hacen falta al menos {needed} pacientes y hay {patients}"
            )
        return {
            f"q_{percent(level)}": covering_factor(residuals, level * (patients + 1) / patients)
            for level in self.levels
        }


def covering_factor(residuals: Sequence[NDArray[np.float32]], coverage: float) -> float:
    """El menor factor que cubre, de media entre los pacientes, esa fracción de sus vóxeles.

    `residuals` tiene los de cada paciente, ordenados. La búsqueda es por bisección entre números
    `float32`, así que el resultado es exacto, y evita ordenar juntos los vóxeles de todos.
    """

    def covers(factor: np.float32) -> bool:
        covered = [np.searchsorted(r, factor, side="right") / r.size for r in residuals]
        return np.mean(covered) >= coverage - ROUNDING

    low = np.float32(0)
    high = max(np.max(r, initial=0, where=np.isfinite(r)) for r in residuals)
    if covers(low):
        return 0.0
    if not covers(high):
        raise ValueError(
            f"Ningún factor cubre el {coverage:.1%} de los vóxeles, porque hay demasiados con "
            "incertidumbre 0. Sube calibrate.sigma_offset"
        )
    while low < (middle := np.float32((low + high) / 2)) < high:
        low, high = (low, middle) if covers(middle) else (middle, high)
    return float(high)


def _normalized(error: NDArray[np.float64], std: NDArray[np.float64]) -> NDArray[np.float32]:
    """`error / std`, ordenado. Con `std` = 0 es infinito, salvo que tampoco haya error."""
    ratio = np.where(error > 0, np.inf, 0.0)
    np.divide(error, std, out=ratio, where=std > 0)
    return np.sort(ratio.astype(np.float32))


def _require_validation(sample: PatientSample, prediction: DosePrediction) -> None:
    require_reference(sample, prediction)
    if sample.split != "validation":
        raise ValueError(
            f"{sample.patient_id} es de {sample.split}: solo se ajusta con validación (P7)"
        )
    _require_raw_uncertainty(prediction)


def _require_raw_uncertainty(prediction: DosePrediction) -> None:
    if prediction.std_gy is None:
        raise ValueError(f"{prediction.patient_id}: {prediction.method} no tiene incertidumbre")
    if prediction.calibration is not None:
        raise ValueError(f"{prediction.patient_id}: la predicción ya está recalibrada")


def _require_level(level: float) -> None:
    if not 0 < level < 1:
        raise ValueError(f"El nivel {level} no está entre 0 y 1")
