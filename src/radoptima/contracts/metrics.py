"""Resultados de las métricas (C6): exactitud y calidad de la incertidumbre. Todo en Gy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class PatientAccuracy:
    """Exactitud de una predicción. `dvh_errors` va por métrica, como `LeftParotid.mean`."""

    patient_id: str
    dose_score: float
    dvh_errors: Mapping[str, float]

    @property
    def dvh_score(self) -> float:
        """Error medio de las métricas DVH de este paciente."""
        return float(np.mean(list(self.dvh_errors.values())))


@dataclass(frozen=True)
class CohortAccuracy:
    """Exactitud en un conjunto de pacientes, como la calcula el desafío OpenKBP."""

    n_patients: int
    dose_score: float
    dvh_score: float
    dvh_errors: Mapping[str, float]


@dataclass(frozen=True, eq=False)
class RejectionCurve:
    """Error medio de lo que queda al descartar una fracción de los casos: los más inciertos.

    La curva ideal descarta los de mayor error real: ninguna incertidumbre puede bajar más.
    """

    fractions: NDArray[np.float64]
    error: NDArray[np.float64]
    ideal: NDArray[np.float64]

    @property
    def ause(self) -> float:
        """Área entre la curva y la ideal, dividida entre el error total. 0 es lo mejor."""
        return self._area_over_ideal(self.error)

    @property
    def random_ause(self) -> float:
        """El `ause` de descartar al azar, que no cambia el error medio. Hay que quedar debajo."""
        return self._area_over_ideal(np.full_like(self.ideal, self.ideal[0]))

    def _area_over_ideal(self, error: NDArray[np.float64]) -> float:
        gap = (error - self.ideal) / self.ideal[0]
        return float(np.sum((gap[1:] + gap[:-1]) / 2 * np.diff(self.fractions)))


@dataclass(frozen=True, eq=False)
class ReliabilityCurve:
    """`σ` y error medios de los casos, repartidos en grupos iguales de menor a mayor `σ`."""

    std: NDArray[np.float64]
    error: NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class PatientUncertainty:
    """Calidad de la incertidumbre de una predicción.

    `coverage` e `interval_width` van por zona (`body`, `targets` y `oars`) y por nivel; una zona
    sin vóxeles no aparece. `scores` son las puntuaciones de incertidumbre del paciente.
    """

    patient_id: str
    n_voxels: int
    dose_score: float
    scores: Mapping[str, float]
    spearman_voxel: float
    coverage: Mapping[str, Mapping[float, float]]
    interval_width: Mapping[str, Mapping[float, float]]
    rejection: RejectionCurve
    reliability: ReliabilityCurve

    @property
    def metrics(self) -> dict[str, float]:
        """Cada métrica con su nombre, como `coverage_95.targets`, para tablas y resúmenes."""
        named = {f"score.{name}": score for name, score in self.scores.items()}
        named["spearman_voxel"] = self.spearman_voxel
        named["ause"] = self.rejection.ause
        named["random_ause"] = self.rejection.random_ause
        for metric, zones in (("coverage", self.coverage), ("interval_width", self.interval_width)):
            for zone, values in zones.items():
                suffix = "" if zone == "body" else f".{zone}"
                named |= {f"{metric}_{percent(k)}{suffix}": value for k, value in values.items()}
        return named


def percent(level: float) -> str:
    """Nivel de un intervalo como aparece en los nombres: 0,95 es `95`."""
    return f"{100 * level:g}"
