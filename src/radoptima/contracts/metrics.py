"""Resultados de las métricas de exactitud (C6). Los errores están en Gy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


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
