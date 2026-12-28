"""Contratos C1, C3 y C6: los tipos de datos que comparten los módulos (solo NumPy).

No importa ninguna otra capa del paquete (ver `.sdd/03-contratos.md`).
"""

from radoptima.contracts.metrics import (
    CohortAccuracy,
    PatientAccuracy,
    PatientUncertainty,
    RejectionCurve,
    ReliabilityCurve,
    percent,
)
from radoptima.contracts.storage import (
    load_prediction,
    load_sample,
    save_prediction,
    save_sample,
)
from radoptima.contracts.types import (
    OARS,
    SPLITS,
    STRUCTURES,
    TARGETS,
    DosePrediction,
    PatientSample,
)

__all__ = [
    "OARS",
    "SPLITS",
    "STRUCTURES",
    "TARGETS",
    "CohortAccuracy",
    "DosePrediction",
    "PatientAccuracy",
    "PatientSample",
    "PatientUncertainty",
    "RejectionCurve",
    "ReliabilityCurve",
    "load_prediction",
    "load_sample",
    "percent",
    "save_prediction",
    "save_sample",
]
