"""Contratos C1–C5: los datos que intercambian los módulos (ver `.sdd/03-contratos.md`).

Todos los objetos son inmutables: para cambiar uno se crea una copia con
`dataclasses.replace`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.sparse import csr_matrix


class Direction(StrEnum):
    """Sentido del límite de un criterio clínico."""

    AT_MOST = "<="
    AT_LEAST = ">="


class CriterionKind(StrEnum):
    """Un criterio duro debe cumplirse; uno blando es deseable."""

    HARD = "hard"
    SOFT = "soft"


class ObjectiveFunction(StrEnum):
    """Funciones objetivo admitidas. Todas son convexas (ADR-013)."""

    QUADRATIC_OVER = "quadratic_over"
    QUADRATIC_UNDER = "quadratic_under"
    QUADRATIC = "quadratic"
    MAX_DOSE = "max_dose"
    MEAN_DOSE = "mean_dose"
    SMOOTHNESS = "smoothness"

    @property
    def needs_dose(self) -> bool:
        """Indica si la función necesita una dosis objetivo o umbral."""
        return self not in (ObjectiveFunction.QUADRATIC, ObjectiveFunction.SMOOTHNESS)


_NUMBER = r"\d+(?:\.\d+)?"
_METRIC = re.compile(rf"Dmax|Dmean|D{_NUMBER}%|D{_NUMBER}cc|V{_NUMBER}Gy")


@dataclass(frozen=True)
class Prescription:
    """Dosis total (Gy), número de fracciones y PTV de referencia."""

    dose_gy: float
    fractions: int
    target: str

    def __post_init__(self) -> None:
        if self.dose_gy <= 0 or self.fractions <= 0:
            raise ValueError("La dosis prescrita y las fracciones deben ser positivas")


@dataclass(frozen=True, eq=False, kw_only=True)
class Structure:
    """Una estructura anatómica y sus vóxeles de optimización.

    `voxel_volumes_cc` da, para cada vóxel de `voxel_indices`, el volumen que pertenece a la
    estructura: los del borde le pertenecen solo en parte. `fraction_in_grid` es la parte de
    `volume_cc` que cae dentro de la zona donde se calcula la dosis.
    """

    name: str
    original_name: str
    voxel_indices: np.ndarray
    voxel_volumes_cc: np.ndarray
    volume_cc: float
    fraction_in_grid: float

    def __post_init__(self) -> None:
        volumes = self.voxel_volumes_cc
        if volumes.shape != self.voxel_indices.shape:
            raise ValueError(f"{self.name} necesita un volumen por vóxel")
        if not (np.isfinite(volumes).all() and (volumes > 0).all()):
            raise ValueError(f"{self.name} tiene vóxeles con un volumen no positivo")
        if not 0 <= self.fraction_in_grid <= 1:
            raise ValueError(f"`fraction_in_grid` de {self.name} debe estar entre 0 y 1")


@dataclass(frozen=True)
class Beam:
    """Un haz candidato y el rango `[first_beamlet, first_beamlet + num_beamlets)`."""

    beam_id: int
    gantry_deg: float
    couch_deg: float
    collimator_deg: float
    first_beamlet: int
    num_beamlets: int


@dataclass(frozen=True)
class ClinicalCriterion:
    """C2: un límite clínico sobre una métrica de una estructura."""

    structure: str
    metric: str
    threshold: float
    direction: Direction = Direction.AT_MOST
    kind: CriterionKind = CriterionKind.HARD
    priority: int = 1

    def __post_init__(self) -> None:
        if not _METRIC.fullmatch(self.metric):
            raise ValueError(f"Métrica desconocida: {self.metric!r}")
        if self.priority < 1:
            raise ValueError("La prioridad empieza en 1")


@dataclass(frozen=True)
class Objective:
    """Un término ponderado y convexo de la función objetivo."""

    function: ObjectiveFunction
    weight: float
    structure: str | None = None
    dose: float | None = None
    priority: int | None = None
    active: bool = True

    def __post_init__(self) -> None:
        if not (np.isfinite(self.weight) and self.weight > 0):
            raise ValueError("El peso debe ser finito y estrictamente positivo")
        if self.function.needs_dose != (self.dose is not None):
            expected = "necesita" if self.function.needs_dose else "no admite"
            raise ValueError(f"{self.function} {expected} una dosis")
        if (self.function is ObjectiveFunction.SMOOTHNESS) != (self.structure is None):
            raise ValueError("Solo `smoothness` se define sin estructura")


@dataclass(frozen=True)
class PlanParameters:
    """C3: los parámetros θ que decide el agente."""

    objectives: tuple[Objective, ...]
    beam_ids: tuple[int, ...] = ()


@dataclass(frozen=True, eq=False)
class Plan:
    """C4: el resultado de una optimización. Un fallo se informa en `status`."""

    fluence: np.ndarray
    dose: np.ndarray
    status: str
    solve_time_s: float
    iterations: int


@dataclass(frozen=True)
class Provenance:
    """De dónde sale un caso."""

    dataset: str
    version: str
    license: str
    source: str


@dataclass(frozen=True, eq=False)
class Case:
    """C1: todo lo necesario para optimizar y evaluar un paciente."""

    case_id: str
    site: str
    prescription: Prescription
    structures: Mapping[str, Structure]
    voxel_positions_mm: np.ndarray
    influence_matrix: csr_matrix
    beams: tuple[Beam, ...]
    criteria: tuple[ClinicalCriterion, ...]
    provenance: Provenance
    reference_plan: Plan | None = None
    reference_parameters: PlanParameters | None = None

    def __post_init__(self) -> None:
        voxels, beamlets = self.influence_matrix.shape
        if ":" not in self.case_id:
            raise ValueError("`case_id` debe tener la forma <dataset>:<id>")
        if beamlets != sum(beam.num_beamlets for beam in self.beams):
            raise ValueError("Los beamlets de los haces no coinciden con las columnas de la matriz")
        positions = self.voxel_positions_mm
        if positions.shape != (voxels, 3) or not np.isfinite(positions).all():
            raise ValueError("Cada vóxel necesita una posición (x, y, z) finita")
        for name, structure in self.structures.items():
            indices = structure.voxel_indices
            if indices.size and (indices.min() < 0 or indices.max() >= voxels):
                raise ValueError(f"{name} tiene vóxeles fuera de la matriz")
        missing = {criterion.structure for criterion in self.criteria} - set(self.structures)
        if missing:
            raise ValueError(f"Criterios sobre estructuras inexistentes: {sorted(missing)}")


@dataclass(frozen=True, eq=False)
class DVHCurve:
    """DVH acumulado: qué fracción del volumen recibe al menos cada dosis."""

    dose_gy: np.ndarray
    volume_fraction: np.ndarray


@dataclass(frozen=True, eq=False)
class Evaluation:
    """C5: la evaluación clínica de un plan."""

    dvh: Mapping[str, DVHCurve]
    metrics: Mapping[str, float]
    criteria_met: Mapping[str, bool]
    hard_violations: int
    score: float
