"""Un paciente (C1) y una predicción de dosis con su incertidumbre (C3).

Se validan al crearlos y después no se pueden modificar: para cambiar uno se crea una copia con
`dataclasses.replace`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

TARGETS = ("PTV70", "PTV63", "PTV56")
OARS = (
    "Brainstem",
    "SpinalCord",
    "RightParotid",
    "LeftParotid",
    "Esophagus",
    "Larynx",
    "Mandible",
)
STRUCTURES = TARGETS + OARS
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True, kw_only=True, eq=False)
class PatientSample:
    """C1: todo lo que se sabe de un paciente. Las estructuras que faltan no aparecen."""

    patient_id: str
    split: str
    ct: NDArray[np.float32]
    structures: Mapping[str, NDArray[np.bool_]]
    possible_dose_mask: NDArray[np.bool_]
    voxel_size_mm: tuple[float, float, float]
    dose_gy: NDArray[np.float32] | None = None

    def __post_init__(self) -> None:
        if self.split not in SPLITS:
            raise ValueError(f"split: «{self.split}» no es una de {SPLITS}")
        if len(self.voxel_size_mm) != 3 or not all(size > 0 for size in self.voxel_size_mm):
            raise ValueError(f"voxel_size_mm: {self.voxel_size_mm} no son tres tamaños positivos")
        unknown = set(self.structures) - set(STRUCTURES)
        if unknown:
            raise ValueError(f"structures: nombres desconocidos {sorted(unknown)}")

        ct = _volume("ct", self.ct)
        mask = _mask("possible_dose_mask", self.possible_dose_mask, ct.shape)
        structures = {
            name: _mask(f"structures[{name}]", self.structures[name], ct.shape)
            for name in STRUCTURES
            if name in self.structures
        }
        dose = None if self.dose_gy is None else _volume("dose_gy", self.dose_gy, ct.shape)
        if dose is not None and dose.min() < 0:
            raise ValueError("dose_gy: hay dosis negativas")
        _set(
            self,
            ct=ct,
            possible_dose_mask=mask,
            structures=MappingProxyType(structures),
            dose_gy=dose,
            voxel_size_mm=tuple(float(size) for size in self.voxel_size_mm),
        )

    @property
    def missing_structures(self) -> tuple[str, ...]:
        """Estructuras que este paciente no tiene."""
        return tuple(name for name in STRUCTURES if name not in self.structures)

    @property
    def voxel_volume_cc(self) -> float:
        """Volumen de un vóxel en cm³."""
        return float(np.prod(self.voxel_size_mm)) / 1000


@dataclass(frozen=True, kw_only=True, eq=False)
class DosePrediction:
    """C3: la dosis predicha (μ) y su incertidumbre (σ), en Gy. Fuera de la región válida, 0."""

    patient_id: str
    method: str
    n_samples: int
    mean_gy: NDArray[np.float32]
    std_gy: NDArray[np.float32] | None = None
    calibration: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        if self.n_samples < 1:
            raise ValueError(f"n_samples: {self.n_samples} no es positivo")
        if (self.n_samples > 1) != (self.std_gy is not None):
            raise ValueError("std_gy: hace falta con varias muestras, y solo entonces")
        mean = _volume("mean_gy", self.mean_gy)
        std = None if self.std_gy is None else _volume("std_gy", self.std_gy, mean.shape)
        if std is not None and std.min() < 0:
            raise ValueError("std_gy: hay desviaciones negativas")
        calibration = self.calibration
        if calibration is not None:
            calibration = MappingProxyType({key: float(calibration[key]) for key in calibration})
        _set(self, mean_gy=mean, std_gy=std, calibration=calibration)


def _set(instance: object, **values: object) -> None:
    for name, value in values.items():
        object.__setattr__(instance, name, value)


def _volume(name: str, array: NDArray, shape: tuple[int, ...] | None = None) -> NDArray[np.float32]:
    volume = _read_only(np.asarray(array, dtype=np.float32))
    _check_shape(name, volume, shape)
    if not np.isfinite(volume).all():
        raise ValueError(f"{name}: hay valores que no son finitos")
    return volume


def _mask(name: str, array: NDArray, shape: tuple[int, ...]) -> NDArray[np.bool_]:
    mask = np.asarray(array)
    if mask.dtype != np.bool_:
        raise ValueError(f"{name}: es {mask.dtype} y debe ser bool")
    _check_shape(name, mask, shape)
    if not mask.any():
        raise ValueError(f"{name}: la máscara está vacía")
    return _read_only(mask)


def _check_shape(name: str, array: NDArray, shape: tuple[int, ...] | None) -> None:
    if array.ndim != 3:
        raise ValueError(f"{name}: tiene {array.ndim} dimensiones y debe tener 3")
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name}: tiene forma {array.shape} y debe tener {shape}")


def _read_only(array: NDArray) -> NDArray:
    view = array.view()
    view.flags.writeable = False
    return view
