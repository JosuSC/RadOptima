"""Los métodos que estiman la incertidumbre (C4, T-018 a T-020, SPEC-010).

Todos obtienen varias dosis del mismo paciente y miden cuánto discrepan. Cada clase solo dice de
dónde salen esas dosis; `combine` calcula la media y la desviación, igual para todas.
"""

from __future__ import annotations

import zlib
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from torch import nn

from radoptima.contracts import DosePrediction, PatientSample
from radoptima.data.augmentation import SpatialTransform
from radoptima.data.tensors import TensorSpec, build_input, restore_dose
from radoptima.models import UNet3D, run_network
from radoptima.seeding import derive_seed, seed_everything


@dataclass(frozen=True)
class DoseNetwork:
    """Una red entrenada, con la normalización y la precisión con las que se entrenó."""

    model: UNet3D
    spec: TensorSpec
    half_precision: bool

    def run(self, inputs: NDArray[np.float32]) -> NDArray[np.float32]:
        """Una pasada. No cambia el modo de la red."""
        return run_network(self.model, inputs, half_precision=self.half_precision)


class UncertaintyMethod(ABC):
    """Contrato C4. `name` es el que se guarda en las predicciones."""

    name: str

    @abstractmethod
    def doses(self, sample: PatientSample) -> Iterator[NDArray[np.float32]]:
        """Las dosis que se combinan, en Gy. `NaN` donde una de ellas no tiene predicción."""

    def predict(self, sample: PatientSample) -> DosePrediction:
        """Predice la dosis de un paciente y su incertidumbre."""
        return combine(sample, self.name, self.doses(sample))


class Deterministic(UncertaintyMethod):
    """La línea base: una pasada con el dropout apagado."""

    name = "deterministic"

    def __init__(self, network: DoseNetwork) -> None:
        self._network = network

    def doses(self, sample: PatientSample) -> Iterator[NDArray[np.float32]]:
        """Una sola dosis."""
        network = self._network
        network.model.eval()
        yield restore_dose(network.run(build_input(sample, network.spec)), sample, network.spec)


class MCDropout(UncertaintyMethod):
    """Varias pasadas de la misma red con solo el dropout activo."""

    name = "mc_dropout"

    def __init__(self, network: DoseNetwork, samples: int, seed: int) -> None:
        if not _dropout_layers(network.model):
            raise ValueError("La red no tiene dropout: todas las pasadas darían lo mismo")
        self._network = network
        self._samples = samples
        self._seed = seed

    def doses(self, sample: PatientSample) -> Iterator[NDArray[np.float32]]:
        """Una dosis por pasada. Dependen de la semilla y del paciente, no del orden."""
        network = self._network
        inputs = build_input(sample, network.spec)
        network.model.eval()  # la normalización sigue así en todas las pasadas
        for layer in _dropout_layers(network.model):
            layer.train()
        try:
            seed_everything(derive_seed(self._seed, zlib.crc32(sample.patient_id.encode())))
            for _ in range(self._samples):
                yield restore_dose(network.run(inputs), sample, network.spec)
        finally:
            network.model.eval()


class TTA(UncertaintyMethod):
    """Una pasada por transformación de la entrada, que se deshace en la salida."""

    name = "tta"

    def __init__(self, network: DoseNetwork, transforms: Sequence[SpatialTransform]) -> None:
        self._network = network
        self._transforms = tuple(transforms)

    def doses(self, sample: PatientSample) -> Iterator[NDArray[np.float32]]:
        """Una dosis por transformación, ya en la posición original."""
        network = self._network
        inputs = build_input(sample, network.spec)
        network.model.eval()
        for transform in self._transforms:
            output = network.run(transform.apply_to_input(inputs, network.spec))
            yield restore_dose(transform.undo(output, network.spec), sample, network.spec)


class Ensemble(UncertaintyMethod):
    """Junta las dosis de varios miembros, que son métodos: uno por red entrenada."""

    def __init__(self, members: Sequence[UncertaintyMethod], name: str = "ensemble") -> None:
        self._members = tuple(members)
        self.name = name

    def doses(self, sample: PatientSample) -> Iterator[NDArray[np.float32]]:
        """Las dosis de cada miembro, una detrás de otra."""
        for member in self._members:
            yield from member.doses(sample)


def combine(
    sample: PatientSample, method: str, doses: Iterable[NDArray[np.float32]]
) -> DosePrediction:
    """Media y desviación (con `N − 1`) de cada vóxel. Con una sola dosis no hay desviación."""
    region = sample.possible_dose_mask
    values = np.stack([dose[region] for dose in doses]).astype(np.float64)
    n_samples = len(values)
    predicted = np.isfinite(values).sum(axis=0)
    if predicted.min() < min(n_samples, 2):
        raise ValueError(f"{sample.patient_id}: hay vóxeles con menos de dos predicciones")

    def rebuild(voxels: NDArray[np.float64]) -> NDArray[np.float32]:
        volume = np.zeros(region.shape, dtype=np.float32)
        volume[region] = voxels
        return volume

    return DosePrediction(
        patient_id=sample.patient_id,
        method=method,
        n_samples=n_samples,
        mean_gy=rebuild(np.nanmean(values, axis=0)),
        std_gy=rebuild(np.nanstd(values, axis=0, ddof=1)) if n_samples > 1 else None,
    )


def one_at_a_time(
    flip_lr: bool, rotation_deg: Sequence[float], translation_vox: Sequence[Sequence[int]]
) -> list[SpatialTransform]:
    """La identidad, cada giro y cada traslación por separado y, con `flip_lr`, todas volteadas."""
    return [
        SpatialTransform(flip_lr=flip, rotation_deg=angle, translation_vox=tuple(shift))
        for flip in ([False, True] if flip_lr else [False])
        for angle, shift in [
            (0.0, (0, 0, 0)),
            *((angle, (0, 0, 0)) for angle in rotation_deg),
            *((0.0, shift) for shift in translation_vox),
        ]
    ]


def _dropout_layers(model: nn.Module) -> list[nn.Module]:
    return [layer for layer in model.modules() if isinstance(layer, nn.Dropout3d)]
