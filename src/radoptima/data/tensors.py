"""Tensor de entrada de la red y paso de su salida a Gy (C2, T-010, SPEC-007)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from radoptima.contracts import PatientSample

CT_CHANNEL = 0
TARGETS_CHANNEL = 1


@dataclass(frozen=True, kw_only=True)
class TensorSpec:
    """Constantes de C2. Sus valores están en `configs/dataset/openkbp.yaml`."""

    ct_clip: Sequence[float]
    dose_scale_gy: float
    targets: Mapping[str, float]
    oars: Sequence[str]
    mirror_axis: int
    mirrored_pairs: Sequence[Sequence[str]]

    @property
    def n_channels(self) -> int:
        """La TC, el mapa de PTV y un canal por órgano."""
        return 2 + len(self.oars)

    def channel_of(self, oar: str) -> int:
        """Canal de un órgano de riesgo."""
        return 2 + list(self.oars).index(oar)


def build_input(sample: PatientSample, spec: TensorSpec) -> NDArray[np.float32]:
    """Los canales de C2, `(canales, x, y, z)`. El canal de un órgano que falta queda en 0."""
    channels = np.zeros((spec.n_channels, *sample.ct.shape), dtype=np.float32)
    low, high = spec.ct_clip
    channels[CT_CHANNEL] = (np.clip(sample.ct, low, high) - low) / (high - low)
    # De menor a mayor prescripción: si dos PTV comparten un vóxel, queda la mayor
    for name, prescription in sorted(spec.targets.items(), key=lambda item: item[1]):
        if name in sample.structures:
            channels[TARGETS_CHANNEL][sample.structures[name]] = prescription / spec.dose_scale_gy
    for name in spec.oars:
        if name in sample.structures:
            channels[spec.channel_of(name)] = sample.structures[name]
    return channels


def build_target(sample: PatientSample, spec: TensorSpec) -> NDArray[np.float32]:
    """La dosis normalizada que debe predecir la red, `(1, x, y, z)`."""
    if sample.dose_gy is None:
        raise ValueError(f"{sample.patient_id} no tiene dosis de referencia")
    return (sample.dose_gy / np.float32(spec.dose_scale_gy))[np.newaxis]


def restore_dose(
    output: NDArray[np.float32], sample: PatientSample, spec: TensorSpec
) -> NDArray[np.float32]:
    """Pasa a Gy la salida de la red, `(x, y, z)`: sin negativos y 0 fuera de la región válida."""
    dose = np.maximum(output, 0) * np.float32(spec.dose_scale_gy)
    return np.where(sample.possible_dose_mask, dose, np.float32(0))
