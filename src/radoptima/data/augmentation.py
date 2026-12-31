"""Volteo, giro y traslación: al azar para entrenar (SPEC-007) y fijos para TTA (SPEC-010).

Los volúmenes llevan los tres ejes espaciales al final, `(…, x, y, z)`. El plano axial son los dos
primeros; el tercero es el de los cortes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from radoptima.data.tensors import CT_CHANNEL, TensorSpec


class TrainingCase(NamedTuple):
    """Lo que la red necesita de un paciente para aprender."""

    inputs: NDArray[np.float32]
    target: NDArray[np.float32]
    mask: NDArray[np.bool_]


@dataclass(frozen=True, kw_only=True)
class AugmentationSettings:
    """Cada transformación se aplica con probabilidad `probability`; 0 o `False` la desactiva."""

    probability: float
    flip_lr: bool
    flip_si: bool
    rotation_deg: float
    translation_vox: int


@dataclass(frozen=True, kw_only=True)
class SpatialTransform:
    """Una transformación concreta que se puede deshacer: volteo, giro y traslación, en orden."""

    flip_lr: bool = False
    rotation_deg: float = 0.0
    translation_vox: tuple[int, int, int] = (0, 0, 0)

    def apply_to_input(self, inputs: NDArray, spec: TensorSpec) -> NDArray:
        """Transforma el tensor de entrada de la red."""
        if self.flip_lr:
            inputs = mirror_input(inputs, spec)
        if self.rotation_deg:
            inputs = rotate_input(inputs, self.rotation_deg)
        return translate(inputs, self.translation_vox)

    def undo(self, output: NDArray[np.float32], spec: TensorSpec) -> NDArray[np.float32]:
        """Devuelve cada vóxel de la salida a su sitio.

        Los que la transformación sacó del volumen no tienen predicción: quedan como `NaN`.
        """
        restored = self._undo(output, spec)
        predicted = self._undo(np.ones_like(output), spec) > 0.999
        return np.where(predicted, restored, np.float32(np.nan))

    def _undo(self, volume: NDArray, spec: TensorSpec) -> NDArray:
        volume = translate(volume, [-shift for shift in self.translation_vox])
        if self.rotation_deg:
            volume = rotate(volume, -self.rotation_deg, smooth=True)
        return mirror(volume, spec) if self.flip_lr else volume


def augment(
    case: TrainingCase,
    spec: TensorSpec,
    settings: AugmentationSettings,
    generator: np.random.Generator,
) -> TrainingCase:
    """Transforma a la vez la entrada, la dosis y la región válida."""
    if settings.flip_lr and generator.random() < settings.probability:
        case = TrainingCase(
            mirror_input(case.inputs, spec), mirror(case.target, spec), mirror(case.mask, spec)
        )
    if settings.flip_si and generator.random() < settings.probability:
        # Cabeza-pies: ningún órgano cambia de canal, y los haces siguen en su plano
        case = TrainingCase(*(np.flip(volume, axis=-1) for volume in case))
    if settings.rotation_deg and generator.random() < settings.probability:
        angle = generator.uniform(-settings.rotation_deg, settings.rotation_deg)
        case = TrainingCase(
            rotate_input(case.inputs, angle),
            rotate(case.target, angle, smooth=True),
            rotate(case.mask, angle, smooth=False),
        )
    if settings.translation_vox and generator.random() < settings.probability:
        shift = _random_shift(case.mask, settings.translation_vox, generator)
        case = TrainingCase(*(translate(volume, shift) for volume in case))
    return case


def mirror(volume: NDArray, spec: TensorSpec) -> NDArray:
    """Intercambia izquierda y derecha en un volumen sin canales de órganos."""
    return np.flip(volume, axis=spec.mirror_axis - 3)


def mirror_input(inputs: NDArray, spec: TensorSpec) -> NDArray:
    """Voltea la entrada: la parótida derecha pasa a ser la izquierda, y al revés."""
    order = list(range(spec.n_channels))
    for right, left in spec.mirrored_pairs:
        i, j = spec.channel_of(right), spec.channel_of(left)
        order[i], order[j] = order[j], order[i]
    return mirror(inputs[order], spec)


def rotate_input(inputs: NDArray, angle_deg: float) -> NDArray:
    """Gira la entrada. Solo la TC se interpola: el resto de canales son máscaras."""
    rotated = rotate(inputs, angle_deg, smooth=False)
    rotated[CT_CHANNEL] = rotate(inputs[CT_CHANNEL], angle_deg, smooth=True)
    return rotated


def rotate(volume: NDArray, angle_deg: float, *, smooth: bool) -> NDArray:
    """Gira en el plano axial, del primer eje hacia el segundo. Lo que entra de fuera vale 0.

    Con `smooth` interpola de forma lineal; si no, copia el vóxel más cercano.
    """
    x, y = _origin(volume.shape[-3:-1], np.deg2rad(angle_deg))
    if not smooth:
        return _take(volume, np.rint(x).astype(int), np.rint(y).astype(int))
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    dx, dy = ((x - x0)[..., np.newaxis], (y - y0)[..., np.newaxis])
    corners = (
        (x0, y0, (1 - dx) * (1 - dy)),
        (x0 + 1, y0, dx * (1 - dy)),
        (x0, y0 + 1, (1 - dx) * dy),
        (x0 + 1, y0 + 1, dx * dy),
    )
    return sum(_take(volume, i, j) * weight.astype(volume.dtype) for i, j, weight in corners)


def translate(volume: NDArray, shift: Sequence[int]) -> NDArray:
    """Desplaza un número entero de vóxeles en cada eje. Lo que entra de fuera vale 0."""
    moved = np.zeros_like(volume)
    origin = tuple(slice(max(0, -s), min(n, n - s)) for s, n in _pairs(shift, volume))
    destination = tuple(slice(max(0, s), min(n, n + s)) for s, n in _pairs(shift, volume))
    moved[(..., *destination)] = volume[(..., *origin)]
    return moved


def _pairs(shift: Sequence[int], volume: NDArray) -> list[tuple[int, int]]:
    return list(zip(shift, volume.shape[-3:], strict=True))


def _random_shift(mask: NDArray, limit: int, generator: np.random.Generator) -> tuple[int, ...]:
    """Un desplazamiento al azar que no saca del volumen ningún vóxel de la región válida."""
    shift = []
    for axis in (-3, -2, -1):
        others = tuple(other for other in range(-mask.ndim, 0) if other != axis)
        occupied = np.flatnonzero(mask.any(axis=others))
        low = max(-limit, -int(occupied[0]))
        high = min(limit, mask.shape[axis] - 1 - int(occupied[-1]))
        shift.append(int(generator.integers(low, high, endpoint=True)))
    return tuple(shift)


def _origin(shape: tuple[int, ...], angle: float) -> tuple[NDArray, NDArray]:
    """De qué punto del volumen original viene cada vóxel del plano girado."""
    center_x, center_y = (shape[0] - 1) / 2, (shape[1] - 1) / 2
    x, y = np.meshgrid(
        np.arange(shape[0]) - center_x, np.arange(shape[1]) - center_y, indexing="ij"
    )
    cos, sin = np.cos(angle), np.sin(angle)
    return cos * x + sin * y + center_x, cos * y - sin * x + center_y


def _take(volume: NDArray, x: NDArray, y: NDArray) -> NDArray:
    """Copia columnas enteras de cortes; fuera del volumen, 0."""
    size_x, size_y = volume.shape[-3:-1]
    outside = (x < 0) | (x >= size_x) | (y < 0) | (y >= size_y)
    taken = volume[..., x.clip(0, size_x - 1), y.clip(0, size_y - 1), :]
    taken[..., outside, :] = 0
    return taken
