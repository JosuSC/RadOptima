"""Perturbaciones de la entrada para las pruebas fuera de distribución (T-022, SPEC-003).

Solo cambian la entrada: la dosis de referencia y la región válida no se tocan. Los niveles están
anidados: subir el nivel agrava la misma perturbación, no genera otra al azar.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Mapping
from dataclasses import replace
from types import MappingProxyType

import numpy as np

from radoptima.contracts import OARS, TARGETS, PatientSample

Perturbation = Callable[[PatientSample, float, np.random.Generator], PatientSample]


def perturb(sample: PatientSample, kind: str, level: float, seed: int = 0) -> PatientSample:
    """Aplica al paciente la perturbación `kind` con intensidad `level` (0 no cambia nada)."""
    if kind not in PERTURBATIONS:
        raise ValueError(f"kind: «{kind}» no es una de {tuple(PERTURBATIONS)}")
    if level < 0:
        raise ValueError(f"level: {level} es negativo")
    if level == 0:
        return sample
    # Cada paciente tiene su propio azar. `hash` no sirve: cambia en cada ejecución de Python
    generator = np.random.default_rng([seed, zlib.crc32(sample.patient_id.encode())])
    return PERTURBATIONS[kind](sample, level, generator)


def _add_ct_noise(
    sample: PatientSample, level: float, generator: np.random.Generator
) -> PatientSample:
    noise = generator.standard_normal(sample.ct.shape, dtype=np.float32)
    return replace(sample, ct=sample.ct + np.float32(level) * noise)


def _drop_oars(
    sample: PatientSample, level: float, generator: np.random.Generator
) -> PatientSample:
    present = [name for name in OARS if name in sample.structures]
    if level != int(level) or level > len(present):
        raise ValueError(
            f"level: no se pueden borrar {level} órganos de {sample.patient_id}, "
            f"que tiene {len(present)}"
        )
    dropped = set(generator.permutation(present)[: int(level)])
    kept = {name: mask for name, mask in sample.structures.items() if name not in dropped}
    return replace(sample, structures=kept)


def _shift_targets(
    sample: PatientSample, level: float, generator: np.random.Generator
) -> PatientSample:
    angle = generator.uniform(0, 2 * np.pi)
    direction = np.array([np.cos(angle), np.sin(angle), 0.0])  # el tercer eje es el de los cortes
    offset = np.rint(level * direction / np.array(sample.voxel_size_mm)).astype(int)
    structures = dict(sample.structures)
    for name in TARGETS:
        if name not in structures:
            continue
        shifted = _translate(structures[name], offset) & sample.possible_dose_mask
        if not shifted.any():
            raise ValueError(
                f"level: con {level} mm, {name} de {sample.patient_id} sale de la región válida"
            )
        structures[name] = shifted
    return replace(sample, structures=structures)


def _translate(mask: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Desplaza una máscara; lo que sale por un borde se pierde y no entra por el otro."""
    voxels = np.argwhere(mask) + offset
    inside = ((voxels >= 0) & (voxels < mask.shape)).all(axis=1)
    moved = np.zeros_like(mask)
    moved[tuple(voxels[inside].T)] = True
    return moved


PERTURBATIONS: Mapping[str, Perturbation] = MappingProxyType(
    {"ct_noise": _add_ct_noise, "drop_oars": _drop_oars, "shift_targets": _shift_targets}
)
