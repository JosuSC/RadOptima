"""Carga de OpenKBP: de los CSV originales a `PatientSample` (T-009, SPEC-005).

Cada CSV guarda solo los vóxeles que no son 0: su índice en la rejilla, en orden C, y su valor. En
las máscaras el valor está vacío.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from radoptima.contracts import STRUCTURES, PatientSample, save_sample
from radoptima.data.fetch import patient_folder

logger = logging.getLogger(__name__)


def load_patient(folder: Path, split: str, grid: Sequence[int]) -> PatientSample:
    """Lee un paciente de su carpeta de OpenKBP. Las estructuras sin archivo no aparecen."""
    try:
        return PatientSample(
            patient_id=folder.name,
            split=split,
            ct=_read_volume(folder / "ct.csv", grid),
            dose_gy=_read_volume(folder / "dose.csv", grid),
            possible_dose_mask=_read_mask(folder / "possible_dose_mask.csv", grid),
            structures={
                name: _read_mask(folder / f"{name}.csv", grid)
                for name in STRUCTURES
                if (folder / f"{name}.csv").is_file()
            },
            voxel_size_mm=tuple(np.loadtxt(folder / "voxel_dimensions.csv")),
        )
    except ValueError as error:
        raise ValueError(f"{folder.name} ({split}): {error}") from error


def prepare_openkbp(
    raw: Path, processed: Path, splits: Mapping[str, int], grid: Sequence[int]
) -> None:
    """Guarda cada paciente en `processed/<split>/<patient_id>.npz` y salta los ya guardados."""
    folders = {split: _patient_folders(raw, split, expected) for split, expected in splits.items()}
    for split, patients in folders.items():
        paths = {folder: processed / split / f"{folder.name}.npz" for folder in patients}
        pending = [folder for folder in patients if not paths[folder].is_file()]
        logger.info("%s: %d pacientes, faltan %d", split, len(patients), len(pending))
        for folder in pending:
            save_sample(load_patient(folder, split, grid), paths[folder])


def _patient_folders(raw: Path, split: str, expected: int) -> list[Path]:
    folders = sorted((raw / patient_folder(split)).glob("pt_*"))
    if len(folders) != expected:
        raise ValueError(f"{split}: hay {len(folders)} pacientes y deberían ser {expected}")
    return folders


def _read_volume(path: Path, grid: Sequence[int]) -> NDArray[np.float32]:
    table = pd.read_csv(path, index_col=0)
    return _fill(path, table.index.to_numpy(), table["data"].to_numpy(np.float32), grid)


def _read_mask(path: Path, grid: Sequence[int]) -> NDArray[np.bool_]:
    indices = pd.read_csv(path, usecols=[0]).iloc[:, 0].to_numpy()
    return _fill(path, indices, np.ones(len(indices), dtype=np.bool_), grid)


def _fill(path: Path, indices: NDArray, values: NDArray, grid: Sequence[int]) -> NDArray:
    if indices.dtype.kind != "i":
        raise ValueError(f"{path.name}: está vacío o tiene índices que no son enteros")
    size = math.prod(grid)
    # Un índice negativo no fallaría al asignar: NumPy empieza a contar desde el final
    if indices.min() < 0 or indices.max() >= size:
        raise ValueError(f"{path.name}: hay índices fuera de la rejilla {tuple(grid)}")
    volume = np.zeros(size, dtype=values.dtype)
    volume[indices] = values
    return volume.reshape(grid)
