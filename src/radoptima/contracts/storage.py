"""Guardado en disco de pacientes (C1) y predicciones (C3), en `.npz` comprimido."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from radoptima.contracts.types import DosePrediction, PatientSample

_STRUCTURE = "structure_"


def save_sample(sample: PatientSample, path: Path) -> None:
    """Guarda un paciente completo."""
    arrays = {
        "ct": sample.ct,
        "possible_dose_mask": sample.possible_dose_mask,
        **{_STRUCTURE + name: mask for name, mask in sample.structures.items()},
    }
    if sample.dose_gy is not None:
        arrays["dose_gy"] = sample.dose_gy
    details = {
        "patient_id": sample.patient_id,
        "split": sample.split,
        "voxel_size_mm": sample.voxel_size_mm,
    }
    _write(path, arrays, details)


def load_sample(path: Path, *, include_dose: bool = True) -> PatientSample:
    """Lee un paciente y permite omitir la dosis cuando no debe evaluarse."""
    arrays, details = _read(path, include_dose=include_dose)
    return PatientSample(
        patient_id=details["patient_id"],
        split=details["split"],
        voxel_size_mm=tuple(details["voxel_size_mm"]),
        ct=arrays["ct"],
        possible_dose_mask=arrays["possible_dose_mask"],
        structures={
            key.removeprefix(_STRUCTURE): array
            for key, array in arrays.items()
            if key.startswith(_STRUCTURE)
        },
        dose_gy=arrays.get("dose_gy"),
    )


def save_prediction(prediction: DosePrediction, mask: NDArray[np.bool_], path: Path) -> None:
    """Guarda una predicción: solo los vóxeles de la región válida `mask` (R-10)."""
    arrays = {"mask": np.asarray(mask)}
    volumes = {"mean_gy": prediction.mean_gy, "std_gy": prediction.std_gy}
    for name, volume in volumes.items():
        if volume is None:
            continue
        if volume.shape != mask.shape:
            raise ValueError(f"{name}: tiene forma {volume.shape} y la máscara, {mask.shape}")
        if volume[~mask].any():
            raise ValueError(f"{name}: hay valores distintos de 0 fuera de la región válida")
        arrays[name] = volume[mask]
    details = {
        "patient_id": prediction.patient_id,
        "method": prediction.method,
        "n_samples": prediction.n_samples,
        "calibration": prediction.calibration and dict(prediction.calibration),
    }
    _write(path, arrays, details)


def load_prediction(path: Path) -> DosePrediction:
    """Lee una predicción guardada con `save_prediction` y reconstruye los volúmenes."""
    arrays, details = _read(path)
    mask = arrays["mask"]

    def rebuild(name: str) -> NDArray[np.float32] | None:
        if name not in arrays:
            return None
        volume = np.zeros(mask.shape, dtype=np.float32)
        volume[mask] = arrays[name]
        return volume

    return DosePrediction(mean_gy=rebuild("mean_gy"), std_gy=rebuild("std_gy"), **details)


def _write(path: Path, arrays: dict[str, NDArray], details: dict[str, object]) -> None:
    """Escribe en un archivo temporal y lo renombra: un corte nunca deja un archivo a medias."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as file:
            np.savez_compressed(file, details=np.array(json.dumps(details)), **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read(path: Path, *, include_dose: bool = True) -> tuple[dict[str, NDArray], dict]:
    with np.load(path, allow_pickle=False) as file:
        arrays = {
            name: file[name]
            for name in file.files
            if name != "details" and (include_dose or name != "dose_gy")
        }
        details = json.loads(str(file["details"]))
    return arrays, details
