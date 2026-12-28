"""Paciente sintético, diminuto y sin datos reales, y un registro de MLflow ya creado."""

import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from radoptima.contracts import PatientSample
from radoptima.tracking.mlflow_tracker import MlflowRunTracker

# Centro y radio de cada estructura, como fracción del lado del volumen. Como en C1, el primer eje
# va de delante a atrás y el segundo, de derecha a izquierda. Los PTV no se solapan
SPHERES = {
    "PTV70": ((0.40, 0.50, 0.50), 0.14),
    "PTV63": ((0.40, 0.50, 0.75), 0.10),
    "PTV56": ((0.40, 0.50, 0.25), 0.10),
    "Brainstem": ((0.65, 0.50, 0.80), 0.08),
    "SpinalCord": ((0.70, 0.50, 0.45), 0.08),
    "RightParotid": ((0.50, 0.25, 0.65), 0.08),
    "LeftParotid": ((0.50, 0.75, 0.65), 0.08),
    "Esophagus": ((0.60, 0.50, 0.20), 0.08),
    "Larynx": ((0.25, 0.50, 0.35), 0.08),
    "Mandible": ((0.20, 0.50, 0.65), 0.08),
}


def make_patient(
    size: int = 16, missing: tuple[str, ...] = (), seed: int = 0, **changes: object
) -> PatientSample:
    """Paciente de `size`³ vóxeles sin las estructuras `missing`; `changes` cambia campos."""
    generator = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(*[(np.arange(size) + 0.5) / size] * 3, indexing="ij"))

    def distance(center: tuple[float, float, float]) -> np.ndarray:
        return np.sqrt(((grid - np.reshape(center, (3, 1, 1, 1))) ** 2).sum(axis=0))

    body = distance((0.5, 0.5, 0.5)) < 0.48
    masks = {name: distance(center) < radius for name, (center, radius) in SPHERES.items()}
    dose = 70 * np.exp(-((distance(SPHERES["PTV70"][0]) / 0.35) ** 2)) * body
    fields = {
        "patient_id": f"pt_{seed}",
        "split": "train",
        "ct": np.where(body, 1024 + generator.normal(0, 30, body.shape), 0),
        "structures": {name: mask for name, mask in masks.items() if name not in missing},
        "possible_dose_mask": body,
        "voxel_size_mm": (3.5, 3.5, 2.0),
        "dose_gy": dose,
    }
    return PatientSample(**(fields | changes))


@pytest.fixture
def make_sample() -> Callable[..., PatientSample]:
    return make_patient


@pytest.fixture
def sample() -> PatientSample:
    return make_patient()


@pytest.fixture(scope="session")
def _mlflow_database(tmp_path_factory) -> Path:
    """Crear las tablas de MLflow tarda segundos: se hace una vez y cada test copia el archivo."""
    folder = tmp_path_factory.mktemp("mlflow")
    MlflowRunTracker(folder, "plantilla")
    return folder / "mlflow.db"


@pytest.fixture
def mlruns(tmp_path, _mlflow_database) -> Path:
    """Carpeta de MLflow vacía, propia de cada test."""
    folder = tmp_path / "mlruns"
    folder.mkdir()
    shutil.copy(_mlflow_database, folder)
    return folder


@pytest.fixture
def without_figures(monkeypatch) -> None:
    """Informes sin guardar las figuras, que tardan segundos: para los tests que no las miran."""
    monkeypatch.setattr("radoptima.reporting.report._save", lambda *_: None)
