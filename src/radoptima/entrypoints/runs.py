"""Lo que comparten las etapas que se registran como una ejecución (C7)."""

from __future__ import annotations

import logging
import platform
import subprocess
from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from radoptima.contracts import OARS, PatientSample, load_sample
from radoptima.data.tensors import TensorSpec
from radoptima.tracking.mlflow_tracker import MlflowRunTracker

logger = logging.getLogger(__name__)

CONFIG, ENVIRONMENT = "config.yaml", "environment.txt"


def open_tracker(config: Mapping[str, Any]) -> MlflowRunTracker:
    """El registro de MLflow del experimento configurado."""
    return MlflowRunTracker(Path(config["paths"]["runs"]), config["experiment"]["name"])


def start_run(
    tracker: MlflowRunTracker, config: Mapping[str, Any], parent: Path, tags: Mapping[str, str]
) -> Path:
    """Abre la ejecución y crea su carpeta, con la configuración y el entorno dentro."""
    commit, clean = git_state()
    if not clean:
        logger.warning("Hay cambios sin commit: este resultado no se podrá reproducir")
    tracker.start_run(config, {**tags, "git_commit": commit, "git_clean": str(clean).lower()})
    folder = parent / tracker.run_id
    folder.mkdir(parents=True)
    text = yaml.safe_dump(dict(config), allow_unicode=True, sort_keys=False)
    (folder / CONFIG).write_text(text, encoding="utf-8", newline="\n")
    lines = "".join(f"{key}: {value}\n" for key, value in _environment(commit).items())
    (folder / ENVIRONMENT).write_text(lines, encoding="utf-8", newline="\n")
    tracker.log_artifact(folder / ENVIRONMENT)
    return folder


def read_yaml(path: Path) -> dict[str, Any]:
    """Lee la configuración o el entorno de una ejecución anterior."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def select(cls: type, values: Mapping[str, Any]) -> dict[str, Any]:
    """Los valores que necesita la clase de datos `cls`."""
    return {field.name: values[field.name] for field in fields(cls)}


def tensor_spec(config: Mapping[str, Any]) -> TensorSpec:
    """Las constantes de C2 de una configuración."""
    return TensorSpec(**select(TensorSpec, config["dataset"]))


def prepared_patients(config: Mapping[str, Any], split: str) -> list[Path]:
    """Los casos preparados de una partición; da un error si falta alguno."""
    folder = Path(config["paths"]["data"]) / "processed" / split
    patients = sorted(folder.glob("*.npz"))
    expected = config["dataset"]["splits"][split]
    if len(patients) != expected:
        raise ValueError(
            f"En {folder} hay {len(patients)} pacientes y deberían ser {expected}. "
            "Ejecuta antes radoptima prepare"
        )
    return patients


def saved_prediction(settings: Mapping[str, Any], run_id: str) -> tuple[Path, dict[str, Any]]:
    """Carpeta y configuración de una predicción guardada, con las rutas de ahora.

    Los datos y el método son los suyos, aunque la configuración haya cambiado después.
    """
    folder = Path(settings["paths"]["results"]) / "predictions" / run_id
    if not (folder / CONFIG).is_file():
        raise ValueError(f"No hay ninguna predicción en {folder}")
    return folder, read_yaml(folder / CONFIG) | {k: settings[k] for k in ("paths", "experiment")}


def recalibration(config: Mapping[str, Any]) -> str | None:
    """El método con el que se recalibró una predicción, o `None` si es la original."""
    return config["calibrate"]["method"] if "calibrate" in config else None


def predicted_patients(config: Mapping[str, Any], folder: Path) -> list[Path]:
    """Los casos preparados que tienen predicción; da un error si la predicción está a medias."""
    patients = prepared_patients(config, config["predict"]["split"])
    predicted = [path for path in patients if (folder / path.name).is_file()]
    missing = [
        path.stem
        for path in patients
        if path not in predicted and fits_every_level(load_sample(path), config)
    ]
    if missing:
        advice = f"Termínala con radoptima predict --resume {folder.name}"
        if recalibration(config):
            advice = "Es una recalibración cortada: repítela con radoptima calibrate"
        raise ValueError(f"La predicción está incompleta: faltan {', '.join(missing)}. {advice}")
    return predicted


def fits_every_level(sample: PatientSample, config: Mapping[str, Any]) -> bool:
    """La curva de una perturbación usa los mismos pacientes en todos sus niveles (SPEC-003)."""
    if config["predict"]["perturbation"] != "drop_oars":
        return True
    return sum(name in sample.structures for name in OARS) >= max(
        config["perturbation"]["drop_oars"]
    )


def choose_device(name: str) -> torch.device:
    """`auto` es la GPU si la hay."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cpu":
        logger.warning("Sin GPU: solo sirve para probar el código")
    return torch.device(name)


def git_state() -> tuple[str, bool]:
    """Commit actual y si el código coincide con él. Fuera de un repositorio, desconocido."""

    def git(*arguments: str) -> str:
        command = ["git", "-C", str(Path(__file__).parent), *arguments]
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()

    try:
        return git("rev-parse", "HEAD"), not git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        return "desconocido", False


def _environment(commit: str) -> dict[str, str | None]:
    return {
        "commit": commit,
        "python": platform.python_version(),
        "sistema": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }
