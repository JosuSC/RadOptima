"""Etapa `train`: une la configuración, los datos, la red, el bucle y el registro (SPEC-009)."""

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
from omegaconf import DictConfig, OmegaConf

from radoptima.data.augmentation import AugmentationSettings
from radoptima.data.tensors import TensorSpec
from radoptima.models import Checkpoint, UNet3D, load_checkpoint
from radoptima.seeding import seed_everything
from radoptima.tracking.mlflow_tracker import MlflowRunTracker
from radoptima.tracking.protocol import RunTracker
from radoptima.training import LAST, EpochReport, TrainingSettings, fit

logger = logging.getLogger(__name__)

CONFIG = "config.yaml"
# Opciones que la configuración nombra y que por ahora solo tienen un valor programado
ONLY_OPTIONS = {
    "loss": "l1",
    "optimizer": "adam",
    "scheduler": "cosine",
    "select_by": "validation_dose_score",
}


def start_training(settings: DictConfig) -> str:
    """Empieza un entrenamiento y devuelve su `run_id`."""
    config = _checked(settings)
    model_config = {key: value for key, value in config["model"].items() if key != "name"}
    seed_everything(config["seed"])
    model = UNet3D(**model_config).to(_device(config))
    _require_channels(model, _tensor_spec(config))
    patients = _patients(config)

    tracker = _tracker(config)
    commit, clean = _git_state()
    if not clean:
        logger.warning("Hay cambios sin commit: este resultado no se podrá reproducir")
    tags = {"stage": "train", "git_commit": commit, "git_clean": str(clean).lower()}
    tracker.start_run(config, tags)
    folder = _folder(config, tracker.run_id)
    folder.mkdir(parents=True)
    (folder / CONFIG).write_text(OmegaConf.to_yaml(config), encoding="utf-8", newline="\n")
    environment = folder / "environment.txt"
    environment.write_text(_environment(), encoding="utf-8", newline="\n")
    tracker.log_artifact(environment)
    return _run(tracker, config, model, patients, folder)


def resume_training(settings: DictConfig, run_id: str) -> str:
    """Continúa un entrenamiento cortado, con la configuración con la que empezó."""
    folder = Path(settings.paths.checkpoints) / run_id
    if not (folder / LAST).is_file():
        raise ValueError(f"No hay nada que continuar en {folder}: falta {LAST}")
    config = _checked(OmegaConf.load(folder / CONFIG))
    checkpoint = load_checkpoint(folder / LAST, _device(config))
    patients = _patients(config)
    tracker = _tracker(config)
    tracker.resume_run(run_id, {"git_commit_resumed": _git_state()[0]})
    return _run(tracker, config, checkpoint.model, patients, folder, checkpoint)


def _run(
    tracker: RunTracker,
    config: Mapping[str, Any],
    model: UNet3D,
    patients: Mapping[str, list[Path]],
    folder: Path,
    resume: Checkpoint | None = None,
) -> str:
    """Entrena, registra cada época y cierra la ejecución con su estado final."""
    train = config["train"]
    run_id = tracker.run_id
    hyperparameters = TrainingSettings(**_select(TrainingSettings, {**train, **config}))
    logger.info("Ejecución %s en %s", run_id, next(model.parameters()).device)
    try:
        for report in fit(
            model,
            patients["train"],
            patients["validation"],
            _tensor_spec(config),
            AugmentationSettings(**train["augment"]),
            hyperparameters,
            folder,
            resume,
        ):
            tracker.log_metrics(_metrics(report), step=report.epoch)
            logger.info("%s", _summary(report, train["epochs"]))
    except KeyboardInterrupt:
        tracker.end_run("KILLED")
        logger.warning("Cortado. Para continuar: radoptima train --resume %s", run_id)
        raise
    except Exception:
        tracker.end_run("FAILED")
        raise
    tracker.end_run("FINISHED")
    return run_id


def _checked(settings: DictConfig) -> dict[str, Any]:
    config = OmegaConf.to_container(settings, resolve=True)
    train = config["train"]
    if train["epochs"] is None:
        raise ValueError("Falta el número de épocas: añade, por ejemplo, train.epochs=100")
    for name, only in ONLY_OPTIONS.items():
        if train[name] != only:
            raise ValueError(f"train.{name}: «{train[name]}» no está programado, solo «{only}»")
    return config


def _select(cls: type, values: Mapping[str, Any]) -> dict[str, Any]:
    return {field.name: values[field.name] for field in fields(cls)}


def _tensor_spec(config: Mapping[str, Any]) -> TensorSpec:
    return TensorSpec(**_select(TensorSpec, config["dataset"]))


def _require_channels(model: UNet3D, spec: TensorSpec) -> None:
    expected = model.architecture["in_channels"]
    if expected != spec.n_channels:
        raise ValueError(f"model.in_channels es {expected} y el tensor tiene {spec.n_channels}")


def _patients(config: Mapping[str, Any]) -> dict[str, list[Path]]:
    """Casos preparados de entrenamiento y validación. El test ni se mira (P7)."""
    processed = Path(config["paths"]["data"]) / "processed"
    patients = {}
    for split in ("train", "validation"):
        patients[split] = sorted((processed / split).glob("*.npz"))
        expected = config["dataset"]["splits"][split]
        if len(patients[split]) != expected:
            raise ValueError(
                f"En {processed / split} hay {len(patients[split])} pacientes y deberían ser "
                f"{expected}. Ejecuta antes radoptima prepare"
            )
    return patients


def _device(config: Mapping[str, Any]) -> torch.device:
    name = config["train"]["device"]
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cpu":
        logger.warning("Sin GPU: solo sirve para probar el código")
    return torch.device(name)


def _tracker(config: Mapping[str, Any]) -> MlflowRunTracker:
    return MlflowRunTracker(Path(config["paths"]["runs"]), config["experiment"]["name"])


def _folder(config: Mapping[str, Any], run_id: str) -> Path:
    return Path(config["paths"]["checkpoints"]) / run_id


def _metrics(report: EpochReport) -> dict[str, float]:
    metrics = {
        "train_loss": report.train_loss,
        "learning_rate": report.learning_rate,
        "epoch_seconds": report.seconds,
    }
    if report.peak_memory_gb is not None:
        metrics["gpu_memory_gb"] = report.peak_memory_gb
    if report.validation is not None:
        metrics["validation_dose_score"] = report.validation.dose_score
        metrics["validation_dvh_score"] = report.validation.dvh_score
        metrics["best_validation_dose_score"] = report.best_dose_score
        for name, error in report.validation.dvh_errors.items():
            metrics[f"validation_dvh/{name}"] = error
    return metrics


def _summary(report: EpochReport, epochs: int) -> str:
    parts = [f"Época {report.epoch}/{epochs}", f"pérdida {report.train_loss:.4f}"]
    if report.validation is not None:
        parts.append(
            f"validación: dose {report.validation.dose_score:.3f} Gy "
            f"(mejor {report.best_dose_score:.3f}), DVH {report.validation.dvh_score:.3f} Gy"
        )
    parts.append(f"{report.seconds:.0f} s")
    if report.peak_memory_gb is not None:
        parts.append(f"{report.peak_memory_gb:.1f} GB")
    return " | ".join(parts)


def _git_state() -> tuple[str, bool]:
    """Commit actual y si el código coincide con él. Fuera de un repositorio, desconocido."""

    def git(*arguments: str) -> str:
        command = ["git", "-C", str(Path(__file__).parent), *arguments]
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()

    try:
        return git("rev-parse", "HEAD"), not git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        return "desconocido", False


def _environment() -> str:
    lines = {
        "python": platform.python_version(),
        "sistema": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }
    return "".join(f"{name}: {value}\n" for name, value in lines.items())
