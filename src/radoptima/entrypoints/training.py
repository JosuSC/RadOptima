"""Etapa `train`: une la configuración, los datos, la red, el bucle y el registro (SPEC-009)."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from radoptima.data.augmentation import AugmentationSettings
from radoptima.entrypoints import runs
from radoptima.models import Checkpoint, UNet3D, load_checkpoint
from radoptima.seeding import seed_everything
from radoptima.tracking.protocol import RunTracker
from radoptima.training import LAST, EpochReport, TrainingSettings, fit

logger = logging.getLogger(__name__)

# Opciones que la configuración nombra y que por ahora solo tienen un valor programado
ONLY_OPTIONS = {
    "loss": "l1",
    "optimizer": "adam",
    "scheduler": "cosine",
    "select_by": "validation_dose_score",
}


def start_training(settings: DictConfig) -> str:
    """Empieza un entrenamiento y devuelve su `run_id`."""
    config = _checked(OmegaConf.to_container(settings, resolve=True))
    seed_everything(config["seed"])
    architecture = {key: value for key, value in config["model"].items() if key != "name"}
    model = UNet3D(**architecture).to(runs.choose_device(config["train"]["device"]))
    channels = runs.tensor_spec(config).n_channels
    if architecture["in_channels"] != channels:
        raise ValueError(
            f"model.in_channels es {architecture['in_channels']} y el tensor tiene {channels}"
        )
    patients = _patients(config)
    tracker = runs.open_tracker(config)
    checkpoints = Path(config["paths"]["checkpoints"])
    folder = runs.start_run(tracker, config, checkpoints, {"stage": "train"})
    return _run(tracker, config, model, patients, folder)


def resume_training(settings: DictConfig, run_id: str) -> str:
    """Continúa un entrenamiento cortado, con la configuración con la que empezó."""
    folder = Path(settings.paths.checkpoints) / run_id
    if not (folder / LAST).is_file():
        raise ValueError(f"No hay nada que continuar en {folder}: falta {LAST}")
    config = _checked(runs.read_yaml(folder / runs.CONFIG))
    checkpoint = load_checkpoint(folder / LAST, runs.choose_device(config["train"]["device"]))
    patients = _patients(config)
    tracker = runs.open_tracker(config)
    tracker.resume_run(run_id, {"git_commit_resumed": runs.git_state()[0]})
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
    logger.info("Ejecución %s en %s", run_id, next(model.parameters()).device)
    try:
        for report in fit(
            model,
            patients["train"],
            patients["validation"],
            runs.tensor_spec(config),
            AugmentationSettings(**train["augment"]),
            TrainingSettings(**runs.select(TrainingSettings, {**train, "seed": config["seed"]})),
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


def _checked(config: dict[str, Any]) -> dict[str, Any]:
    train = config["train"]
    if train["epochs"] is None:
        raise ValueError("Falta el número de épocas: añade, por ejemplo, train.epochs=100")
    for name, only in ONLY_OPTIONS.items():
        if train[name] != only:
            raise ValueError(f"train.{name}: «{train[name]}» no está programado, solo «{only}»")
    return config


def _patients(config: Mapping[str, Any]) -> dict[str, list[Path]]:
    """Pacientes de entrenamiento y validación. El test ni se mira (P7)."""
    return {split: runs.prepared_patients(config, split) for split in ("train", "validation")}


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
