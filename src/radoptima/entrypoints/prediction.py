"""Etapa `predict`: aplica un método de incertidumbre a una partición (SPEC-010)."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

from radoptima.contracts import OARS, PatientSample, load_sample, save_prediction
from radoptima.data.perturbations import perturb
from radoptima.entrypoints import runs
from radoptima.models import load_checkpoint
from radoptima.tracking.protocol import RunTracker
from radoptima.training import BEST
from radoptima.uncertainty import (
    TTA,
    Deterministic,
    DoseNetwork,
    Ensemble,
    MCDropout,
    UncertaintyMethod,
    one_at_a_time,
)

logger = logging.getLogger(__name__)

ENSEMBLES = ("ensemble", "bagging")
# Lo único que puede cambiar entre los miembros de un ensemble, además de la semilla
FREE_TRAINING_OPTIONS = ("device", "workers")


def start_prediction(settings: DictConfig) -> str:
    """Predice todos los pacientes de una partición y devuelve el `run_id`."""
    config = _checked(OmegaConf.to_container(settings, resolve=True))
    trainings = _trainings(config)
    # La red ve los datos como en su entrenamiento, aunque la configuración haya cambiado después
    config = {key: value for key, value in config.items() if key != "train"}
    config |= {"dataset": trainings[0]["dataset"], "model": trainings[0]["model"]}
    method = _build_method(config, trainings)
    patients = runs.prepared_patients(config, config["predict"]["split"])
    tags = {"stage": "predict", "parent_runs": ",".join(config["predict"]["runs"])}
    tracker = runs.open_tracker(config)
    folder = runs.start_run(tracker, config, _predictions(config), tags)
    return _run(tracker, config, method, patients, folder)


def resume_prediction(settings: DictConfig, run_id: str) -> str:
    """Continúa una predicción cortada: salta los pacientes ya guardados."""
    folder = Path(settings.paths.results) / "predictions" / run_id
    if not (folder / runs.CONFIG).is_file():
        raise ValueError(f"No hay nada que continuar en {folder}")
    config = _checked(runs.read_yaml(folder / runs.CONFIG))
    method = _build_method(config, _trainings(config))
    patients = runs.prepared_patients(config, config["predict"]["split"])
    tracker = runs.open_tracker(config)
    tracker.resume_run(run_id, {"git_commit_resumed": runs.git_state()[0]})
    return _run(tracker, config, method, patients, folder)


def _run(
    tracker: RunTracker,
    config: Mapping[str, Any],
    method: UncertaintyMethod,
    patients: Sequence[Path],
    folder: Path,
) -> str:
    run_id = tracker.run_id
    on_gpu = torch.cuda.is_available()
    logger.info("Ejecución %s: %s en %d pacientes", run_id, method.name, len(patients))
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    seconds, skipped = [], 0
    try:
        for number, path in enumerate(patients, start=1):
            target = folder / path.name
            if target.is_file():
                continue
            sample = load_sample(path)
            if not _fits_every_level(sample, config):
                skipped += 1
                continue
            start = time.perf_counter()
            prediction = method.predict(_perturbed(sample, config))
            seconds.append(time.perf_counter() - start)
            save_prediction(prediction, sample.possible_dose_mask, target)
            logger.info("%d/%d %s: %.1f s", number, len(patients), path.stem, seconds[-1])
        if skipped:
            logger.warning("%d pacientes no llegan al nivel máximo y quedan fuera", skipped)
        metrics = {"n_patients": len(patients) - skipped, "n_skipped": skipped}
        if seconds:
            metrics["seconds_per_patient"] = sum(seconds) / len(seconds)
        if on_gpu:
            metrics["gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
        tracker.log_metrics(metrics)
    except KeyboardInterrupt:
        tracker.end_run("KILLED")
        logger.warning("Cortado. Para continuar: radoptima predict --resume %s", run_id)
        raise
    except Exception:
        tracker.end_run("FAILED")
        raise
    tracker.end_run("FINISHED")
    return run_id


def _checked(config: dict[str, Any]) -> dict[str, Any]:
    predict = config["predict"]
    if not predict["runs"]:
        raise ValueError("Falta el modelo: añade predict.runs=[<run_id>] de un entrenamiento")
    if predict["split"] not in config["dataset"]["splits"]:
        raise ValueError(f"predict.split: «{predict['split']}» no es una partición")
    if predict["split"] == "test" and not predict["final_test"]:
        raise ValueError(
            "El test solo se usa en la ejecución final (T-029, P7). "
            "Si es esta, añade predict.final_test=true"
        )
    kind, level = predict["perturbation"], predict["level"]
    if (kind is None) != (level is None):
        raise ValueError("predict.perturbation y predict.level van juntos")
    if kind is not None and level not in config["perturbation"].get(kind, []):
        raise ValueError(f"{kind}={level} no está en configs/perturbation")
    return config


def _trainings(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """La configuración de cada entrenamiento, comprobando que se pueden usar juntos."""
    run_ids, uncertainty = config["predict"]["runs"], config["uncertainty"]
    method = uncertainty["method"]
    expected = uncertainty["members"] if method in ENSEMBLES else 1
    if len(run_ids) != expected:
        raise ValueError(
            f"{method} necesita {expected} modelos y predict.runs tiene {len(run_ids)}"
        )
    folders = [Path(config["paths"]["checkpoints"]) / run_id for run_id in run_ids]
    for folder in folders:
        if not (folder / BEST).is_file():
            raise ValueError(f"No hay ningún modelo en {folder}: falta {BEST}")
    trainings = [runs.read_yaml(folder / runs.CONFIG) for folder in folders]
    if method in ENSEMBLES:
        _require_same_conditions(run_ids, trainings, bootstrap=method == "bagging")
        commits = {runs.read_yaml(folder / runs.ENVIRONMENT)["commit"] for folder in folders}
        if len(commits) > 1:
            logger.warning("Las redes se entrenaron con commits distintos: %s", sorted(commits))
    return trainings


def _require_same_conditions(
    run_ids: Sequence[str], trainings: Sequence[Mapping[str, Any]], bootstrap: bool
) -> None:
    """Los miembros de un ensemble solo pueden diferir en la semilla (ADR-012)."""

    def conditions(training: Mapping[str, Any]) -> dict[str, Any]:
        train = {k: v for k, v in training["train"].items() if k not in FREE_TRAINING_OPTIONS}
        return {"dataset": training["dataset"], "model": training["model"], "train": train}

    for run_id, training in zip(run_ids, trainings, strict=True):
        if conditions(training) != conditions(trainings[0]):
            raise ValueError(f"{run_id} no se entrenó con la misma configuración que {run_ids[0]}")
    if len({training["seed"] for training in trainings}) != len(trainings):
        raise ValueError("Hay redes entrenadas con la misma semilla")
    if trainings[0]["train"]["bootstrap"] != bootstrap:
        expected = "con" if bootstrap else "sin"
        raise ValueError(f"Este método necesita redes entrenadas {expected} train.bootstrap")


def _build_method(
    config: Mapping[str, Any], trainings: Sequence[Mapping[str, Any]]
) -> UncertaintyMethod:
    device = runs.choose_device(config["predict"]["device"])
    checkpoints = Path(config["paths"]["checkpoints"])
    networks = [
        DoseNetwork(
            load_checkpoint(checkpoints / run_id / BEST, device).model,
            runs.tensor_spec(training),
            training["train"]["mixed_precision"],
        )
        for run_id, training in zip(config["predict"]["runs"], trainings, strict=True)
    ]
    options = config["uncertainty"]
    match options["method"]:
        case "deterministic":
            return Deterministic(networks[0])
        case "mc_dropout":
            return MCDropout(networks[0], options["samples"], config["seed"])
        case "tta":
            transforms = one_at_a_time(
                options["flip_lr"], options["rotation_deg"], options["translation_vox"]
            )
            return TTA(networks[0], transforms)
        case "ensemble" | "bagging" as name:
            return Ensemble([Deterministic(network) for network in networks], name)
        case unknown:
            raise ValueError(f"uncertainty.method: «{unknown}» no está programado")


def _fits_every_level(sample: PatientSample, config: Mapping[str, Any]) -> bool:
    """La curva de una perturbación usa los mismos pacientes en todos sus niveles (SPEC-003)."""
    if config["predict"]["perturbation"] != "drop_oars":
        return True
    return sum(name in sample.structures for name in OARS) >= max(
        config["perturbation"]["drop_oars"]
    )


def _perturbed(sample: PatientSample, config: Mapping[str, Any]) -> PatientSample:
    predict = config["predict"]
    if predict["perturbation"] is None:
        return sample
    return perturb(sample, predict["perturbation"], predict["level"], config["seed"])


def _predictions(config: Mapping[str, Any]) -> Path:
    return Path(config["paths"]["results"]) / "predictions"
