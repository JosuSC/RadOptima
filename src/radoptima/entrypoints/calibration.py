"""Etapa `calibrate`: ajusta `σ` en validación y la corrige en otra predicción (SPEC-012)."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from radoptima.contracts import load_prediction, load_sample, save_prediction
from radoptima.entrypoints import runs
from radoptima.uncertainty import Conformal, Recalibrator, SigmaScaling

logger = logging.getLogger(__name__)


def start_calibration(settings: DictConfig) -> str:
    """Recalibra una predicción completa y devuelve el `run_id` de la recalibrada."""
    current = OmegaConf.to_container(settings, resolve=True)
    options = current["calibrate"]
    recalibrator = _build(options)
    fit_folder, fit_config = _source(current, "fit")
    folder, config = _source(current, "apply")
    _require_same_method(fit_config, config)
    patients = runs.predicted_patients(config, folder)

    # Se ajusta antes de abrir la ejecución: si algo falla, no queda ningún resultado a medias
    fit_patients = runs.predicted_patients(fit_config, fit_folder)
    logger.info("Ajuste con %d pacientes de %s", len(fit_patients), fit_folder.name)
    recalibrator = recalibrator.fit(
        (load_prediction(fit_folder / path.name) for path in fit_patients),
        (load_sample(path) for path in fit_patients),
    )

    # La configuración es la de la predicción, y `calibrate` la distingue de una sin recalibrar
    config |= {"calibrate": options}
    tags = {"stage": "calibrate", "parent_runs": f"{options['fit']},{options['apply']}"}
    tracker = runs.open_tracker(config)
    target = runs.start_run(tracker, config, folder.parent, tags)
    try:
        for number, path in enumerate(patients, start=1):
            mask = load_sample(path).possible_dose_mask
            prediction = recalibrator.transform(load_prediction(folder / path.name), mask)
            save_prediction(prediction, mask, target / path.name)
            logger.info("%d/%d %s", number, len(patients), path.stem)
        tracker.log_metrics(
            {
                "n_fit_patients": len(fit_patients),
                "n_patients": len(patients),
                "zero_std_fraction": recalibrator.zero_std_fraction,
                **recalibrator.calibration,
            }
        )
    except BaseException:
        tracker.end_run("FAILED")
        raise
    tracker.end_run("FINISHED")
    return target.name


def _build(options: Mapping[str, Any]) -> Recalibrator:
    match options["method"]:
        case "scaling":
            return SigmaScaling(level=options["level"], sigma_offset=options["sigma_offset"])
        case "conformal":
            return Conformal(levels=options["levels"], sigma_offset=options["sigma_offset"])
        case unknown:
            raise ValueError(f"calibrate.method: «{unknown}» no está programado")


def _source(current: Mapping[str, Any], name: str) -> tuple[Path, dict[str, Any]]:
    """La predicción de `calibrate.fit` o `calibrate.apply`, si se puede recalibrar."""
    run_id = current["calibrate"][name]
    if not run_id:
        raise ValueError(f"Falta la predicción: añade calibrate.{name}=<run_id> de una predicción")
    folder, config = runs.saved_prediction(current, run_id)
    if runs.recalibration(config):
        raise ValueError(f"{run_id} ya está recalibrada")
    if config["predict"]["perturbation"] is not None:
        raise ValueError(f"{run_id} es de una entrada perturbada, y no se recalibra")
    return folder, config


def _require_same_method(first: Mapping[str, Any], second: Mapping[str, Any]) -> None:
    """Un factor solo vale para las redes y el método con los que se ajustó."""
    if sorted(first["predict"]["runs"]) != sorted(second["predict"]["runs"]):
        raise ValueError("Las dos predicciones son de redes distintas: compara su predict.runs")
    if first["uncertainty"] != second["uncertainty"]:
        raise ValueError("Las dos predicciones usan métodos distintos: compara su uncertainty")
