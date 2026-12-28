"""Etapa `report`: reúne las evaluaciones guardadas en tablas y figuras (T-028, SPEC-015)."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from radoptima.contracts import DosePrediction, PatientSample, load_prediction, load_sample
from radoptima.entrypoints import runs
from radoptima.entrypoints.evaluation import PER_PATIENT, REJECTION, RELIABILITY
from radoptima.reporting.report import write_report
from radoptima.reporting.results import BASELINE, Cost, Evaluation, Results
from radoptima.tracking.mlflow_tracker import MlflowReader

matplotlib.use("Agg")  # solo se guardan archivos: no hace falta una pantalla

logger = logging.getLogger(__name__)

SHARED_OPTIONS = ("levels", "high_error_fraction", "resamples")


def start_report(settings: DictConfig) -> str:
    """Escribe el informe y devuelve el nombre de su carpeta en `results/report`."""
    current = OmegaConf.to_container(settings, resolve=True)
    options, paths = current["report"], current["paths"]
    metrics = Path(paths["results"]) / "metrics"
    configs, skipped = _find(metrics, options["split"], options["runs"])
    measured = _shared_options(configs)
    readers = _open_readers(options["trackers"])
    evaluations = [_read(folder, config, paths, readers) for folder, config in configs.items()]
    results = Results(
        split=options["split"], evaluations=evaluations, score=options["score"], **measured
    )

    def load_cases(
        evaluation: Evaluation, patients: Sequence[str]
    ) -> list[tuple[PatientSample, DosePrediction]] | None:
        source = next(
            c["evaluate"]["run"] for f, c in configs.items() if f.name == evaluation.run_id
        )
        predictions = Path(paths["results"]) / "predictions" / source
        samples = Path(paths["data"]) / "processed" / options["split"]
        files = [(samples / f"{p}.npz", predictions / f"{p}.npz") for p in patients]
        if not all(path.is_file() for pair in files for path in pair):
            return None
        return [(load_sample(sample), load_prediction(prediction)) for sample, prediction in files]

    commit, clean = runs.git_state()
    moment = datetime.now()
    provenance = {
        "Commit": f"`{commit}`" + ("" if clean else ", con cambios sin guardar"),
        "Fecha": f"{moment:%Y-%m-%d %H:%M}",
    }
    folder = Path(paths["results"]) / "report" / f"{options['split']}_{moment:%Y-%m-%d_%H%M%S}"
    warnings = [*skipped, *_cost_warnings(results)]
    write_report(results, load_cases, folder, warnings, provenance)
    return folder.name


def _find(
    metrics: Path, split: str, run_ids: Sequence[str]
) -> tuple[dict[Path, dict[str, Any]], list[str]]:
    """Carpeta y configuración de cada evaluación, y avisos de las que no se pueden usar.

    Son las pedidas o, si no se pide ninguna, todas las de la partición.
    """
    folders = [metrics / run_id for run_id in run_ids] or sorted(metrics.glob("*"))
    found, skipped = {}, []
    for folder in folders:
        is_run = (folder / runs.CONFIG).is_file()
        config = runs.read_yaml(folder / runs.CONFIG) if is_run else None
        if config and config["predict"]["split"] != split:
            if run_ids:
                raise ValueError(f"{folder.name} es de {config['predict']['split']}, no de {split}")
            continue
        problem = _problem(folder, config)
        if problem and run_ids:
            raise ValueError(f"{folder}: {problem}")
        if problem:
            logger.warning("%s: %s. No entra en el informe", folder.name, problem)
            skipped.append(f"No entra `{folder.name}`: {problem}.")
        else:
            found[folder] = config
    if not found:
        raise ValueError(f"No hay evaluaciones de {split} en {metrics}: ejecuta radoptima evaluate")
    logger.info("%d evaluaciones de %s", len(found), split)
    return found, skipped


def _problem(folder: Path, config: Mapping[str, Any] | None) -> str | None:
    """Por qué no se puede usar una evaluación, o `None` si está bien."""
    if config is None:
        return "no es una evaluación"
    expected = [PER_PATIENT]
    if config["uncertainty"]["method"] != BASELINE and config["predict"]["perturbation"] is None:
        expected += [REJECTION, RELIABILITY]
    if not all((folder / name).is_file() for name in expected) or (
        "n_samples" not in pd.read_csv(folder / PER_PATIENT, nrows=0)
    ):
        return "está a medias o es de una versión anterior; repítela con radoptima evaluate"
    return None


def _shared_options(configs: Mapping[Path, Mapping[str, Any]]) -> dict[str, Any]:
    """Las opciones de `evaluate`, que tienen que ser las mismas en todas."""
    first, *others = configs.items()
    for folder, config in others:
        for name in SHARED_OPTIONS:
            if config["evaluate"][name] != first[1]["evaluate"][name]:
                raise ValueError(
                    f"{folder.name} y {first[0].name} se evaluaron con distinto evaluate.{name}"
                )
    return {name: first[1]["evaluate"][name] for name in SHARED_OPTIONS}


def _read(
    folder: Path,
    config: Mapping[str, Any],
    paths: Mapping[str, str],
    readers: Sequence[MlflowReader],
) -> Evaluation:
    patients = pd.read_csv(folder / PER_PATIENT, index_col="patient_id")
    tables = {
        name: pd.read_csv(folder / file) if (folder / file).is_file() else None
        for name, file in (("rejection", REJECTION), ("reliability", RELIABILITY))
    }
    return Evaluation(
        run_id=folder.name,
        method=patients["method"].iloc[0],
        n_samples=int(patients["n_samples"].iloc[0]),
        calibration=runs.recalibration(config),
        perturbation=config["predict"]["perturbation"],
        level=config["predict"]["level"],
        networks=tuple(config["predict"]["runs"]),
        patients=patients,
        cost=_cost(config, paths, readers),
        **tables,
    )


def _open_readers(folders: Sequence[str]) -> list[MlflowReader]:
    readers = []
    for folder in folders:
        try:
            readers.append(MlflowReader(Path(folder)))
        except ValueError as error:
            logger.warning("%s", error)
    return readers


def _cost(
    config: Mapping[str, Any], paths: Mapping[str, str], readers: Sequence[MlflowReader]
) -> Cost:
    """El costo de una predicción y de todas sus redes. Si falta el de una, no se sabe el total."""

    def history(run_id: str, name: str) -> list[float]:
        return next((values for r in readers if (values := r.history(run_id, name))), [])

    networks = config["predict"]["runs"]
    seconds = [history(run_id, "epoch_seconds") for run_id in networks]
    memory = [history(run_id, "gpu_memory_gb") for run_id in networks]
    gpus = [_gpu(Path(paths["checkpoints"]) / run_id) for run_id in networks]
    # Recalibrar no ejecuta la red: el tiempo es el de la predicción original
    calibrated = runs.recalibration(config) is not None
    prediction = config["calibrate"]["apply"] if calibrated else config["evaluate"]["run"]
    return Cost(
        n_networks=len(networks),
        training_hours=sum(map(sum, seconds)) / 3600 if networks and all(seconds) else None,
        training_memory_gb=max(map(max, memory)) if networks and all(memory) else None,
        training_gpu=" + ".join(sorted(set(gpus))) if networks and all(gpus) else None,
        seconds_per_patient=next(iter(history(prediction, "seconds_per_patient")[-1:]), None),
        inference_memory_gb=next(iter(history(prediction, "gpu_memory_gb")[-1:]), None),
        inference_gpu=_gpu(Path(paths["results"]) / "predictions" / prediction),
    )


def _gpu(folder: Path) -> str | None:
    environment = folder / runs.ENVIRONMENT
    return runs.read_yaml(environment)["gpu"] if environment.is_file() else None


def _cost_warnings(results: Results) -> list[str]:
    unknown = [
        e.name
        for e in (results.baseline, *results.methods)
        if e.cost.training_hours is None or e.cost.seconds_per_patient is None
    ]
    if not unknown:
        return []
    return [
        f"Falta parte del costo de {', '.join(unknown)}: añade a report.trackers la carpeta "
        "mlruns del ordenador donde se entrenó o se predijo."
    ]
