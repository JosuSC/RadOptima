"""Etapa `evaluate`: mide una predicción guardada, sin ejecutar la red (SPEC-011)."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from radoptima.contracts import PatientUncertainty, load_prediction, load_sample
from radoptima.entrypoints import runs
from radoptima.evaluation.accuracy import evaluate_accuracy, summarize_accuracy
from radoptima.evaluation.statistics import Interval, bootstrap_interval
from radoptima.evaluation.uncertainty_quality import (
    evaluate_uncertainty,
    summarize_uncertainty,
    uncertainty_scores,
)

logger = logging.getLogger(__name__)

PER_PATIENT, REJECTION = "per_patient.csv", "rejection.csv"


@dataclass
class Measures:
    """Lo que deja una evaluación: una fila por paciente, las curvas y los agregados."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    curves: list[pd.DataFrame] = field(default_factory=list)
    aggregates: dict[str, float] = field(default_factory=dict)


def start_evaluation(settings: DictConfig) -> str:
    """Evalúa una predicción completa y devuelve el `run_id` de la evaluación."""
    current = OmegaConf.to_container(settings, resolve=True)
    source_id, results = current["evaluate"]["run"], Path(current["paths"]["results"])
    if not source_id:
        raise ValueError("Falta la predicción: añade evaluate.run=<run_id> de una predicción")
    source = results / "predictions" / source_id
    if not (source / runs.CONFIG).is_file():
        raise ValueError(f"No hay ninguna predicción en {source}")
    # Los datos y el método son los de la predicción, aunque la configuración haya cambiado después
    config = runs.read_yaml(source / runs.CONFIG)
    config |= {key: current[key] for key in ("evaluate", "paths", "experiment")}
    patients = _predicted_patients(config, source)

    # Se mide todo antes de abrir la ejecución: si algo falla, no queda ningún resultado a medias
    if config["predict"]["perturbation"] is None:
        measures = _measure(config, patients, source)
    else:
        measures = _measure_perturbed(config, patients, source)

    tracker = runs.open_tracker(config)
    tags = {"stage": "evaluate", "parent_runs": source_id}
    folder = runs.start_run(tracker, config, results / "metrics", tags)
    try:
        tables = {PER_PATIENT: pd.DataFrame(measures.rows)}
        if measures.curves:
            tables[REJECTION] = pd.concat(measures.curves)
        for name, table in tables.items():
            table.to_csv(folder / name, index=False, encoding="utf-8", lineterminator="\n")
            tracker.log_artifact(folder / name)
        tracker.log_metrics({"n_patients": len(patients), **measures.aggregates})
    except BaseException:
        tracker.end_run("FAILED")
        raise
    tracker.end_run("FINISHED")
    return folder.name


def _predicted_patients(config: Mapping[str, Any], source: Path) -> list[Path]:
    """Los casos preparados que tienen predicción; da un error si la predicción está a medias."""
    patients = runs.prepared_patients(config, config["predict"]["split"])
    predicted = [path for path in patients if (source / path.name).is_file()]
    missing = [
        path.stem
        for path in patients
        if path not in predicted and runs.fits_every_level(load_sample(path), config)
    ]
    if missing:
        raise ValueError(
            f"La predicción está incompleta: faltan {', '.join(missing)}. "
            f"Termínala con radoptima predict --resume {source.name}"
        )
    return predicted


def _measure(config: Mapping[str, Any], patients: Sequence[Path], source: Path) -> Measures:
    """Exactitud y, si el método da incertidumbre, su calidad."""
    options, measures = config["evaluate"], Measures()
    accuracies, qualities = [], []
    for number, path in enumerate(patients, start=1):
        sample, prediction = load_sample(path), load_prediction(source / path.name)
        accuracy = evaluate_accuracy(sample, prediction)
        accuracies.append(accuracy)
        row = _identity(config, sample.patient_id, prediction.method)
        row |= {"dose_score": accuracy.dose_score, "dvh_score": accuracy.dvh_score}
        row |= {f"dvh/{name}": error for name, error in accuracy.dvh_errors.items()}
        if prediction.std_gy is not None:
            quality = evaluate_uncertainty(sample, prediction, options["levels"])
            qualities.append(quality)
            row |= quality.metrics
            measures.curves.append(_curve_table(quality))
        measures.rows.append(row)
        logger.info("%d/%d %s", number, len(patients), sample.patient_id)

    cohort = summarize_accuracy(accuracies)
    measures.aggregates = {"dose_score": cohort.dose_score, "dvh_score": cohort.dvh_score}
    measures.aggregates |= {f"dvh/{name}": error for name, error in cohort.dvh_errors.items()}
    if qualities:
        fraction, resamples = options["high_error_fraction"], options["resamples"]
        measures.aggregates |= _named(summarize_uncertainty(qualities, fraction, resamples))
    return measures


def _measure_perturbed(
    config: Mapping[str, Any], patients: Sequence[Path], source: Path
) -> Measures:
    """Solo la incertidumbre: la dosis de referencia no corresponde a esta entrada (SPEC-003)."""
    measures = Measures()
    columns: dict[str, list[float]] = {}
    for path in patients:
        sample, prediction = load_sample(path), load_prediction(source / path.name)
        scores = uncertainty_scores(sample, prediction)
        named = {f"score.{name}": score for name, score in scores.items()}
        measures.rows.append(_identity(config, sample.patient_id, prediction.method) | named)
        for name, score in named.items():
            columns.setdefault(name, []).append(score)
    resamples = config["evaluate"]["resamples"]
    measures.aggregates = _named(
        {
            name: bootstrap_interval(np.mean, column, n_resamples=resamples)
            for name, column in columns.items()
        }
    )
    return measures


def _identity(config: Mapping[str, Any], patient_id: str, method: str) -> dict[str, Any]:
    """Qué se midió: así se pueden juntar las tablas de varias evaluaciones."""
    predict = config["predict"]
    return {
        "patient_id": patient_id,
        "method": method,
        "perturbation": predict["perturbation"],
        "level": predict["level"],
    }


def _curve_table(quality: PatientUncertainty) -> pd.DataFrame:
    curve = quality.rejection
    return pd.DataFrame(
        {
            "patient_id": quality.patient_id,
            "fraction": curve.fractions,
            "error": curve.error,
            "ideal": curve.ideal,
        }
    )


def _named(summary: Mapping[str, Interval]) -> dict[str, float]:
    """Cada métrica y los dos extremos de su intervalo de confianza, como métricas de MLflow."""
    named = {}
    for name, interval in summary.items():
        named |= {name: interval.estimate, f"{name}.low": interval.low}
        named[f"{name}.high"] = interval.high
    return named
