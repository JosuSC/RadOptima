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

from radoptima.contracts import (
    DosePrediction,
    PatientUncertainty,
    load_prediction,
    load_sample,
)
from radoptima.entrypoints import runs
from radoptima.evaluation.accuracy import evaluate_accuracy, summarize_accuracy
from radoptima.evaluation.statistics import Interval, bootstrap_interval
from radoptima.evaluation.uncertainty_quality import (
    evaluate_uncertainty,
    summarize_uncertainty,
    uncertainty_scores,
)

logger = logging.getLogger(__name__)

PER_PATIENT, REJECTION, RELIABILITY = "per_patient.csv", "rejection.csv", "reliability.csv"


@dataclass
class Measures:
    """Lo que deja una evaluación: una fila por paciente, sus curvas y los agregados."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    curves: list[pd.DataFrame] = field(default_factory=list)
    groups: list[pd.DataFrame] = field(default_factory=list)
    aggregates: dict[str, float] = field(default_factory=dict)


def start_evaluation(settings: DictConfig) -> str:
    """Evalúa una predicción completa y devuelve el `run_id` de la evaluación."""
    current = OmegaConf.to_container(settings, resolve=True)
    source_id = current["evaluate"]["run"]
    if not source_id:
        raise ValueError("Falta la predicción: añade evaluate.run=<run_id> de una predicción")
    source, config = runs.saved_prediction(current, source_id)
    config |= {"evaluate": current["evaluate"]}
    patients = runs.predicted_patients(config, source)

    # Se mide todo antes de abrir la ejecución: si algo falla, no queda ningún resultado a medias
    if config["predict"]["perturbation"] is None:
        measures = _measure(config, patients, source)
    else:
        measures = _measure_perturbed(config, patients, source)

    tracker = runs.open_tracker(config)
    tags = {"stage": "evaluate", "parent_runs": source_id}
    folder = runs.start_run(tracker, config, Path(config["paths"]["results"]) / "metrics", tags)
    try:
        tables = {PER_PATIENT: pd.DataFrame(measures.rows)}
        if measures.curves:
            tables[REJECTION] = pd.concat(measures.curves)
            tables[RELIABILITY] = pd.concat(measures.groups)
        for name, table in tables.items():
            table.to_csv(folder / name, index=False, encoding="utf-8", lineterminator="\n")
            tracker.log_artifact(folder / name)
        tracker.log_metrics({"n_patients": len(patients), **measures.aggregates})
    except BaseException:
        tracker.end_run("FAILED")
        raise
    tracker.end_run("FINISHED")
    return folder.name


def _measure(config: Mapping[str, Any], patients: Sequence[Path], source: Path) -> Measures:
    """Exactitud y, si el método da incertidumbre, su calidad."""
    options, measures = config["evaluate"], Measures()
    accuracies, qualities = [], []
    for number, path in enumerate(patients, start=1):
        sample, prediction = load_sample(path), load_prediction(source / path.name)
        accuracy = evaluate_accuracy(sample, prediction)
        accuracies.append(accuracy)
        row = _identity(config, prediction)
        row |= {"dose_score": accuracy.dose_score, "dvh_score": accuracy.dvh_score}
        row |= {f"dvh/{name}": error for name, error in accuracy.dvh_errors.items()}
        if prediction.std_gy is not None:
            quality = evaluate_uncertainty(sample, prediction, options["levels"])
            qualities.append(quality)
            row |= quality.metrics
            measures.curves.append(_curve_table(quality))
            measures.groups.append(_group_table(quality))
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
        measures.rows.append(_identity(config, prediction) | named)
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


def _identity(config: Mapping[str, Any], prediction: DosePrediction) -> dict[str, Any]:
    """Qué se midió: así se pueden juntar las tablas de varias evaluaciones."""
    predict = config["predict"]
    return {
        "patient_id": prediction.patient_id,
        "method": prediction.method,
        "n_samples": prediction.n_samples,
        "calibration": runs.recalibration(config),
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


def _group_table(quality: PatientUncertainty) -> pd.DataFrame:
    curve = quality.reliability
    return pd.DataFrame(
        {
            "patient_id": quality.patient_id,
            "group": np.arange(1, curve.std.size + 1),
            "std": curve.std,
            "error": curve.error,
        }
    )


def _named(summary: Mapping[str, Interval]) -> dict[str, float]:
    """Cada métrica y los dos extremos de su intervalo de confianza, como métricas de MLflow."""
    named = {}
    for name, interval in summary.items():
        named |= {name: interval.estimate, f"{name}.low": interval.low}
        named[f"{name}.high"] = interval.high
    return named
