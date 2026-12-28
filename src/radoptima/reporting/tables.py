"""Tablas del informe (guía, §5.3 y §5.5): los números sin redondear y cómo se muestran."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from radoptima.contracts import percent
from radoptima.evaluation.statistics import Interval, bootstrap_interval, compare_to_baseline
from radoptima.evaluation.uncertainty_quality import (
    auroc,
    high_error,
    perturbation_response,
    reference_coverage,
    spearman,
)
from radoptima.reporting.results import PERTURBATIONS, SCORES, Evaluation, Results
from radoptima.reporting.visualization import STRUCTURE_LABELS

UNKNOWN = "—"
ZONES = {"body": "Cuerpo", "targets": "PTV", "oars": "Órganos"}
_DVH_LABELS = {"mean": "media", "D0.1cc": "D0.1cc", "D99": "D99", "D95": "D95", "D1": "D1"}


@dataclass(frozen=True, eq=False)
class Table:
    """`data` se guarda en CSV; `display` es lo que se lee en el informe."""

    name: str
    title: str
    note: str
    data: pd.DataFrame
    display: pd.DataFrame


def build_tables(results: Results) -> list[Table]:
    """Todas las tablas que se pueden hacer con estas evaluaciones."""
    builders = (_summary, _comparison, _dvh_errors, _cost, _calibration, _perturbations)
    return [table for build in builders if (table := build(results)) is not None]


def coverage_column(level: float, zone: str = "body", metric: str = "coverage") -> str:
    """Columna de `per_patient.csv` con la cobertura, o la anchura, de una zona (C6)."""
    return f"{metric}_{percent(level)}" + ("" if zone == "body" else f".{zone}")


def expected_coverage(evaluation: Evaluation, level: float) -> float:
    """La cobertura de un método perfecto con esas muestras; recalibrado, el propio nivel."""
    if evaluation.calibration is not None:
        return level
    return reference_coverage(level, evaluation.n_samples)


def _summary(results: Results) -> Table:
    level = max(results.levels)
    covered = coverage_column(level)
    rows, shown = [], []
    for evaluation in results.clean:
        patients, cost = evaluation.patients, evaluation.cost
        errors = patients["dose_score"]
        row = {
            "model": evaluation.name,
            "run_id": evaluation.run_id,
            "n_patients": len(patients),
            "dose_score": errors.mean(),
            "dose_score.sd": errors.std(),
            # La media de todos los errores juntos, como en el código oficial (C6)
            "dvh_score": np.nanmean(patients.filter(regex="^dvh/").to_numpy()),
            "dvh_score.sd": patients["dvh_score"].std(),
        }
        if evaluation in results.uncertain:
            scores = patients[results.column]
            worst = high_error(errors, results.high_error_fraction)
            row |= _interval(results, "spearman_voxel", np.mean, patients["spearman_voxel"])
            row |= _interval(results, "spearman_patient", spearman, scores, errors)
            row |= _interval(results, covered, np.mean, patients[covered])
            row[f"{covered}.reference"] = expected_coverage(evaluation, level)
            row |= _interval(results, "auroc_high_error", auroc, scores, worst)
            row |= _interval(results, "ause", np.mean, patients["ause"])
        row |= {
            "training_hours": cost.training_hours,
            "seconds_per_patient": cost.seconds_per_patient,
        }
        rows.append(row)
        shown.append(
            {
                "Modelo": evaluation.name,
                "Dose score (Gy)": _with_deviation(row, "dose_score"),
                "DVH score (Gy)": _with_deviation(row, "dvh_score"),
                "Spearman error–σ": _with_interval(row, "spearman_voxel"),
                f"Cobertura {percent(level)} %": _with_interval(row, covered, _percentage),
                "Cobertura de referencia": _value(row, f"{covered}.reference", _percentage),
                "AUROC": _with_interval(row, "auroc_high_error"),
                "Entrenamiento (h)": _value(row, "training_hours", _one_decimal),
                "Inferencia (s/paciente)": _value(row, "seconds_per_patient", _one_decimal),
            }
        )
    note = (
        "*Dose* y *DVH score*: media ± desviación entre pacientes; menos es mejor. La media del "
        "*DVH score* es la de todos los errores DVH juntos, como en el código oficial. Las demás: "
        "valor e intervalo de confianza del 95 %. **Cobertura de referencia:** la que tendría un "
        "método perfecto con el mismo número de muestras; con pocas no llega a la prometida. "
        f"**AUROC:** si la `σ` media {SCORES[results.score]} detecta el "
        f"{percent(results.high_error_fraction)} % de pacientes con mayor error; 0.5 es acertar al "
        "azar."
    )
    return _table("summary", "Resumen", note, rows, shown)


def _comparison(results: Results) -> Table | None:
    """Solo métodos sin recalibrar: la recalibración no cambia la dosis predicha."""
    if not results.methods:
        return None
    order = results.baseline.patients.index
    compared = [results.baseline, *results.methods]
    rows, shown = [], []
    for column, label in (("dose_score", "Dose score"), ("dvh_score", "DVH score")):
        scores = {e.name: e.patients.loc[order, column] for e in compared}
        for name, comparison in compare_to_baseline(scores, results.baseline.name).items():
            rows.append(
                {
                    "metric": column,
                    "model": name,
                    "n_patients": comparison.n_patients,
                    "median_difference": comparison.median_difference,
                    "effect_size": comparison.effect_size,
                    "p_value": comparison.p_value,
                    "p_adjusted": comparison.p_adjusted,
                }
            )
            shown.append(
                {
                    "Métrica": label,
                    "Modelo": name,
                    "Diferencia mediana (Gy)": f"{comparison.median_difference:+.3f}",
                    "Tamaño del efecto": f"{comparison.effect_size:+.2f}",
                    "p (Holm)": _p_value(comparison.p_adjusted),
                }
            )
    note = (
        f"Diferencia con {results.baseline.name}, paciente a paciente: negativa si el método "
        "acierta más. El tamaño del efecto va de −1 (mejora en todos los pacientes) a +1 (empeora "
        "en todos). Prueba de Wilcoxon bilateral, corregida con Holm dentro de cada métrica."
    )
    return _table("comparison", "Comparación con la línea base", note, rows, shown)


def _dvh_errors(results: Results) -> Table:
    models = [results.baseline, *results.methods]
    present = results.baseline.patients.filter(regex="^dvh/")
    rows, shown = [], []
    for column in present:
        structure, metric = column.removeprefix("dvh/").split(".", 1)
        n_patients = int(present[column].notna().sum())
        errors = {e.name: e.patients[column].mean() for e in models}
        rows.append({"structure": structure, "metric": metric, "n_patients": n_patients} | errors)
        shown.append(
            {
                "Estructura": STRUCTURE_LABELS[structure],
                "Métrica": _DVH_LABELS[metric],
                "Pacientes": str(n_patients),
                **{name: f"{error:.2f}" for name, error in errors.items()},
            }
        )
    note = "Error absoluto medio, en Gy, en los pacientes que tienen la estructura."
    return _table("dvh_errors", "Error por estructura", note, rows, shown)


def _cost(results: Results) -> Table:
    rows, shown = [], []
    for evaluation in (results.baseline, *results.methods):
        row = {"model": evaluation.name} | vars(evaluation.cost)
        rows.append(row)
        shown.append(
            {
                "Modelo": evaluation.name,
                "Redes": str(evaluation.cost.n_networks),
                "Entrenamiento (h)": _value(row, "training_hours", _one_decimal),
                "Memoria al entrenar (GB)": _value(row, "training_memory_gb", _one_decimal),
                "GPU de entrenamiento": row["training_gpu"] or UNKNOWN,
                "Inferencia (s/paciente)": _value(row, "seconds_per_patient", _one_decimal),
                "Memoria al predecir (GB)": _value(row, "inference_memory_gb", _one_decimal),
                "GPU de inferencia": row["inference_gpu"] or UNKNOWN,
            }
        )
    note = (
        "El entrenamiento suma todas las redes del método; MC Dropout y TTA solo necesitan una. La "
        "memoria es el máximo de la GPU. Recalibrar no usa la red y su costo es despreciable."
    )
    return _table("cost", "Costo", note, rows, shown)


def _calibration(results: Results) -> Table | None:
    if not results.uncertain:
        return None
    rows, shown = [], []
    widest = max(results.levels)
    for evaluation in results.uncertain:
        for zone, label in ZONES.items():
            if coverage_column(widest, zone) not in evaluation.patients:
                continue
            line = {"Modelo": evaluation.name, "Zona": label}
            for level in results.levels:
                covered = evaluation.patients[coverage_column(level, zone)].dropna()
                width = evaluation.patients[coverage_column(level, zone, "interval_width")].mean()
                row = {"model": evaluation.name, "zone": zone, "level": level}
                row |= {"n_patients": len(covered), "interval_width": width}
                row |= _interval(results, "coverage", np.mean, covered)
                row["reference"] = expected_coverage(evaluation, level)
                rows.append(row)
                line[f"{percent(level)} %"] = _percentage(row["coverage"])
            line[f"Anchura al {percent(widest)} % (Gy)"] = f"{width:.1f}"
            shown.append(line)
        reference = {"Modelo": evaluation.name, "Zona": "*Referencia*"}
        for level in results.levels:
            reference[f"{percent(level)} %"] = (
                f"*{_percentage(expected_coverage(evaluation, level))}*"
            )
        shown.append(reference | {f"Anchura al {percent(widest)} % (Gy)": ""})
    note = (
        "Cobertura de cada nivel: el porcentaje de vóxeles cuya dosis real cae en el intervalo. "
        "Debe parecerse a la referencia. A igual cobertura, es mejor el intervalo más estrecho."
    )
    return _table("calibration", "Calibración", note, rows, shown)


def _perturbations(results: Results) -> Table | None:
    rows, shown = [], []
    for series in results.perturbation_series():
        response = perturbation_response(series.levels, series.scores)
        identity = {"model": series.evaluation.name, "perturbation": series.perturbation}
        # Si `σ` no cambia nada en un paciente, su correlación no está definida
        defined = response.spearman[np.isfinite(response.spearman)]
        trend = _interval(results, "spearman", np.mean, defined) if defined.size else {}
        for column, level in enumerate(series.levels):
            row = identity | {"level": level, "n_patients": len(series.scores)}
            row |= _interval(results, "score", np.mean, series.scores[:, column])
            row["growth"] = response.growth[:, column].mean()
            rows.append(row | (trend or {"spearman": np.nan}))
        values = zip(series.levels, series.scores.mean(axis=0), strict=True)
        shown.append(
            {
                "Modelo": series.evaluation.name,
                "Perturbación": PERTURBATIONS.get(series.perturbation, series.perturbation),
                "σ media (Gy) en cada nivel": " · ".join(f"{k:g}: {v:.2f}" for k, v in values),
                "Crecimiento en el nivel máximo": f"×{response.growth[:, -1].mean():.2f}",
                "Spearman σ–nivel": _with_interval(trend, "spearman"),
            }
        )
    if not rows:
        return None
    note = (
        "El nivel 0 es la entrada sin perturbar, con los mismos pacientes. Si la incertidumbre "
        "avisa de lo desconocido, `σ` crece con el nivel y Spearman se acerca a 1."
    )
    return _table("perturbations", "Respuesta a perturbaciones", note, rows, shown)


def _table(name: str, title: str, note: str, rows: list[dict], shown: list[dict]) -> Table:
    return Table(name, title, note, pd.DataFrame(rows), pd.DataFrame(shown))


def _interval(
    results: Results, name: str, statistic: Callable[..., float], *data: Any
) -> dict[str, float]:
    """Una métrica y su intervalo de confianza, calculados como en `evaluate`."""
    interval: Interval = bootstrap_interval(statistic, *data, n_resamples=results.resamples)
    return {name: interval.estimate, f"{name}.low": interval.low, f"{name}.high": interval.high}


def _value(row: Mapping[str, Any], name: str, show: Callable[[float], str]) -> str:
    value = row.get(name)
    return UNKNOWN if value is None or np.isnan(value) else show(value)


def _with_deviation(row: Mapping[str, Any], name: str) -> str:
    return f"{row[name]:.2f} ± {row[f'{name}.sd']:.2f}"


def _with_interval(
    row: Mapping[str, Any], name: str, show: Callable[[float], str] = lambda value: f"{value:.2f}"
) -> str:
    if name not in row:
        return UNKNOWN
    low, high = show(row[f"{name}.low"]), show(row[f"{name}.high"])
    return f"{show(row[name])} [{low.removesuffix(' %')}, {high}]"


def _percentage(value: float) -> str:
    return f"{100 * value:.1f} %"


def _one_decimal(value: float) -> str:
    return f"{value:.1f}"


def _p_value(value: float) -> str:
    return "< 0.001" if value < 0.001 else f"{value:.3f}"
