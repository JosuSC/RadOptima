"""Análisis exploratorio de pacientes OpenKBP preparados."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from radoptima.contracts.storage import load_sample
from radoptima.contracts.types import SPLITS, STRUCTURES, TARGETS, PatientSample


@dataclass(frozen=True)
class ExploratoryAnalysis:
    """Tablas numéricas del análisis, con una fila por paciente."""

    patient_metrics: pd.DataFrame
    structure_presence: pd.DataFrame
    dose_distribution: pd.DataFrame
    ptv_volumes: pd.DataFrame
    structure_dose: pd.DataFrame


def iter_prepared_samples(
    processed: Path,
    *,
    splits: Sequence[str] = SPLITS,
) -> Iterator[PatientSample]:
    """Cargar pacientes preparados de a uno, en el orden oficial de splits."""
    unknown_splits = set(splits) - set(SPLITS)
    if unknown_splits:
        raise ValueError(f"Unknown splits: {sorted(unknown_splits)}")

    for split in splits:
        for path in sorted((processed / split).glob("*.npz")):
            yield load_sample(path, include_dose=split != "test")


def analyze_samples(samples: Iterable[PatientSample]) -> ExploratoryAnalysis:
    """Extraer una fila de métricas por paciente y derivar de ella todos los resúmenes."""
    rows = []
    for sample in samples:
        rows.append(_patient_metrics_row(sample))
        del sample

    patient_metrics = pd.DataFrame(rows)
    if patient_metrics.empty:
        patient_metrics = pd.DataFrame(
            columns=[
                "patient_id",
                "split",
                "valid_region_fraction",
                "dose_mean_gy",
                "dose_max_gy",
                *[f"{structure}_present" for structure in STRUCTURES],
                *[f"{ptv}_volume_cc" for ptv in TARGETS],
                *[
                    f"{structure}_{metric}_gy"
                    for structure in STRUCTURES
                    for metric in ("d95", "dmean", "dmax")
                ],
            ]
        )

    return ExploratoryAnalysis(
        patient_metrics=patient_metrics,
        structure_presence=_structure_presence_table(patient_metrics),
        dose_distribution=_dose_distribution_table(patient_metrics),
        ptv_volumes=_ptv_volume_table(patient_metrics),
        structure_dose=_structure_dose_table(patient_metrics),
    )


def save_exploratory_analysis(
    analysis: ExploratoryAnalysis,
    output_directory: Path,
) -> dict[str, Path]:
    """Guardar las tablas del análisis como CSV."""
    output_directory.mkdir(parents=True, exist_ok=True)
    obsolete_tables = (
        "dataset_summary.csv",
        "structure_dose_metrics.csv",
        "ptv_overlap.csv",
        "voxel_size_distribution.csv",
        "anatomy_dose_correlations.csv",
        "anatomical_spatial_summary.csv",
        "split_comparison.csv",
        "extreme_cases.csv",
        "ptv_geometry_quality.csv",
    )
    for filename in obsolete_tables:
        (output_directory / filename).unlink(missing_ok=True)

    tables = {
        "patient_metrics.csv": analysis.patient_metrics,
        "structure_presence.csv": analysis.structure_presence,
        "dose_distribution.csv": analysis.dose_distribution,
        "ptv_volumes.csv": analysis.ptv_volumes,
        "structure_dose.csv": analysis.structure_dose,
    }
    return {
        filename: _save_table(table, output_directory / filename)
        for filename, table in tables.items()
    }


def _patient_metrics_row(sample: PatientSample) -> dict[str, object]:
    row: dict[str, object] = {
        "patient_id": sample.patient_id,
        "split": sample.split,
        "valid_region_fraction": (
            float(np.count_nonzero(sample.possible_dose_mask)) / sample.possible_dose_mask.size
        ),
    }
    for structure in STRUCTURES:
        mask = sample.structures.get(structure)
        row[f"{structure}_present"] = mask is not None
        if structure in TARGETS:
            row[f"{structure}_volume_cc"] = (
                _mask_volume_cc(mask, sample.voxel_size_mm) if mask is not None else np.nan
            )

        if sample.split == "test" or sample.dose_gy is None or mask is None:
            row[f"{structure}_d95_gy"] = np.nan
            row[f"{structure}_dmean_gy"] = np.nan
            row[f"{structure}_dmax_gy"] = np.nan
            continue

        doses = sample.dose_gy[mask]
        row[f"{structure}_d95_gy"] = (
            float(np.percentile(doses, 5)) if structure in TARGETS and doses.size else np.nan
        )
        row[f"{structure}_dmean_gy"] = float(doses.mean()) if doses.size else np.nan
        row[f"{structure}_dmax_gy"] = float(doses.max()) if doses.size else np.nan

    if sample.split == "test" or sample.dose_gy is None:
        row.update(
            dose_mean_gy=np.nan,
            dose_max_gy=np.nan,
        )
    else:
        valid_doses = sample.dose_gy[sample.possible_dose_mask]
        row.update(
            dose_mean_gy=float(valid_doses.mean()) if valid_doses.size else np.nan,
            dose_max_gy=float(valid_doses.max()) if valid_doses.size else np.nan,
        )
    return row


def _structure_presence_table(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for structure in STRUCTURES:
        present_column = f"{structure}_present"
        for cohort in (*SPLITS, "all"):
            cohort_rows = metrics if cohort == "all" else metrics[metrics["split"] == cohort]
            present = int(cohort_rows[present_column].sum()) if not cohort_rows.empty else 0
            total = len(cohort_rows)
            rows.append(
                {
                    "cohort": cohort,
                    "structure": structure,
                    "patients": total,
                    "present": present,
                    "missing": total - present,
                    "present_percent": _percentage(present, total),
                }
            )
    return pd.DataFrame(rows)


def _dose_distribution_table(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cohort in ("train", "validation", "all"):
        cohort_rows = metrics[metrics["split"].isin(("train", "validation"))]
        if cohort != "all":
            cohort_rows = cohort_rows[cohort_rows["split"] == cohort]
        for field in ("dose_mean_gy", "dose_max_gy"):
            values = cohort_rows[field].dropna().to_numpy(dtype=np.float64)
            rows.append(
                {
                    "cohort": cohort,
                    "metric": field.removeprefix("dose_").removesuffix("_gy"),
                    "patients": int(values.size),
                    "mean_gy": float(values.mean()) if values.size else np.nan,
                    "median_gy": float(np.median(values)) if values.size else np.nan,
                    "std_gy": float(values.std()) if values.size else np.nan,
                    "min_gy": float(values.min()) if values.size else np.nan,
                    "max_gy": float(values.max()) if values.size else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _ptv_volume_table(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ptv in TARGETS:
        column = f"{ptv}_volume_cc"
        for cohort in (*SPLITS, "all"):
            cohort_rows = metrics if cohort == "all" else metrics[metrics["split"] == cohort]
            values = cohort_rows[column].dropna().to_numpy(dtype=np.float64)
            rows.append(
                {
                    "ptv": ptv,
                    "cohort": cohort,
                    "patients": int(values.size),
                    "mean_cc": float(values.mean()) if values.size else np.nan,
                    "median_cc": float(np.median(values)) if values.size else np.nan,
                    "std_cc": float(values.std()) if values.size else np.nan,
                    "min_cc": float(values.min()) if values.size else np.nan,
                    "max_cc": float(values.max()) if values.size else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _structure_dose_table(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for structure in STRUCTURES:
        for cohort in ("train", "validation", "all"):
            cohort_rows = metrics[metrics["split"].isin(("train", "validation"))]
            if cohort != "all":
                cohort_rows = cohort_rows[cohort_rows["split"] == cohort]
            present = cohort_rows[cohort_rows[f"{structure}_present"]]
            row: dict[str, object] = {
                "cohort": cohort,
                "structure": structure,
                "patients": int(present[f"{structure}_dmean_gy"].notna().sum()),
            }
            for metric in ("d95", "dmean", "dmax"):
                values = present[f"{structure}_{metric}_gy"].dropna().to_numpy(dtype=np.float64)
                row[f"median_{metric}_gy"] = float(np.median(values)) if values.size else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def _save_table(table: pd.DataFrame, path: Path) -> Path:
    temporary = path.with_suffix(path.suffix + ".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(path)
    return path


def _mask_volume_cc(
    mask: NDArray[np.bool_],
    voxel_size_mm: tuple[float, float, float],
) -> float:
    """Convertir el número de vóxeles a centímetros cúbicos."""
    return float(np.count_nonzero(mask) * np.prod(voxel_size_mm) / 1000)


def _percentage(count: int, total: int) -> float:
    return 100.0 * count / total if total else 0.0
