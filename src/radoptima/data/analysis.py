"""Exploratory analysis for prepared OpenKBP patient samples."""

# ==============================================================================
# IMPORTS
# ==============================================================================

# Import future annotations to keep public type hints readable and forward-compatible.
from __future__ import annotations

# Standard-library imports provide iterable, dataclass, and filesystem primitives.
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

# NumPy and Pandas provide vectorized calculations and tabular CSV output.
import numpy as np
import pandas as pd
from numpy.typing import NDArray

# Project imports load patient contracts and prepared patient files.
from radoptima.contracts.storage import load_sample
from radoptima.contracts.types import SPLITS, STRUCTURES, TARGETS, PatientSample

# ==============================================================================
# DATA MODELS
# ==============================================================================


@dataclass(frozen=True)
class ExploratoryAnalysis:
    """Store the tables produced by the exploratory analysis."""

    structure_presence: pd.DataFrame
    dose_distribution: pd.DataFrame
    ptv_volumes: pd.DataFrame


# ==============================================================================
# PUBLIC SUMMARY TABLES
# ==============================================================================


def structure_presence_table(samples: Iterable[PatientSample]) -> pd.DataFrame:
    """Count present structures overall and by official data split."""
    # 1. Materialize the iterable so every structure pass uses the same patients.
    sample_list = list(samples)
    rows: list[dict[str, object]] = []

    # 2. Count presence for each structure and official split.
    for structure in STRUCTURES:
        split_counts = {
            split: sum(
                structure in sample.structures
                for sample in sample_list
                if sample.split == split
            )
            for split in SPLITS
        }
        present = sum(split_counts.values())

        # 3. Add the combined presence, missing count, and split counts.
        rows.append(
            {
                "structure": structure,
                "present": present,
                "missing": len(sample_list) - present,
                "present_percent": _percentage(present, len(sample_list)),
                "train_present": split_counts["train"],
                "validation_present": split_counts["validation"],
                "test_present": split_counts["test"],
            }
        )

    # 4. Return one summary row per structure.
    return pd.DataFrame(rows)


def dose_distribution_table(samples: Iterable[PatientSample]) -> pd.DataFrame:
    """Summarize reference-dose values inside each valid-dose region."""
    # 1. Materialize the samples and prepare the result rows.
    sample_list = list(samples)
    rows: list[dict[str, object]] = []

    # 2. Build a distribution for every split and the complete cohort.
    for split in (*SPLITS, "all"):
        split_samples = (
            sample_list
            if split == "all"
            else [sample for sample in sample_list if sample.split == split]
        )
        dose_values = [
            sample.dose_gy[sample.possible_dose_mask]
            for sample in split_samples
            if sample.dose_gy is not None
        ]

        # 3. Keep a stable empty row when a cohort has no reference dose.
        if not dose_values:
            rows.append(_empty_distribution_row(split))
            continue

        # 4. Flatten valid voxels and calculate descriptive dose statistics.
        combined = np.concatenate(dose_values).astype(np.float32)
        rows.append(
            {
                "cohort": split,
                "patients": len(dose_values),
                "mean_gy": float(combined.mean()),
                "median_gy": float(np.median(combined)),
                "std_gy": float(combined.std()),
                "min_gy": float(combined.min()),
                "max_gy": float(combined.max()),
                "nonzero_percent": _percentage(
                    int(np.count_nonzero(combined)),
                    int(combined.size),
                ),
            }
        )

    # 5. Return the split and cohort distributions as a table.
    return pd.DataFrame(rows)


def ptv_volume_table(samples: Iterable[PatientSample]) -> pd.DataFrame:
    """Summarize PTV volumes in cubic centimeters for each PTV and split."""
    # 1. Materialize samples so PTVs can be evaluated across cohorts.
    sample_list = list(samples)
    rows: list[dict[str, object]] = []

    # 2. Calculate volumes for every PTV in every split and the full cohort.
    for ptv in TARGETS:
        for cohort in (*SPLITS, "all"):
            volumes = [
                _mask_volume_cc(sample.structures[ptv], sample.voxel_size_mm)
                for sample in sample_list
                if (cohort == "all" or sample.split == cohort)
                and ptv in sample.structures
            ]

            # 3. Convert the volume list into one summary row.
            rows.append(_volume_row(ptv, cohort, volumes))

    # 4. Return the PTV volume summaries.
    return pd.DataFrame(rows)


def analyze_samples(samples: Iterable[PatientSample]) -> ExploratoryAnalysis:
    """Build all exploratory tables from a sample sequence."""
    # 1. Materialize the samples once for a consistent analysis.
    sample_list = list(samples)

    # 2. Build the three coordinated summary tables.
    # 3. Return them as one immutable analysis object.
    return ExploratoryAnalysis(
        structure_presence=structure_presence_table(sample_list),
        dose_distribution=dose_distribution_table(sample_list),
        ptv_volumes=ptv_volume_table(sample_list),
    )


# ==============================================================================
# DATA LOADING
# ==============================================================================


def load_prepared_samples(processed: Path) -> list[PatientSample]:
    """Load all prepared NPZ samples from the official splits."""
    # 1. Traverse only the train, validation, and test directories.
    samples: list[PatientSample] = []

    # 2. Sort files and load each patient with the shared storage contract.
    for split in SPLITS:
        for path in sorted((processed / split).glob("*.npz")):
            samples.append(load_sample(path))

    # 3. Return the loaded, immutable patient samples.
    return samples


def load_samples_for_analysis(
    processed: Path,
    *,
    splits: Sequence[str] = SPLITS,
) -> list[PatientSample]:
    """Load one or more prepared splits for exploratory analysis."""
    # 1. Reject split names outside the project contract.
    unknown_splits = set(splits) - set(SPLITS)
    if unknown_splits:
        raise ValueError(f"Unknown splits: {sorted(unknown_splits)}")

    # 2. Load sorted NPZ files for the requested splits.
    samples: list[PatientSample] = []
    for split in splits:
        for path in sorted((processed / split).glob("*.npz")):
            samples.append(load_sample(path))

    # 3. Return the selected patient samples.
    return samples


# ==============================================================================
# CSV OUTPUT
# ==============================================================================


def save_exploratory_analysis(
    analysis: ExploratoryAnalysis,
    output_directory: Path,
) -> dict[str, Path]:
    """Write each exploratory table as a reproducible CSV file."""
    # 1. Create the output directory and collect named tables.
    output_directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "structure_presence.csv": analysis.structure_presence,
        "dose_distribution.csv": analysis.dose_distribution,
        "ptv_volumes.csv": analysis.ptv_volumes,
    }

    # 2. Save every table atomically and collect the resulting paths.
    # 3. Return a mapping that makes downstream output reporting explicit.
    return {
        filename: _save_table(table, output_directory / filename)
        for filename, table in tables.items()
    }


# ==============================================================================
# PRIVATE HELPERS
# ==============================================================================


def _save_table(table: pd.DataFrame, path: Path) -> Path:
    """Write a table atomically to avoid leaving partial CSV files."""
    # 1. Write to a temporary CSV file.
    temporary = path.with_suffix(path.suffix + ".tmp")
    table.to_csv(temporary, index=False)

    # 2. Replace the final path only after writing completes.
    temporary.replace(path)
    return path


def _mask_volume_cc(
    mask: NDArray[np.bool_],
    voxel_size_mm: tuple[float, float, float],
) -> float:
    """Convert a structure mask voxel count into cubic centimeters."""
    # 1. Calculate the volume represented by one voxel.
    voxel_volume_cc = float(np.prod(voxel_size_mm)) / 1000.0

    # 2. Multiply it by the number of structure voxels.
    return float(np.count_nonzero(mask) * voxel_volume_cc)


def _volume_row(
    ptv: str,
    cohort: str,
    volumes: Sequence[float],
) -> dict[str, object]:
    """Create one PTV-volume summary row."""
    # 1. Preserve a stable row shape when no PTV is present.
    if not volumes:
        return {
            "ptv": ptv,
            "cohort": cohort,
            "patients": 0,
            "mean_cc": np.nan,
            "median_cc": np.nan,
            "std_cc": np.nan,
            "min_cc": np.nan,
            "max_cc": np.nan,
        }

    # 2. Convert volumes to an array and calculate descriptive statistics.
    values = np.asarray(volumes, dtype=np.float64)

    # 3. Return patient count and volume summary values.
    return {
        "ptv": ptv,
        "cohort": cohort,
        "patients": int(values.size),
        "mean_cc": float(values.mean()),
        "median_cc": float(np.median(values)),
        "std_cc": float(values.std()),
        "min_cc": float(values.min()),
        "max_cc": float(values.max()),
    }


def _empty_distribution_row(cohort: str) -> dict[str, object]:
    """Create a consistent dose-distribution row when no dose is available."""
    # 1. Report patient count and fill numeric fields with missing values.
    return {
        "cohort": cohort,
        "patients": 0,
        "mean_gy": np.nan,
        "median_gy": np.nan,
        "std_gy": np.nan,
        "min_gy": np.nan,
        "max_gy": np.nan,
        "nonzero_percent": np.nan,
    }


def _percentage(count: int, total: int) -> float:
    """Calculate a percentage safely when the denominator is zero."""
    # 1. Avoid division by zero for an empty patient collection.
    if total == 0:
        return 0.0

    # 2. Convert the fraction to a percentage.
    return 100.0 * count / total
