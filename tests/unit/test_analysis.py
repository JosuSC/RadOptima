"""Tests for exploratory analysis of prepared patient samples."""

# ==============================================================================
# IMPORTS
# ==============================================================================

# Standard-library imports provide filesystem paths for CSV output tests.
from pathlib import Path

# NumPy and pytest support numeric calculations and test assertions.
import numpy as np
import pytest

# Project imports expose the exploratory-analysis public API.
from radoptima.data.analysis import (
    analyze_samples,
    load_samples_for_analysis,
    ptv_volume_table,
    save_exploratory_analysis,
    structure_presence_table,
)
from radoptima.reporting.exploratory import (
    generate_exploratory_report,
    generate_separated_dvh_images,
)

# ==============================================================================
# STRUCTURE PRESENCE TESTS
# ==============================================================================


def test_structure_presence_counts_present_and_missing(make_sample):
    """Verify structure presence and missing counts across splits."""
    # 1. Create two patients with different presence values.
    samples = [
        make_sample(seed=1, split="train", missing=("Larynx",)),
        make_sample(seed=2, split="validation"),
    ]

    # 2. Build the table and select the Larynx row.
    table = structure_presence_table(samples)
    larynx = table.loc[table["structure"] == "Larynx"].iloc[0]

    # 3. Verify combined and per-split counts.
    assert larynx["present"] == 1
    assert larynx["missing"] == 1
    assert larynx["present_percent"] == pytest.approx(50.0)
    assert larynx["train_present"] == 0
    assert larynx["validation_present"] == 1


# ==============================================================================
# PTV VOLUME TESTS
# ==============================================================================


def test_ptv_volume_uses_voxel_size_and_omits_missing_ptvs(make_sample):
    """Verify PTV volumes use voxel size and omit missing structures."""
    # 1. Create a patient with PTV63 missing.
    sample = make_sample(seed=1, split="train", missing=("PTV63",))

    # 2. Calculate PTV volume summaries.
    table = ptv_volume_table([sample])
    ptv70 = table.loc[(table["ptv"] == "PTV70") & (table["cohort"] == "train")].iloc[0]
    ptv63 = table.loc[(table["ptv"] == "PTV63") & (table["cohort"] == "train")].iloc[0]

    # 3. Verify PTV70 volume and PTV63 absence.
    voxel_volume_cc = float(np.prod(sample.voxel_size_mm)) / 1000.0
    assert ptv70["mean_cc"] == pytest.approx(
        np.count_nonzero(sample.structures["PTV70"]) * voxel_volume_cc
    )
    assert ptv63["patients"] == 0


# ==============================================================================
# CSV OUTPUT TESTS
# ==============================================================================


def test_analysis_writes_three_csv_tables(make_sample, tmp_path: Path):
    """Verify the analysis writes one CSV file per summary table."""
    # 1. Build an analysis from one synthetic patient.
    analysis = analyze_samples([make_sample(seed=1, split="train")])

    # 2. Save all tables to the temporary directory.
    paths = save_exploratory_analysis(analysis, tmp_path)

    # 3. Verify names and file creation.
    assert set(paths) == {
        "structure_presence.csv",
        "dose_distribution.csv",
        "ptv_volumes.csv",
    }
    assert all(path.is_file() for path in paths.values())


# ==============================================================================
# INPUT VALIDATION TESTS
# ==============================================================================


def test_load_samples_rejects_unknown_split(tmp_path: Path):
    """Verify unknown split names are rejected before loading data."""
    # 1. Request an invalid split.
    # 2. Verify that loading raises a descriptive validation error.
    with pytest.raises(ValueError, match="Unknown splits"):
        load_samples_for_analysis(tmp_path, splits=("unknown",))


# ==============================================================================
# REPORT GENERATION TESTS
# ==============================================================================


def test_exploratory_report_generates_images_and_captions(make_sample, tmp_path: Path):
    """Verify figures and captioned reports are generated for synthetic data."""
    # 1. Create one synthetic patient from every official split.
    samples = [
        make_sample(seed=1, split="train"),
        make_sample(seed=2, split="validation"),
        make_sample(seed=3, split="test"),
    ]

    # 2. Generate the complete reporting structure.
    generate_exploratory_report(samples, tmp_path)

    # 3. Verify the Markdown report and 22 figures exist.
    assert (tmp_path / "report.md").is_file()
    assert not (tmp_path / "report.html").exists()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 22


# ==============================================================================
# SEPARATED DVH TESTS
# ==============================================================================


def test_separated_dvh_images_include_ptv_and_oar(make_sample, tmp_path: Path):
    """Verify standalone PTV and organ-at-risk DVH images are generated."""
    # 1. Create one patient from each official split.
    samples = [
        make_sample(seed=1, split="train"),
        make_sample(seed=2, split="validation"),
        make_sample(seed=3, split="test"),
    ]

    # 2. Generate only the two requested DVH images.
    paths = generate_separated_dvh_images(samples, tmp_path)

    # 3. Verify both standalone files exist.
    assert set(paths) == {
        "ptv_dvh_separated.png",
        "oar_dvh_separated.png",
    }
    assert all(path.is_file() for path in paths.values())
