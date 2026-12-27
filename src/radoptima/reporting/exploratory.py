"""Generate readable exploratory-analysis figures and reports."""

# ==============================================================================
# IMPORTS
# ==============================================================================

# Import future annotations to keep public type hints readable and forward-compatible.
from __future__ import annotations

# Standard-library imports provide counters, HTML escaping, and filesystem primitives.
import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

# Configure Matplotlib for non-interactive report generation before importing pyplot.
import matplotlib

matplotlib.use("Agg")

# NumPy and Pandas support vector calculations and tabular summaries.
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy import ndimage

# Project contracts define the structure names and immutable patient sample model.
from radoptima.contracts.types import SPLITS, STRUCTURES, TARGETS, PatientSample

logger = logging.getLogger(__name__)

# ==============================================================================
# CONSTANTS
# ==============================================================================

COLOR_PALETTE = (
    "#315A7D",
    "#C65D38",
    "#6A994E",
    "#7B61A8",
    "#D9A21B",
)


# ==============================================================================
# PUBLIC REPORT API
# ==============================================================================


def generate_separated_dvh_images(
    samples: Sequence[PatientSample],
    output_directory: Path,
) -> dict[str, Path]:
    """Generate separate PTV and organ-at-risk DVH images with one curve per panel."""
    # 1. Create the requested output directory and validate the sample collection.
    sample_list = list(samples)
    if not sample_list:
        raise ValueError("At least one patient sample is required.")
    output_directory.mkdir(parents=True, exist_ok=True)

    # 2. Generate PTV and organ-at-risk panels independently.
    ptv_path = output_directory / "ptv_dvh_separated.png"
    oar_path = output_directory / "oar_dvh_separated.png"
    _save_separated_ptv_dvh(sample_list, ptv_path)
    _save_separated_oar_dvh(sample_list, oar_path)

    # 3. Return both standalone image paths.
    return {
        "ptv_dvh_separated.png": ptv_path,
        "oar_dvh_separated.png": oar_path,
    }


def generate_exploratory_report(
    samples: Sequence[PatientSample],
    output_directory: Path,
) -> dict[str, Path]:
    """Create CSV tables, critical figures, and captioned Markdown/HTML reports."""
    # 1. Materialize and validate the sample collection.
    sample_list = list(samples)
    if not sample_list:
        raise ValueError("At least one patient sample is required.")

    # 2. Create separate directories for tables and figures.
    tables_directory = output_directory / "tables"
    figures_directory = output_directory / "figures"
    tables_directory.mkdir(parents=True, exist_ok=True)
    figures_directory.mkdir(parents=True, exist_ok=True)

    # 3. Generate every figure and keep its short explanatory caption.
    figures, captions = _generate_figures(sample_list, figures_directory)

    # 4. Build a detailed Markdown report with captions.
    markdown_path = output_directory / "report.md"
    _write_markdown_report(sample_list, markdown_path, figures, captions)

    # 5. Write a machine-readable dataset summary.
    summary_path = tables_directory / "dataset_summary.csv"
    _dataset_summary(sample_list).to_csv(summary_path, index=False)

    # 6. Write detailed clinical, geometric, and split-comparison tables.
    tables_directory.joinpath("structure_dose_metrics.csv").write_text(
        _structure_dose_metrics_table(sample_list).to_csv(index=False),
        encoding="utf-8",
    )
    tables_directory.joinpath("ptv_overlap.csv").write_text(
        _ptv_overlap_table(sample_list).to_csv(index=False),
        encoding="utf-8",
    )
    tables_directory.joinpath("voxel_size_distribution.csv").write_text(
        _voxel_size_table(sample_list).to_csv(index=False),
        encoding="utf-8",
    )
    tables_directory.joinpath("anatomy_dose_correlations.csv").write_text(
        _anatomy_dose_correlation_table(sample_list).to_csv(index=False),
        encoding="utf-8",
    )
    tables_directory.joinpath("anatomical_spatial_summary.csv").write_text(
        _spatial_summary_table(sample_list).to_csv(index=False),
        encoding="utf-8",
    )
    tables_directory.joinpath("split_comparison.csv").write_text(
        _split_comparison_table(sample_list).to_csv(index=False),
        encoding="utf-8",
    )
    tables_directory.joinpath("extreme_cases.csv").write_text(
        _extreme_cases_table(sample_list).to_csv(index=False),
        encoding="utf-8",
    )
    tables_directory.joinpath("ptv_geometry_quality.csv").write_text(
        _ptv_geometry_table(sample_list).to_csv(index=False),
        encoding="utf-8",
    )

    # 7. Return report and summary paths for CLI reporting.
    return {
        "report.md": markdown_path,
        "dataset_summary.csv": summary_path,
        **{filename: path for filename, path in figures.items()},
    }


# ==============================================================================
# FIGURE GENERATION
# ==============================================================================


def _generate_figures(
    samples: Sequence[PatientSample],
    output_directory: Path,
) -> tuple[dict[str, Path], dict[str, str]]:
    """Generate the complete set of exploratory-analysis figures."""
    captions = {
        "01_split_distribution.png": (
            "Shows the number of patients assigned to each official OpenKBP partition: "
            "200 for training, 40 for validation, and 100 for testing. It verifies that "
            "the local dataset preserves the challenge protocol and prevents accidental "
            "mixing or loss of patients before model training."
        ),
        "02_structure_presence.png": (
            "Counts patients containing each PTV or organ-at-risk mask. Missing structures "
            "are normal in OpenKBP and become all-zero input channels. This reveals anatomical "
            "completeness and helps identify structures that are sparse or unreliable for "
            "perturbation and uncertainty experiments."
        ),
        "03_missing_structure_patterns.png": (
            "Summarizes individual missing structures and the most frequent combinations of "
            "absences. It distinguishes isolated omissions from systematic co-missing patterns "
            "that may create natural out-of-distribution cases or bias model inputs."
        ),
        "04_ptv_volume_distribution.png": (
            "Displays physical volumes for PTV70, PTV63, and PTV56 using points and box "
            "summaries. It exposes asymmetry, variability, and extreme target sizes that can "
            "affect geometric learning and the interpretation of dose-prediction errors."
        ),
        "05_ptv_volume_histograms.png": (
            "Compares PTV volume distributions across training, validation, and test. Similar "
            "distributions support a representative partition; clear shifts may indicate "
            "sampling bias or explain differences in model performance across splits."
        ),
        "06_dose_distribution.png": (
            "Characterizes reference-dose values inside the valid-dose region with a histogram "
            "and cumulative curve for every split. It exposes dose range, central tendency, "
            "and extreme values, supporting normalization checks and model-evaluation design."
        ),
        "07_valid_region_fraction.png": (
            "Measures the fraction of the 128-cubic grid belonging to the valid-dose mask for "
            "each patient. The region is small and highly variable, so predictions and metrics "
            "must be evaluated inside this spatial mask rather than across the entire volume."
        ),
        "08_voxel_and_structure_volumes.png": (
            "Shows physical voxel dimensions and median volumes for PTV and organ structures. "
            "It verifies spatial resolution and units, and explains volume differences and "
            "geometric coverage among patients."
        ),
        "09_ct_distribution.png": (
            "Shows OpenKBP CT values inside the valid-dose region by split. OpenKBP CT units "
            "are not standard Hounsfield units: air is near zero and soft tissue can approach "
            "1000. The distribution also checks that clipping and normalization are appropriate."
        ),
        "10_representative_anatomy.png": (
            "Displays a typical central axial slice as CT, PTV contours, and reference dose. "
            "The patient is nearest the median PTV70 volume, providing a visual check that "
            "masks, grid orientation, contours, and dose maps are correctly aligned."
        ),
        "11_voxel_size_distribution.png": (
            "Compares each physical voxel dimension across training, validation, and test. "
            "Differences in spacing affect true PTV and organ volumes, so this chart detects "
            "resolution heterogeneity and supports physical-volume conversions."
        ),
        "12_valid_region_volume.png": (
            "Reports valid-dose volume both in cubic centimeters and as a fraction of the grid. "
            "Absolute volume reflects anatomy and voxel spacing, while relative volume reflects "
            "grid coverage, revealing systematic geometric differences."
        ),
        "13_ptv_overlap.png": (
            "Measures pairwise overlap among PTV70, PTV63, and PTV56 as a percentage of the "
            "smaller target. It validates nested planning geometry and identifies unusual "
            "overlaps that could influence dose prediction."
        ),
        "14_structure_missing_heatmap.png": (
            "Counts pairwise co-occurrences of missing structures. It distinguishes independent "
            "absences from correlated omissions and helps anticipate patient-specific missing "
            "channels, rare anatomy combinations, and perturbation edge cases."
        ),
        "15_dose_metrics_by_structure.png": (
            "Summarizes D95 for targets and Dmean/Dmax for structures, combining clinically "
            "interpretable dose metrics with physical mask volumes. It highlights unusually "
            "high or low doses and provides a compact summary of the reference plans."
        ),
        "16_anatomy_dose_correlations.png": (
            "Measures linear relationships among PTV volume, valid-region coverage, voxel volume, "
            "structure count, mean dose, and maximum dose. Strong correlations help explain which "
            "geometric features are associated with dose and where simple size effects may exist."
        ),
        "17_spatial_presence.png": (
            "Projects mean structure presence across the cohort onto each structure's principal "
            "spatial slice. It reveals anatomical location, alignment, and typical spatial extent, "
            "and can expose systematic left-right or superior-inferior shifts."
        ),
        "18_split_comparison.png": (
            "Summarizes PTV70 volume, valid-region fraction, reference dose, and missing "
            "structures by official split. It is a compact guard against partition drift "
            "and confirms whether validation and test remain representative of training."
        ),
        "19_extreme_cases.png": (
            "Lists visual extremes for valid-region coverage, PTV70 volume, maximum dose, and "
            "missing structures. These patients are useful for robustness tests and error analysis "
            "because they may stress rare geometries or incomplete anatomy."
        ),
        "20_ptv_geometry_quality.png": (
            "Compares PTV connected components with a surface-to-volume complexity proxy. Complex "
            "or fragmented targets may be harder to learn and can reveal segmentation or mask "
            "irregularities requiring separate outlier review."
        ),
        "21_ptv_dvh.png": (
            "Combines PTV70, PTV63, and PTV56 mean DVH curves in one graph with 10th-90th "
            "percentile bands. It describes how the prescribed target volumes receive dose across "
            "the cohort and is the key dose-coverage summary for planning targets."
        ),
        "22_oar_dvh.png": (
            "Shows one mean DVH curve and 10th-90th percentile band per organ at risk. It compares "
            "how sensitive structures receive dose and identifies organs with broad variability or "
            "undesirable high-dose exposure."
        ),
    }

    # 1. Generate each panel with a stable filename and noninteractive backend.
    logger.info("Generating figure 01/22: split distribution")
    _save_split_distribution(samples, output_directory / "01_split_distribution.png")
    logger.info("Generating figure 02/22: structure presence")
    _save_structure_presence(samples, output_directory / "02_structure_presence.png")
    logger.info("Generating figure 03/22: missing structure patterns")
    _save_missing_structure_patterns(
        samples,
        output_directory / "03_missing_structure_patterns.png",
    )
    logger.info("Generating figure 04/22: PTV volume distribution")
    _save_ptv_volume_distribution(
        samples,
        output_directory / "04_ptv_volume_distribution.png",
    )
    logger.info("Generating figure 05/22: PTV volume histograms")
    _save_ptv_volume_histograms(
        samples,
        output_directory / "05_ptv_volume_histograms.png",
    )
    logger.info("Generating figure 06/22: dose distribution")
    _save_dose_distribution(samples, output_directory / "06_dose_distribution.png")
    logger.info("Generating figure 07/22: valid region fraction")
    _save_valid_region_fraction(
        samples,
        output_directory / "07_valid_region_fraction.png",
    )
    logger.info("Generating figure 08/22: voxel and structure volumes")
    _save_voxel_and_structure_volumes(
        samples,
        output_directory / "08_voxel_and_structure_volumes.png",
    )
    logger.info("Generating figure 09/22: CT distribution")
    _save_ct_distribution(samples, output_directory / "09_ct_distribution.png")
    logger.info("Generating figure 10/22: representative anatomy")
    _save_representative_anatomy(
        samples,
        output_directory / "10_representative_anatomy.png",
    )
    logger.info("Generating figure 11/22: voxel size distribution")
    _save_voxel_size_distribution(samples, output_directory / "11_voxel_size_distribution.png")
    logger.info("Generating figure 12/22: valid region volume")
    _save_valid_region_volume(samples, output_directory / "12_valid_region_volume.png")
    logger.info("Generating figure 13/22: PTV overlap")
    _save_ptv_overlap(samples, output_directory / "13_ptv_overlap.png")
    logger.info("Generating figure 14/22: structure co-missing heatmap")
    _save_structure_missing_heatmap(samples, output_directory / "14_structure_missing_heatmap.png")
    logger.info("Generating figure 15/20: structure dose metrics")
    _save_dose_metrics_by_structure(
        samples,
        output_directory / "15_dose_metrics_by_structure.png",
    )
    logger.info("Generating figure 16/20: anatomy-dose correlations")
    _save_anatomy_dose_correlations(
        samples,
        output_directory / "16_anatomy_dose_correlations.png",
    )
    logger.info("Generating figure 17/20: spatial presence")
    _save_spatial_presence(samples, output_directory / "17_spatial_presence.png")
    logger.info("Generating figure 18/20: split comparison")
    _save_split_comparison(samples, output_directory / "18_split_comparison.png")
    logger.info("Generating figure 19/20: extreme cases")
    _save_extreme_cases(samples, output_directory / "19_extreme_cases.png")
    logger.info("Generating figure 20/20: PTV geometry quality")
    _save_ptv_geometry_quality(
        samples,
        output_directory / "20_ptv_geometry_quality.png",
    )
    logger.info("Generating figure 21/22: PTV DVH with dispersion")
    _save_separated_ptv_dvh(samples, output_directory / "21_ptv_dvh.png")
    logger.info("Generating figure 22/22: organ-at-risk DVH with dispersion")
    _save_separated_oar_dvh(samples, output_directory / "22_oar_dvh.png")

    # 2. Attach captions to generated image paths.
    figures = {filename: (output_directory / filename) for filename in captions}
    return figures, captions


# ==============================================================================
# SUMMARY TABLES
# ==============================================================================


def _dataset_summary(samples: Sequence[PatientSample]) -> pd.DataFrame:
    """Create a compact dataset-level summary of size and completeness."""
    # 1. Count patients and structure completeness for each split.
    rows: list[dict[str, object]] = []
    for split in (*SPLITS, "all"):
        split_samples = (
            samples if split == "all" else [sample for sample in samples if sample.split == split]
        )
        complete = sum(len(sample.missing_structures) == 0 for sample in split_samples)
        valid_fraction = np.mean(
            [
                np.count_nonzero(sample.possible_dose_mask) / sample.possible_dose_mask.size
                for sample in split_samples
            ]
        )
        rows.append(
            {
                "cohort": split,
                "patients": len(split_samples),
                "complete_anatomies": complete,
                "patients_with_missing_structures": len(split_samples) - complete,
                "mean_valid_region_fraction": float(valid_fraction),
            }
        )

    # 2. Return one row per split and the complete cohort.
    return pd.DataFrame(rows)


# ==============================================================================
# INDIVIDUAL FIGURES
# ==============================================================================


def _save_split_distribution(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Create a donut chart of the official split distribution."""
    # 1. Count patients and preserve the official split order.
    counts = [sum(sample.split == split for sample in samples) for split in SPLITS]

    # 2. Draw the donut and place percentages beside labels.
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    wedges, _labels, _percentages = ax.pie(
        counts,
        labels=[split.title() for split in SPLITS],
        autopct="%1.1f%%",
        startangle=90,
        colors=COLOR_PALETTE,
        wedgeprops={"width": 0.42, "edgecolor": "white"},
    )
    ax.set_title("Official OpenKBP Split Distribution", fontsize=14, weight="bold")
    ax.text(
        0,
        0,
        f"{sum(counts)}\npatients",
        ha="center",
        va="center",
        fontsize=12,
        weight="bold",
    )
    ax.legend(
        wedges,
        [f"{split.title()}: {count}" for split, count in zip(SPLITS, counts, strict=True)],
        loc="lower left",
        bbox_to_anchor=(-0.24, -0.12),
    )
    _save_figure(fig, path)


def _save_structure_presence(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Create horizontal structure-presence bars."""
    # 1. Calculate patient counts and percentages for every structure.
    counts = [sum(structure in sample.structures for sample in samples) for structure in STRUCTURES]
    percentages = 100 * np.asarray(counts) / len(samples)
    order = np.argsort(percentages)

    # 2. Draw labeled bars ordered from most complete to least complete.
    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    ax.barh(
        np.asarray(STRUCTURES)[order],
        percentages[order],
        color=COLOR_PALETTE[0],
        edgecolor="white",
    )
    ax.set_xlim(0, 100)
    ax.set_xlabel("Patients with structure (%)")
    ax.set_title("Anatomical Structure Presence", fontsize=14, weight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.25)

    # 3. Add exact counts and percentages.
    for y, percent, count in zip(
        range(len(STRUCTURES)),
        percentages[order],
        np.asarray(counts)[order],
        strict=True,
    ):
        ax.text(percent + 1, y, f"{count} ({percent:.1f}%)", va="center", fontsize=9)

    _save_figure(fig, path)


def _save_missing_structure_patterns(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Create missing-structure frequency and combination panels."""
    # 1. Count missing structures and exact combinations.
    missing_counts = Counter(
        structure for sample in samples for structure in sample.missing_structures
    )
    combination_counts = Counter(
        ", ".join(sample.missing_structures) or "None" for sample in samples
    )
    top_combinations = combination_counts.most_common(8)

    # 2. Draw missing frequency and the most common patterns.
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    names = list(missing_counts)
    values = [missing_counts[name] for name in names]
    axes[0].barh(names, values, color=COLOR_PALETTE[1])
    axes[0].set_xlabel("Missing patients")
    axes[0].set_title("Missing Structures", fontsize=12, weight="bold")
    axes[0].grid(axis="x", linestyle="--", alpha=0.25)

    names = [name if len(name) < 35 else name[:32] + "..." for name, _ in top_combinations]
    values = [count for _, count in top_combinations]
    axes[1].barh(names[::-1], values[::-1], color=COLOR_PALETTE[2])
    axes[1].set_xlabel("Patients")
    axes[1].set_title("Most Common Missing Patterns", fontsize=12, weight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.25)

    _save_figure(fig, path)


def _save_ptv_volume_distribution(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Create PTV volume box plots with patient points."""
    # 1. Collect present PTV volumes by target.
    volume_groups = [_ptv_volumes(samples, ptv) for ptv in TARGETS]

    # 2. Draw boxes and jittered patient points to expose outliers.
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    ax.boxplot(volume_groups, tick_labels=TARGETS, patch_artist=True, showmeans=True)
    for index, volumes in enumerate(volume_groups, start=1):
        jitter = np.random.default_rng(index).uniform(-0.08, 0.08, len(volumes))
        ax.scatter(
            index + jitter,
            volumes,
            s=14,
            alpha=0.38,
            color=COLOR_PALETTE[index - 1],
        )
    ax.set_ylabel("Volume (cm³)")
    ax.set_title("Planning Target Volume Distribution", fontsize=14, weight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    _save_figure(fig, path)


def _save_ptv_volume_histograms(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Create PTV volume histograms across official splits."""
    # 1. Draw one panel per PTV and overlay split histograms.
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for axis, ptv in zip(axes, TARGETS, strict=True):
        for index, split in enumerate(SPLITS):
            split_samples = [sample for sample in samples if sample.split == split]
            volumes = _ptv_volumes(split_samples, ptv)
            if volumes:
                axis.hist(
                    volumes,
                    bins=12,
                    alpha=0.38,
                    label=split.title(),
                    color=COLOR_PALETTE[index],
                    edgecolor="white",
                )
        axis.set_title(ptv)
        axis.set_xlabel("Volume (cm³)")
        axis.set_ylabel("Patients")
        axis.grid(axis="y", linestyle="--", alpha=0.20)
        axis.legend(fontsize=8, loc="upper right")
    fig.suptitle("PTV Volume Distributions by Split", fontsize=14, weight="bold")
    _save_figure(fig, path)


def _save_dose_distribution(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Create dose histograms and cumulative dose curves."""
    # 1. Collect valid-dose voxels for each official split.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for index, split in enumerate(SPLITS):
        doses = _valid_dose_values([sample for sample in samples if sample.split == split])
        if not doses.size:
            continue

        # 2. Add histogram and cumulative distribution panels.
        axes[0].hist(
            doses,
            bins=80,
            density=True,
            alpha=0.32,
            label=split.title(),
            color=COLOR_PALETTE[index],
        )
        sorted_doses = np.sort(doses)
        cumulative = np.linspace(0, 1, sorted_doses.size)
        axes[1].plot(
            sorted_doses,
            cumulative,
            label=split.title(),
            color=COLOR_PALETTE[index],
            linewidth=2,
        )

    axes[0].set_xlabel("Reference dose (Gy)")
    axes[0].set_ylabel("Probability density")
    axes[0].set_title("Dose Histogram", fontsize=12, weight="bold")
    axes[0].grid(linestyle="--", alpha=0.20)
    axes[0].legend(loc="upper right")

    axes[1].set_xlabel("Reference dose (Gy)")
    axes[1].set_ylabel("Cumulative fraction")
    axes[1].set_title("Dose Cumulative Curve", fontsize=12, weight="bold")
    axes[1].grid(linestyle="--", alpha=0.20)
    axes[1].legend(loc="lower right")
    _save_figure(fig, path)


def _save_valid_region_fraction(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Create a histogram of valid-dose region fraction by split."""
    # 1. Calculate each patient's fraction of valid-dose voxels.
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    fractions = []
    for index, split in enumerate(SPLITS):
        split_fractions = [
            np.count_nonzero(sample.possible_dose_mask) / sample.possible_dose_mask.size
            for sample in samples
            if sample.split == split
        ]
        fractions.extend(100 * np.asarray(split_fractions))
        ax.hist(
            100 * np.asarray(split_fractions),
            bins=15,
            alpha=0.42,
            label=split.title(),
            color=COLOR_PALETTE[index],
            edgecolor="white",
        )

    # 2. Mark the cohort median and explain the scale.
    if fractions:
        ax.axvline(
            float(np.median(fractions)),
            color="#202020",
            linestyle="--",
            linewidth=2,
            label=f"Cohort median: {np.median(fractions):.2f}%",
        )
    ax.set_xlabel("Valid-dose voxels (% of 128³ grid)")
    ax.set_ylabel("Patients")
    ax.set_title("Valid-Dose Region Fraction", fontsize=14, weight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.20)
    ax.legend(fontsize=9, loc="upper left")
    _save_figure(fig, path)


def _save_voxel_and_structure_volumes(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Create voxel-size and median structure-volume summary panels."""
    # 1. Summarize voxel dimensions and all structure volumes.
    voxel_sizes = np.asarray([sample.voxel_size_mm for sample in samples])
    structure_volumes: dict[str, list[float]] = {structure: [] for structure in STRUCTURES}
    for sample in samples:
        for structure, mask in sample.structures.items():
            voxel_volume_cc = float(np.prod(sample.voxel_size_mm)) / 1000
            structure_volumes[structure].append(float(np.count_nonzero(mask) * voxel_volume_cc))

    structure_medians = [
        float(np.median(structure_volumes[structure])) if structure_volumes[structure] else 0.0
        for structure in STRUCTURES
    ]
    order = np.argsort(structure_medians)

    # 2. Draw voxel-size bars and structure-volume medians.
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    voxel_medians = np.median(voxel_sizes, axis=0)
    axes[0].bar(
        ("Axis 0", "Axis 1", "Axis 2"),
        voxel_medians,
        color=COLOR_PALETTE[:3],
    )
    axes[0].set_ylabel("Voxel size (mm)")
    axes[0].set_title("Median Voxel Dimensions", fontsize=12, weight="bold")

    axes[1].barh(
        np.asarray(STRUCTURES)[order],
        np.asarray(structure_medians)[order],
        color=COLOR_PALETTE[3],
    )
    axes[1].set_xlabel("Median volume (cm³)")
    axes[1].set_title("Median Structure Volumes", fontsize=12, weight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.25)
    _save_figure(fig, path)


def _save_ct_distribution(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Create CT distributions for air and body tissue."""
    # 1. Combine CT values inside body masks for each split.
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for index, split in enumerate(SPLITS):
        split_values = [
            sample.ct[sample.possible_dose_mask].ravel()
            for sample in samples
            if sample.split == split
        ]
        ct_values = (
            np.concatenate(split_values) if split_values else np.asarray([], dtype=np.float32)
        )
        if ct_values.size:
            ax.hist(
                ct_values,
                bins=100,
                density=True,
                alpha=0.38,
                label=split.title(),
                color=COLOR_PALETTE[index],
            )

    # 2. Mark the known OpenKBP CT behavior and save.
    ax.axvline(0, color="#202020", linestyle="--", linewidth=1.5)
    ax.set_xlabel("OpenKBP CT value")
    ax.set_ylabel("Probability density")
    ax.set_title("CT Distribution Inside the Valid-Dose Region", fontsize=14, weight="bold")
    ax.grid(linestyle="--", alpha=0.20)
    ax.legend(loc="upper right")
    _save_figure(fig, path)


def _save_representative_anatomy(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Create representative central-slice panels for the most typical PTV volume."""
    # 1. Select the patient nearest the median PTV70 volume.
    candidates = [sample for sample in samples if "PTV70" in sample.structures]
    if not candidates:
        candidates = list(samples)
    volumes = np.asarray([_ptv_volumes([sample], "PTV70")[0] for sample in candidates])
    representative = candidates[int(np.argmin(np.abs(volumes - np.median(volumes))))]

    # 2. Display CT, PTV contours, and reference dose on a central axial slice.
    slice_index = representative.ct.shape[2] // 2
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    ct_slice = representative.ct[:, :, slice_index]
    im = axes[0].imshow(ct_slice.T, cmap="gray", origin="lower")
    axes[0].set_title("CT")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    axes[1].imshow(ct_slice.T, cmap="gray", origin="lower")
    for structure in TARGETS:
        if structure not in representative.structures:
            continue
        axes[1].contour(
            representative.structures[structure][:, :, slice_index].T,
            levels=[0.5],
            colors=[{"PTV70": "#E74C3C", "PTV63": "#F1C40F", "PTV56": "#27AE60"}[structure]],
            linewidths=1.2,
        )
    axes[1].set_title("PTV Contours")

    if representative.dose_gy is not None:
        dose_slice = representative.dose_gy[:, :, slice_index]
        im = axes[2].imshow(dose_slice.T, cmap="turbo", origin="lower")
        fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04, label="Gy")
    else:
        axes[2].text(
            0.5,
            0.5,
            "Reference dose unavailable",
            ha="center",
            va="center",
        )
    axes[2].set_title("Reference Dose")

    for axis in axes:
        axis.set_xlabel("Left-right voxel")
        axis.set_ylabel("Anterior-posterior voxel")
    fig.suptitle(
        f"Representative Patient: {representative.patient_id}",
        fontsize=14,
        weight="bold",
    )
    _save_figure(fig, path)


def _save_voxel_size_distribution(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Plot physical voxel-size distributions across axes and splits."""
    # 1. Collect each physical dimension by official split.
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for axis_index, axis in enumerate(axes):
        for split_index, split in enumerate(SPLITS):
            values = [
                sample.voxel_size_mm[axis_index] for sample in samples if sample.split == split
            ]
            axis.hist(
                values,
                bins=12,
                alpha=0.38,
                label=split.title(),
                color=COLOR_PALETTE[split_index],
            )
        axis.set_title(f"Voxel axis {axis_index}")
        axis.set_xlabel("Size (mm)")
        axis.set_ylabel("Patients")
        axis.legend(loc="upper right")
        axis.grid(axis="y", linestyle="--", alpha=0.20)
    fig.suptitle("Voxel-Size Distribution", fontsize=14, weight="bold")
    _save_figure(fig, path)


def _save_valid_region_volume(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Plot absolute and relative valid-dose region volumes."""
    # 1. Calculate patient-specific absolute and relative volumes.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    absolute: list[float] = []
    relative: list[float] = []
    for index, split in enumerate(SPLITS):
        split_absolute = [
            np.count_nonzero(sample.possible_dose_mask)
            * float(np.prod(sample.voxel_size_mm))
            / 1000
            for sample in samples
            if sample.split == split
        ]
        split_relative = [
            100 * np.count_nonzero(sample.possible_dose_mask) / sample.possible_dose_mask.size
            for sample in samples
            if sample.split == split
        ]
        absolute.extend(split_absolute)
        relative.extend(split_relative)
        axes[0].hist(
            split_absolute,
            bins=15,
            alpha=0.42,
            label=split.title(),
            color=COLOR_PALETTE[index],
        )
        axes[1].hist(
            split_relative,
            bins=15,
            alpha=0.42,
            label=split.title(),
            color=COLOR_PALETTE[index],
        )

    # 2. Mark cohort medians for quick comparison.
    if absolute:
        axes[0].axvline(
            float(np.median(absolute)),
            linestyle="--",
            color="#202020",
            label=f"Median: {np.median(absolute):.1f} cm³",
        )
    if relative:
        axes[1].axvline(
            float(np.median(relative)),
            linestyle="--",
            color="#202020",
            label=f"Median: {np.median(relative):.2f}%",
        )
    axes[0].set_xlabel("Valid-region volume (cm³)")
    axes[1].set_xlabel("Valid-region fraction (%)")
    axes[0].set_ylabel("Patients")
    axes[1].set_ylabel("Patients")
    axes[0].set_title("Absolute Valid Region", fontsize=12, weight="bold")
    axes[1].set_title("Relative Valid Region", fontsize=12, weight="bold")
    for axis in axes:
        axis.grid(axis="y", linestyle="--", alpha=0.20)
        axis.legend(loc="upper right")
    fig = axes[0].figure
    fig.suptitle("Valid-Dose Region Volume", fontsize=14, weight="bold")
    _save_figure(fig, path)


def _save_ptv_overlap(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Plot pairwise PTV overlap and overlap fractions."""
    # 1. Aggregate intersection voxel counts for every PTV pair.
    pairs: list[tuple[str, str, list[float]]] = []
    for first_index, first in enumerate(TARGETS):
        for second in TARGETS[first_index + 1 :]:
            fractions = []
            for sample in samples:
                if first not in sample.structures or second not in sample.structures:
                    continue
                intersection = np.count_nonzero(
                    sample.structures[first] & sample.structures[second]
                )
                smaller = min(
                    np.count_nonzero(sample.structures[first]),
                    np.count_nonzero(sample.structures[second]),
                )
                fractions.append(100 * intersection / smaller if smaller else 0.0)
            pairs.append((first, second, fractions))

    # 2. Draw one box plot per PTV pair.
    labels = [f"{first}-{second}" for first, second, _ in pairs]
    groups = [fractions for _, _, fractions in pairs]
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ax.boxplot(groups, tick_labels=labels, patch_artist=True, showmeans=True)
    ax.set_ylabel("Overlap (% of smaller PTV)")
    ax.set_title("Pairwise PTV Overlap", fontsize=14, weight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    _save_figure(fig, path)


def _save_structure_missing_heatmap(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Plot missing-structure co-occurrence by split."""
    # 1. Count pairwise co-missing relationships.
    matrix = np.zeros((len(STRUCTURES), len(STRUCTURES)), dtype=np.int64)
    for sample in samples:
        missing = set(sample.missing_structures)
        for row, first in enumerate(STRUCTURES):
            if first not in missing:
                continue
            for column, second in enumerate(STRUCTURES):
                if second in missing:
                    matrix[row, column] += 1

    # 2. Render a labeled co-missing heatmap.
    fig, ax = plt.subplots(figsize=(12, 9), constrained_layout=True)
    image = ax.imshow(matrix, cmap="Reds")
    ax.set_xticks(range(len(STRUCTURES)), STRUCTURES, rotation=45, ha="right")
    ax.set_yticks(range(len(STRUCTURES)), STRUCTURES)
    ax.set_title("Structure Co-Missing Counts", fontsize=14, weight="bold")
    fig.colorbar(image, ax=ax, label="Patients")
    _save_figure(fig, path)


def _save_dose_metrics_by_structure(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Plot dose D95/Dmean/Dmax summaries for target and organ structures."""
    # 1. Compute mean D95, Dmean, or Dmax for every structure.
    metrics: dict[str, list[float]] = {structure: [] for structure in STRUCTURES}
    kinds: dict[str, str] = {}
    for structure in TARGETS:
        kinds[structure] = "d95"
    for structure in STRUCTURES[len(TARGETS) :]:
        kinds[structure] = "dmean"
    for sample in samples:
        if sample.dose_gy is None:
            continue
        for structure in STRUCTURES:
            if structure not in sample.structures:
                continue
            doses = sample.dose_gy[sample.structures[structure]]
            if doses.size == 0:
                continue
            metrics[structure].append(
                float(np.percentile(doses, 5)) if kinds[structure] == "d95" else float(doses.mean())
            )

    # 2. Render medians and spread as a horizontal strip of target/organ values.
    medians = [
        float(np.median(metrics[structure])) if metrics[structure] else 0.0
        for structure in STRUCTURES
    ]
    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    ax.barh(STRUCTURES, medians, color=COLOR_PALETTE[:1] * len(STRUCTURES))
    ax.set_xlabel("Median D95 (targets) / Dmean (organs) (Gy)")
    ax.set_title("Dose Metrics by Structure", fontsize=14, weight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    _save_figure(fig, path)


def _save_anatomy_dose_correlations(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Plot correlations among PTV volume, valid region, and dose."""
    # 1. Assemble one row of anatomy and dose features per patient.
    features = _feature_rows(samples)
    frame = pd.DataFrame(features)
    numeric = frame.select_dtypes(include="number")
    correlation = numeric.corr()

    # 2. Render a labeled correlation heatmap.
    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlation)), correlation.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(correlation)), correlation.index)
    for row in range(len(correlation)):
        for column in range(len(correlation)):
            ax.text(
                column,
                row,
                f"{correlation.iloc[row, column]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
            )
    ax.set_title("Anatomy-Dose Feature Correlations", fontsize=14, weight="bold")
    fig.colorbar(image, ax=ax, label="Pearson r")
    _save_figure(fig, path)


def _save_spatial_presence(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Plot normalized mean spatial presence for every structure."""
    # 1. Accumulate masks incrementally to avoid stacking every complete volume.
    fig, axes = plt.subplots(
        3,
        3,
        figsize=(15, 13),
        constrained_layout=True,
    )
    for axis, structure in zip(axes.ravel(), STRUCTURES, strict=False):
        present = [
            sample.structures[structure] for sample in samples if structure in sample.structures
        ]
        if not present:
            axis.set_visible(False)
            continue
        presence_sum = np.zeros(present[0].shape, dtype=np.uint16)
        for mask in present:
            presence_sum += mask
        presence = presence_sum.astype(np.float32) / len(present)
        axis.imshow(presence.max(axis=2).T, cmap="inferno", origin="lower")
        axis.set_title(structure)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle("Mean Spatial Presence Across the Cohort", fontsize=14, weight="bold")
    _save_figure(fig, path)


def _save_split_comparison(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Plot normalized cross-split comparisons of major dataset features."""
    # 1. Build comparable cohort summary values.
    table = _split_comparison_table(samples)
    features = [
        "mean_ptv70_cc",
        "mean_valid_fraction",
        "mean_dose_gy",
        "mean_missing_structures",
    ]
    labels = ["PTV70 volume", "Valid region", "Reference dose", "Missing structures"]
    fig, axes = plt.subplots(1, len(features), figsize=(16, 5), constrained_layout=True)
    for axis, feature, label in zip(axes, features, labels, strict=True):
        values = table[feature].to_numpy(dtype=np.float64)
        axis.bar(SPLITS, values, color=COLOR_PALETTE[:3])
        axis.set_title(label)
        axis.set_ylabel("Original units")
        axis.grid(axis="y", linestyle="--", alpha=0.20)
    fig.suptitle("Official-Split Comparison", fontsize=14, weight="bold")
    _save_figure(fig, path)


def _save_extreme_cases(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Plot the patient IDs of extreme valid-region and PTV cases."""
    # 1. Rank representative extreme cases.
    valid_region = [
        (
            np.count_nonzero(sample.possible_dose_mask) / sample.possible_dose_mask.size,
            sample.patient_id,
        )
        for sample in samples
    ]
    ptv70 = [
        (
            _mask_volume_cc(sample.structures["PTV70"], sample.voxel_size_mm),
            sample.patient_id,
        )
        for sample in samples
        if "PTV70" in sample.structures
    ]
    valid_sorted = sorted(valid_region)
    ptv_sorted = sorted(ptv70)

    # 2. Render small labeled panels for the most extreme cases.
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    valid_values = [100 * fraction for fraction, _ in valid_sorted[:5]]
    valid_ids = [patient_id for _, patient_id in valid_sorted[:5]]
    ptv_values = [volume for volume, _ in ptv_sorted[-5:][::-1]]
    ptv_ids = [patient_id for _, patient_id in ptv_sorted[-5:][::-1]]
    axes[0].barh(valid_ids[::-1], valid_values[::-1], color=COLOR_PALETTE[1])
    axes[0].set_xlabel("Smallest valid-region fraction (%)")
    axes[1].barh(ptv_ids[::-1], ptv_values[::-1], color=COLOR_PALETTE[3])
    axes[1].set_xlabel("Largest PTV70 volume (cm³)")
    axes[0].set_title("Smallest Valid Regions", fontsize=12, weight="bold")
    axes[1].set_title("Largest PTV70 Volumes", fontsize=12, weight="bold")
    for axis in axes:
        axis.grid(axis="x", linestyle="--", alpha=0.20)
    fig.suptitle("Extreme Patient Cases", fontsize=14, weight="bold")
    _save_figure(fig, path)


def _save_ptv_geometry_quality(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Plot PTV compactness and connected-component complexity."""
    # 1. Compute surface-area-like compactness proxies and component counts.
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for axis, ptv in zip(axes, TARGETS, strict=True):
        compactness: list[float] = []
        component_counts: list[int] = []
        for sample in samples:
            if ptv not in sample.structures:
                continue
            mask = sample.structures[ptv]
            components, _volume, surface_ratio = _ptv_geometry_features(mask)
            component_counts.append(components)
            compactness.append(surface_ratio)
        axis.scatter(
            component_counts,
            compactness,
            s=18,
            alpha=0.45,
            color=COLOR_PALETTE[TARGETS.index(ptv)],
        )
        axis.set_xlabel("Connected components")
        axis.set_ylabel("Surface/volume proxy")
        axis.set_title(ptv)
        axis.grid(linestyle="--", alpha=0.20)
    fig.suptitle("PTV Geometric Complexity", fontsize=14, weight="bold")
    _save_figure(fig, path)


# ==============================================================================
# PRIVATE HELPERS
# ==============================================================================


def _mask_volume_cc(
    mask: np.ndarray,
    voxel_size_mm: tuple[float, float, float],
) -> float:
    """Convert a structure mask voxel count into cubic centimeters."""
    # 1. Calculate physical volume represented by one voxel.
    voxel_volume_cc = float(np.prod(voxel_size_mm)) / 1000.0

    # 2. Multiply voxel count by the physical voxel volume.
    return float(np.count_nonzero(mask) * voxel_volume_cc)


def _ptv_geometry_features(mask: np.ndarray) -> tuple[int, int, float]:
    """Calculate PTV components and compactness only inside its bounding box."""
    # 1. Crop the mask to its occupied bounding box.
    coordinates = np.argwhere(mask)
    if not len(coordinates):
        return 0, 0, 0.0
    starts = coordinates.min(axis=0)
    stops = coordinates.max(axis=0) + 1
    cropped = mask[
        starts[0] : stops[0],
        starts[1] : stops[1],
        starts[2] : stops[2],
    ]

    # 2. Use the cropped volume for component and surface estimates.
    volume = int(np.count_nonzero(cropped))
    components = int(ndimage.label(cropped)[1])
    surface = int(
        np.count_nonzero(ndimage.binary_dilation(cropped) != ndimage.binary_erosion(cropped))
    )
    surface_ratio = float(surface / volume) if volume else 0.0
    return components, volume, surface_ratio


def _feature_rows(samples: Sequence[PatientSample]) -> list[dict[str, object]]:
    """Build numeric anatomy and dose features for correlation analysis."""
    # 1. Create one feature row per patient.
    rows: list[dict[str, object]] = []
    for sample in samples:
        ptv70_volume = (
            _mask_volume_cc(sample.structures["PTV70"], sample.voxel_size_mm)
            if "PTV70" in sample.structures
            else np.nan
        )
        valid_fraction = (
            np.count_nonzero(sample.possible_dose_mask) / sample.possible_dose_mask.size
        )
        valid_values = (
            sample.dose_gy[sample.possible_dose_mask]
            if sample.dose_gy is not None
            else np.asarray([], dtype=np.float32)
        )
        rows.append(
            {
                "ptv70_cc": ptv70_volume,
                "valid_fraction": float(valid_fraction),
                "mean_dose_gy": float(valid_values.mean()) if valid_values.size else np.nan,
                "max_dose_gy": float(valid_values.max()) if valid_values.size else np.nan,
                "present_structures": len(sample.structures),
                "voxel_volume_cc": float(np.prod(sample.voxel_size_mm)) / 1000,
            }
        )
    return rows


def _voxel_size_table(samples: Sequence[PatientSample]) -> pd.DataFrame:
    """Summarize voxel dimensions and physical volume for every split."""
    # 1. Calculate split and cohort distributions.
    rows: list[dict[str, object]] = []
    for cohort in (*SPLITS, "all"):
        cohort_samples = (
            samples if cohort == "all" else [sample for sample in samples if sample.split == cohort]
        )
        for axis_index in range(3):
            values = np.asarray([sample.voxel_size_mm[axis_index] for sample in cohort_samples])
            rows.append(
                {
                    "cohort": cohort,
                    "axis": axis_index,
                    "patients": len(cohort_samples),
                    "mean_mm": float(values.mean()) if values.size else np.nan,
                    "median_mm": float(np.median(values)) if values.size else np.nan,
                    "std_mm": float(values.std()) if values.size else np.nan,
                    "min_mm": float(values.min()) if values.size else np.nan,
                    "max_mm": float(values.max()) if values.size else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _ptv_overlap_table(samples: Sequence[PatientSample]) -> pd.DataFrame:
    """Summarize pairwise PTV voxel overlap for every cohort."""
    # 1. Aggregate intersection and smaller-PTV fractions.
    rows: list[dict[str, object]] = []
    for cohort in (*SPLITS, "all"):
        cohort_samples = (
            samples if cohort == "all" else [sample for sample in samples if sample.split == cohort]
        )
        for first_index, first in enumerate(TARGETS):
            for second in TARGETS[first_index + 1 :]:
                intersections: list[int] = []
                fractions: list[float] = []
                for sample in cohort_samples:
                    if first not in sample.structures or second not in sample.structures:
                        continue
                    intersection = np.count_nonzero(
                        sample.structures[first] & sample.structures[second]
                    )
                    smaller = min(
                        np.count_nonzero(sample.structures[first]),
                        np.count_nonzero(sample.structures[second]),
                    )
                    intersections.append(int(intersection))
                    fractions.append(100 * intersection / smaller if smaller else 0.0)
                rows.append(
                    {
                        "cohort": cohort,
                        "ptv_pair": f"{first}-{second}",
                        "patients": len(fractions),
                        "mean_overlap_voxels": (
                            float(np.mean(intersections)) if intersections else np.nan
                        ),
                        "mean_overlap_percent": (
                            float(np.mean(fractions)) if fractions else np.nan
                        ),
                        "max_overlap_voxels": (int(np.max(intersections)) if intersections else 0),
                    }
                )
    return pd.DataFrame(rows)


def _structure_dose_metrics_table(samples: Sequence[PatientSample]) -> pd.DataFrame:
    """Summarize D95/Dmean/Dmax and physical volumes for every structure."""
    # 1. Calculate patient-level metrics, then aggregate by structure and split.
    rows: list[dict[str, object]] = []
    for cohort in (*SPLITS, "all"):
        cohort_samples = (
            samples if cohort == "all" else [sample for sample in samples if sample.split == cohort]
        )
        for structure in STRUCTURES:
            d95: list[float] = []
            dmean: list[float] = []
            dmax: list[float] = []
            volumes: list[float] = []
            for sample in cohort_samples:
                if structure not in sample.structures:
                    continue
                volumes.append(_mask_volume_cc(sample.structures[structure], sample.voxel_size_mm))
                if sample.dose_gy is None:
                    continue
                doses = sample.dose_gy[sample.structures[structure]]
                if doses.size:
                    d95.append(float(np.percentile(doses, 5)))
                    dmean.append(float(doses.mean()))
                    dmax.append(float(doses.max()))
            rows.append(
                {
                    "cohort": cohort,
                    "structure": structure,
                    "patients": len(volumes),
                    "mean_volume_cc": float(np.mean(volumes)) if volumes else np.nan,
                    "median_d95_gy": float(np.median(d95)) if d95 else np.nan,
                    "median_dmean_gy": float(np.median(dmean)) if dmean else np.nan,
                    "median_dmax_gy": float(np.median(dmax)) if dmax else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _anatomy_dose_correlation_table(samples: Sequence[PatientSample]) -> pd.DataFrame:
    """Return correlation coefficients among anatomy and reference-dose features."""
    # 1. Convert feature rows and calculate a full correlation matrix.
    frame = pd.DataFrame(_feature_rows(samples))
    correlation = frame.select_dtypes(include="number").corr()
    rows: list[dict[str, object]] = []

    # 2. Emit the upper triangle so every pair appears once.
    columns = list(correlation.columns)
    for row_index, first in enumerate(columns):
        for second in columns[row_index + 1 :]:
            rows.append(
                {
                    "feature_a": first,
                    "feature_b": second,
                    "pearson_r": float(correlation.loc[first, second]),
                }
            )
    return pd.DataFrame(rows)


def _spatial_summary_table(samples: Sequence[PatientSample]) -> pd.DataFrame:
    """Summarize the mean spatial center and spread of every structure."""
    # 1. Calculate physical center coordinates for present structures.
    rows: list[dict[str, object]] = []
    for structure in STRUCTURES:
        centers: list[np.ndarray] = []
        for sample in samples:
            if structure not in sample.structures:
                continue
            if not np.any(sample.structures[structure]):
                continue
            center_voxel = ndimage.center_of_mass(sample.structures[structure])
            center_mm = np.asarray(center_voxel) * np.asarray(sample.voxel_size_mm)
            centers.append(center_mm)
        if centers:
            coordinates = np.stack(centers)
            rows.append(
                {
                    "structure": structure,
                    "patients": len(centers),
                    "mean_axis0_mm": float(coordinates[:, 0].mean()),
                    "mean_axis1_mm": float(coordinates[:, 1].mean()),
                    "mean_axis2_mm": float(coordinates[:, 2].mean()),
                    "std_axis0_mm": float(coordinates[:, 0].std()),
                    "std_axis1_mm": float(coordinates[:, 1].std()),
                    "std_axis2_mm": float(coordinates[:, 2].std()),
                }
            )
    return pd.DataFrame(rows)


def _split_comparison_table(samples: Sequence[PatientSample]) -> pd.DataFrame:
    """Summarize major features for direct official-split comparison."""
    # 1. Aggregate comparable values for one row per split.
    rows: list[dict[str, object]] = []
    for split in SPLITS:
        split_samples = [sample for sample in samples if sample.split == split]
        ptv70 = [
            _mask_volume_cc(sample.structures["PTV70"], sample.voxel_size_mm)
            for sample in split_samples
            if "PTV70" in sample.structures
        ]
        valid_fractions = [
            np.count_nonzero(sample.possible_dose_mask) / sample.possible_dose_mask.size
            for sample in split_samples
        ]
        dose_values = [
            sample.dose_gy[sample.possible_dose_mask].mean()
            for sample in split_samples
            if sample.dose_gy is not None
        ]
        missing_counts = [len(sample.missing_structures) for sample in split_samples]
        rows.append(
            {
                "split": split,
                "patients": len(split_samples),
                "mean_ptv70_cc": float(np.mean(ptv70)) if ptv70 else np.nan,
                "mean_valid_fraction": (
                    float(np.mean(valid_fractions)) if valid_fractions else np.nan
                ),
                "mean_dose_gy": (float(np.mean(dose_values)) if dose_values else np.nan),
                "mean_missing_structures": (
                    float(np.mean(missing_counts)) if missing_counts else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def _extreme_cases_table(samples: Sequence[PatientSample]) -> pd.DataFrame:
    """Return ranked extreme cases for valid region, PTV volume, dose, and missingness."""
    # 1. Build one row per patient with ranking features.
    rows: list[dict[str, object]] = []
    for sample in samples:
        valid_fraction = (
            np.count_nonzero(sample.possible_dose_mask) / sample.possible_dose_mask.size
        )
        ptv70_volume = (
            _mask_volume_cc(sample.structures["PTV70"], sample.voxel_size_mm)
            if "PTV70" in sample.structures
            else np.nan
        )
        valid_dose = (
            sample.dose_gy[sample.possible_dose_mask]
            if sample.dose_gy is not None
            else np.asarray([], dtype=np.float32)
        )
        rows.append(
            {
                "patient_id": sample.patient_id,
                "split": sample.split,
                "valid_region_fraction": float(valid_fraction),
                "ptv70_volume_cc": float(ptv70_volume),
                "mean_dose_gy": (float(valid_dose.mean()) if valid_dose.size else np.nan),
                "max_dose_gy": (float(valid_dose.max()) if valid_dose.size else np.nan),
                "missing_structure_count": len(sample.missing_structures),
                "missing_structures": ", ".join(sample.missing_structures),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame

    # 2. Rank and keep the six smallest/largest cases in stable columns.
    ranked = pd.concat(
        [
            frame.nsmallest(5, "valid_region_fraction").assign(rank="smallest_valid_region"),
            frame.nlargest(5, "ptv70_volume_cc").assign(rank="largest_ptv70"),
            frame.nlargest(5, "max_dose_gy").assign(rank="largest_max_dose"),
            frame.nlargest(5, "missing_structure_count").assign(rank="most_missing_structures"),
        ],
        ignore_index=True,
    )
    return ranked


def _ptv_geometry_table(samples: Sequence[PatientSample]) -> pd.DataFrame:
    """Summarize PTV connected components and surface-volume complexity."""
    # 1. Calculate geometric complexity for each patient/PTV pair.
    rows: list[dict[str, object]] = []
    for sample in samples:
        for ptv in TARGETS:
            if ptv not in sample.structures:
                continue
            mask = sample.structures[ptv]
            components, volume, surface_ratio = _ptv_geometry_features(mask)
            rows.append(
                {
                    "patient_id": sample.patient_id,
                    "split": sample.split,
                    "ptv": ptv,
                    "volume_voxels": int(volume),
                    "connected_components": components,
                    "surface_volume_ratio": surface_ratio,
                }
            )
    return pd.DataFrame(rows)


def _ptv_volumes(
    samples: Sequence[PatientSample],
    ptv: str,
) -> list[float]:
    """Calculate present PTV volumes in cubic centimeters."""
    volumes: list[float] = []
    for sample in samples:
        if ptv not in sample.structures:
            continue
        voxel_volume_cc = float(np.prod(sample.voxel_size_mm)) / 1000
        volumes.append(float(np.count_nonzero(sample.structures[ptv]) * voxel_volume_cc))
    return volumes


def _valid_dose_values(samples: Sequence[PatientSample]) -> np.ndarray:
    """Collect reference-dose voxels from the valid-dose region."""
    values = [
        sample.dose_gy[sample.possible_dose_mask].ravel()
        for sample in samples
        if sample.dose_gy is not None
    ]
    return np.concatenate(values) if values else np.asarray([], dtype=np.float32)


def _save_figure(fig: plt.Figure, path: Path) -> None:
    """Apply report defaults and save a closed figure."""
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_separated_ptv_dvh(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Create one PTV DVH plot with three curves and percentile dispersion."""
    # 1. Plot all planning targets in the same panel.
    dose_grid = np.linspace(0, 80, 161)
    fig, axis = plt.subplots(figsize=(10, 7), constrained_layout=True)
    for structure, color in zip(TARGETS, COLOR_PALETTE[: len(TARGETS)], strict=True):
        mean_curve, percentile_10, percentile_90 = _structure_dvh_summary(
            samples,
            structure,
            dose_grid,
        )
        if mean_curve is None:
            continue
        axis.plot(dose_grid, mean_curve, color=color, linewidth=2.2, label=structure)
        axis.fill_between(
            dose_grid,
            percentile_10,
            percentile_90,
            color=color,
            alpha=0.16,
            label=f"{structure} 10th-90th",
        )
    axis.set_title("Mean Reference-Dose DVH by PTV", fontsize=14, weight="bold")
    axis.set_xlabel("Dose (Gy)")
    axis.set_ylabel("Volume above dose (%)")
    axis.set_xlim(0, 80)
    axis.set_ylim(0, 105)
    axis.grid(linestyle="--", alpha=0.20)
    axis.legend(loc="lower left", fontsize=9)
    _save_figure(fig, path)


def _save_separated_oar_dvh(
    samples: Sequence[PatientSample],
    path: Path,
) -> None:
    """Create one organ-at-risk DVH mean curve per separate panel."""
    # 1. Arrange seven organs across a compact two-row grid.
    dose_grid = np.linspace(0, 80, 161)
    organs = STRUCTURES[len(TARGETS) :]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
    for index, (axis, structure) in enumerate(zip(axes.ravel(), organs, strict=False)):
        mean_curve, percentile_10, percentile_90 = _structure_dvh_summary(
            samples,
            structure,
            dose_grid,
        )
        if mean_curve is not None:
            color = COLOR_PALETTE[index % len(COLOR_PALETTE)]
            axis.plot(
                dose_grid,
                mean_curve,
                color=color,
                linewidth=2,
            )
            axis.fill_between(
                dose_grid,
                percentile_10,
                percentile_90,
                color=color,
                alpha=0.18,
            )
        axis.set_title(structure, fontsize=11, weight="bold")
        axis.set_xlabel("Dose (Gy)")
        axis.set_ylabel("Volume above dose (%)")
        axis.set_xlim(0, 80)
        axis.set_ylim(0, 105)
        axis.grid(linestyle="--", alpha=0.20)

    # 2. Hide the unused eighth panel.
    axes.ravel()[len(organs)].set_visible(False)
    fig.suptitle("Mean Reference-Dose DVH by Organ at Risk", fontsize=14, weight="bold")
    _save_figure(fig, path)


def _structure_dvh_summary(
    samples: Sequence[PatientSample],
    structure: str,
    dose_grid: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Calculate mean, 10th-percentile, and 90th-percentile DVH curves."""
    # 1. Collect one DVH curve per patient containing the structure.
    curves: list[np.ndarray] = []
    for sample in samples:
        if sample.dose_gy is None or structure not in sample.structures:
            continue
        doses = sample.dose_gy[sample.structures[structure]].ravel()
        if doses.size == 0:
            continue
        sorted_doses = np.sort(doses)
        indices = np.searchsorted(sorted_doses, dose_grid, side="left")
        curves.append(100 * (len(sorted_doses) - indices) / len(sorted_doses))

    # 2. Return dispersion bands only when at least one patient contributes.
    if not curves:
        return None, np.asarray([]), np.asarray([])
    values = np.stack(curves)
    return (
        np.mean(values, axis=0),
        np.percentile(values, 10, axis=0),
        np.percentile(values, 90, axis=0),
    )


def _write_markdown_report(
    samples: Sequence[PatientSample],
    path: Path,
    figures: dict[str, Path],
    captions: dict[str, str],
) -> None:
    """Write a detailed Markdown report with interpretation notes below every figure."""
    lines = [
        "# Exploratory Analysis",
        "",
        f"**Patients analyzed:** {len(samples)}",
        "",
        "## Purpose",
        "",
        "This report validates the 340-patient OpenKBP cohort before and during model "
        "development. It examines split integrity, anatomical completeness, geometry, CT "
        "scale, voxel spacing, valid-dose coverage, reference-dose behavior, patient extremes, "
        "and dose-volume relationships.",
        "",
        "## Interpretation Guide",
        "",
        "- Differences among training, validation, and test are relevant when they are large "
        "relative to the within-split variability.",
        "- Missing structures are modeled as all-zero channels, so absence patterns affect both "
        "input consistency and uncertainty analysis.",
        "- PTV and organ volumes are computed in cubic centimeters using each patient's physical "
        "voxel size.",
        "- DVH panels show mean curves and percentile bands. A band indicates patient-to-patient "
        "dispersion, not uncertainty of the machine-learning model.",
        "- This is an exploratory reference-plan analysis, not a clinical validation.",
        "",
        "## Figures",
        "",
    ]

    for filename in sorted(figures):
        lines.extend(
            [
                f"## {filename[:-4].replace('_', ' ').title()}",
                "",
                f"![{filename}](figures/{filename})",
                "",
                f"*{captions.get(filename, 'Exploratory-analysis figure.')}*",
                "",
            ]
        )

    path.write_text("\n".join(lines), encoding="utf-8")
