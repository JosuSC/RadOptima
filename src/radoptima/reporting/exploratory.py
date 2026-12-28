"""Figuras e informe del análisis exploratorio de OpenKBP."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from radoptima.contracts.types import SPLITS, STRUCTURES, TARGETS
from radoptima.data.analysis import ExploratoryAnalysis
from radoptima.reporting.visualization import STRUCTURE_LABELS

# Un color por partición. Se distinguen también con daltonismo
COLORS = ("#2a78d6", "#eb6834", "#4a3aa7")
SPLIT_LABELS = {"train": "Entrenamiento", "validation": "Validación", "test": "Test"}
METRIC_LABELS = {"mean": "Media", "max": "Máxima"}


def generate_exploratory_report(
    analysis: ExploratoryAnalysis,
    output_directory: Path,
) -> dict[str, Path]:
    """Generar cinco figuras comparables y un informe con resultados medidos."""
    if analysis.patient_metrics.empty:
        raise ValueError("Se necesita al menos un paciente para generar el informe.")

    figures_directory = output_directory / "figures"
    figures_directory.mkdir(parents=True, exist_ok=True)
    figure_functions = (
        ("01_structure_presence.png", _plot_structure_presence),
        ("02_ptv_volumes.png", _plot_ptv_volumes),
        ("03_missing_structures.png", _plot_missing_structures),
        ("04_dose_distributions.png", _plot_dose_distributions),
        ("05_structure_dose.png", _plot_structure_dose),
    )

    figures: dict[str, Path] = {}
    for filename, plot in figure_functions:
        path = figures_directory / filename
        plot(analysis, path)
        figures[filename] = path

    report_path = output_directory / "report.md"
    _write_markdown_report(analysis, report_path, figures)
    return {"report.md": report_path, **figures}


def _plot_structure_presence(analysis: ExploratoryAnalysis, path: Path) -> None:
    table = analysis.structure_presence
    fig, axis = plt.subplots(figsize=(12, 7), constrained_layout=True)
    y = np.arange(len(STRUCTURES))
    for split_index, split in enumerate(SPLITS):
        rows = table[table["cohort"] == split].set_index("structure").reindex(STRUCTURES)
        offset = (split_index - 1) * 0.23
        values = rows["present_percent"].to_numpy(dtype=np.float64)
        axis.barh(
            y + offset,
            values,
            height=0.21,
            color=COLORS[split_index],
            label=f"{SPLIT_LABELS[split]} (n={int(rows['patients'].iloc[0])})",
        )
    axis.set_yticks(y, [STRUCTURE_LABELS[name] for name in STRUCTURES])
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.set_xlabel("Pacientes con estructura (%)")
    axis.set_title("Presencia de estructuras por partición")
    axis.grid(axis="x", linestyle="--", alpha=0.25)
    axis.legend()
    _save_figure(fig, path)


def _plot_ptv_volumes(analysis: ExploratoryAnalysis, path: Path) -> None:
    metrics = analysis.patient_metrics
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(15, 5), constrained_layout=True)
    for axis, ptv in zip(axes, TARGETS, strict=True):
        column = f"{ptv}_volume_cc"
        all_values = metrics[column].dropna().to_numpy(dtype=np.float64)
        if not all_values.size:
            axis.set_title(ptv)
            continue
        low, high = float(all_values.min()), float(all_values.max())
        edges = np.linspace(low, high if high > low else low + 1, 13)
        _percentage_histograms(axis, metrics, column, edges)
        axis.set_title(ptv)
        axis.set_xlabel("Volumen (cm³)")
        axis.grid(axis="y", linestyle="--", alpha=0.2)
    axes[0].set_ylabel("Pacientes de la partición (%)")
    fig.suptitle("Volumen de PTV: mismos intervalos y porcentajes", fontsize=14)
    _save_figure(fig, path)


def _plot_missing_structures(analysis: ExploratoryAnalysis, path: Path) -> None:
    metrics = analysis.patient_metrics
    columns = [f"{structure}_present" for structure in STRUCTURES]
    metrics = metrics.assign(missing_count=(~metrics[columns].astype(bool)).sum(axis=1))
    edges = np.arange(-0.5, len(STRUCTURES) + 1.5, 1)
    fig, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    _percentage_histograms(axis, metrics, "missing_count", edges)
    axis.set_xlabel("Estructuras faltantes por paciente")
    axis.set_ylabel("Pacientes de la partición (%)")
    axis.set_title("Completitud anatómica por partición")
    axis.set_xticks(range(len(STRUCTURES) + 1))
    axis.grid(axis="y", linestyle="--", alpha=0.2)
    _save_figure(fig, path)


def _plot_dose_distributions(analysis: ExploratoryAnalysis, path: Path) -> None:
    metrics = analysis.patient_metrics
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, column, title in zip(
        axes,
        ("dose_mean_gy", "dose_max_gy"),
        ("Dosis media válida", "Dosis máxima válida"),
        strict=True,
    ):
        values = metrics.loc[metrics["split"].isin(("train", "validation")), column]
        values = values.dropna().to_numpy(dtype=np.float64)
        if values.size:
            low, high = float(values.min()), float(values.max())
            edges = np.linspace(low, high if high > low else low + 1, 16)
            _percentage_histograms(axis, metrics, column, edges)
        axis.set_title(title)
        axis.set_xlabel("Dosis (Gy), resumen por paciente")
        axis.grid(axis="y", linestyle="--", alpha=0.2)
    axes[0].set_ylabel("Pacientes de la partición (%)")
    fig.suptitle("Dosis de referencia: solo entrenamiento y validación", fontsize=14)
    _save_figure(fig, path)


def _plot_structure_dose(analysis: ExploratoryAnalysis, path: Path) -> None:
    metrics = analysis.patient_metrics
    fig, axes = plt.subplots(1, 3, figsize=(16, 8), constrained_layout=True)
    groups = (
        (axes[0], TARGETS, "d95", "PTV: D95"),
        (axes[1], STRUCTURES[len(TARGETS) :], "dmean", "OAR: dosis media"),
        (axes[2], STRUCTURES[len(TARGETS) :], "dmax", "OAR: dosis máxima"),
    )
    for axis, structures, metric, title in groups:
        for structure_index, structure in enumerate(structures):
            column = f"{structure}_{metric}_gy"
            for split_index, split in enumerate(("train", "validation")):
                values = metrics.loc[metrics["split"] == split, column].dropna()
                if values.empty:
                    continue
                low, median, high = np.percentile(values.to_numpy(dtype=np.float64), [10, 50, 90])
                y = structure_index + (split_index - 0.5) * 0.18
                axis.errorbar(
                    median,
                    y,
                    xerr=[[median - low], [high - median]],
                    fmt="o",
                    capsize=3,
                    color=COLORS[split_index],
                    label=SPLIT_LABELS[split] if structure_index == 0 else None,
                )
        axis.set_yticks(range(len(structures)), [STRUCTURE_LABELS[name] for name in structures])
        axis.invert_yaxis()
        axis.set_xlabel("Dosis (Gy), mediana y percentiles 10–90")
        axis.set_title(title)
        axis.grid(axis="x", linestyle="--", alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    fig.suptitle("Métricas de dosis por estructura: solo entrenamiento y validación", fontsize=14)
    _save_figure(fig, path)


def _percentage_histograms(
    axis: plt.Axes,
    metrics: pd.DataFrame,
    column: str,
    edges: np.ndarray,
) -> None:
    for split_index, split in enumerate(SPLITS):
        values = metrics.loc[metrics["split"] == split, column].dropna().to_numpy(dtype=np.float64)
        if not values.size:
            continue
        counts, _ = np.histogram(values, bins=edges)
        axis.stairs(
            100 * counts / values.size,
            edges,
            linewidth=2,
            color=COLORS[split_index],
            label=f"{SPLIT_LABELS[split]} (n={values.size})",
        )
    axis.legend(fontsize=8)


def _findings(analysis: ExploratoryAnalysis) -> list[str]:
    """Conclusiones que se leen en las tablas. Describen los datos: no prueban diferencias."""
    presence = analysis.structure_presence.pivot(
        index="structure", columns="cohort", values="present_percent"
    ).loc[list(STRUCTURES)]
    findings = []
    rare = presence.index[presence["all"] < 50]
    if len(rare):
        names = ", ".join(
            f"{STRUCTURE_LABELS[name]} ({presence['all'][name]:.0f} %)" for name in rare
        )
        findings.append(
            f"Estructuras que tiene menos de la mitad de los pacientes: {names}. Sus métricas se "
            "calculan con menos casos."
        )

    patients = analysis.patient_metrics["split"].value_counts()
    splits = [split for split in SPLITS if split in patients.index]
    changes = presence[splits].max(axis=1) - presence[splits].min(axis=1)
    if changes.max() > 0:
        name = changes.idxmax()
        percents = [
            f"{presence[split][name]:.0f} % en {SPLIT_LABELS[split].lower()}" for split in splits
        ]
        smallest = min(splits, key=patients.get)
        findings.append(
            f"{STRUCTURE_LABELS[name]} es la estructura cuya presencia más cambia entre "
            f"particiones: {', '.join(percents[:-1])} y {percents[-1]}. Con solo "
            f"{patients[smallest]} pacientes en {SPLIT_LABELS[smallest].lower()}, puede ser "
            "casualidad."
        )

    volumes = analysis.ptv_volumes.query("cohort == 'all' and patients > 0")
    ranges = [
        f"{row.ptv} va de {row.min_cc:.1f} a {row.max_cc:.1f} cm³" for row in volumes.itertuples()
    ]
    if ranges:
        findings.append(
            f"El tamaño de los PTV varía mucho de un paciente a otro: {'; '.join(ranges)}."
        )
    return findings


def _write_markdown_report(
    analysis: ExploratoryAnalysis,
    path: Path,
    figures: dict[str, Path],
) -> None:
    metrics = analysis.patient_metrics
    split_counts = metrics["split"].value_counts().reindex(SPLITS, fill_value=0)
    lines = [
        "# Análisis exploratorio de OpenKBP",
        "",
        f"**Pacientes analizados:** {len(metrics)}.",
        "",
        "| Partición | Pacientes |",
        "|---|---:|",
        *[f"| {SPLIT_LABELS[split]} | {int(split_counts[split])} |" for split in SPLITS],
        "",
        "Se cuentan estructuras y volúmenes PTV en todos los pacientes. Las dosis de referencia "
        "y métricas por estructura se resumen exclusivamente para entrenamiento y validación; "
        "no se lee ni se calcula dosis del conjunto de test.",
        "",
        "Los histogramas comparables comparten intervalos y muestran el porcentaje de pacientes "
        "de cada partición, no recuentos. Los volúmenes usan el tamaño de vóxel individual.",
        "",
        "## Qué muestran los datos",
        "",
        *[f"- {finding}" for finding in _findings(analysis)],
        "",
        "## Resultados",
        "",
        "### Presencia de estructuras",
        "",
        "| Estructura | Presentes | Faltantes | Porcentaje |",
        "|---|---:|---:|---:|",
    ]
    all_presence = analysis.structure_presence.query("cohort == 'all'").set_index("structure")
    for structure in STRUCTURES:
        row = all_presence.loc[structure]
        lines.append(
            f"| {STRUCTURE_LABELS[structure]} | {int(row['present'])} | {int(row['missing'])} | "
            f"{row['present_percent']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "### Volúmenes PTV",
            "",
            "| PTV | Partición | Pacientes con PTV | Mediana (cm³) |",
            "|---|---|---:|---:|",
        ]
    )
    for row in analysis.ptv_volumes.query("cohort != 'all'").itertuples(index=False):
        median = f"{row.median_cc:.2f}" if pd.notna(row.median_cc) else "—"
        lines.append(f"| {row.ptv} | {SPLIT_LABELS[row.cohort]} | {row.patients} | {median} |")

    lines.extend(
        [
            "",
            "### Dosis de referencia",
            "",
            "| Métrica por paciente | Partición | Pacientes | Mediana (Gy) |",
            "|---|---|---:|---:|",
        ]
    )
    for row in analysis.dose_distribution.query("cohort != 'all'").itertuples(index=False):
        median = f"{row.median_gy:.2f}" if pd.notna(row.median_gy) else "—"
        metric, split = METRIC_LABELS[row.metric], SPLIT_LABELS[row.cohort]
        lines.append(f"| {metric} | {split} | {row.patients} | {median} |")

    lines.extend(["", "## Figuras", ""])
    captions = {
        "01_structure_presence.png": (
            "Porcentaje de pacientes con cada estructura en cada partición; los recuentos "
            "están en `structure_presence.csv`."
        ),
        "02_ptv_volumes.png": (
            "Distribuciones de volumen de los tres PTV. Cada panel usa intervalos comunes entre "
            "particiones y normaliza al porcentaje de pacientes con ese PTV."
        ),
        "03_missing_structures.png": (
            "Porcentaje de pacientes según número de estructuras ausentes, con intervalos enteros "
            "compartidos entre particiones."
        ),
        "04_dose_distributions.png": (
            "Distribuciones por paciente de la dosis media y máxima dentro de la región válida; "
            "solo se incluyen entrenamiento y validación."
        ),
        "05_structure_dose.png": (
            "Mediana y percentiles 10–90 de D95 para PTV, y dosis media/máxima para OAR; "
            "solo se incluyen entrenamiento y validación."
        ),
    }
    for filename, image_path in figures.items():
        lines.extend(
            [
                f"### {filename[:-4].replace('_', ' ').title()}",
                "",
                f"![{filename}]({image_path.relative_to(path.parent).as_posix()})",
                "",
                captions[filename],
                "",
            ]
        )
    lines.extend(
        [
            "## Limitaciones",
            "",
            "Es un análisis exploratorio de planes de referencia OpenKBP, no una validación "
            "clínica. "
            "Las dosis por paciente en las tablas resumen primero cada paciente, de modo que cada "
            "uno pesa igual en las comparaciones.",
            "",
            "Referencia: Babier *et al.*, “OpenKBP: The open-access knowledge-based planning grand "
            "challenge and dataset”, *Medical Physics* 48(9), 2021.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
