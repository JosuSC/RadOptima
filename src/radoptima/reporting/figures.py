"""Figuras del informe (guía, §5.4), salvo los cortes axiales, que son de `visualization`.

Cada método tiene su propio panel, con los mismos ejes que los demás: así se comparan sin
superponer líneas. Las que juntan métodos usan siempre el mismo color para cada uno.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from radoptima.contracts import OARS, TARGETS, DosePrediction, PatientSample, percent
from radoptima.evaluation.accuracy import dvh_curve
from radoptima.evaluation.statistics import bootstrap_interval
from radoptima.evaluation.uncertainty_quality import auroc, high_error, spearman
from radoptima.reporting.results import CALIBRATIONS, PERTURBATIONS, Evaluation, Results
from radoptima.reporting.tables import ZONES, coverage_column, expected_coverage
from radoptima.reporting.visualization import STRUCTURE_COLORS, STRUCTURE_LABELS

# Se distinguen también con daltonismo; el marcador distingue los métodos sin color
BLUE, ORANGE, PURPLE, GREEN, GRAY = "#2a78d6", "#eb6834", "#4a3aa7", "#1baf7a", "#666666"
METHOD_STYLES = {
    "mc_dropout": (BLUE, "o"),
    "ensemble": (ORANGE, "s"),
    "tta": (PURPLE, "^"),
    "bagging": (GREEN, "D"),
}
CALIBRATION_STYLES = {"conformal": (BLUE, "s"), "scaling": (ORANGE, "^")}
# Error absoluto medio de una normal de desviación 1
IDEAL_SLOPE = np.sqrt(2 / np.pi)

_PANEL_INCHES = 3.0
_STROKES = ("-", "--", ":", "-.")
_REFERENCE = {"color": GRAY, "linestyle": ":", "linewidth": 1.5}


def plot_error_vs_uncertainty(results: Results) -> Figure:
    """Arriba, un punto por paciente; abajo, el error de los vóxeles agrupados según su `σ`."""
    fig, axes = _panels(results.methods, rows=2)
    for ax, evaluation in zip(axes[0], results.methods, strict=True):
        patients = evaluation.patients
        scores, errors = patients[results.column], patients["dose_score"]
        worst = high_error(errors, results.high_error_fraction)
        for chosen, label, face in ((~worst, "Resto", "white"), (worst, "Error alto", ORANGE)):
            ax.scatter(
                scores[chosen], errors[chosen], s=28, facecolor=face, edgecolor=BLUE, label=label
            )
        numbers = f"Spearman {spearman(scores, errors):.2f} · AUROC {auroc(scores, worst):.2f}"
        ax.set_title(f"{evaluation.name}\n{numbers}", fontsize=10)
        ax.set_xlabel("σ media del paciente (Gy)")
    axes[0, 0].set_ylabel("Error del paciente\n(dose score, Gy)")

    for ax, evaluation in zip(axes[1], results.methods, strict=True):
        # Primero se agrupa cada paciente y después se promedian: nunca se juntan sus vóxeles
        groups = evaluation.reliability.groupby("group")[["std", "error"]].mean()
        ax.plot(groups["std"], groups["error"], marker="o", markersize=4, color=BLUE)
        top = groups["std"].max()
        ax.plot([0, top], [0, IDEAL_SLOPE * top], label="σ ideal", **_REFERENCE)
        ax.set_xlabel("σ media del grupo (Gy)")
    axes[1, 0].set_ylabel("Error medio de los\nvóxeles del grupo (Gy)")
    _share_limits(axes[0])
    _share_limits(axes[1], from_zero=True)
    _shared_legend(fig, axes)
    return fig


def plot_calibration(results: Results) -> Figure:
    """Cobertura prometida y real, por método y zona, antes y después de recalibrar."""
    zones = [
        zone
        for zone in ZONES
        if any(coverage_column(results.levels[0], zone) in e.patients for e in results.methods)
    ]
    fig, axes = _panels(results.methods, rows=len(zones), sharex=True, sharey=True)
    nominal = 100 * np.array(results.levels)
    for column, method in enumerate(results.methods):
        for row, zone in enumerate(zones):
            ax = axes[row, column]
            ax.plot([0, 100], [0, 100], color=GRAY, linewidth=0.8, label="Ideal")
            reference = [100 * expected_coverage(method, level) for level in results.levels]
            ax.plot(nominal, reference, label="Método perfecto con esas muestras", **_REFERENCE)
            _plot_coverage(ax, method, zone, results, GRAY, "o", "Sin recalibrar")
            for evaluation in results.recalibrated(method):
                color, marker = CALIBRATION_STYLES[evaluation.calibration]
                label = f"Recalibrado: {CALIBRATIONS[evaluation.calibration]}"
                _plot_coverage(ax, evaluation, zone, results, color, marker, label)
            ax.set(xlim=(0, 100), ylim=(0, 100), aspect="equal")
            # En vertical: 90 y 95 están tan cerca que se montarían
            ax.set_xticks(nominal, [percent(level) for level in results.levels], rotation=90)
        axes[0, column].set_title(method.name)
        axes[-1, column].set_xlabel("Cobertura prometida (%)")
    for row, zone in enumerate(zones):
        axes[row, 0].set_ylabel(f"{ZONES[zone]}\nCobertura real (%)")
    _shared_legend(fig, axes)
    return fig


def _plot_coverage(
    ax: Axes,
    evaluation: Evaluation,
    zone: str,
    results: Results,
    color: str,
    marker: str,
    label: str,
) -> None:
    columns = [coverage_column(level, zone) for level in results.levels]
    if columns[0] in evaluation.patients:
        covered = 100 * evaluation.patients[columns].mean()
        nominal = [100 * level for level in results.levels]
        ax.plot(nominal, covered, color=color, marker=marker, markersize=5, label=label)


def plot_rejection(results: Results) -> Figure:
    """Error de lo que queda al descartar los vóxeles más inciertos, medio entre pacientes."""
    fig, axes = _panels(results.methods, sharey=True)
    for ax, evaluation in zip(axes[0], results.methods, strict=True):
        curve = evaluation.rejection.groupby("fraction")[["error", "ideal"]].mean()
        rejected = 100 * curve.index
        ax.axhline(curve["error"].iloc[0], label="Al azar", **_REFERENCE)
        ax.plot(rejected, curve["error"], color=BLUE, linewidth=2, label="Por incertidumbre")
        ax.plot(rejected, curve["ideal"], color=GRAY, linestyle="--", label="Ideal: por error real")
        ax.set(xlim=(0, 100), xlabel="Vóxeles descartados (%)")
        ause, random_ause = evaluation.patients[["ause", "random_ause"]].mean()
        ax.set_title(f"{evaluation.name}\nAUSE {ause:.2f} · al azar {random_ause:.2f}", fontsize=10)
    axes[0, 0].set_ylabel("Error medio del resto (Gy)")
    axes[0, 0].set_ylim(0, None)  # al final: antes, el eje común solo cabría la primera curva
    _shared_legend(fig, axes)
    return fig


def plot_dvh(cases: Sequence[tuple[PatientSample, DosePrediction]], names: Sequence[str]) -> Figure:
    """Curvas DVH de cada paciente: la dosis real y la predicha, sin bandas (SPEC-015, §3)."""
    fig, axes = plt.subplots(
        2,
        len(cases),
        figsize=(3.6 * len(cases) + 0.6, 6.4),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    # Hasta la dosis más alta de las estructuras: así todas las curvas llegan a 0
    top = max(
        dose[mask].max()
        for sample, prediction in cases
        for mask in sample.structures.values()
        for dose in (sample.dose_gy, prediction.mean_gy)
    )
    doses = np.arange(0, top + 0.5, 0.25)
    drawn = set()
    for column, ((sample, prediction), name) in enumerate(zip(cases, names, strict=True)):
        for row, group in enumerate((TARGETS, OARS)):
            ax = axes[row, column]
            for structure in group:
                if structure not in sample.structures:
                    continue
                drawn.add(structure)
                mask, color = sample.structures[structure], STRUCTURE_COLORS[structure]
                for dose, style in ((sample.dose_gy, "-"), (prediction.mean_gy, "--")):
                    ax.plot(doses, dvh_curve(dose, mask, doses), color=color, linestyle=style)
            ax.set(xlim=(0, doses[-1]), ylim=(0, 101))
            ax.grid(alpha=0.2)
        axes[0, column].set_title(f"{name}\n{sample.patient_id}")
        axes[1, column].set_xlabel("Dosis (Gy)")
    axes[0, 0].set_ylabel("PTV\nVolumen (%)")
    axes[1, 0].set_ylabel("Órganos\nVolumen (%)")
    handles = [
        Line2D([], [], color=STRUCTURE_COLORS[name], linewidth=3, label=STRUCTURE_LABELS[name])
        for name in (*TARGETS, *OARS)
        if name in drawn
    ]
    handles += [
        Line2D([], [], color="black", linestyle=style, label=label)
        for style, label in (("-", "Dosis real"), ("--", "Dosis predicha"))
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=6, fontsize=8, frameon=False)
    return fig


def plot_perturbations(results: Results) -> Figure:
    """`σ` media, con su intervalo de confianza, según la intensidad de cada perturbación."""
    every = list(results.perturbation_series())
    kinds = list(dict.fromkeys(series.perturbation for series in every))
    fig, axes = plt.subplots(
        1,
        len(kinds),
        figsize=(3.8 * len(kinds) + 0.6, 3.6),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, kind in zip(axes[0], kinds, strict=True):
        chosen = [series for series in every if series.perturbation == kind]
        for series in chosen:
            evaluation = series.evaluation
            color, marker = METHOD_STYLES.get(evaluation.method, (GRAY, "x"))
            # El mismo método con otras muestras lleva el mismo color y otro trazo
            same = [e.n_samples for e in results.methods if e.method == evaluation.method]
            style = _STROKES[same.index(evaluation.n_samples) % len(_STROKES)]
            intervals = [
                bootstrap_interval(np.mean, scores, n_resamples=results.resamples)
                for scores in series.scores.T
            ]
            ax.fill_between(
                series.levels,
                [interval.low for interval in intervals],
                [interval.high for interval in intervals],
                color=color,
                alpha=0.15,
                linewidth=0,
            )
            means = [interval.estimate for interval in intervals]
            ax.plot(
                series.levels,
                means,
                color=color,
                linestyle=style,
                marker=marker,
                label=evaluation.name,
            )
        ax.set_xlabel(PERTURBATIONS.get(kind, kind))
        levels = sorted({level for series in chosen for level in series.levels})
        ax.set_xticks(levels, [f"{level:g}" for level in levels])
        ax.grid(alpha=0.2)
    axes[0, 0].set_ylabel("σ media (Gy)")
    axes[0, 0].set_ylim(0, None)  # al final, como en `plot_rejection`
    _shared_legend(fig, axes)
    return fig


def _panels(
    evaluations: Sequence[Evaluation], rows: int = 1, **options: bool
) -> tuple[Figure, np.ndarray]:
    """Una columna por método."""
    size = (_PANEL_INCHES * len(evaluations) + 0.6, _PANEL_INCHES * rows + 0.4)
    fig, axes = plt.subplots(
        rows, len(evaluations), figsize=size, squeeze=False, layout="constrained", **options
    )
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    return fig, axes


def _share_limits(row: Sequence[Axes], from_zero: bool = False) -> None:
    """Los mismos ejes en toda la fila."""
    (left, right), (bottom, top) = (
        (min(low for low, _ in limits), max(high for _, high in limits))
        for limits in ([ax.get_xlim() for ax in row], [ax.get_ylim() for ax in row])
    )
    if from_zero:
        left, bottom = 0, 0
    for ax in row:
        ax.set(xlim=(left, right), ylim=(bottom, top))


def _shared_legend(fig: Figure, axes: np.ndarray) -> None:
    """Una sola leyenda, debajo, con todo lo que aparece en algún panel."""
    entries = {}
    for ax in axes.flat:
        entries |= dict(zip(*reversed(ax.get_legend_handles_labels()), strict=True))
    if entries:
        columns = max(1, int(fig.get_figwidth() // 3))  # las que caben a lo ancho
        fig.legend(
            entries.values(),
            entries.keys(),
            loc="outside lower center",
            ncols=columns,
            frameon=False,
        )
