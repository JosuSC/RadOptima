"""Figuras de cortes axiales para pacientes y predicciones (T-012).

Ofrece funciones para dibujar, en un corte axial de un volumen 3D:

- la TC con los contornos de las estructuras (PTV y OAR),
- la dosis real (mapa de color),
- la dosis predicha (mapa de color),
- el error absoluto entre dosis real y predicha,
- la incertidumbre (desviación estándar σ) de la predicción.

La orientación sigue las convenciones de OpenKBP (C1): el eje izquierda–derecha
es el segundo (``axis=1``) y la parótida derecha está en los índices menores.
En el corte axial se dibuja sin transponer y con el origen arriba, de modo que
la parótida derecha queda a la izquierda de la imagen (convención radiológica)
y la parte anterior arriba.

Las funciones aceptan un objeto ``matplotlib.axes.Axes`` opcional; si no se
proporciona, se crea una figura y un eje nuevos. Esto permite reutilizar las
funciones tanto de forma aislada como dentro de una figura compuesta.
"""

from __future__ import annotations

__all__ = [
    "plot_axial_comparison",
    "plot_axial_dose",
    "plot_axial_error",
    "plot_axial_tc_with_contours",
    "plot_axial_uncertainty",
    "show",
]

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Colormap
from matplotlib.lines import Line2D
from numpy.typing import NDArray

from radoptima.contracts.types import TARGETS, DosePrediction, PatientSample

# Mapa y rango por defecto de la dosis: inferno evita que la dosis alta se
# confunda con el fondo, y el máximo (110 % de 70 Gy) deja margen para que el
# PTV70 no se sature en blanco.
DOSE_CMAP = "inferno"
DOSE_VMAX_GY = 77.0

# Color del fondo fuera de la región válida en los mapas de dosis, error y σ.
# Es un gris neutro que no coincide ni con el negro ni con el amarillo de inferno.
_OUTSIDE_COLOR = "#7f7f7f"

# Paleta accesible para daltonismo (Okabe-Ito) para los contornos de estructuras.
_STRUCTURE_COLORS = {
    "PTV70": "#0072B2",
    "PTV63": "#D55E00",
    "PTV56": "#009E73",
    "Brainstem": "#CC79A7",
    "SpinalCord": "#E69F00",
    "RightParotid": "#56B4E9",
    "LeftParotid": "#F0E442",
    "Esophagus": "#000000",
    "Larynx": "#8C564B",
    "Mandible": "#7F7F7F",
}


def _color_for(structure_name: str) -> str:
    """Devuelve el color asignado a una estructura."""
    return _STRUCTURE_COLORS[structure_name]


def _contour_style(structure_name: str, linewidth: float) -> tuple[float, str]:
    """Grosor y estilo de línea: los PTV son sólidos y más gruesos que los OAR."""
    if structure_name in TARGETS:
        return linewidth * 1.8, "-"
    return linewidth, "--"


def _masked_volume(data: NDArray, mask: NDArray) -> NDArray[np.float32]:
    """Copia ``data`` a float32 con NaN fuera de la máscara."""
    display = np.asarray(data, dtype=np.float32).copy()
    display[~np.asarray(mask, dtype=bool)] = np.nan
    return display


def _show_map(
    ax,
    data: NDArray,
    mask: NDArray,
    *,
    cmap: str | Colormap,
    vmin: float | None,
    vmax: float | None,
    bad_color: str = _OUTSIDE_COLOR,
):
    """Dibuja un corte 2D con fondo distinguible y devuelve el mapa de color."""
    cmap_obj = plt.get_cmap(cmap).with_extremes(bad=bad_color)
    display = _masked_volume(data, mask)
    return ax.imshow(
        display,
        origin="upper",
        cmap=cmap_obj,
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
    )


def _add_colorbar(ax, image, label: str) -> None:
    """Añade una barra de color con su etiqueta y unidad."""
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label(label, fontsize=9)
    colorbar.ax.tick_params(labelsize=8)


def _decorate_panel(ax, title: str) -> None:
    """Título corto de panel y ejes sin marcas."""
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def _default_slice(sample: PatientSample, axis: int) -> int:
    """Corte con más área del PTV de mayor dosis presente; si no hay, el central."""
    for target in TARGETS:
        mask = sample.structures.get(target)
        if mask is not None:
            other_axes = tuple(index for index in range(3) if index != axis)
            areas = np.asarray(mask).sum(axis=other_axes)
            if areas.size and areas.max() > 0:
                return int(np.argmax(areas))
    return sample.ct.shape[axis] // 2


def plot_axial_tc_with_contours(
    sample: PatientSample,
    slice_idx: int,
    ax=None,
    *,
    axis: int = 2,
    ct_vmin: float | None = None,
    ct_vmax: float | None = None,
    cmap: str = "gray",
    alpha_contour: float = 0.7,
    linewidth: float = 1.0,
) -> plt.Axes:
    """Dibuja la TC de un paciente en un corte axial con los contornos de sus estructuras.

    Parámetros
    ----------
    sample:
        Paciente con volumen de TC y máscaras de estructuras.
    slice_idx:
        Índice del corte axial sobre el eje ``axis``.
    ax:
        Eje de matplotlib donde dibujar. Si es ``None``, se crea uno nuevo.
    axis:
        Eje sobre el que se toma el corte (0, 1 o 2). Por defecto 2.
    ct_vmin, ct_vmax:
        Límites de intensidad para la TC. Si son ``None``, se usan el percentil
        1 y el 99 de los vóxeles dentro de la región válida.
    cmap:
        Mapa de color para la TC.
    alpha_contour:
        Opacidad de los contornos (0 = transparente, 1 = opaco).
    linewidth:
        Grosor base de las líneas de contorno.

    Devuelve
    -------
    plt.Axes
        El eje con el dibujo y la leyenda de estructuras.
    """
    if ax is None:
        _, ax = plt.subplots()

    ct = _axial_slice(sample.ct, slice_idx, axis)
    mask = _axial_slice(sample.possible_dose_mask, slice_idx, axis)

    # Límites de la TC: percentiles dentro de la región válida para evitar
    # que el aire fuera del cuerpo domine la escala.
    if ct_vmin is None or ct_vmax is None:
        valid = ct[mask]
        if valid.size > 0:
            if ct_vmin is None:
                ct_vmin = float(np.percentile(valid, 1))
            if ct_vmax is None:
                ct_vmax = float(np.percentile(valid, 99))

    _show_map(
        ax,
        ct,
        mask,
        cmap=cmap,
        vmin=ct_vmin,
        vmax=ct_vmax,
        bad_color="white",
    )

    # Dibujar contorno de cada estructura presente en este corte.
    handles: list[Line2D] = []
    for name in sorted(sample.structures):
        structure_mask = _axial_slice(sample.structures[name], slice_idx, axis)
        if not structure_mask.any():
            continue
        color = _color_for(name)
        lw, linestyle = _contour_style(name, linewidth)
        ax.contour(
            structure_mask,
            levels=[0.5],
            colors=[color],
            alpha=alpha_contour,
            linewidths=lw,
            linestyles=linestyle,
        )
        handles.append(Line2D([0], [0], color=color, lw=lw, ls=linestyle, label=name))

    if handles:
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=2,
            fontsize=6,
            frameon=False,
            handlelength=1.8,
            columnspacing=1.0,
            borderaxespad=0.0,
        )

    _decorate_panel(ax, "TC + contornos")
    return ax


def plot_axial_dose(
    dose: NDArray[np.float32],
    mask: NDArray[np.bool_],
    slice_idx: int,
    ax=None,
    *,
    axis: int = 2,
    vmin: float = 0.0,
    vmax: float = DOSE_VMAX_GY,
    cmap: str | Colormap = DOSE_CMAP,
    title: str = "Dosis",
) -> plt.Axes:
    """Dibuja un volumen de dosis (real o predicha) en un corte axial.

    Parámetros
    ----------
    dose:
        Volumen 3D de dosis en Gy.
    mask:
        Máscara de región válida (misma forma que ``dose``).
    slice_idx:
        Índice del corte axial sobre el eje ``axis``.
    ax:
        Eje de matplotlib. Si es ``None``, se crea uno nuevo.
    axis:
        Eje sobre el que se toma el corte.
    vmin, vmax:
        Rango de dosis en Gy para el mapa de color.
    cmap:
        Mapa de color para la dosis.
    title:
        Título del panel (por ejemplo, «Dosis real» o «Dosis predicha»).

    Devuelve
    -------
    plt.Axes
        El eje con el dibujo y su barra de color en Gy.
    """
    if ax is None:
        _, ax = plt.subplots()

    dose_slice = _axial_slice(dose, slice_idx, axis)
    mask_slice = _axial_slice(mask, slice_idx, axis)

    image = _show_map(ax, dose_slice, mask_slice, cmap=cmap, vmin=vmin, vmax=vmax)
    _add_colorbar(ax, image, "Dosis (Gy)")
    _decorate_panel(ax, title)
    return ax


def plot_axial_error(
    dose_real: NDArray[np.float32],
    dose_pred: NDArray[np.float32],
    mask: NDArray[np.bool_],
    slice_idx: int,
    ax=None,
    *,
    axis: int = 2,
    vmax: float = 10.0,
    cmap: str | Colormap = "Reds",
) -> plt.Axes:
    """Dibuja el error absoluto |real − predicha| en un corte axial.

    Parámetros
    ----------
    dose_real:
        Volumen 3D de dosis real en Gy.
    dose_pred:
        Volumen 3D de dosis predicha en Gy.
    mask:
        Máscara de región válida.
    slice_idx:
        Índice del corte axial sobre el eje ``axis``.
    ax:
        Eje de matplotlib. Si es ``None``, se crea uno nuevo.
    axis:
        Eje sobre el que se toma el corte.
    vmax:
        Error máximo en Gy para el mapa de color (se satura por encima).
    cmap:
        Mapa de color para el error.

    Devuelve
    -------
    plt.Axes
        El eje con el dibujo y su barra de color en Gy.
    """
    if ax is None:
        _, ax = plt.subplots()

    real_slice = _axial_slice(dose_real, slice_idx, axis)
    pred_slice = _axial_slice(dose_pred, slice_idx, axis)
    mask_slice = _axial_slice(mask, slice_idx, axis)

    error = np.abs(real_slice - pred_slice)
    image = _show_map(ax, error, mask_slice, cmap=cmap, vmin=0.0, vmax=vmax)
    _add_colorbar(ax, image, "Error absoluto (Gy)")
    _decorate_panel(ax, "Error |real − predicha|")
    return ax


def plot_axial_uncertainty(
    std: NDArray[np.float32],
    mask: NDArray[np.bool_],
    slice_idx: int,
    ax=None,
    *,
    axis: int = 2,
    vmax: float | None = None,
    cmap: str | Colormap = "plasma",
) -> plt.Axes:
    """Dibuja la incertidumbre (desviación estándar σ) en un corte axial.

    Parámetros
    ----------
    std:
        Volumen 3D de desviación estándar en Gy.
    mask:
        Máscara de región válida.
    slice_idx:
        Índice del corte axial sobre el eje ``axis``.
    ax:
        Eje de matplotlib. Si es ``None``, se crea uno nuevo.
    axis:
        Eje sobre el que se toma el corte.
    vmax:
        Incertidumbre máxima en Gy para el mapa de color. Si es ``None``, se
        usa el percentil 99 de los vóxeles válidos.
    cmap:
        Mapa de color para la incertidumbre.

    Devuelve
    -------
    plt.Axes
        El eje con el dibujo y su barra de color en Gy.
    """
    if ax is None:
        _, ax = plt.subplots()

    std_slice = _axial_slice(std, slice_idx, axis)
    mask_slice = _axial_slice(mask, slice_idx, axis)

    if vmax is None:
        valid = std_slice[mask_slice]
        vmax = float(np.percentile(valid, 99)) if valid.size > 0 else 1.0
        if vmax <= 0.0:
            vmax = 1.0

    image = _show_map(ax, std_slice, mask_slice, cmap=cmap, vmin=0.0, vmax=vmax)
    _add_colorbar(ax, image, "Incertidumbre σ (Gy)")
    _decorate_panel(ax, "Incertidumbre σ")
    return ax


def plot_axial_comparison(
    sample: PatientSample,
    prediction: DosePrediction | None = None,
    slice_idx: int | None = None,
    *,
    axis: int = 2,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Dibuja una fila de paneles con TC, contornos, dosis, error e incertidumbre.

    Es la figura clave de T-012 y se reutiliza en el informe final (§5.4).

    Parámetros
    ----------
    sample:
        Paciente con TC, estructuras y (opcional) dosis real.
    prediction:
        Predicción con dosis media y (opcional) incertidumbre. Si es ``None``,
        solo se dibuja la TC con contornos. Debe ser del mismo paciente que
        ``sample``.
    slice_idx:
        Índice del corte axial. Si es ``None``, se usa el corte con más área
        del PTV de mayor dosis presente, o el central si no hay PTV.
    axis:
        Eje sobre el que se toma el corte.
    figsize:
        Tamaño de la figura. Si es ``None``, se escala con el número de paneles.

    Devuelve
    -------
    plt.Figure
        La figura con los paneles.
    """
    if prediction is not None and prediction.patient_id != sample.patient_id:
        raise ValueError(
            f"La predicción es del paciente «{prediction.patient_id}», no de «{sample.patient_id}»"
        )

    if slice_idx is None:
        slice_idx = _default_slice(sample, axis)

    # Calcular cuántos paneles se van a dibujar realmente, para no dejar ejes vacíos.
    n_panels = 1  # TC + contornos (siempre)
    if sample.dose_gy is not None:
        n_panels += 1  # dosis real
    if prediction is not None:
        n_panels += 1  # dosis predicha
    if sample.dose_gy is not None and prediction is not None:
        n_panels += 1  # error |real − predicha|
    if prediction is not None and prediction.std_gy is not None:
        n_panels += 1  # incertidumbre σ

    if figsize is None:
        figsize = (3.8 * n_panels, 4.3)

    fig, axes = plt.subplots(1, n_panels, figsize=figsize, constrained_layout=True)
    axes = [axes] if n_panels == 1 else list(axes)

    panel = 0

    # Panel 1: TC + contornos (siempre)
    plot_axial_tc_with_contours(sample, slice_idx, ax=axes[panel], axis=axis)
    panel += 1

    # Panel 2: dosis real (si hay)
    if sample.dose_gy is not None:
        plot_axial_dose(
            sample.dose_gy,
            sample.possible_dose_mask,
            slice_idx,
            ax=axes[panel],
            axis=axis,
            title="Dosis real",
        )
        panel += 1

    # Panel 3: dosis predicha (si hay predicción)
    if prediction is not None:
        plot_axial_dose(
            prediction.mean_gy,
            sample.possible_dose_mask,
            slice_idx,
            ax=axes[panel],
            axis=axis,
            title="Dosis predicha",
        )
        panel += 1

    # Panel 4: error |real − predicha| (si hay ambas)
    if sample.dose_gy is not None and prediction is not None:
        plot_axial_error(
            sample.dose_gy,
            prediction.mean_gy,
            sample.possible_dose_mask,
            slice_idx,
            ax=axes[panel],
            axis=axis,
        )
        panel += 1

    # Panel 5: incertidumbre σ (si hay predicción con std)
    if prediction is not None and prediction.std_gy is not None:
        plot_axial_uncertainty(
            prediction.std_gy,
            sample.possible_dose_mask,
            slice_idx,
            ax=axes[panel],
            axis=axis,
        )
        panel += 1

    fig.suptitle(
        f"{sample.patient_id} — corte axial {slice_idx} (eje {axis})",
        fontsize=13,
    )

    return fig


def _axial_slice(
    volume: NDArray,
    slice_idx: int,
    axis: int,
) -> NDArray:
    """Extrae un corte 2D de un volumen 3D sobre el eje dado."""
    if volume.ndim != 3:
        raise ValueError(f"El volumen debe tener 3 dimensiones, tiene {volume.ndim}")
    if not 0 <= axis <= 2:
        raise ValueError(f"axis debe ser 0, 1 o 2, no {axis}")
    if not 0 <= slice_idx < volume.shape[axis]:
        raise ValueError(
            f"slice_idx {slice_idx} fuera de rango para el eje {axis} (tamaño {volume.shape[axis]})"
        )

    if axis == 0:
        return volume[slice_idx, :, :]
    if axis == 1:
        return volume[:, slice_idx, :]
    return volume[:, :, slice_idx]


def show() -> None:
    """Muestra todas las figuras abiertas (equivalente a ``plt.show()``)."""
    plt.show()
