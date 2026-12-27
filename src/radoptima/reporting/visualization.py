"""Figuras de cortes axiales para pacientes y predicciones (T-012).

Ofrece funciones para dibujar, en un corte axial de un volumen 3D:

- la TC con los contornos de las estructuras (PTV y OAR),
- la dosis real (mapa de color),
- la dosis predicha (mapa de color),
- el error absoluto entre dosis real y predicha,
- la incertidumbre (desviación estándar σ) de la predicción.

La orientación sigue las convenciones de OpenKBP (C1): el eje izquierda–derecha
es el segundo (``axis=1``) y la parótida derecha está en los índices menores.
En el corte axial (``axis=2``) se dibuja sin transponer y con el origen arriba,
de modo que la parótida derecha queda a la izquierda de la imagen (convención
radiológica) y la parte anterior arriba. Las funciones aceptan ``axis=0`` o
``axis=1`` para otros planos sin cambiar la convención de la imagen.

Todas las funciones validan el eje, el corte y las formas de los volúmenes antes
de crear ninguna figura, y lanzan ``ValueError`` con un mensaje claro si algo no
encaja.

Las funciones aceptan un objeto ``matplotlib.axes.Axes`` opcional; si no se
proporciona, se crea una figura y un eje nuevos con layout restringido. Esto
permite reutilizar las funciones tanto de forma aislada como dentro de una
figura compuesta.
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

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from numpy.typing import NDArray

from radoptima.contracts import TARGETS, DosePrediction, PatientSample

# Mapa y rango por defecto de la dosis: inferno evita que la dosis alta se
# confunda con el fondo, y el máximo (110 % de 70 Gy) deja margen para que el
# PTV70 no se sature en blanco.
DOSE_CMAP = "inferno"
DOSE_VMAX_GY = 77.0

# Color del fondo fuera de la región válida en los mapas de dosis, error y σ.
# Es un gris neutro que no coincide ni con el negro ni con el amarillo de inferno.
_OUTSIDE_COLOR = "#7f7f7f"

# Paleta accesible para daltonismo, derivada de Okabe-Ito y oscurecida para que
# cada color tenga contraste suficiente sobre fondo blanco (≥ 4,4:1) y no se
# confunda con el gris de la TC. Los contornos llevan además un halo blanco.
_STRUCTURE_COLORS = {
    "PTV70": "#003F7D",
    "PTV63": "#A3261B",
    "PTV56": "#006E52",
    "Brainstem": "#B03A7A",
    "SpinalCord": "#B85C00",
    "RightParotid": "#1C7FB0",
    "LeftParotid": "#8A6D00",
    "Esophagus": "#000000",
    "Larynx": "#7A4A38",
    "Mandible": "#6A3D9A",
}


def _color_for(structure_name: str) -> str:
    """Devuelve el color asignado a una estructura."""
    return _STRUCTURE_COLORS[structure_name]


def _contour_style(structure_name: str, linewidth: float) -> tuple[float, str]:
    """Grosor y estilo de línea: los PTV son sólidos y más gruesos que los OAR."""
    if structure_name in TARGETS:
        return linewidth * 1.8, "-"
    return linewidth, "--"


def _validate_axis(axis: int) -> int:
    """Comprueba que ``axis`` es un entero 0, 1 o 2 y lo devuelve normalizado."""
    if (
        isinstance(axis, bool)
        or not isinstance(axis, (int, np.integer))
        or int(axis) not in (0, 1, 2)
    ):
        raise ValueError(f"axis debe ser 0, 1 o 2, no {axis!r}")
    return int(axis)


def _validate_volume_shape(name: str, volume: NDArray) -> tuple[int, ...]:
    """Comprueba que ``volume`` es 3D y devuelve su forma."""
    shape = np.asarray(volume).shape
    if len(shape) != 3:
        raise ValueError(f"{name} debe ser un volumen 3D, tiene {len(shape)} dimensiones")
    return shape


def _validate_volumes(volumes: dict[str, NDArray]) -> tuple[int, ...]:
    """Comprueba que todos los volúmenes son 3D y tienen la misma forma."""
    shapes = {name: _validate_volume_shape(name, volume) for name, volume in volumes.items()}
    first_name, first_shape = next(iter(shapes.items()))
    for name, shape in shapes.items():
        if shape != first_shape:
            raise ValueError(
                f"{name} y {first_name} deben tener la misma forma "
                f"(se recibieron {shape} y {first_shape})"
            )
    return first_shape


def _validate_slice_idx(slice_idx: int, shape: tuple[int, ...], axis: int) -> int:
    """Comprueba que ``slice_idx`` es un entero dentro del eje y lo devuelve."""
    if isinstance(slice_idx, bool) or not isinstance(slice_idx, (int, np.integer)):
        raise ValueError(f"slice_idx debe ser un entero, no {slice_idx!r}")
    index = int(slice_idx)
    if not 0 <= index < shape[axis]:
        raise ValueError(
            f"slice_idx {slice_idx} fuera de rango para el eje {axis} (tamaño {shape[axis]})"
        )
    return index


def _prepare_slice(
    volumes: dict[str, NDArray],
    slice_idx: int,
    axis: int,
) -> tuple[int, int]:
    """Valida formas, eje y corte antes de crear figuras; devuelve ``(axis, slice_idx)``."""
    checked_axis = _validate_axis(axis)
    shape = _validate_volumes(volumes)
    checked_slice = _validate_slice_idx(slice_idx, shape, checked_axis)
    return checked_axis, checked_slice


def _masked_volume(data: NDArray, mask: NDArray) -> NDArray[np.float32]:
    """Copia ``data`` a float32 con NaN fuera de la máscara."""
    display = np.asarray(data, dtype=np.float32).copy()
    display[~np.asarray(mask, dtype=bool)] = np.nan
    return display


def _show_map(
    ax: Axes,
    data: NDArray,
    mask: NDArray,
    *,
    cmap: str | Colormap,
    vmin: float | None,
    vmax: float | None,
    bad_color: str = _OUTSIDE_COLOR,
) -> AxesImage:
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


def _add_colorbar(ax: Axes, image: AxesImage, label: str) -> None:
    """Añade una barra de color con su etiqueta y unidad."""
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label(label, fontsize=9)
    colorbar.ax.tick_params(labelsize=8)


def _decorate_panel(ax: Axes, title: str) -> None:
    """Título corto de panel y ejes sin marcas."""
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def _default_slice(sample: PatientSample, axis: int) -> int:
    """Corte con más área del PTV de mayor dosis presente; si no hay, el central."""
    checked_axis = _validate_axis(axis)
    for target in TARGETS:
        mask = sample.structures.get(target)
        if mask is not None:
            other_axes = tuple(index for index in range(3) if index != checked_axis)
            areas = np.asarray(mask).sum(axis=other_axes)
            if areas.size and areas.max() > 0:
                return int(np.argmax(areas))
    return sample.ct.shape[checked_axis] // 2


def plot_axial_tc_with_contours(
    sample: PatientSample,
    slice_idx: int,
    ax: Axes | None = None,
    *,
    axis: int = 2,
    ct_vmin: float | None = None,
    ct_vmax: float | None = None,
    cmap: str = "gray",
    alpha_contour: float = 0.85,
    linewidth: float = 1.0,
) -> Axes:
    """Dibuja la TC de un paciente en un corte axial con los contornos de sus estructuras.

    Parámetros
    ----------
    sample:
        Paciente con volumen de TC y máscaras de estructuras.
    slice_idx:
        Índice del corte sobre el eje ``axis``.
    ax:
        Eje de matplotlib donde dibujar. Si es ``None``, se crea uno nuevo.
    axis:
        Eje sobre el que se toma el corte (0, 1 o 2). Por defecto 2 (axial).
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
    Axes
        El eje con el dibujo y la leyenda de estructuras.

    Raises:
    ------
    ValueError
        Si ``axis``, ``slice_idx`` o las formas de los volúmenes no son válidos.
    """
    axis, slice_idx = _prepare_slice(
        {"CT": sample.ct, "máscara": sample.possible_dose_mask},
        slice_idx,
        axis,
    )
    if ax is None:
        _, ax = plt.subplots(layout="constrained")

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
            path_effects=[path_effects.withStroke(linewidth=lw + 1.2, foreground="white")],
        )
        handles.append(Line2D([0], [0], color=color, lw=lw, ls=linestyle, label=name))

    if handles:
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=2,
            fontsize=7,
            frameon=False,
            handlelength=2.0,
            columnspacing=1.0,
            borderaxespad=0.0,
        )

    _decorate_panel(ax, "TC + contornos")
    return ax


def plot_axial_dose(
    dose: NDArray[np.float32],
    mask: NDArray[np.bool_],
    slice_idx: int,
    ax: Axes | None = None,
    *,
    axis: int = 2,
    vmin: float = 0.0,
    vmax: float = DOSE_VMAX_GY,
    cmap: str | Colormap = DOSE_CMAP,
    title: str = "Dosis",
) -> Axes:
    """Dibuja un volumen de dosis (real o predicha) en un corte axial.

    Parámetros
    ----------
    dose:
        Volumen 3D de dosis en Gy.
    mask:
        Máscara de región válida (misma forma que ``dose``).
    slice_idx:
        Índice del corte sobre el eje ``axis``.
    ax:
        Eje de matplotlib. Si es ``None``, se crea uno nuevo.
    axis:
        Eje sobre el que se toma el corte (0, 1 o 2).
    vmin, vmax:
        Rango de dosis en Gy para el mapa de color.
    cmap:
        Mapa de color para la dosis.
    title:
        Título del panel (por ejemplo, «Dosis real» o «Dosis predicha»).

    Devuelve
    -------
    Axes
        El eje con el dibujo y su barra de color en Gy.

    Raises:
    ------
    ValueError
        Si ``dose`` y ``mask`` no son volúmenes 3D de la misma forma, o si
        ``axis`` o ``slice_idx`` no son válidos.
    """
    axis, slice_idx = _prepare_slice({"dosis": dose, "máscara": mask}, slice_idx, axis)
    if ax is None:
        _, ax = plt.subplots(layout="constrained")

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
    ax: Axes | None = None,
    *,
    axis: int = 2,
    vmax: float = 10.0,
    cmap: str | Colormap = "Reds",
) -> Axes:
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
        Índice del corte sobre el eje ``axis``.
    ax:
        Eje de matplotlib. Si es ``None``, se crea uno nuevo.
    axis:
        Eje sobre el que se toma el corte (0, 1 o 2).
    vmax:
        Error máximo en Gy para el mapa de color (se satura por encima).
    cmap:
        Mapa de color para el error.

    Devuelve
    -------
    Axes
        El eje con el dibujo y su barra de color en Gy.

    Raises:
    ------
    ValueError
        Si los volúmenes no son 3D, no tienen la misma forma, o si ``axis`` o
        ``slice_idx`` no son válidos.
    """
    axis, slice_idx = _prepare_slice(
        {"dosis real": dose_real, "dosis predicha": dose_pred, "máscara": mask},
        slice_idx,
        axis,
    )
    if ax is None:
        _, ax = plt.subplots(layout="constrained")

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
    ax: Axes | None = None,
    *,
    axis: int = 2,
    vmax: float | None = None,
    cmap: str | Colormap = "plasma",
) -> Axes:
    """Dibuja la incertidumbre (desviación estándar σ) en un corte axial.

    Parámetros
    ----------
    std:
        Volumen 3D de desviación estándar en Gy.
    mask:
        Máscara de región válida.
    slice_idx:
        Índice del corte sobre el eje ``axis``.
    ax:
        Eje de matplotlib. Si es ``None``, se crea uno nuevo.
    axis:
        Eje sobre el que se toma el corte (0, 1 o 2).
    vmax:
        Incertidumbre máxima en Gy para el mapa de color. Si es ``None``, se
        usa el percentil 99 de los vóxeles válidos.
    cmap:
        Mapa de color para la incertidumbre.

    Devuelve
    -------
    Axes
        El eje con el dibujo y su barra de color en Gy.

    Raises:
    ------
    ValueError
        Si ``std`` y ``mask`` no son volúmenes 3D de la misma forma, o si
        ``axis`` o ``slice_idx`` no son válidos.
    """
    axis, slice_idx = _prepare_slice(
        {"desviación σ": std, "máscara": mask},
        slice_idx,
        axis,
    )
    if ax is None:
        _, ax = plt.subplots(layout="constrained")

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
) -> Figure:
    """Dibuja una fila de paneles con TC, contornos, dosis, error e incertidumbre.

    Es la figura clave de T-012 y se reutiliza en el informe final (§5.4).

    Parámetros
    ----------
    sample:
        Paciente con TC, estructuras y (opcional) dosis real.
    prediction:
        Predicción con dosis media y (opcional) incertidumbre. Si es ``None``,
        solo se dibuja la TC con contornos. Debe ser del mismo paciente que
        ``sample`` y sus volúmenes deben tener la forma de los de ``sample``.
    slice_idx:
        Índice del corte. Si es ``None``, se usa el corte con más área del PTV
        de mayor dosis presente, o el central si no hay PTV.
    axis:
        Eje sobre el que se toma el corte (0, 1 o 2; por defecto 2, axial).
    figsize:
        Tamaño de la figura. Si es ``None``, se escala con el número de paneles.

    Devuelve
    -------
    Figure
        La figura con los paneles.

    Raises:
    ------
    ValueError
        Si la predicción es de otro paciente, si los volúmenes no tienen la misma
        forma 3D, o si ``axis`` o ``slice_idx`` no son válidos.
    """
    axis = _validate_axis(axis)
    if prediction is not None and prediction.patient_id != sample.patient_id:
        raise ValueError(
            f"La predicción es del paciente «{prediction.patient_id}», no de «{sample.patient_id}»"
        )

    volumes: dict[str, NDArray] = {
        "CT": sample.ct,
        "máscara": sample.possible_dose_mask,
    }
    if sample.dose_gy is not None:
        volumes["dosis real"] = sample.dose_gy
    if prediction is not None:
        volumes["dosis predicha"] = prediction.mean_gy
        if prediction.std_gy is not None:
            volumes["σ"] = prediction.std_gy
    shape = _validate_volumes(volumes)

    if slice_idx is None:
        slice_idx = _default_slice(sample, axis)
    slice_idx = _validate_slice_idx(slice_idx, shape, axis)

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
        f"{sample.patient_id} — corte {slice_idx} (eje {axis})",
        fontsize=13,
    )

    return fig


def _axial_slice(
    volume: NDArray,
    slice_idx: int,
    axis: int,
) -> NDArray:
    """Extrae un corte 2D de un volumen 3D sobre el eje dado."""
    checked_axis = _validate_axis(axis)
    shape = _validate_volume_shape("volumen", volume)
    checked_slice = _validate_slice_idx(slice_idx, shape, checked_axis)

    if checked_axis == 0:
        return volume[checked_slice, :, :]
    if checked_axis == 1:
        return volume[:, checked_slice, :]
    return volume[:, :, checked_slice]


def show() -> None:
    """Muestra todas las figuras abiertas (equivalente a ``plt.show()``)."""
    plt.show()
