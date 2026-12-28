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

Cada panel se encuadra en la región válida y respeta el tamaño real del vóxel. Si
un valor se sale de la escala, su barra de color termina en flecha.

Todas las funciones validan el eje, el corte y las formas de los volúmenes antes
de crear ninguna figura, y lanzan ``ValueError`` con un mensaje claro si algo no
encaja.

Las funciones aceptan un objeto ``matplotlib.axes.Axes`` opcional; si no se
proporciona, se crea una figura y un eje nuevos con layout restringido. Esto
permite reutilizar las funciones tanto de forma aislada como dentro de una
figura compuesta, como hace ``plot_axial_patients`` con varios pacientes.
"""

from __future__ import annotations

__all__ = [
    "STRUCTURE_COLORS",
    "STRUCTURE_LABELS",
    "plot_axial_comparison",
    "plot_axial_dose",
    "plot_axial_error",
    "plot_axial_patients",
    "plot_axial_tc_with_contours",
    "plot_axial_uncertainty",
    "show",
]

from collections.abc import Sequence

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from numpy.typing import NDArray

from radoptima.contracts import OARS, TARGETS, DosePrediction, PatientSample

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
STRUCTURE_COLORS = {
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

# Nombre de cada estructura en las figuras y tablas del informe
STRUCTURE_LABELS = {
    "PTV70": "PTV70",
    "PTV63": "PTV63",
    "PTV56": "PTV56",
    "Brainstem": "Tronco",
    "SpinalCord": "Médula",
    "RightParotid": "Parótida D",
    "LeftParotid": "Parótida I",
    "Esophagus": "Esófago",
    "Larynx": "Laringe",
    "Mandible": "Mandíbula",
}

# Los OAR primero y los PTV de menor dosis al final: pueden ser un anillo de un vóxel
# alrededor del PTV70, que los taparía.
_DRAWING_ORDER = (*OARS, *TARGETS)

# Paneles de la figura, en orden y con su título
_PANELS = {
    "tc": "TC + contornos",
    "real": "Dosis real",
    "predicted": "Dosis predicha",
    "error": "Error |real − predicha|",
    "std": "Incertidumbre σ",
}

_MARGIN_VOXELS = 2
_SCALE_BAR_MM = 50.0
# Grosor base de los contornos en la figura de varios pacientes, con paneles pequeños
_THIN_LINE = 0.6
# Alto mínimo de un panel respecto a su ancho en la figura de varios pacientes: por
# debajo, el nombre de una fila pisa el de la siguiente.
_FLATTEST_PANEL = 0.3


def _color_for(structure_name: str) -> str:
    """Devuelve el color asignado a una estructura."""
    return STRUCTURE_COLORS[structure_name]


def _contour_style(structure_name: str, linewidth: float) -> tuple[float, str]:
    """Grosor y estilo de línea: los PTV son sólidos y más gruesos que los OAR."""
    if structure_name in TARGETS:
        return linewidth * 1.8, "-"
    return linewidth, "--"


def _legend_line(structure_name: str, linewidth: float = 1.0) -> Line2D:
    """Línea de la leyenda con el color, el estilo y el nombre de una estructura."""
    lw, linestyle = _contour_style(structure_name, linewidth)
    label = STRUCTURE_LABELS[structure_name]
    return Line2D([0], [0], color=_color_for(structure_name), lw=lw, ls=linestyle, label=label)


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
    voxel_mm: tuple[float, float],
    bad_color: str = _OUTSIDE_COLOR,
) -> AxesImage:
    """Dibuja un corte 2D encuadrado en la máscara y devuelve el mapa de color.

    ``voxel_mm`` es el alto y el ancho de un vóxel en la imagen.
    """
    cmap_obj = plt.get_cmap(cmap).with_extremes(bad=bad_color)
    display = _masked_volume(data, mask)
    image = ax.imshow(
        display,
        origin="upper",
        cmap=cmap_obj,
        vmin=vmin,
        vmax=vmax,
        aspect=voxel_mm[0] / voxel_mm[1],
    )
    _frame(ax, mask)
    return image


def _framed_box(mask: NDArray[np.bool_]) -> tuple[float, float, float, float]:
    """Izquierda, derecha, arriba y abajo de la máscara con su margen, en vóxeles."""
    if not mask.any():
        mask = np.ones_like(mask)
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    margin = _MARGIN_VOXELS + 0.5
    return cols[0] - margin, cols[-1] + margin, rows[0] - margin, rows[-1] + margin


def _frame(ax: Axes, mask: NDArray[np.bool_], size: tuple[float, float] | None = None) -> None:
    """Centra el panel en la máscara. ``size`` es el alto y el ancho visibles, en vóxeles."""
    left, right, top, bottom = _framed_box(mask)
    height, width = size or (bottom - top, right - left)
    x, y = (left + right) / 2, (top + bottom) / 2
    ax.set_xlim(x - width / 2, x + width / 2)
    ax.set_ylim(y + height / 2, y - height / 2)


def _voxel_in_plane(
    voxel_size_mm: tuple[float, float, float] | None, axis: int
) -> tuple[float, float]:
    """Alto y ancho de un vóxel en la imagen del corte. Sin tamaño, se supone cúbico."""
    height, width = np.delete(voxel_size_mm or (1.0, 1.0, 1.0), axis)
    return float(height), float(width)


def _draw_contour(
    ax: Axes, mask: NDArray[np.bool_], color: str, linewidth: float, *, halo: str, **style: object
) -> None:
    """Dibuja el borde de los vóxeles de una máscara 2D.

    ``contour`` une los centros en diagonal, y un vóxel suelto sale como un rombo más pequeño que
    él. Dividiendo cada vóxel en ``fine`` partes, el contorno sigue su borde.
    """
    fine = 8
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    top, left = rows[0], cols[0]
    box = np.pad(mask[top : rows[-1] + 1, left : cols[-1] + 1], 1)
    x, y = ((np.arange(fine * size) + 0.5) / fine - 1.5 for size in box.shape[::-1])
    ax.contour(
        x + left,
        y + top,
        box.repeat(fine, axis=0).repeat(fine, axis=1),
        levels=[0.5],
        colors=[color],
        linewidths=linewidth,
        path_effects=[
            path_effects.withStroke(linewidth=linewidth + min(linewidth, 1.2), foreground=halo)
        ],
        **style,
    )


def _draw_marks(ax: Axes, voxel_mm: tuple[float, float], axis: int) -> None:
    """Derecha (D) e izquierda (I) del paciente, y una barra de 5 cm."""
    halo = [path_effects.withStroke(linewidth=2, foreground="white")]
    if axis == 2:
        for side, x, align in (("D", 0.02, "left"), ("I", 0.98, "right")):
            ax.text(
                x,
                0.98,
                side,
                transform=ax.transAxes,
                ha=align,
                va="top",
                fontsize=8,
                path_effects=halo,
            )
    bar = AnchoredSizeBar(
        ax.transData,
        _SCALE_BAR_MM / voxel_mm[1],
        f"{_SCALE_BAR_MM / 10:.0f} cm",
        loc="lower left",
        pad=0.2,
        borderpad=0.2,
        sep=2,
        frameon=False,
        label_top=True,
        fontproperties=FontProperties(size=7),
    )
    bar.txt_label.get_children()[0].set_path_effects(halo)
    ax.add_artist(bar)


def _out_of_scale(images: Sequence[AxesImage]) -> str:
    """Extremos de la barra que terminan en flecha, porque algún valor visible se sale."""
    low, high = images[0].get_clim()
    values = [np.ma.masked_invalid(image.get_array()).compressed() for image in images]
    below = any((shown < low).any() for shown in values)
    above = any((shown > high).any() for shown in values)
    if below and above:
        return "both"
    return "max" if above else "min" if below else "neither"


def _add_colorbar(ax: Axes, image: AxesImage, label: str) -> None:
    """Añade una barra de color con su etiqueta y unidad."""
    colorbar = ax.figure.colorbar(
        image, ax=ax, fraction=0.046, pad=0.04, extend=_out_of_scale([image])
    )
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
    legend: bool = True,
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
    legend:
        Si se dibuja la leyenda de estructuras debajo del panel.

    Devuelve
    -------
    Axes
        El eje con el dibujo, los lados del paciente (D e I), una barra de 5 cm y la
        leyenda de estructuras.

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

    voxel_mm = _voxel_in_plane(sample.voxel_size_mm, axis)
    _show_map(
        ax,
        ct,
        mask,
        cmap=cmap,
        vmin=ct_vmin,
        vmax=ct_vmax,
        voxel_mm=voxel_mm,
        bad_color="white",
    )
    _draw_marks(ax, voxel_mm, axis)

    # Dibujar contorno de cada estructura presente en este corte.
    handles: list[Line2D] = []
    for name in sorted(sample.structures, key=_DRAWING_ORDER.index):
        structure_mask = _axial_slice(sample.structures[name], slice_idx, axis)
        if not structure_mask.any():
            continue
        color = _color_for(name)
        lw, linestyle = _contour_style(name, linewidth)
        _draw_contour(
            ax, structure_mask, color, lw, halo="white", linestyles=linestyle, alpha=alpha_contour
        )
        handles.append(_legend_line(name, linewidth))

    if handles and legend:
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

    _decorate_panel(ax, _PANELS["tc"])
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
    voxel_size_mm: tuple[float, float, float] | None = None,
    colorbar: bool = True,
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
    voxel_size_mm:
        Tamaño del vóxel en cada eje, para respetar sus proporciones. Si es ``None``, se
        supone cúbico.
    colorbar:
        Si se añade la barra de color.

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

    voxel_mm = _voxel_in_plane(voxel_size_mm, axis)
    image = _show_map(
        ax, dose_slice, mask_slice, cmap=cmap, vmin=vmin, vmax=vmax, voxel_mm=voxel_mm
    )
    if colorbar:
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
    voxel_size_mm: tuple[float, float, float] | None = None,
    colorbar: bool = True,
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
        Error máximo en Gy para el mapa de color. Por encima se satura, y la barra lo
        avisa con una flecha.
    cmap:
        Mapa de color para el error.
    voxel_size_mm:
        Tamaño del vóxel en cada eje, para respetar sus proporciones. Si es ``None``, se
        supone cúbico.
    colorbar:
        Si se añade la barra de color.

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
    voxel_mm = _voxel_in_plane(voxel_size_mm, axis)
    image = _show_map(ax, error, mask_slice, cmap=cmap, vmin=0.0, vmax=vmax, voxel_mm=voxel_mm)
    if colorbar:
        _add_colorbar(ax, image, "Error absoluto (Gy)")
    _decorate_panel(ax, _PANELS["error"])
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
    voxel_size_mm: tuple[float, float, float] | None = None,
    colorbar: bool = True,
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
    voxel_size_mm:
        Tamaño del vóxel en cada eje, para respetar sus proporciones. Si es ``None``, se
        supone cúbico.
    colorbar:
        Si se añade la barra de color.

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
        vmax = _std_top(std_slice[mask_slice])

    voxel_mm = _voxel_in_plane(voxel_size_mm, axis)
    image = _show_map(ax, std_slice, mask_slice, cmap=cmap, vmin=0.0, vmax=vmax, voxel_mm=voxel_mm)
    if colorbar:
        _add_colorbar(ax, image, "Incertidumbre σ (Gy)")
    _decorate_panel(ax, _PANELS["std"])
    return ax


def _std_top(values: NDArray[np.floating]) -> float:
    """Final de la escala de σ: percentil 99, o 1 Gy si no hay valores o todos son cero."""
    top = float(np.percentile(values, 99)) if values.size > 0 else 0.0
    return top if top > 0.0 else 1.0


def _checked_case(
    sample: PatientSample, prediction: DosePrediction | None, slice_idx: int | None, axis: int
) -> int:
    """Comprueba que la predicción es del paciente y encaja con él; devuelve el corte."""
    if prediction is not None and prediction.patient_id != sample.patient_id:
        raise ValueError(
            f"La predicción es del paciente «{prediction.patient_id}», no de «{sample.patient_id}»"
        )
    volumes: dict[str, NDArray] = {"CT": sample.ct, "máscara": sample.possible_dose_mask}
    if sample.dose_gy is not None:
        volumes["dosis real"] = sample.dose_gy
    if prediction is not None:
        volumes["dosis predicha"] = prediction.mean_gy
        if prediction.std_gy is not None:
            volumes["σ"] = prediction.std_gy
    shape = _validate_volumes(volumes)
    if slice_idx is None:
        slice_idx = _default_slice(sample, axis)
    return _validate_slice_idx(slice_idx, shape, axis)


def _available_panels(sample: PatientSample, prediction: DosePrediction | None) -> list[str]:
    """Paneles que se pueden dibujar con los datos que hay, para no dejar ejes vacíos."""
    has_real, has_predicted = sample.dose_gy is not None, prediction is not None
    available = {
        "tc": True,
        "real": has_real,
        "predicted": has_predicted,
        "error": has_real and has_predicted,
        "std": has_predicted and prediction.std_gy is not None,
    }
    return [panel for panel, present in available.items() if present]


def _draw_panel(
    panel: str,
    ax: Axes,
    sample: PatientSample,
    prediction: DosePrediction | None,
    slice_idx: int,
    axis: int,
    *,
    alone: bool = True,
    std_vmax: float | None = None,
) -> None:
    """Dibuja un panel de la figura. Con ``alone`` lleva su propia leyenda o barra de color."""
    if panel == "tc":
        linewidth = 1.0 if alone else _THIN_LINE
        plot_axial_tc_with_contours(
            sample, slice_idx, ax=ax, axis=axis, linewidth=linewidth, legend=alone
        )
        return

    mask = sample.possible_dose_mask
    common = {
        "ax": ax,
        "axis": axis,
        "voxel_size_mm": sample.voxel_size_mm,
        "colorbar": alone,
    }
    if panel == "real":
        plot_axial_dose(sample.dose_gy, mask, slice_idx, title=_PANELS["real"], **common)
    elif panel == "predicted":
        plot_axial_dose(prediction.mean_gy, mask, slice_idx, title=_PANELS["predicted"], **common)
    elif panel == "error":
        plot_axial_error(sample.dose_gy, prediction.mean_gy, mask, slice_idx, **common)
    else:
        plot_axial_uncertainty(prediction.std_gy, mask, slice_idx, vmax=std_vmax, **common)

    # Todos los PTV juntos: entre dos que se tocan, una frontera solo confundiría.
    targets = [
        _axial_slice(sample.structures[name], slice_idx, axis)
        for name in TARGETS
        if name in sample.structures
    ]
    if np.any(targets):
        _draw_contour(
            ax, np.any(targets, axis=0), "white", 1.0 if alone else _THIN_LINE, halo="black"
        )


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
    slice_idx = _checked_case(sample, prediction, slice_idx, axis)
    panels = _available_panels(sample, prediction)

    if figsize is None:
        figsize = (3.8 * len(panels), 4.3)
    fig, axes = plt.subplots(1, len(panels), figsize=figsize, constrained_layout=True)
    for ax, panel in zip(np.atleast_1d(axes), panels, strict=True):
        _draw_panel(panel, ax, sample, prediction, slice_idx, axis)

    fig.suptitle(
        f"{sample.patient_id} — corte {slice_idx} (eje {axis})",
        fontsize=13,
    )

    return fig


def plot_axial_patients(
    cases: Sequence[tuple[PatientSample, DosePrediction | None]],
    slices: Sequence[int] | None = None,
    names: Sequence[str] | None = None,
) -> Figure:
    """Dibuja una fila por paciente con los paneles de ``plot_axial_comparison`` (guía, §5.4).

    Todas las filas abarcan los mismos milímetros y comparten la escala de cada columna,
    para poder compararlas.

    Parámetros
    ----------
    cases:
        Pacientes con su predicción, o con ``None`` si no la hay.
    slices:
        Corte axial de cada paciente. Si es ``None``, el de ``plot_axial_comparison``.
    names:
        Texto que encabeza el nombre de cada fila, por ejemplo «difícil».

    Devuelve
    -------
    Figure
        La figura. No aparecen las columnas que no tiene ningún paciente; si un dato solo
        le falta a alguno, su panel dice «no disponible».

    Raises:
    ------
    ValueError
        Si no hay pacientes, si no hay un corte por paciente, o en los casos de
        ``plot_axial_comparison``.
    """
    if not cases:
        raise ValueError("No hay ningún paciente que dibujar")
    slices = [None] * len(cases) if slices is None else list(slices)
    if len(slices) != len(cases):
        raise ValueError(f"Hay {len(slices)} cortes para {len(cases)} pacientes")
    if names is not None and len(names) != len(cases):
        raise ValueError(f"Hay {len(names)} nombres para {len(cases)} pacientes")
    slices = [_checked_case(*case, index, 2) for case, index in zip(cases, slices, strict=True)]

    available = [_available_panels(*case) for case in cases]
    panels = [panel for panel in _PANELS if any(panel in present for present in available)]
    masks = [
        sample.possible_dose_mask[:, :, index]
        for (sample, _), index in zip(cases, slices, strict=True)
    ]
    std_values = [
        prediction.std_gy[:, :, index][mask]
        for (_, prediction), index, mask in zip(cases, slices, masks, strict=True)
        if prediction is not None and prediction.std_gy is not None
    ]
    std_vmax = _std_top(np.concatenate(std_values)) if std_values else None
    height_mm, width_mm = _shared_window_mm([sample for sample, _ in cases], masks)

    row_height = 2.2 * height_mm / width_mm
    fig = plt.figure(
        figsize=(2.3 * len(panels) + 0.7, row_height * len(cases) + 1.5), layout="constrained"
    )
    # Las barras de color van en su propia fila: así no mueven unos paneles más que otros.
    grid = fig.add_gridspec(
        len(cases) + 1, len(panels), height_ratios=[row_height] * len(cases) + [0.1]
    )
    axes = np.array(
        [
            [fig.add_subplot(grid[row, col]) for col in range(len(panels))]
            for row in range(len(cases))
        ]
    )
    for row, ((sample, prediction), index, mask) in enumerate(
        zip(cases, slices, masks, strict=True)
    ):
        size = (height_mm / sample.voxel_size_mm[0], width_mm / sample.voxel_size_mm[1])
        for ax, panel in zip(axes[row], panels, strict=True):
            if panel in available[row]:
                _draw_panel(panel, ax, sample, prediction, index, 2, alone=False, std_vmax=std_vmax)
                _frame(ax, mask, size)
            else:
                ax.text(0.5, 0.5, "no disponible", transform=ax.transAxes, ha="center", va="center")
            _decorate_panel(ax, _PANELS[panel] if row == 0 else "")
        name = f"{sample.patient_id}\ncorte {index}"
        if names is not None:
            name = f"{names[row]}\n{name}"
        axes[row, 0].set_ylabel(name, rotation="horizontal", ha="right", va="center")

    for col in range(1, len(panels)):
        images = [image for ax in axes[:, col] for image in ax.images]
        colorbar = fig.colorbar(
            images[0],
            cax=fig.add_subplot(grid[-1, col]),
            orientation="horizontal",
            extend=_out_of_scale(images),
        )
        colorbar.set_label("Gy", fontsize=9)
        colorbar.ax.tick_params(labelsize=8)
    visible = [
        name
        for name in _DRAWING_ORDER
        if any(
            name in sample.structures and sample.structures[name][:, :, index].any()
            for (sample, _), index in zip(cases, slices, strict=True)
        )
    ]
    if visible:
        fig.legend(
            handles=[_legend_line(name) for name in visible],
            loc="outside lower center",
            ncol=2 * len(panels),
            fontsize=8,
            frameon=False,
        )
    return fig


def _shared_window_mm(
    samples: Sequence[PatientSample], masks: Sequence[NDArray[np.bool_]]
) -> tuple[float, float]:
    """Alto y ancho, en mm, donde cabe la región válida de todos los cortes."""
    heights, widths = [], []
    for sample, mask in zip(samples, masks, strict=True):
        left, right, top, bottom = _framed_box(mask)
        heights.append((bottom - top) * sample.voxel_size_mm[0])
        widths.append((right - left) * sample.voxel_size_mm[1])
    return max(*heights, _FLATTEST_PANEL * max(widths)), max(widths)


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
