"""Visualización de cortes axiales para pacientes y predicciones (T-012).

Ofrece funciones para dibujar, en un corte axial de un volumen 3D:

- la TC con los contornos de las estructuras (PTV y OAR),
- la dosis real (mapa de color),
- la dosis predicha (mapa de color),
- el error absoluto entre dosis real y predicha,
- la incertidumbre (desviación estándar σ) de la predicción.

Todos los volúmenes son 3D (``(x, y, z)``). El corte axial se toma sobre el
último eje (``axis=2``) por defecto, pero es configurable.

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
from numpy.typing import NDArray

from radoptima.contracts.types import STRUCTURES, DosePrediction, PatientSample

# Color de cada estructura para los contornos, en el orden de STRUCTURES.
# Se repiten los colores si hay más estructuras que colores definidos.
_STRUCTURE_COLORS = [
    "#e41a1c",  # PTV70   - rojo
    "#377eb8",  # PTV63   - azul
    "#4daf4a",  # PTV56   - verde
    "#ff7f00",  # Brainstem - naranja
    "#984ea3",  # SpinalCord - morado
    "#ffff33",  # RightParotid - amarillo
    "#a65628",  # LeftParotid - marrón
    "#f781bf",  # Esophagus - rosa
    "#999999",  # Larynx - gris
    "#1b9e77",  # Mandible - verde azulado
]


_COLOR_MAP = {
    name: _STRUCTURE_COLORS[i % len(_STRUCTURE_COLORS)] for i, name in enumerate(STRUCTURES)
}


def _color_for(structure_name: str) -> str:
    """Devuelve el color asignado a una estructura."""
    return _COLOR_MAP[structure_name]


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
        Grosor de las líneas de contorno.

    Devuelve
    -------
    plt.Axes
        El eje con el dibujo.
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

    # Fuera de la región válida, mostrar en blanco.
    ct_display = np.where(mask, ct, np.nan)
    ax.imshow(
        ct_display.T,
        origin="lower",
        cmap=cmap,
        vmin=ct_vmin,
        vmax=ct_vmax,
        aspect="equal",
    )

    # Dibujar contorno de cada estructura presente en este corte.
    for name in sorted(sample.structures):
        structure_mask = _axial_slice(sample.structures[name], slice_idx, axis)
        if structure_mask.any():
            color = _color_for(name)
            ax.contour(
                structure_mask.T,
                levels=[0.5],
                colors=[color],
                alpha=alpha_contour,
                linewidths=linewidth,
            )

    ax.set_title(f"{sample.patient_id} — TC + contornos (corte {slice_idx}, eje {axis})")
    ax.set_xlabel("x (vóxel)")
    ax.set_ylabel("y (vóxel)")
    ax.set_xticks([])
    ax.set_yticks([])

    return ax


def plot_axial_dose(
    dose: NDArray[np.float32],
    mask: NDArray[np.bool_],
    slice_idx: int,
    ax=None,
    *,
    axis: int = 2,
    vmin: float = 0.0,
    vmax: float = 70.0,
    cmap: str = "hot",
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
    """
    if ax is None:
        _, ax = plt.subplots()

    dose_slice = _axial_slice(dose, slice_idx, axis)
    mask_slice = _axial_slice(mask, slice_idx, axis)

    dose_display = np.where(mask_slice, dose_slice, np.nan)
    ax.imshow(
        dose_display.T,
        origin="lower",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
    )

    ax.set_title(f"Dosis (corte {slice_idx}, eje {axis})")
    ax.set_xlabel("x (vóxel)")
    ax.set_ylabel("y (vóxel)")
    ax.set_xticks([])
    ax.set_yticks([])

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
    cmap: str = "Reds",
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
    """
    if ax is None:
        _, ax = plt.subplots()

    real_slice = _axial_slice(dose_real, slice_idx, axis)
    pred_slice = _axial_slice(dose_pred, slice_idx, axis)
    mask_slice = _axial_slice(mask, slice_idx, axis)

    error = np.abs(real_slice - pred_slice)
    error_display = np.where(mask_slice, error, np.nan)
    ax.imshow(
        error_display.T,
        origin="lower",
        cmap=cmap,
        vmin=0.0,
        vmax=vmax,
        aspect="equal",
    )

    ax.set_title(f"Error |real − predicha| (corte {slice_idx}, eje {axis})")
    ax.set_xlabel("x (vóxel)")
    ax.set_ylabel("y (vóxel)")
    ax.set_xticks([])
    ax.set_yticks([])

    return ax


def plot_axial_uncertainty(
    std: NDArray[np.float32],
    mask: NDArray[np.bool_],
    slice_idx: int,
    ax=None,
    *,
    axis: int = 2,
    vmax: float | None = None,
    cmap: str = "plasma",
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
    """
    if ax is None:
        _, ax = plt.subplots()

    std_slice = _axial_slice(std, slice_idx, axis)
    mask_slice = _axial_slice(mask, slice_idx, axis)

    if vmax is None:
        valid = std_slice[mask_slice]
        vmax = float(np.percentile(valid, 99)) if valid.size > 0 else 1.0

    std_display = np.where(mask_slice, std_slice, np.nan)
    ax.imshow(
        std_display.T,
        origin="lower",
        cmap=cmap,
        vmin=0.0,
        vmax=vmax,
        aspect="equal",
    )

    ax.set_title(f"Incertidumbre σ (corte {slice_idx}, eje {axis})")
    ax.set_xlabel("x (vóxel)")
    ax.set_ylabel("y (vóxel)")
    ax.set_xticks([])
    ax.set_yticks([])

    return ax


def plot_axial_comparison(
    sample: PatientSample,
    prediction: DosePrediction | None = None,
    slice_idx: int | None = None,
    *,
    axis: int = 2,
    figsize: tuple[float, float] = (15, 3),
) -> plt.Figure:
    """Dibuja una fila de paneles con TC, contornos, dosis, error e incertidumbre.

    Es la figura clave de T-012 y se reutiliza en el informe final (§5.4).

    Parámetros
    ----------
    sample:
        Paciente con TC, estructuras y (opcional) dosis real.
    prediction:
        Predicción con dosis media y (opcional) incertidumbre. Si es ``None``,
        solo se dibuja la TC con contornos.
    slice_idx:
        Índice del corte axial. Si es ``None``, se usa el corte central del eje.
    axis:
        Eje sobre el que se toma el corte.
    figsize:
        Tamaño de la figura.
    """
    if slice_idx is None:
        shape = sample.ct.shape
        size = shape[axis]
        slice_idx = size // 2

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

    fig, axes = plt.subplots(1, n_panels, figsize=figsize, constrained_layout=True)
    if n_panels == 1:
        axes = [axes]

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
        fontsize=14,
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
