"""Tests unitarios para las figuras de cortes axiales (T-012).

Comprueban los datos que se dibujan en cada panel, la orientación radiológica,
las barras de color con unidades, la leyenda de estructuras, la validación de
paciente, formas, eje y corte, la elección del corte por defecto y que importar
el paquete no cargue Matplotlib. También el encuadre y el tamaño real, los avisos
de las escalas y la figura con varios pacientes.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from itertools import pairwise

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from numpy.typing import NDArray

from radoptima.contracts import DosePrediction, PatientSample
from radoptima.reporting.visualization import (
    DOSE_CMAP,
    DOSE_VMAX_GY,
    STRUCTURE_COLORS,
    plot_axial_comparison,
    plot_axial_dose,
    plot_axial_error,
    plot_axial_patients,
    plot_axial_tc_with_contours,
    plot_axial_uncertainty,
)


def _make_sample(
    shape: tuple[int, int, int] = (11, 9, 7),
    *,
    with_dose: bool = True,
    structures: dict[str, NDArray[np.bool_]] | None = None,
) -> PatientSample:
    """Paciente sintético no cuadrado, con TC, dosis y parótidas asimétricas."""
    rows = np.arange(shape[0], dtype=np.float32)[:, None, None]
    cols = np.arange(shape[1], dtype=np.float32)[None, :, None]
    zeros = np.zeros(shape, dtype=np.float32)
    ct = (1000.0 + rows + 2.0 * cols + zeros).astype(np.float32)
    mask = np.ones(shape, dtype=np.bool_)

    if structures is None:
        ptv = np.zeros(shape, dtype=np.bool_)
        ptv[3:6, 3:6, :] = True
        right = np.zeros(shape, dtype=np.bool_)
        right[4:5, 1:3, :] = True
        left = np.zeros(shape, dtype=np.bool_)
        left[4:5, 6:8, :] = True
        structures = {"PTV70": ptv, "RightParotid": right, "LeftParotid": left}

    dose_gy = None
    if with_dose:
        dose_gy = (10.0 + rows + 2.0 * cols + zeros).astype(np.float32)
        dose_gy[structures["PTV70"]] = 70.0

    return PatientSample(
        patient_id="pt_test",
        split="validation",
        ct=ct,
        structures=structures,
        possible_dose_mask=mask,
        voxel_size_mm=(2.0, 2.0, 2.0),
        dose_gy=dose_gy,
    )


def _make_eight_structure_sample(
    shape: tuple[int, int, int] = (11, 9, 7),
) -> PatientSample:
    """Paciente con ocho estructuras presentes en todos los cortes."""
    boxes = {
        "PTV70": (slice(2, 4), slice(2, 4)),
        "PTV63": (slice(5, 7), slice(2, 4)),
        "PTV56": (slice(2, 4), slice(5, 7)),
        "Brainstem": (slice(1, 2), slice(1, 3)),
        "SpinalCord": (slice(8, 9), slice(1, 3)),
        "RightParotid": (slice(4, 5), slice(1, 2)),
        "LeftParotid": (slice(4, 5), slice(7, 8)),
        "Mandible": (slice(9, 10), slice(3, 5)),
    }
    structures = {}
    for name, (rows, cols) in boxes.items():
        mask = np.zeros(shape, dtype=np.bool_)
        mask[rows, cols, :] = True
        structures[name] = mask
    return _make_sample(shape, with_dose=False, structures=structures)


def _make_prediction(
    sample: PatientSample,
    *,
    with_std: bool = True,
    patient_id: str | None = None,
    offset: float = -3.0,
) -> DosePrediction:
    """Predicción sintética del paciente, desplazada ``offset`` Gy respecto a la dosis real."""
    base = sample.dose_gy if sample.dose_gy is not None else np.zeros(sample.ct.shape, np.float32)
    mean_gy = (base + offset).astype(np.float32)
    if with_std:
        std_gy = np.full(sample.ct.shape, 2.5, dtype=np.float32)
        return DosePrediction(
            patient_id=patient_id or sample.patient_id,
            method="mc_dropout",
            n_samples=10,
            mean_gy=mean_gy,
            std_gy=std_gy,
        )
    return DosePrediction(
        patient_id=patient_id or sample.patient_id,
        method="single",
        n_samples=1,
        mean_gy=mean_gy,
    )


def _panel_axes(fig: plt.Figure) -> list[Axes]:
    """Ejes de panel (con título), sin contar los ejes de las barras de color."""
    return [ax for ax in fig.axes if ax.get_title()]


def _image_values(ax: Axes) -> NDArray[np.float64]:
    return np.asarray(ax.images[0].get_array(), dtype=np.float64)


def _colorbar_labels(fig: plt.Figure) -> list[str]:
    return [other.get_ylabel() for other in fig.axes if other.get_ylabel()]


def _contour_bounds(collection) -> tuple[float, float, float, float]:
    """Devuelve ``(x_min, x_max, y_min, y_max)`` de los vértices del contorno."""
    vertices = np.vstack([path.vertices for path in collection.get_paths()])
    return (
        float(vertices[:, 0].min()),
        float(vertices[:, 0].max()),
        float(vertices[:, 1].min()),
        float(vertices[:, 1].max()),
    )


def _relative_luminance(color: str) -> float:
    rgb = mcolors.to_rgb(color)
    linear = [
        channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
        for channel in rgb
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast_on_white(color: str) -> float:
    return (1.0 + 0.05) / (_relative_luminance(color) + 0.05)


@pytest.fixture(autouse=True)
def close_figures() -> None:
    """Cierra todas las figuras después de cada test para evitar fugas de memoria."""
    yield
    plt.close("all")


# ---------------------------------------------------------------------------
# plot_axial_tc_with_contours
# ---------------------------------------------------------------------------


def test_tc_orientation_keeps_radiological_convention() -> None:
    """Sin transponer: la parótida derecha (axis=1 menor) queda a la izquierda."""
    sample = _make_sample()
    ax = plot_axial_tc_with_contours(sample, slice_idx=3, axis=2)

    image = ax.images[0]
    assert image.origin == "upper"
    displayed = _image_values(ax)
    expected = sample.ct[:, :, 3]
    assert displayed.shape == expected.shape == (11, 9)
    np.testing.assert_allclose(displayed, expected)

    legend = ax.get_legend()
    assert legend is not None
    labels = [text.get_text() for text in legend.get_texts()]
    assert set(labels) == {"PTV70", "Parótida D", "Parótida I"}

    right = ax.collections[labels.index("Parótida D")]
    left = ax.collections[labels.index("Parótida I")]
    right_min, right_max, right_y_min, right_y_max = _contour_bounds(right)
    left_min, left_max, _, _ = _contour_bounds(left)
    assert right_max < left_min
    assert right_min >= 0.0 and left_max <= sample.ct.shape[1]
    # La fila 4 del eje 0 (parte superior de la imagen) queda en y pequeña.
    assert right_y_min == pytest.approx(3.5)
    assert right_y_max == pytest.approx(4.5)


def test_tc_legend_hides_structures_absent_in_slice() -> None:
    """Una estructura que no está en el corte no aparece en la leyenda."""
    shape = (11, 9, 7)
    ptv = np.zeros(shape, dtype=np.bool_)
    ptv[3:6, 3:6, 3:5] = True
    right = np.zeros(shape, dtype=np.bool_)
    right[4:5, 1:3, 3:5] = True
    left = np.zeros(shape, dtype=np.bool_)
    left[4:5, 6:8, 0:2] = True  # solo existe en los cortes 0 y 1
    structures = {"PTV70": ptv, "RightParotid": right, "LeftParotid": left}
    sample = _make_sample(shape, structures=structures)

    ax = plot_axial_tc_with_contours(sample, slice_idx=3, axis=2)

    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert set(labels) == {"PTV70", "Parótida D"}


def test_tc_legend_stays_inside_figure_with_many_structures() -> None:
    """Con ocho estructuras la leyenda no se recorta por abajo."""
    sample = _make_eight_structure_sample()
    ax = plot_axial_tc_with_contours(sample, slice_idx=3, axis=2)

    fig = ax.figure
    legend = ax.get_legend()
    assert legend is not None
    assert len(legend.get_texts()) == 8

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_bbox = legend.get_window_extent(renderer)
    assert legend_bbox.y0 >= 0.0
    assert legend_bbox.x0 >= 0.0
    assert legend_bbox.x1 <= fig.bbox.x1
    assert legend_bbox.y1 <= fig.bbox.y1


def test_tc_uses_gray_clip_percentiles_in_valid_region() -> None:
    """Los valores fuera de la región válida quedan en NaN y no fijan la escala."""
    shape = (11, 9, 7)
    ct = np.full(shape, 1000.0, dtype=np.float32)
    ct[3:6, 3:6, 3] = 2000.0
    ct[0, :, 3] = -5000.0  # fuera del cuerpo, no debe afectar al percentil
    mask = np.ones(shape, dtype=np.bool_)
    mask[0, :, :] = False
    ptv = np.zeros(shape, dtype=np.bool_)
    ptv[3:6, 3:6, :] = True
    sample = PatientSample(
        patient_id="pt_clip",
        split="validation",
        ct=ct,
        structures={"PTV70": ptv},
        possible_dose_mask=mask,
        voxel_size_mm=(2.0, 2.0, 2.0),
    )

    ax = plot_axial_tc_with_contours(sample, slice_idx=3, axis=2)

    vmin, vmax = ax.images[0].get_clim()
    assert 900.0 <= vmin <= 1100.0
    assert 1900.0 <= vmax <= 2100.0
    assert np.isnan(_image_values(ax)[0, :]).all()


@pytest.mark.parametrize(
    ("axis", "slice_idx", "match"),
    [
        (5, 0, "axis debe ser 0, 1 o 2"),
        (1.0, 0, "axis debe ser 0, 1 o 2"),
        (2, 100, "fuera de rango"),
        (2, 1.5, "slice_idx debe ser un entero"),
        (True, 0, "axis debe ser 0, 1 o 2"),
    ],
)
def test_tc_rejects_invalid_axis_or_slice_without_creating_figure(
    axis: int, slice_idx: int, match: str
) -> None:
    """Un eje o corte inválido lanza ValueError antes de abrir ninguna figura."""
    sample = _make_sample()
    with pytest.raises(ValueError, match=match):
        plot_axial_tc_with_contours(sample, slice_idx=slice_idx, axis=axis)
    assert plt.get_fignums() == []


def test_structure_palette_is_distinct_and_has_contrast() -> None:
    """Los colores son únicos y legibles sobre blanco."""
    colors = list(STRUCTURE_COLORS.values())
    assert len(colors) == len(set(colors))
    for name, color in STRUCTURE_COLORS.items():
        assert _contrast_on_white(color) >= 4.4, f"{name} ({color})"


def test_importing_package_does_not_load_matplotlib() -> None:
    """CA-5: importar ``radoptima`` no debe cargar Matplotlib."""
    result = subprocess.run(
        [sys.executable, "-c", "import sys, radoptima; print('matplotlib' in sys.modules)"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "False"


# ---------------------------------------------------------------------------
# plot_axial_dose
# ---------------------------------------------------------------------------


def test_dose_data_cmap_colorbar_and_background() -> None:
    """Dosis con inferno, máximo > 70 Gy, fondo distinguible y barra en Gy."""
    sample = _make_sample()
    ax = plot_axial_dose(sample.dose_gy, sample.possible_dose_mask, slice_idx=3, axis=2)

    image = ax.images[0]
    assert image.cmap.name == DOSE_CMAP == "inferno"
    assert image.get_clim() == (0.0, DOSE_VMAX_GY)
    assert DOSE_VMAX_GY > 70.0
    assert image.origin == "upper"

    displayed = _image_values(ax)
    expected = sample.dose_gy[:, :, 3]
    assert displayed.shape == expected.shape == (11, 9)
    np.testing.assert_allclose(displayed, expected)
    assert ax.get_title() == "Dosis"

    bad = mcolors.to_rgb(image.cmap.get_bad())
    high = mcolors.to_rgb(image.cmap(1.0))
    assert bad != high
    assert bad == mcolors.to_rgb("#7f7f7f")
    assert "Dosis (Gy)" in _colorbar_labels(ax.figure)


def test_dose_masks_outside_region_and_custom_title_and_range() -> None:
    """Fuera de la máscara es NaN; acepta título y rango personalizados."""
    sample = _make_sample()
    mask = np.zeros_like(sample.possible_dose_mask)
    mask[2:7, 2:7, :] = True
    ax = plot_axial_dose(
        sample.dose_gy,
        mask,
        slice_idx=3,
        axis=2,
        vmin=0.0,
        vmax=35.0,
        title="Dosis real",
    )

    displayed = _image_values(ax)
    slice_mask = mask[:, :, 3]
    assert np.isnan(displayed[~slice_mask]).all()
    np.testing.assert_allclose(displayed[slice_mask], sample.dose_gy[:, :, 3][slice_mask])
    assert ax.get_title() == "Dosis real"
    assert ax.images[0].get_clim() == (0.0, 35.0)


@pytest.mark.parametrize(
    ("dose_shape", "mask_shape"),
    [
        ((11, 9, 7), (11, 9, 8)),
        ((11, 9, 7), (10, 9, 7)),
    ],
)
def test_dose_rejects_incompatible_shapes_without_creating_figure(
    dose_shape: tuple[int, int, int], mask_shape: tuple[int, int, int]
) -> None:
    """Dosis y máscara de distinta forma lanzan ValueError y no dejan figuras abiertas."""
    with pytest.raises(ValueError, match="misma forma"):
        plot_axial_dose(
            np.zeros(dose_shape, dtype=np.float32),
            np.ones(mask_shape, dtype=np.bool_),
            slice_idx=3,
            axis=2,
        )
    assert plt.get_fignums() == []


def test_dose_rejects_non_3d_volume() -> None:
    """Un volumen 2D se rechaza con un mensaje claro."""
    with pytest.raises(ValueError, match="3D"):
        plot_axial_dose(
            np.zeros((9, 7), dtype=np.float32),
            np.ones((9, 7), dtype=np.bool_),
            slice_idx=0,
        )
    assert plt.get_fignums() == []


# ---------------------------------------------------------------------------
# plot_axial_error
# ---------------------------------------------------------------------------


def test_error_draws_absolute_difference_not_sum() -> None:
    """El panel de error muestra |real − predicha| y no real + predicha."""
    shape = (6, 4, 3)
    real = np.zeros(shape, dtype=np.float32)
    pred = np.ones(shape, dtype=np.float32)
    real[1, 1, 1] = 40.0
    pred[1, 1, 1] = 10.0
    real[2, 2, 1] = 10.0
    pred[2, 2, 1] = 30.0
    pred[3, 3, 1] = 0.0
    mask = np.ones(shape, dtype=np.bool_)
    mask[0, 0, 1] = False

    ax = plot_axial_error(real, pred, mask, slice_idx=1, axis=2)

    displayed = _image_values(ax)
    assert displayed.shape == (6, 4)
    assert displayed[1, 1] == pytest.approx(30.0)
    assert displayed[2, 2] == pytest.approx(20.0)
    assert displayed[3, 3] == pytest.approx(0.0)
    assert displayed[4, 1] == pytest.approx(1.0)
    assert np.isnan(displayed[0, 0])
    assert ax.images[0].origin == "upper"
    assert ax.get_title() == "Error |real − predicha|"
    assert "Error absoluto (Gy)" in _colorbar_labels(ax.figure)


def test_error_custom_vmax() -> None:
    """Respeta el máximo de error indicado."""
    shape = (6, 4, 3)
    real = np.full(shape, 20.0, dtype=np.float32)
    pred = np.full(shape, 15.0, dtype=np.float32)
    mask = np.ones(shape, dtype=np.bool_)
    ax = plot_axial_error(real, pred, mask, slice_idx=1, vmax=7.5)
    assert ax.images[0].get_clim() == (0.0, 7.5)


def test_error_rejects_incompatible_shapes() -> None:
    """Dosis real, predicha y máscara deben compartir forma."""
    with pytest.raises(ValueError, match="misma forma"):
        plot_axial_error(
            np.zeros((6, 4, 3), dtype=np.float32),
            np.zeros((6, 4, 2), dtype=np.float32),
            np.ones((6, 4, 3), dtype=np.bool_),
            slice_idx=1,
        )
    assert plt.get_fignums() == []


# ---------------------------------------------------------------------------
# plot_axial_uncertainty
# ---------------------------------------------------------------------------


def test_uncertainty_data_vmax_and_colorbar() -> None:
    """Dibuja σ, respeta vmax y añade barra en Gy."""
    sample = _make_sample()
    std = np.arange(np.prod(sample.ct.shape), dtype=np.float32).reshape(sample.ct.shape)
    mask = sample.possible_dose_mask

    ax = plot_axial_uncertainty(std, mask, slice_idx=3, axis=2, vmax=12.0)
    displayed = _image_values(ax)
    expected = std[:, :, 3]
    assert displayed.shape == expected.shape == (11, 9)
    np.testing.assert_allclose(displayed, expected)
    assert ax.images[0].get_clim() == (0.0, 12.0)
    assert "Incertidumbre σ (Gy)" in _colorbar_labels(ax.figure)
    assert ax.get_title() == "Incertidumbre σ"


def test_uncertainty_auto_vmax_is_percentile_99_of_valid_voxels() -> None:
    """Sin vmax usa el percentil 99 de los vóxeles válidos del corte."""
    shape = (4, 3, 2)
    std = np.zeros(shape, dtype=np.float32)
    slice_values = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 100]], dtype=np.float32)
    std[:, :, 0] = slice_values
    mask = np.ones(shape, dtype=np.bool_)
    mask[3, 2, 0] = False  # el 100 queda fuera y no debe dominar la escala

    ax = plot_axial_uncertainty(std, mask, slice_idx=0, axis=2)

    expected = float(np.percentile(slice_values[mask[:, :, 0]], 99))
    assert expected < 20.0
    vmin, vmax = ax.images[0].get_clim()
    assert vmin == pytest.approx(0.0)
    assert vmax == pytest.approx(expected)


def test_uncertainty_zero_fallback() -> None:
    """Si σ es todo cero, el rango no queda vacío."""
    shape = (5, 5, 3)
    std = np.zeros(shape, dtype=np.float32)
    mask = np.ones(shape, dtype=np.bool_)
    ax = plot_axial_uncertainty(std, mask, slice_idx=1, axis=2)
    assert ax.images[0].get_clim() == (0.0, 1.0)


def test_uncertainty_rejects_incompatible_shapes() -> None:
    """σ y máscara de distinta forma lanzan ValueError."""
    with pytest.raises(ValueError, match="misma forma"):
        plot_axial_uncertainty(
            np.zeros((5, 5, 3), dtype=np.float32),
            np.ones((5, 5, 4), dtype=np.bool_),
            slice_idx=1,
        )
    assert plt.get_fignums() == []


# ---------------------------------------------------------------------------
# plot_axial_comparison
# ---------------------------------------------------------------------------


def test_comparison_full_panels_titles_data_and_colorbars() -> None:
    """Figura completa: 5 paneles con títulos distintos y datos correctos."""
    sample = _make_sample()
    prediction = _make_prediction(sample, offset=-3.0)
    fig = plot_axial_comparison(sample, prediction, slice_idx=3, axis=2)

    panels = _panel_axes(fig)
    assert [ax.get_title() for ax in panels] == [
        "TC + contornos",
        "Dosis real",
        "Dosis predicha",
        "Error |real − predicha|",
        "Incertidumbre σ",
    ]
    assert panels[1].get_title() != panels[2].get_title()

    # Dosis real y predicha tienen datos distintos y no transpuestos.
    np.testing.assert_allclose(_image_values(panels[1]), sample.dose_gy[:, :, 3])
    np.testing.assert_allclose(_image_values(panels[2]), (sample.dose_gy - 3.0)[:, :, 3], rtol=1e-6)
    for panel in panels[1:]:
        assert _image_values(panel).shape == (11, 9)

    # El panel de error es |real − predicha| = 3 Gy en todo el corte.
    np.testing.assert_allclose(_image_values(panels[3]), np.full((11, 9), 3.0), atol=1e-5)
    # El panel de incertidumbre es σ = 2.5 Gy.
    np.testing.assert_allclose(_image_values(panels[4]), np.full((11, 9), 2.5), atol=1e-6)

    labels = _colorbar_labels(fig)
    assert labels.count("Dosis (Gy)") == 2
    assert "Error absoluto (Gy)" in labels
    assert "Incertidumbre σ (Gy)" in labels
    assert "pt_test" in fig.get_suptitle()
    assert "corte 3 (eje 2)" in fig.get_suptitle()


def test_comparison_only_tc() -> None:
    """Sin predicción ni dosis real: solo TC + contornos (1 panel)."""
    sample = _make_sample(with_dose=False)
    fig = plot_axial_comparison(sample, None, slice_idx=3, axis=2)

    panels = _panel_axes(fig)
    assert len(panels) == 1
    assert panels[0].get_title() == "TC + contornos"
    assert _colorbar_labels(fig) == []


def test_comparison_without_real_dose_with_std() -> None:
    """Sin dosis real y con σ: TC + dosis predicha + incertidumbre = 3 paneles."""
    sample = _make_sample(with_dose=False)
    prediction = _make_prediction(sample, with_std=True)
    fig = plot_axial_comparison(sample, prediction, slice_idx=3, axis=2)

    titles = [ax.get_title() for ax in _panel_axes(fig)]
    assert titles == ["TC + contornos", "Dosis predicha", "Incertidumbre σ"]


def test_comparison_without_real_dose_without_std() -> None:
    """Sin dosis real y sin σ: TC + dosis predicha = 2 paneles."""
    sample = _make_sample(with_dose=False)
    prediction = _make_prediction(sample, with_std=False)
    fig = plot_axial_comparison(sample, prediction, slice_idx=3, axis=2)

    titles = [ax.get_title() for ax in _panel_axes(fig)]
    assert titles == ["TC + contornos", "Dosis predicha"]


def test_comparison_with_real_dose_without_std() -> None:
    """Con dosis real y sin σ: TC + dosis + error = 4 paneles, sin panel vacío."""
    sample = _make_sample()
    prediction = _make_prediction(sample, with_std=False)
    fig = plot_axial_comparison(sample, prediction, slice_idx=3, axis=2)

    titles = [ax.get_title() for ax in _panel_axes(fig)]
    assert titles == [
        "TC + contornos",
        "Dosis real",
        "Dosis predicha",
        "Error |real − predicha|",
    ]


def test_comparison_rejects_prediction_from_another_patient() -> None:
    """Con patient_id distintos debe lanzar ValueError sin dejar figuras abiertas."""
    sample = _make_sample()
    prediction = _make_prediction(sample, patient_id="otro_paciente")
    with pytest.raises(ValueError, match="no de «pt_test»"):
        plot_axial_comparison(sample, prediction, slice_idx=3, axis=2)
    assert plt.get_fignums() == []


@pytest.mark.parametrize("wrong_shape", [(11, 9, 8), (10, 9, 7)])
def test_comparison_rejects_incompatible_prediction_shape(
    wrong_shape: tuple[int, int, int],
) -> None:
    """Una predicción con forma distinta a la del paciente se rechaza."""
    sample = _make_sample()
    prediction = DosePrediction(
        patient_id=sample.patient_id,
        method="mc_dropout",
        n_samples=2,
        mean_gy=np.zeros(wrong_shape, dtype=np.float32),
        std_gy=np.ones(wrong_shape, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="misma forma"):
        plot_axial_comparison(sample, prediction, slice_idx=3, axis=2)
    assert plt.get_fignums() == []


def test_comparison_validates_axis_and_slice_before_creating_figure() -> None:
    """Eje o corte inválido lanzan ValueError sin abrir la figura."""
    sample = _make_sample(with_dose=False, structures={})
    with pytest.raises(ValueError, match="axis debe ser 0, 1 o 2"):
        plot_axial_comparison(sample, None, slice_idx=None, axis=5)
    assert plt.get_fignums() == []
    with pytest.raises(ValueError, match="fuera de rango"):
        plot_axial_comparison(sample, None, slice_idx=7, axis=2)
    assert plt.get_fignums() == []
    with pytest.raises(ValueError, match="slice_idx debe ser un entero"):
        plot_axial_comparison(sample, None, slice_idx=1.5, axis=2)
    assert plt.get_fignums() == []


def test_comparison_default_slice_is_largest_highest_dose_ptv_area() -> None:
    """Sin slice_idx elige el corte con más área del PTV de mayor dosis presente."""
    shape = (11, 9, 7)
    ptv70 = np.zeros(shape, dtype=np.bool_)
    ptv70[3:6, 3:6, 4] = True  # 9 vóxeles en el corte 4
    ptv63 = np.zeros(shape, dtype=np.bool_)
    ptv63[1:8, 1:8, 1] = True  # 49 vóxeles en el corte 1, pero es PTV63
    sample = _make_sample(shape, with_dose=False, structures={"PTV70": ptv70, "PTV63": ptv63})
    fig = plot_axial_comparison(sample, None, slice_idx=None, axis=2)

    assert "corte 4 (eje 2)" in fig.get_suptitle()


def test_comparison_default_slice_falls_back_to_center_without_ptv() -> None:
    """Sin PTV en el paciente, el corte por defecto es el central."""
    shape = (11, 9, 7)
    right = np.zeros(shape, dtype=np.bool_)
    right[4:5, 1:3, :] = True
    sample = _make_sample(shape, with_dose=False, structures={"RightParotid": right})
    fig = plot_axial_comparison(sample, None, slice_idx=None, axis=2)

    assert "corte 3 (eje 2)" in fig.get_suptitle()


def test_comparison_all_axes_extract_correct_slice() -> None:
    """Cada eje extrae el corte correcto, sin transponer, y usa el título del eje."""
    sample = _make_sample()
    prediction = _make_prediction(sample)
    for axis in (0, 1, 2):
        fig = plot_axial_comparison(sample, prediction, slice_idx=2, axis=axis)
        panels = _panel_axes(fig)
        assert len(panels) == 5
        displayed = _image_values(panels[1])
        expected = np.take(sample.dose_gy, 2, axis=axis)
        assert displayed.shape == expected.shape
        np.testing.assert_allclose(displayed, expected)
        assert f"corte 2 (eje {axis})" in fig.get_suptitle()
        plt.close(fig)


# ---------------------------------------------------------------------------
# Encuadre, tamaño real y contornos
# ---------------------------------------------------------------------------


def _box(
    rows: slice, cols: slice, slices: slice = slice(None), shape: tuple[int, int, int] = (20, 24, 7)
) -> NDArray[np.bool_]:
    """Máscara rectangular."""
    mask = np.zeros(shape, dtype=np.bool_)
    mask[rows, cols, slices] = True
    return mask


def _window(ax: Axes) -> tuple[float, float, float, float]:
    """Límites visibles: izquierda, derecha, arriba y abajo, en vóxeles."""
    return (*ax.get_xlim(), *reversed(ax.get_ylim()))


def test_every_panel_is_framed_on_the_valid_region() -> None:
    """El paciente llena el panel: se ven la región válida y dos vóxeles de margen."""
    region = _box(slice(5, 12), slice(8, 18))
    sample = replace(_make_sample((20, 24, 7)), possible_dose_mask=region)
    fig = plot_axial_comparison(sample, _make_prediction(sample), slice_idx=3)

    for ax in _panel_axes(fig):
        assert _window(ax) == (5.5, 19.5, 2.5, 13.5)


def test_a_slice_without_valid_region_is_shown_whole() -> None:
    region = _box(slice(5, 12), slice(8, 18), slice(0, 2))
    sample = replace(_make_sample((20, 24, 7)), possible_dose_mask=region)
    ax = plot_axial_tc_with_contours(sample, slice_idx=5)

    assert _window(ax) == (-2.5, 25.5, -2.5, 21.5)


@pytest.mark.parametrize(("axis", "expected"), [(0, 3.0 / 2.0), (1, 4.0 / 2.0), (2, 4.0 / 3.0)])
def test_voxels_keep_their_real_proportions(axis: int, expected: float) -> None:
    """Los vóxeles no son cúbicos: sin esto, los otros planos salen deformados."""
    sample = replace(_make_sample(), voxel_size_mm=(4.0, 3.0, 2.0))
    fig = plot_axial_comparison(sample, _make_prediction(sample), slice_idx=3, axis=axis)

    assert [ax.get_aspect() for ax in _panel_axes(fig)] == [pytest.approx(expected)] * 5


def test_tc_marks_the_sides_and_five_centimetres() -> None:
    """D a la izquierda de la imagen e I a la derecha; la barra mide 50 mm."""
    sample = replace(_make_sample((20, 24, 7)), voxel_size_mm=(5.0, 4.0, 3.0))
    ax = plot_axial_tc_with_contours(sample, slice_idx=3)

    ax.figure.draw_without_rendering()
    marks = {text.get_text(): text.get_window_extent() for text in ax.texts}
    assert marks["D"].x1 < marks["I"].x0
    (bar,) = [artist for artist in ax.artists if isinstance(artist, AnchoredSizeBar)]
    assert bar.txt_label.get_text() == "5 cm"
    drawn = bar.size_bar.get_window_extent().width
    assert drawn == pytest.approx(ax.get_window_extent().width * 50.0 / (28 * 4.0), rel=0.02)


def test_only_the_axial_plane_marks_the_sides() -> None:
    """En los otros planos la imagen no va de derecha a izquierda del paciente."""
    ax = plot_axial_tc_with_contours(_make_sample(), slice_idx=3, axis=0)

    assert not {"D", "I"} & {text.get_text() for text in ax.texts}


def test_the_contour_follows_the_border_of_the_voxels() -> None:
    """Un vóxel suelto se rodea entero, y no con un rombo más pequeño que él."""
    structures = {"PTV56": _box(slice(6, 7), slice(9, 10))}
    sample = _make_sample((20, 24, 7), with_dose=False, structures=structures)
    ax = plot_axial_tc_with_contours(sample, slice_idx=3)

    (path,) = ax.collections[0].get_paths()
    assert _contour_bounds(ax.collections[0]) == pytest.approx((8.5, 9.5, 5.5, 6.5))
    x, y = path.vertices[:, 0], path.vertices[:, 1]
    area = abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2
    assert area > 0.95


def test_a_structure_at_the_border_of_the_volume_has_a_closed_contour() -> None:
    sample = _make_sample((20, 24, 7), structures={"PTV70": _box(slice(0, 4), slice(0, 5))})
    ax = plot_axial_tc_with_contours(sample, slice_idx=3)

    assert _contour_bounds(ax.collections[0]) == pytest.approx((-0.5, 4.5, -0.5, 3.5))


def test_the_ptv_of_lower_dose_are_drawn_on_top() -> None:
    """PTV63 y PTV56 pueden ser un anillo de un vóxel alrededor del PTV70, que los taparía."""
    structures = {
        "PTV56": _box(slice(1, 2), slice(1, 2)),
        "SpinalCord": _box(slice(3, 4), slice(1, 2)),
        "PTV70": _box(slice(5, 6), slice(1, 2)),
        "PTV63": _box(slice(7, 8), slice(1, 2)),
        "Mandible": _box(slice(9, 10), slice(1, 2)),
    }
    ax = plot_axial_tc_with_contours(_make_sample((20, 24, 7), structures=structures), slice_idx=3)

    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == ["Médula", "Mandíbula", "PTV70", "PTV63", "PTV56"]


def test_the_maps_mark_all_the_ptv_with_one_contour() -> None:
    """Entre dos PTV que se tocan no se dibuja una frontera."""
    structures = {
        "PTV70": _box(slice(6, 8), slice(6, 8)),
        "PTV63": _box(slice(6, 8), slice(8, 10)),
        "SpinalCord": _box(slice(12, 14), slice(6, 8)),
    }
    sample = _make_sample((20, 24, 7), structures=structures)
    fig = plot_axial_comparison(sample, _make_prediction(sample), slice_idx=3)

    for ax in _panel_axes(fig)[1:]:
        (contour,) = ax.collections
        assert len(contour.get_paths()) == 1
        assert _contour_bounds(contour) == pytest.approx((5.5, 9.5, 5.5, 7.5))


# ---------------------------------------------------------------------------
# Escalas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "limits", "extend"),
    [
        (9.0, {}, "neither"),
        (11.0, {}, "max"),
        (9.0, {"vmin": 10.0}, "min"),
    ],
)
def test_the_bar_says_when_a_value_is_out_of_scale(
    value: float, limits: dict[str, float], extend: str
) -> None:
    """Un valor fuera de la escala sale del color del extremo: la barra lo avisa con una flecha."""
    volume = np.full((6, 4, 3), value, dtype=np.float32)
    ax = plot_axial_dose(volume, np.ones_like(volume, bool), 1, **({"vmax": 10.0} | limits))

    assert ax.images[0].colorbar.extend == extend


def test_the_bar_ignores_what_is_outside_the_valid_region() -> None:
    volume = np.full((6, 4, 3), 5.0, dtype=np.float32)
    volume[0, 0, 1] = 99.0
    mask = np.ones(volume.shape, dtype=np.bool_)
    mask[0, 0, 1] = False

    assert plot_axial_dose(volume, mask, 1, vmax=10.0).images[0].colorbar.extend == "neither"


# ---------------------------------------------------------------------------
# plot_axial_patients
# ---------------------------------------------------------------------------


def _bars(fig: plt.Figure) -> list[Axes]:
    images = [image for ax in fig.axes for image in ax.images]
    return [image.colorbar.ax for image in images if image.colorbar is not None]


def _patient_rows(fig: plt.Figure) -> list[list[Axes]]:
    """Paneles de la figura, por filas y sin las barras de color."""
    bars = _bars(fig)
    grid = [ax for ax in fig.axes if ax not in bars]
    tops = sorted({round(ax.get_subplotspec().rowspan.start) for ax in grid})
    return [[ax for ax in grid if ax.get_subplotspec().rowspan.start == top] for top in tops]


def _other_patient(**changes: object) -> PatientSample:
    return replace(_make_sample((20, 24, 7)), patient_id="pt_otro", **changes)


def test_patients_draws_one_row_per_patient_with_their_data() -> None:
    """Cada fila es de un paciente y cada columna, del dato que dice su título.

    Con valores al azar: si todos los cortes fueran iguales, no se notaría uno equivocado.
    """
    volumes = np.random.default_rng(0).uniform(1, 70, (6, 20, 24, 7)).astype(np.float32)
    first = replace(_make_sample((20, 24, 7)), dose_gy=volumes[0])
    second = _other_patient(dose_gy=volumes[1])
    predictions = [
        replace(_make_prediction(first), mean_gy=volumes[2], std_gy=volumes[3]),
        replace(_make_prediction(second), mean_gy=volumes[4], std_gy=volumes[5]),
    ]
    fig = plot_axial_patients([(first, predictions[0]), (second, predictions[1])], [2, 4])

    rows = _patient_rows(fig)
    assert [ax.get_title() for ax in rows[0]] == [
        "TC + contornos",
        "Dosis real",
        "Dosis predicha",
        "Error |real − predicha|",
        "Incertidumbre σ",
    ]
    assert [row[0].get_ylabel() for row in rows] == ["pt_test\ncorte 2", "pt_otro\ncorte 4"]
    for row, sample, prediction, index in zip(
        rows, (first, second), predictions, (2, 4), strict=True
    ):
        expected = (
            sample.ct,
            sample.dose_gy,
            prediction.mean_gy,
            np.abs(sample.dose_gy - prediction.mean_gy),
            prediction.std_gy,
        )
        for ax, volume in zip(row, expected, strict=True):
            np.testing.assert_allclose(_image_values(ax), volume[:, :, index], rtol=1e-5)


@pytest.mark.parametrize("rows", [1, 3])
def test_patients_aligns_the_panels_of_each_row(rows: int) -> None:
    """Las barras de color no empujan a unas columnas más que a otras."""
    sample = _make_sample((20, 24, 7))
    fig = plot_axial_patients([(sample, _make_prediction(sample))] * rows, [3] * rows)
    fig.draw_without_rendering()

    for row in _patient_rows(fig):
        bottoms = [ax.get_window_extent().y0 for ax in row]
        assert bottoms == pytest.approx([bottoms[0]] * 5, abs=0.1)


def test_patients_share_the_scale_and_the_millimetres_of_each_column() -> None:
    """Con el mismo color y el mismo tamaño para lo mismo, las filas se pueden comparar."""
    first = replace(_make_sample((20, 24, 7)), voxel_size_mm=(2.0, 2.0, 2.0))
    second = _other_patient(voxel_size_mm=(5.0, 4.0, 2.0))
    low, high = _make_prediction(first), _make_prediction(second)
    high = replace(high, std_gy=2 * high.std_gy)
    fig = plot_axial_patients([(first, low), (second, high)], [3, 3])

    rows = _patient_rows(fig)
    for one, other in zip(rows[0][1:], rows[1][1:], strict=True):
        assert one.images[0].get_clim() == other.images[0].get_clim()
    assert rows[0][4].images[0].get_clim() == pytest.approx((0.0, 5.0))
    for row, (height, width) in zip(rows, ((2.0, 2.0), (5.0, 4.0)), strict=True):
        left, right, top, bottom = _window(row[0])
        assert (right - left) * width == pytest.approx((24 + 4) * 4.0)
        assert (bottom - top) * height == pytest.approx((20 + 4) * 5.0)
    assert len(_bars(fig)) == 4


def test_patients_uses_the_default_slice_of_each_one() -> None:
    first = _make_sample((20, 24, 7), structures={"PTV70": _box(slice(4, 9), slice(4, 9), 5)})
    second = _other_patient(structures={"PTV63": _box(slice(4, 9), slice(4, 9), 1)})
    fig = plot_axial_patients([(first, None), (second, None)])

    assert [row[0].get_ylabel() for row in _patient_rows(fig)] == [
        "pt_test\ncorte 5",
        "pt_otro\ncorte 1",
    ]


def test_patients_says_what_is_missing_and_omits_empty_columns() -> None:
    """Una columna sin datos no aparece; si solo le faltan a uno, su panel lo dice."""
    first, second = _make_sample((20, 24, 7)), _other_patient(dose_gy=None)
    fig = plot_axial_patients(
        [(first, _make_prediction(first, with_std=False)), (second, _make_prediction(second))],
        [3, 3],
    )

    rows = _patient_rows(fig)
    shown = [[len(ax.images) for ax in row] for row in rows]
    assert shown == [[1, 1, 1, 1, 0], [1, 0, 1, 0, 1]]
    empty = [ax for row in rows for ax in row if not ax.images]
    assert all(ax.texts[0].get_text() == "no disponible" for ax in empty)

    without_std = plot_axial_patients([(first, _make_prediction(first, with_std=False))], [3])
    assert len(_patient_rows(without_std)[0]) == 4
    assert len(_patient_rows(plot_axial_patients([(second, None)], [3]))[0]) == 1


@pytest.mark.parametrize("depth_mm", [0.5, 6.0])
def test_patients_texts_fit_in_the_figure(depth_mm: float) -> None:
    """También con cortes anchos y bajos, como los de los hombros."""
    sample = replace(_make_eight_structure_sample(), voxel_size_mm=(depth_mm, 6.0, 3.0))
    fig = plot_axial_patients([(sample, _make_prediction(sample))] * 3, [3, 3, 3])
    fig.draw_without_rendering()

    (legend,) = fig.legends
    assert len(legend.get_texts()) == 8
    panels = [row[0] for row in _patient_rows(fig)]
    names = [ax.yaxis.label.get_window_extent() for ax in panels]
    titles = [ax.title.get_window_extent() for ax in _patient_rows(fig)[0]]
    for box in (legend.get_window_extent(), *names, *titles):
        assert fig.bbox.x0 <= box.x0 and box.x1 <= fig.bbox.x1
        assert fig.bbox.y0 <= box.y0 and box.y1 <= fig.bbox.y1
    for upper, lower in pairwise(names):
        assert lower.y1 < upper.y0
    assert all(name.x1 <= ax.get_window_extent().x0 for name, ax in zip(names, panels, strict=True))
    assert legend.get_window_extent().y1 <= panels[-1].get_window_extent().y0


def test_patients_can_name_each_row() -> None:
    first, second = _make_sample((20, 24, 7)), _other_patient()
    fig = plot_axial_patients([(first, None), (second, None)], [2, 4], ["típico", "difícil"])

    assert [row[0].get_ylabel() for row in _patient_rows(fig)] == [
        "típico\npt_test\ncorte 2",
        "difícil\npt_otro\ncorte 4",
    ]


def test_patients_rejects_wrong_input_without_creating_figure() -> None:
    first, second = _make_sample((20, 24, 7)), _other_patient()
    with pytest.raises(ValueError, match="ningún paciente"):
        plot_axial_patients([])
    with pytest.raises(ValueError, match="1 cortes para 2 pacientes"):
        plot_axial_patients([(first, None), (second, None)], [3])
    with pytest.raises(ValueError, match="1 nombres para 2 pacientes"):
        plot_axial_patients([(first, None), (second, None)], names=["típico"])
    with pytest.raises(ValueError, match="no de «pt_otro»"):
        plot_axial_patients([(first, None), (second, _make_prediction(first))])
    with pytest.raises(ValueError, match="fuera de rango"):
        plot_axial_patients([(first, None)], [7])
    small = _make_sample()
    with pytest.raises(ValueError, match="misma forma"):
        plot_axial_patients([(first, _make_prediction(small))])
    assert plt.get_fignums() == []
