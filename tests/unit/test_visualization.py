"""Tests unitarios para las figuras de cortes axiales (T-012).

Comprueban los datos que se dibujan en cada panel, la orientación radiológica,
las barras de color con unidades, la leyenda de estructuras, la validación del
paciente y la elección del corte por defecto.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from numpy.typing import NDArray

from radoptima.contracts.types import DosePrediction, PatientSample
from radoptima.reporting.visualization import (
    DOSE_CMAP,
    DOSE_VMAX_GY,
    plot_axial_comparison,
    plot_axial_dose,
    plot_axial_error,
    plot_axial_tc_with_contours,
    plot_axial_uncertainty,
)


def _make_sample(
    shape: tuple[int, int, int] = (9, 9, 7),
    *,
    with_dose: bool = True,
    structures: dict[str, NDArray[np.bool_]] | None = None,
) -> PatientSample:
    """Paciente sintético con la parótida derecha en axis=1 menor que la izquierda."""
    ct = np.full(shape, 1000.0, dtype=np.float32)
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
        dose_gy = np.full(shape, 20.0, dtype=np.float32)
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


def _contour_x_range(collection) -> tuple[float, float]:
    vertices = np.vstack([path.vertices for path in collection.get_paths()])
    return float(vertices[:, 0].min()), float(vertices[:, 0].max())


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
    assert displayed.shape == sample.ct[:, :, 3].shape
    np.testing.assert_allclose(displayed, sample.ct[:, :, 3])

    legend = ax.get_legend()
    assert legend is not None
    labels = [text.get_text() for text in legend.get_texts()]
    assert set(labels) == {"PTV70", "RightParotid", "LeftParotid"}

    right = ax.collections[labels.index("RightParotid")]
    left = ax.collections[labels.index("LeftParotid")]
    right_min, right_max = _contour_x_range(right)
    left_min, left_max = _contour_x_range(left)
    assert right_max < left_min
    assert right_min >= 0.0 and left_max <= sample.ct.shape[1]


def test_tc_legend_hides_structures_absent_in_slice() -> None:
    """Una estructura que no está en el corte no aparece en la leyenda."""
    shape = (9, 9, 7)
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
    assert set(labels) == {"PTV70", "RightParotid"}


def test_tc_uses_gray_clip_percentiles_in_valid_region() -> None:
    """Los valores fuera de la región válida quedan en NaN y no fijan la escala."""
    shape = (9, 9, 7)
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


def test_plot_axial_tc_slice_out_of_range() -> None:
    """Debe lanzar ValueError si slice_idx está fuera de rango."""
    sample = _make_sample()
    with pytest.raises(ValueError, match="fuera de rango"):
        plot_axial_tc_with_contours(sample, slice_idx=100, axis=2)


def test_plot_axial_tc_invalid_axis() -> None:
    """Debe lanzar ValueError si axis no es 0, 1 o 2."""
    sample = _make_sample()
    with pytest.raises(ValueError, match="axis debe ser 0, 1 o 2"):
        plot_axial_tc_with_contours(sample, slice_idx=0, axis=5)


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

    displayed = _image_values(ax)
    expected = sample.dose_gy[:, :, 3]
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


# ---------------------------------------------------------------------------
# plot_axial_error
# ---------------------------------------------------------------------------


def test_error_draws_absolute_difference_not_sum() -> None:
    """El panel de error muestra |real − predicha| y no real + predicha."""
    shape = (5, 5, 3)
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
    assert displayed[1, 1] == pytest.approx(30.0)
    assert displayed[2, 2] == pytest.approx(20.0)
    assert displayed[3, 3] == pytest.approx(0.0)
    assert np.isnan(displayed[0, 0])
    assert ax.get_title() == "Error |real − predicha|"
    assert "Error absoluto (Gy)" in _colorbar_labels(ax.figure)


def test_error_custom_vmax() -> None:
    """Respeta el máximo de error indicado."""
    shape = (5, 5, 3)
    real = np.full(shape, 20.0, dtype=np.float32)
    pred = np.full(shape, 15.0, dtype=np.float32)
    mask = np.ones(shape, dtype=np.bool_)
    ax = plot_axial_error(real, pred, mask, slice_idx=1, vmax=7.5)
    assert ax.images[0].get_clim() == (0.0, 7.5)


# ---------------------------------------------------------------------------
# plot_axial_uncertainty
# ---------------------------------------------------------------------------


def test_uncertainty_data_vmax_and_colorbar() -> None:
    """Dibuja σ, calcula el máximo automático y añade barra en Gy."""
    sample = _make_sample()
    std = np.arange(np.prod(sample.ct.shape), dtype=np.float32).reshape(sample.ct.shape)
    mask = sample.possible_dose_mask

    ax = plot_axial_uncertainty(std, mask, slice_idx=3, axis=2, vmax=12.0)
    displayed = _image_values(ax)
    np.testing.assert_allclose(displayed, std[:, :, 3])
    assert ax.images[0].get_clim() == (0.0, 12.0)
    assert "Incertidumbre σ (Gy)" in _colorbar_labels(ax.figure)
    assert ax.get_title() == "Incertidumbre σ"


def test_uncertainty_auto_vmax_and_zero_fallback() -> None:
    """Sin vmax usa el percentil 99; si todo es cero, no deja el rango vacío."""
    shape = (5, 5, 3)
    std = np.zeros(shape, dtype=np.float32)
    mask = np.ones(shape, dtype=np.bool_)
    ax = plot_axial_uncertainty(std, mask, slice_idx=1, axis=2)
    assert ax.images[0].get_clim() == (0.0, 1.0)

    std[2, 2, 1] = 8.0
    ax2 = plot_axial_uncertainty(std, mask, slice_idx=1, axis=2)
    assert ax2.images[0].get_clim()[1] > 0.0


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

    # Dosis real y predicha tienen datos distintos.
    np.testing.assert_allclose(_image_values(panels[1]), sample.dose_gy[:, :, 3])
    np.testing.assert_allclose(_image_values(panels[2]), (sample.dose_gy - 3.0)[:, :, 3], rtol=1e-6)

    # El panel de error es |real − predicha| = 3 Gy en todo el corte.
    np.testing.assert_allclose(_image_values(panels[3]), np.full((9, 9), 3.0), atol=1e-5)
    # El panel de incertidumbre es σ = 2.5 Gy.
    np.testing.assert_allclose(_image_values(panels[4]), np.full((9, 9), 2.5), atol=1e-6)

    labels = _colorbar_labels(fig)
    assert labels.count("Dosis (Gy)") == 2
    assert "Error absoluto (Gy)" in labels
    assert "Incertidumbre σ (Gy)" in labels
    assert "pt_test" in fig.get_suptitle()
    assert "corte axial 3" in fig.get_suptitle()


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
    """Con patient_id distintos debe lanzar ValueError."""
    sample = _make_sample()
    prediction = _make_prediction(sample, patient_id="otro_paciente")
    with pytest.raises(ValueError, match="no de «pt_test»"):
        plot_axial_comparison(sample, prediction, slice_idx=3, axis=2)


def test_comparison_default_slice_is_largest_highest_dose_ptv_area() -> None:
    """Sin slice_idx elige el corte con más área del PTV de mayor dosis presente."""
    shape = (9, 9, 7)
    ptv70 = np.zeros(shape, dtype=np.bool_)
    ptv70[3:6, 3:6, 4] = True  # 9 vóxeles en el corte 4
    ptv63 = np.zeros(shape, dtype=np.bool_)
    ptv63[1:8, 1:8, 1] = True  # 49 vóxeles en el corte 1, pero es PTV63
    sample = _make_sample(shape, with_dose=False, structures={"PTV70": ptv70, "PTV63": ptv63})
    fig = plot_axial_comparison(sample, None, slice_idx=None, axis=2)

    assert "corte axial 4" in fig.get_suptitle()


def test_comparison_default_slice_falls_back_to_center_without_ptv() -> None:
    """Sin PTV en el paciente, el corte por defecto es el central."""
    shape = (9, 9, 7)
    right = np.zeros(shape, dtype=np.bool_)
    right[4:5, 1:3, :] = True
    sample = _make_sample(shape, with_dose=False, structures={"RightParotid": right})
    fig = plot_axial_comparison(sample, None, slice_idx=None, axis=2)

    assert "corte axial 3" in fig.get_suptitle()


def test_comparison_all_axes() -> None:
    """Debe funcionar para los tres ejes."""
    sample = _make_sample()
    prediction = _make_prediction(sample)
    for axis in (0, 1, 2):
        fig = plot_axial_comparison(sample, prediction, slice_idx=2, axis=axis)
        assert len(_panel_axes(fig)) == 5
        plt.close(fig)
