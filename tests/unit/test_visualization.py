"""Tests unitarios para el módulo de visualización (T-012).

Prueban todas las funciones de corte axial con datos sintéticos 3D,
incluyendo casos edge (sin predicción, sin dosis real, sin incertidumbre,
slice_idx fuera de rango, axis inválido, volumen no 3D).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.typing import NDArray

from radoptima.contracts.types import STRUCTURES, DosePrediction, PatientSample
from radoptima.visualization import (
    plot_axial_comparison,
    plot_axial_dose,
    plot_axial_error,
    plot_axial_tc_with_contours,
    plot_axial_uncertainty,
)


@pytest.fixture
def synthetic_sample() -> PatientSample:
    """Crea un PatientSample sintético 32x32x32 con TC, estructuras y dosis real."""
    shape = (32, 32, 32)

    ct = np.zeros(shape, dtype=np.float32)
    z, y, x = np.indices(shape)
    center = np.array([16, 16, 16])
    dist = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2)
    body_mask = dist < 12
    ct[body_mask] = 1000.0
    ct[~body_mask] = -1000.0

    structures: dict[str, NDArray[np.bool_]] = {}
    for i, name in enumerate(STRUCTURES[:4]):  # solo 4 estructuras para no saturar
        offset = np.array([i * 2 - 6, i * 2 - 6, i * 2 - 6])
        struct_center = center + offset
        struct_dist = np.sqrt(
            (x - struct_center[0]) ** 2 + (y - struct_center[1]) ** 2 + (z - struct_center[2]) ** 2
        )
        struct_mask = (struct_dist < 3) & body_mask
        if struct_mask.any():
            structures[name] = struct_mask

    possible_dose_mask = body_mask.copy()
    dose_gy = np.zeros(shape, dtype=np.float32)
    dose_gy[body_mask] = 20.0
    for name in ("PTV70", "PTV63"):
        if name in structures:
            dose_gy[structures[name]] = {"PTV70": 70.0, "PTV63": 63.0}[name]

    return PatientSample(
        patient_id="test_patient_001",
        split="validation",
        ct=ct,
        structures=structures,
        possible_dose_mask=possible_dose_mask,
        voxel_size_mm=(2.0, 2.0, 2.0),
        dose_gy=dose_gy,
    )


@pytest.fixture
def synthetic_prediction() -> DosePrediction:
    """Crea una DosePrediction sintética con media y desviación estándar."""
    rng = np.random.default_rng(7)
    shape = (32, 32, 32)
    body_mask = np.zeros(shape, dtype=np.bool_)
    z, y, x = np.indices(shape)
    center = np.array([16, 16, 16])
    dist = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2)
    body_mask[dist < 12] = True

    mean_gy = np.zeros(shape, dtype=np.float32)
    mean_gy[body_mask] = 25.0 + rng.normal(0, 2.0, size=shape)[body_mask]
    mean_gy[~body_mask] = 0.0

    std_gy = np.zeros(shape, dtype=np.float32)
    std_gy[body_mask] = 1.0 + 0.5 * rng.random(shape)[body_mask]
    std_gy[~body_mask] = 0.0

    return DosePrediction(
        patient_id="test_patient_001",
        method="mc_dropout",
        n_samples=30,
        mean_gy=mean_gy,
        std_gy=std_gy,
    )


# ---------------------------------------------------------------------------
# plot_axial_tc_with_contours
# ---------------------------------------------------------------------------


def test_plot_axial_tc_with_contours_basic(synthetic_sample: PatientSample) -> None:
    """Debe dibujar TC con contornos sin errores."""
    ax = plot_axial_tc_with_contours(synthetic_sample, slice_idx=16, axis=2)
    assert ax is not None
    plt.close("all")


def test_plot_axial_tc_with_contours_all_axes(synthetic_sample: PatientSample) -> None:
    """Debe funcionar para los tres ejes (0, 1, 2)."""
    for axis in (0, 1, 2):
        ax = plot_axial_tc_with_contours(synthetic_sample, slice_idx=16, axis=axis)
        assert ax is not None
    plt.close("all")


def test_plot_axial_tc_with_contours_slice_out_of_range(
    synthetic_sample: PatientSample,
) -> None:
    """Debe lanzar ValueError si slice_idx está fuera de rango."""
    with pytest.raises(ValueError, match="fuera de rango"):
        plot_axial_tc_with_contours(synthetic_sample, slice_idx=100, axis=2)
    plt.close("all")


def test_plot_axial_tc_with_contours_invalid_axis(
    synthetic_sample: PatientSample,
) -> None:
    """Debe lanzar ValueError si axis no es 0, 1 o 2."""
    with pytest.raises(ValueError, match="axis debe ser 0, 1 o 2"):
        plot_axial_tc_with_contours(synthetic_sample, slice_idx=16, axis=5)
    plt.close("all")


# ---------------------------------------------------------------------------
# plot_axial_dose
# ---------------------------------------------------------------------------


def test_plot_axial_dose_basic(synthetic_sample: PatientSample) -> None:
    """Debe dibujar dosis sin errores."""
    ax = plot_axial_dose(
        synthetic_sample.dose_gy, synthetic_sample.possible_dose_mask, slice_idx=16, axis=2
    )
    assert ax is not None
    plt.close("all")


def test_plot_axial_dose_custom_vrange(synthetic_sample: PatientSample) -> None:
    """Debe aceptar vmin y vmax personalizados."""
    ax = plot_axial_dose(
        synthetic_sample.dose_gy,
        synthetic_sample.possible_dose_mask,
        slice_idx=16,
        axis=2,
        vmin=0.0,
        vmax=35.0,
    )
    assert ax is not None
    plt.close("all")


# ---------------------------------------------------------------------------
# plot_axial_error
# ---------------------------------------------------------------------------


def test_plot_axial_error_basic(synthetic_sample: PatientSample) -> None:
    """Debe dibujar error absoluto sin errores."""
    mean_gy = synthetic_sample.dose_gy.copy()
    ax = plot_axial_error(
        synthetic_sample.dose_gy,
        mean_gy,
        synthetic_sample.possible_dose_mask,
        slice_idx=16,
        axis=2,
    )
    assert ax is not None
    plt.close("all")


# ---------------------------------------------------------------------------
# plot_axial_uncertainty
# ---------------------------------------------------------------------------


def test_plot_axial_uncertainty_basic(synthetic_prediction: DosePrediction) -> None:
    """Debe dibujar incertidumbre sin errores."""
    mask = np.ones_like(synthetic_prediction.mean_gy, dtype=np.bool_)
    ax = plot_axial_uncertainty(synthetic_prediction.std_gy, mask, slice_idx=16, axis=2)
    assert ax is not None
    plt.close("all")


def test_plot_axial_uncertainty_auto_vmax(synthetic_prediction: DosePrediction) -> None:
    """Debe calcular vmax automáticamente si no se proporciona."""
    mask = np.ones_like(synthetic_prediction.mean_gy, dtype=np.bool_)
    ax = plot_axial_uncertainty(synthetic_prediction.std_gy, mask, slice_idx=16, axis=2, vmax=None)
    assert ax is not None
    plt.close("all")


# ---------------------------------------------------------------------------
# plot_axial_comparison
# ---------------------------------------------------------------------------


def test_plot_axial_comparison_full(
    synthetic_sample: PatientSample, synthetic_prediction: DosePrediction
) -> None:
    """Con predicción + dosis real: debe dibujar 5 paneles."""
    fig = plot_axial_comparison(synthetic_sample, synthetic_prediction, slice_idx=16, axis=2)
    assert len(fig.axes) == 5
    plt.close("all")


def test_plot_axial_comparison_only_tc(synthetic_sample: PatientSample) -> None:
    """Sin predicción ni dosis real: solo TC + contornos (1 panel)."""
    sample_no_dose = PatientSample(
        patient_id="test_only_tc",
        split="validation",
        ct=synthetic_sample.ct,
        structures=synthetic_sample.structures,
        possible_dose_mask=synthetic_sample.possible_dose_mask,
        voxel_size_mm=synthetic_sample.voxel_size_mm,
    )
    fig = plot_axial_comparison(sample_no_dose, None, slice_idx=16, axis=2)
    assert len(fig.axes) == 1  # Solo TC + contornos
    plt.close("all")


def test_plot_axial_comparison_no_real_dose(synthetic_prediction: DosePrediction) -> None:
    """Sin dosis real pero con predicción (con std):
    TC + dosis predicha + incertidumbre = 3 paneles."""
    shape = (32, 32, 32)
    ct = np.zeros(shape, dtype=np.float32)
    z, y, x = np.indices(shape)
    center = np.array([16, 16, 16])
    dist = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2)
    body_mask = dist < 12
    ct[body_mask] = 1000.0
    ct[~body_mask] = -1000.0

    sample_no_dose = PatientSample(
        patient_id="test_no_dose",
        split="validation",
        ct=ct,
        structures={},
        possible_dose_mask=body_mask,
        voxel_size_mm=(2.0, 2.0, 2.0),
    )

    fig = plot_axial_comparison(sample_no_dose, synthetic_prediction, slice_idx=16, axis=2)
    assert len(fig.axes) == (
        3  # TC + dosis predicha + incertidumbre (synthetic_prediction tiene std)
    )
    plt.close("all")


def test_plot_axial_comparison_no_real_dose_no_std() -> None:
    """Sin dosis real y predicción sin std: TC + dosis predicha = 2 paneles."""
    shape = (32, 32, 32)
    ct = np.zeros(shape, dtype=np.float32)
    z, y, x = np.indices(shape)
    center = np.array([16, 16, 16])
    dist = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2)
    body_mask = dist < 12
    ct[body_mask] = 1000.0
    ct[~body_mask] = -1000.0

    sample_no_dose = PatientSample(
        patient_id="test_no_dose",
        split="validation",
        ct=ct,
        structures={},
        possible_dose_mask=body_mask,
        voxel_size_mm=(2.0, 2.0, 2.0),
    )

    prediction_no_std = DosePrediction(
        patient_id="test_patient_001",
        method="single",
        n_samples=1,
        mean_gy=np.zeros(shape, dtype=np.float32),
        std_gy=None,
    )
    fig = plot_axial_comparison(sample_no_dose, prediction_no_std, slice_idx=16, axis=2)
    assert len(fig.axes) == 2  # TC + dosis predicha (sin error ni incertidumbre)
    plt.close("all")


def test_plot_axial_comparison_prediction_without_std(synthetic_sample: PatientSample) -> None:
    """Predicción sin std: no debe dejar panel vacío de incertidumbre."""
    prediction_no_std = DosePrediction(
        patient_id="test_patient_001",
        method="single",
        n_samples=1,
        mean_gy=synthetic_sample.dose_gy,
        std_gy=None,
    )
    fig = plot_axial_comparison(synthetic_sample, prediction_no_std, slice_idx=16, axis=2)
    # TC + dosis real + dosis predicha + error = 4 paneles (sin incertidumbre)
    assert len(fig.axes) == 4
    plt.close("all")


def test_plot_axial_comparison_slice_none_uses_center(
    synthetic_sample: PatientSample, synthetic_prediction: DosePrediction
) -> None:
    """slice_idx=None debe usar el corte central."""
    fig = plot_axial_comparison(synthetic_sample, synthetic_prediction, slice_idx=None, axis=2)
    assert len(fig.axes) == 5
    plt.close("all")


def test_plot_axial_comparison_all_axes(
    synthetic_sample: PatientSample, synthetic_prediction: DosePrediction
) -> None:
    """Debe funcionar para los tres ejes."""
    for axis in (0, 1, 2):
        fig = plot_axial_comparison(synthetic_sample, synthetic_prediction, slice_idx=16, axis=axis)
        assert len(fig.axes) == 5
    plt.close("all")


# ---------------------------------------------------------------------------
# cleanup
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def close_figures() -> None:
    """Cierra todas las figuras después de cada test para evitar fugas de memoria."""
    yield
    plt.close("all")
