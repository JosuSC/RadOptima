"""Cortes axiales de un paciente (T-012, SPEC-013). Comprueban lo que muestra cada panel."""

import subprocess
import sys
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from matplotlib.figure import Figure

from radoptima.contracts import DosePrediction
from radoptima.reporting.slices import (
    DOSE_TOP_GY,
    TARGET_COLORS,
    draw_anatomy,
    draw_map,
    patients_figure,
    widest_slice,
)

ANATOMY, REAL, PREDICTED = "TC y contornos", "Dosis real", "Dosis predicha"
ERROR, STD = "Error absoluto", "Incertidumbre (σ)"


def box(rows: slice, columns: slice, index: int = 8, size: int = 16) -> np.ndarray:
    """Estructura rectangular en un solo corte."""
    mask = np.zeros((size, size, size), dtype=bool)
    mask[rows, columns, index] = True
    return mask


def predict(sample, shift: float = 2.0, std: float | None = 1.0) -> DosePrediction:
    """Predicción que se aleja `shift` Gy de la dosis de referencia."""
    region = sample.possible_dose_mask
    dose = 30 * region if sample.dose_gy is None else sample.dose_gy
    return DosePrediction(
        patient_id=sample.patient_id,
        method="inventado",
        n_samples=1 if std is None else 30,
        mean_gy=(dose + shift) * region,
        std_gy=None if std is None else std * region,
    )


def panels(figure: Figure, title: str) -> list:
    """Paneles de una columna, de arriba abajo."""
    grid = [axes for axes in figure.axes if axes.get_label() != "colorbar"]
    left = next(axes for axes in grid if axes.get_title() == title).get_position().x0
    return [axes for axes in grid if axes.get_position().x0 == pytest.approx(left)]


def titles(figure: Figure) -> list[str]:
    return [axes.get_title() for axes in figure.axes if axes.get_title()]


def drawn(axes) -> np.ma.MaskedArray:
    (image,) = axes.images
    return image.get_array()


def on_screen(axes, text: str) -> tuple[float, float]:
    """Dónde queda un rótulo en la imagen: x hacia la derecha, y hacia arriba."""
    label = next(label for label in axes.texts if label.get_text() == text)
    bounds = label.get_window_extent()
    return (bounds.x0 + bounds.x1) / 2, (bounds.y0 + bounds.y1) / 2


def outline(axes, color: str) -> np.ndarray:
    """Extremos de los tramos de un contorno, en mm."""
    from matplotlib.colors import to_rgba

    lines = [c for c in axes.collections if tuple(c.get_edgecolor()[0]) == to_rgba(color)]
    return np.concatenate([segment for line in lines for segment in line.get_segments()])


def new_axes():
    return Figure(figsize=(3, 3)).subplots()


# --- Orientación, tamaño y contornos


def test_the_right_of_the_patient_is_on_the_left_of_the_image(make_sample):
    sample = make_sample(
        structures={
            "RightParotid": box(slice(7, 9), slice(3, 5)),
            "LeftParotid": box(slice(7, 9), slice(11, 13)),
            "Mandible": box(slice(3, 5), slice(7, 9)),
            "SpinalCord": box(slice(11, 13), slice(7, 9)),
        }
    )
    axes = new_axes()
    draw_anatomy(axes, sample, 8)

    assert on_screen(axes, "Parótida D")[0] < on_screen(axes, "Parótida I")[0]
    assert on_screen(axes, "D")[0] < on_screen(axes, "I")[0]
    assert on_screen(axes, "Mandíbula")[1] > on_screen(axes, "Médula")[1]


def test_the_image_and_the_contours_share_the_orientation(make_sample):
    """La TC marca los mismos vóxeles que el PTV: si uno de los dos se gira, no coinciden."""
    target = box(slice(4, 6), slice(9, 14))
    sample = make_sample(
        structures={"PTV70": target},
        ct=np.where(target, 2000, 1000),
        voxel_size_mm=(4.0, 3.0, 2.0),
    )
    axes = new_axes()
    draw_anatomy(axes, sample, 8)

    left, right, bottom, top = axes.images[0].get_extent()
    assert (left, right, bottom, top) == (0, 48, 64, 0)
    np.testing.assert_array_equal(drawn(axes) == 2000, target[:, :, 8])
    edges = outline(axes, TARGET_COLORS["PTV70"])
    assert edges.min(axis=0) == pytest.approx((27, 16))
    assert edges.max(axis=0) == pytest.approx((42, 24))


def test_the_contour_of_one_voxel_is_its_border(make_sample):
    sample = make_sample(
        structures={"PTV56": box(slice(6, 7), slice(9, 10))}, voxel_size_mm=(4.0, 3.0, 2.0)
    )
    axes = new_axes()
    draw_anatomy(axes, sample, 8)

    corners = {tuple(point) for point in outline(axes, TARGET_COLORS["PTV56"])}
    assert corners == {(27, 24), (30, 24), (27, 28), (30, 28)}


def test_a_structure_at_the_border_of_the_volume_has_a_closed_contour(make_sample):
    sample = make_sample(structures={"PTV70": np.ones((16, 16, 16), dtype=bool)})
    axes = new_axes()
    draw_anatomy(axes, sample, 8)

    assert len(outline(axes, TARGET_COLORS["PTV70"])) == 2 * 4 * 16


def test_every_panel_covers_the_same_millimetres(make_sample):
    small = make_sample(voxel_size_mm=(3.0, 3.0, 2.0))
    large = make_sample(seed=1, voxel_size_mm=(5.0, 4.0, 2.0))
    figure = patients_figure([(small, predict(small)), (large, predict(large))])

    for title in (ANATOMY, REAL, PREDICTED, ERROR, STD):
        for axes in panels(figure, title):
            window = axes.get_window_extent()
            width, height = np.ptp(axes.get_xlim()), np.ptp(axes.get_ylim())
            assert width == pytest.approx(np.ptp(figure.axes[0].get_xlim()))
            assert window.width / width == pytest.approx(window.height / height, rel=1e-3)
            region = drawn(panels(figure, REAL)[1])
            assert width >= np.ptp(np.flatnonzero(~region.mask.all(axis=0))) * 4.0


@pytest.mark.parametrize("voxel_mm", [3.0, 25.0])
def test_the_marks_fit_in_the_panel_and_the_bar_is_true(make_sample, voxel_mm):
    figure = patients_figure([(make_sample(voxel_size_mm=(voxel_mm, voxel_mm, 2.0)), None)])
    axes = figure.axes[0]

    (bar,) = axes.lines
    assert np.ptp(bar.get_xdata()) == 50
    panel = axes.get_window_extent()
    marks = [text for text in axes.texts if text.get_text() in {"D", "I", "5 cm"}]
    assert len(marks) == 3
    for mark in marks:
        bounds = mark.get_window_extent()
        assert panel.contains(bounds.x0, bounds.y0)
        assert panel.contains(bounds.x1, bounds.y1)


@pytest.mark.parametrize("depth_mm", [6.0, 1.0])
def test_the_name_of_each_row_fits_next_to_its_panel(make_sample, depth_mm):
    """En los hombros el corte es ancho y bajo, y el nombre de una fila podría pisar el de otra."""
    sample = make_sample(voxel_size_mm=(depth_mm, 25.0, 2.0))
    cases = [(sample, predict(sample))] * 2
    figure = patients_figure(cases, [8, 8])
    figure.draw_without_rendering()  # hasta entonces matplotlib no coloca estos nombres

    rows = panels(figure, ANATOMY)
    assert [axes.get_ylabel() for axes in rows] == [f"{sample.patient_id}\ncorte 8"] * 2
    for axes in rows:
        panel, name = axes.get_window_extent(), axes.yaxis.label.get_window_extent()
        assert figure.bbox.x0 <= name.x0 and name.x1 <= panel.x0
        assert panel.y0 <= name.y0 and name.y1 <= panel.y1


@pytest.mark.parametrize("complete", [True, False])
def test_the_legend_fits_under_the_first_panel(make_sample, complete):
    sample = make_sample(
        structures={
            "PTV70": box(slice(6, 8), slice(6, 8)),
            "PTV63": box(slice(4, 6), slice(6, 8)),
            "PTV56": box(slice(8, 10), slice(6, 8)),
        }
    )
    sample = sample if complete else replace(sample, dose_gy=None)
    figure = patients_figure([(sample, predict(sample) if complete else None)], [8])

    figure.draw_without_rendering()

    (legend,), panel = figure.legends, figure.axes[0].get_window_extent()
    names = legend.get_window_extent()
    assert len(legend.get_texts()) == 3
    assert figure.bbox.y0 <= names.y0 and names.y1 <= panel.y0
    assert figure.bbox.x0 <= names.x0 and names.x1 <= panel.x1


def test_the_names_of_the_organs_fit_in_the_panel(make_sample):
    """Junto al borde del cuerpo no hay sitio hacia fuera: se escriben hacia dentro."""
    sample = make_sample(
        structures={
            "Mandible": box(slice(0, 2), slice(7, 9)),
            "Larynx": box(slice(0, 2), slice(8, 10)),
            "SpinalCord": box(slice(14, 16), slice(7, 9)),
            "Esophagus": box(slice(14, 16), slice(8, 10)),
        },
        voxel_size_mm=(25.0, 25.0, 2.0),
    )
    axes = patients_figure([(sample, predict(sample))], [8]).axes[0]

    panel = axes.get_window_extent()
    names = [text.get_window_extent() for text in axes.texts]
    assert len(names) == 4 + 3
    assert all(panel.y0 <= name.y0 and name.y1 <= panel.y1 for name in names)
    assert not any(one.overlaps(other) for one, other in combinations(names, 2))


def test_the_names_of_the_organs_do_not_overlap(make_sample):
    sample = make_sample(
        structures={
            "Brainstem": box(slice(9, 11), slice(7, 9)),
            "SpinalCord": box(slice(9, 11), slice(9, 11)),
            "RightParotid": box(slice(9, 11), slice(5, 7)),
            "Larynx": box(slice(4, 6), slice(7, 9)),
            "Mandible": box(slice(4, 6), slice(8, 10)),
        }
    )
    axes = new_axes()
    draw_anatomy(axes, sample, 8)

    names = [text.get_window_extent() for text in axes.texts]
    assert len(names) == 5 + 3  # con D, I y la marca de 5 cm
    assert not any(one.overlaps(other) for one, other in combinations(names, 2))


# --- Qué corte se muestra


def test_the_slice_is_where_the_highest_dose_target_is_widest(make_sample):
    ptv70 = box(slice(4, 6), slice(4, 6), 5) | box(slice(4, 8), slice(4, 8), 9)
    ptv63 = box(slice(2, 14), slice(2, 14), 3)
    sample = make_sample(structures={"PTV63": ptv63, "PTV70": ptv70})

    assert widest_slice(sample) == 9
    assert widest_slice(replace(sample, structures={"PTV63": ptv63})) == 3


def test_without_targets_the_slice_is_the_widest_of_the_valid_region(make_sample):
    sample = make_sample(structures={}, possible_dose_mask=box(slice(2, 9), slice(2, 9), 11))

    assert widest_slice(sample) == 11


# --- Contenido de cada panel


def test_each_panel_shows_what_its_title_says(make_sample):
    """Con valores al azar: en un paciente simétrico no se notaría un mapa girado."""
    generator = np.random.default_rng(0)
    cases = []
    for seed in (0, 1):
        dose, mean, std = generator.uniform(0, 70, (3, 16, 16, 16))
        sample = make_sample(seed=seed, dose_gy=dose)
        region = sample.possible_dose_mask
        prediction = replace(predict(sample), mean_gy=mean * region, std_gy=std * region)
        cases.append((sample, prediction))
    slices = [7, 9]
    figure = patients_figure(cases, slices)

    assert titles(figure) == [ANATOMY, REAL, PREDICTED, ERROR, STD]
    for row, ((sample, prediction), index) in enumerate(zip(cases, slices, strict=True)):
        region = sample.possible_dose_mask[:, :, index]
        expected = {
            REAL: sample.dose_gy,
            PREDICTED: prediction.mean_gy,
            ERROR: np.abs(prediction.mean_gy - sample.dose_gy),
            STD: prediction.std_gy,
        }
        np.testing.assert_array_equal(drawn(panels(figure, ANATOMY)[row]), sample.ct[:, :, index])
        for title, volume in expected.items():
            shown = drawn(panels(figure, title)[row])
            np.testing.assert_array_equal(np.ma.getmaskarray(shown), ~region)
            np.testing.assert_allclose(shown[region], volume[:, :, index][region])


def test_the_error_does_not_depend_on_its_sign(make_sample):
    sample = make_sample(dose_gy=np.full((16, 16, 16), 40.0))
    figure = patients_figure([(sample, predict(sample, -3))], [8])

    (axes,) = panels(figure, ERROR)
    np.testing.assert_allclose(drawn(axes).compressed(), 3)


def test_the_maps_mark_all_the_targets_with_one_contour(make_sample):
    """OpenKBP no solapa los PTV: entre dos que se tocan no se dibuja una frontera."""
    sample = make_sample(
        structures={
            "PTV70": box(slice(6, 8), slice(6, 8)),
            "PTV63": box(slice(6, 8), slice(8, 10)),
        },
        voxel_size_mm=(1.0, 1.0, 1.0),
    )
    axes = new_axes()
    draw_map(axes, sample, 8, sample.dose_gy, DOSE_TOP_GY)

    edges = outline(axes, "white").reshape(-1, 2, 2)
    assert len(edges) == 2 * (2 + 4)
    assert not (edges[:, :, 0] == 8).all(axis=1).any()


# --- Escalas


def test_patients_share_the_scale_of_each_column(make_sample):
    low, high = make_sample(), make_sample(seed=1)
    figure = patients_figure([(low, predict(low, 1, 0.4)), (high, predict(high, 9, 2.6))])

    for title, top in ((REAL, DOSE_TOP_GY), (PREDICTED, DOSE_TOP_GY), (ERROR, 10), (STD, 3)):
        assert [axes.images[0].get_clim() for axes in panels(figure, title)] == [(0, top)] * 2


def test_the_scale_only_depends_on_what_is_shown(make_sample):
    sample = make_sample()
    std = np.where(np.arange(16) == 8, 1.0, 40.0) * sample.possible_dose_mask
    figure = patients_figure([(sample, replace(predict(sample), std_gy=std))], [8])

    assert panels(figure, STD)[0].images[0].get_clim() == (0, 1)


@pytest.mark.parametrize(("dose", "extend"), [(75.0, "neither"), (85.0, "max")])
def test_the_bar_says_when_a_value_is_out_of_scale(make_sample, dose, extend):
    sample = make_sample(dose_gy=np.full((16, 16, 16), dose))
    figure = patients_figure([(sample, None)])

    assert panels(figure, REAL)[0].images[0].colorbar.extend == extend


def test_a_perfect_prediction_has_a_valid_scale(make_sample):
    sample = make_sample()
    figure = patients_figure([(sample, predict(sample, 0, 0))])

    for title in (ERROR, STD):
        low, high = panels(figure, title)[0].images[0].get_clim()
        assert low == 0 < high


# --- Datos que faltan


def test_columns_without_data_do_not_appear(make_sample):
    sample = make_sample(missing=("PTV70", "RightParotid"))
    blind = replace(sample, dose_gy=None)

    assert titles(patients_figure([(sample, None)])) == [ANATOMY, REAL]
    assert titles(patients_figure([(blind, None)])) == [ANATOMY]
    assert titles(patients_figure([(blind, predict(blind))])) == [ANATOMY, PREDICTED, STD]
    baseline = patients_figure([(sample, predict(sample, std=None))])
    assert titles(baseline) == [ANATOMY, REAL, PREDICTED, ERROR]


def test_a_panel_says_when_only_one_patient_lacks_the_data(make_sample):
    complete, other = make_sample(), make_sample(seed=1, dose_gy=None)
    figure = patients_figure([(complete, predict(complete)), (other, predict(other, std=None))])

    for title in (REAL, ERROR, STD):
        assert [len(axes.images) for axes in panels(figure, title)] == [1, 0]
        assert panels(figure, title)[1].texts[0].get_text() == "no disponible"
    assert [len(axes.images) for axes in panels(figure, PREDICTED)] == [1, 1]


def test_the_legend_only_names_the_targets_that_are_drawn(make_sample):
    sample = make_sample(
        structures={
            "PTV70": box(slice(6, 8), slice(6, 8), 8),
            "PTV56": box(slice(6, 8), slice(6, 8), 3),
        }
    )

    (legend,) = patients_figure([(sample, None)], [8]).legends
    assert [text.get_text() for text in legend.get_texts()] == ["PTV 70"]
    assert not patients_figure([(sample, None)], [12]).legends


def test_a_slice_outside_the_valid_region_can_be_drawn(make_sample):
    sample = make_sample(possible_dose_mask=box(slice(2, 9), slice(2, 9), 11))
    figure = patients_figure([(sample, predict(sample))], [2])

    assert drawn(panels(figure, PREDICTED)[0]).mask.all()


# --- Errores


def test_the_prediction_of_another_patient_is_rejected(make_sample):
    sample, other = make_sample(), make_sample(seed=1)

    with pytest.raises(ValueError, match=r"pt_1.*pt_0"):
        patients_figure([(sample, predict(other))])


def test_another_grid_is_rejected(make_sample):
    sample, small = make_sample(), make_sample(size=12)

    with pytest.raises(ValueError, match="rejilla"):
        patients_figure([(sample, predict(small))])
    with pytest.raises(ValueError, match="rejilla"):
        draw_map(new_axes(), sample, 8, small.dose_gy, DOSE_TOP_GY)


@pytest.mark.parametrize("index", [-1, 16])
def test_a_slice_that_does_not_exist_is_rejected(make_sample, index):
    sample = make_sample()

    with pytest.raises(ValueError, match="corte"):
        patients_figure([(sample, None)], [index])
    with pytest.raises(ValueError, match="corte"):
        draw_anatomy(new_axes(), sample, index)


def test_one_slice_per_patient_is_required(make_sample):
    with pytest.raises(ValueError, match="cortes"):
        patients_figure([(make_sample(), None)], [3, 4])
    with pytest.raises(ValueError, match="paciente"):
        patients_figure([])


# --- Efectos


def test_the_volumes_do_not_change_and_the_figure_is_saved(make_sample, tmp_path):
    sample = make_sample()
    prediction = predict(sample)
    before = sample.dose_gy.copy(), prediction.std_gy.copy()
    patients_figure([(sample, prediction)]).savefig(tmp_path / "figura.pdf")

    assert (tmp_path / "figura.pdf").stat().st_size > 0
    np.testing.assert_array_equal(sample.dose_gy, before[0])
    np.testing.assert_array_equal(prediction.std_gy, before[1])


def test_the_command_line_does_not_load_matplotlib():
    """Tarda segundos en cargarse, y casi ningún comando dibuja."""
    code = (
        "import sys, radoptima.entrypoints.cli\n"
        "assert 'matplotlib' not in sys.modules\n"
        "import radoptima.reporting.slices\n"
        "assert 'matplotlib.pyplot' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
