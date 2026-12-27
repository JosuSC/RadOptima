"""Cortes axiales de un paciente: TC, contornos, dosis, error e incertidumbre (T-012, SPEC-013).

Los paneles se dibujan en milímetros, con la derecha del paciente a la izquierda de la imagen y la
parte de delante arriba. Se usa `Figure` y no `pyplot`, que guarda estado global.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import Colormap, LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox
from numpy.typing import NDArray

from radoptima.contracts import OARS, TARGETS, DosePrediction, PatientSample

TARGET_COLORS = {"PTV70": "#338ced", "PTV63": "#e76624", "PTV56": "#00a888"}
TARGET_NAMES = {"PTV70": "PTV 70", "PTV63": "PTV 63", "PTV56": "PTV 56"}
ORGAN_NAMES = {
    "Brainstem": "Tronco",
    "SpinalCord": "Médula",
    "RightParotid": "Parótida D",
    "LeftParotid": "Parótida I",
    "Esophagus": "Esófago",
    "Larynx": "Laringe",
    "Mandible": "Mandíbula",
}

# Mapas cuya luminosidad crece siempre con el valor. Error y σ no comparten color porque tampoco
# comparten escala
DOSE_COLORS = colormaps["inferno"]
ERROR_COLORS = LinearSegmentedColormap.from_list(
    "error", ["#06101f", "#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#e8f3ff"]
)
STD_COLORS = LinearSegmentedColormap.from_list(
    "std", ["#04140f", "#07493a", "#0a7a61", "#1fb08c", "#8bdcc4", "#e9fbf5"]
)
DOSE_TOP_GY = 80.0
# Finales posibles de las escalas del error y de σ, en Gy
ROUND_TOPS_GY = (0.5, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100)
# Valores de la TC de OpenKBP que van de negro a blanco: distinguen los tejidos blandos
CT_WINDOW = (840, 1240)

MARGIN_MM = 12.0
SCALE_BAR_MM = 50.0
# Alto mínimo de un panel respecto a su ancho: por debajo, los textos no caben
FLATTEST_PANEL = 0.25

# Medidas de la figura, en pulgadas: ocupa el ancho de una página A4 con márgenes
WIDTH, LARGEST_PANEL = 7.2, 2.0
LEFT, RIGHT, TOP, BOTTOM, GAP = 0.46, 0.03, 0.2, 0.42, 0.05
GREY = "#666666"
SMALL, NORMAL, TITLE = 4.8, 6.0, 7.0


@dataclass(frozen=True)
class _Column:
    """Un mapa por paciente, todos con la misma escala. `None` si a ese paciente le falta."""

    title: str
    volumes: Sequence[NDArray | None]
    colors: Colormap
    top_gy: float
    exceeds: bool


def widest_slice(sample: PatientSample) -> int:
    """Corte donde el PTV de mayor dosis ocupa más área. Sin PTV, usa la región válida."""
    targets = [sample.structures[name] for name in TARGETS if name in sample.structures]
    mask = targets[0] if targets else sample.possible_dose_mask
    return int(mask.sum(axis=(0, 1)).argmax())


def draw_anatomy(
    axes: Axes, sample: PatientSample, index: int, window_mm: tuple[float, float] | None = None
) -> None:
    """Dibuja la TC de un corte con los contornos de las estructuras que haya.

    `window_mm` es el ancho y el alto que abarca el panel; sin él, se ajusta al paciente.
    """
    plane = _plane(sample.ct, index)
    axes.imshow(
        plane,
        cmap="gray",
        vmin=CT_WINDOW[0],
        vmax=CT_WINDOW[1],
        extent=_extent(sample),
        interpolation="nearest",
    )
    for name in OARS:
        if name in sample.structures:
            _outline(axes, sample, _plane(sample.structures[name], index), "white", 0.5)
    for name in TARGETS:
        if name in sample.structures:
            color = TARGET_COLORS[name]
            _outline(axes, sample, _plane(sample.structures[name], index), color, 1.0)
    _frame(axes, sample, index, window_mm)
    _write_names(axes, sample, index, _draw_marks(axes))


def draw_map(
    axes: Axes,
    sample: PatientSample,
    index: int,
    values: NDArray[np.floating],
    top_gy: float,
    colors: Colormap = DOSE_COLORS,
    window_mm: tuple[float, float] | None = None,
) -> AxesImage:
    """Dibuja un corte de un volumen en Gy, de 0 a `top_gy` y solo en la región válida.

    Marca el borde de la región y el de todos los PTV juntos. Devuelve la imagen, para la barra.
    """
    if values.shape != sample.ct.shape:
        raise ValueError(f"la rejilla es {values.shape} y la del paciente, {sample.ct.shape}")
    region = _plane(sample.possible_dose_mask, index)
    image = axes.imshow(
        np.ma.masked_where(~region, _plane(values, index)),
        cmap=colors,
        vmin=0,
        vmax=top_gy,
        extent=_extent(sample),
        interpolation="nearest",
    )
    _outline(axes, sample, region, "#9c9c9c", 0.5, halo=False)
    targets = [_plane(sample.structures[n], index) for n in TARGETS if n in sample.structures]
    if targets:
        _outline(axes, sample, np.any(targets, axis=0), "white", 0.7)
    _frame(axes, sample, index, window_mm)
    return image


def patients_figure(
    cases: Sequence[tuple[PatientSample, DosePrediction | None]],
    slices: Sequence[int] | None = None,
) -> Figure:
    """Una fila por paciente: TC, dosis real, dosis predicha, error absoluto y σ (guía, §5.4).

    Sin `slices`, el corte de cada paciente es el de `widest_slice`. Las columnas que no tiene
    ningún paciente no aparecen.
    """
    _check(cases)
    samples = [sample for sample, _ in cases]
    slices = [widest_slice(sample) for sample in samples] if slices is None else list(slices)
    if len(slices) != len(cases):
        raise ValueError(f"hay {len(slices)} cortes para {len(cases)} pacientes")

    boxes = [_region_box(sample, index) for sample, index in zip(samples, slices, strict=True)]
    width = max(right - left for left, right, _, _ in boxes) + 2 * MARGIN_MM
    height = max(back - front for _, _, front, back in boxes) + 2 * MARGIN_MM
    window_mm = (width, max(height, FLATTEST_PANEL * width))
    columns = _columns(cases, slices)
    figure, grid = _layout(len(cases), 1 + len(columns), window_mm)

    for row, (sample, index) in enumerate(zip(samples, slices, strict=True)):
        draw_anatomy(grid[row, 0], sample, index, window_mm)
        # En horizontal: en vertical no cabe cuando el corte es ancho y bajo, como en los hombros
        grid[row, 0].set_ylabel(
            f"{sample.patient_id}\ncorte {index}",
            fontsize=NORMAL,
            rotation="horizontal",
            ha="right",
            va="center",
            labelpad=2,
        )
    grid[0, 0].set_title("TC y contornos", fontsize=TITLE, pad=3)
    _add_legend(figure, samples, slices)

    for position, column in enumerate(columns, start=1):
        for axes, sample, index, volume in zip(
            grid[:, position], samples, slices, column.volumes, strict=True
        ):
            if volume is None:
                _leave_empty(axes)
            else:
                image = draw_map(
                    axes, sample, index, volume, column.top_gy, column.colors, window_mm
                )
        grid[0, position].set_title(column.title, fontsize=TITLE, pad=3)
        _add_bar(figure, grid[-1, position], image, column.exceeds)
    return figure


def _check(cases: Sequence[tuple[PatientSample, DosePrediction | None]]) -> None:
    if not cases:
        raise ValueError("no hay ningún paciente que dibujar")
    for sample, prediction in cases:
        if prediction is None:
            continue
        if prediction.patient_id != sample.patient_id:
            raise ValueError(
                f"la predicción es de {prediction.patient_id} y el paciente es {sample.patient_id}"
            )
        if prediction.mean_gy.shape != sample.ct.shape:
            raise ValueError(
                f"{sample.patient_id}: la rejilla de la predicción es {prediction.mean_gy.shape} "
                f"y la del paciente, {sample.ct.shape}"
            )


def _columns(
    cases: Sequence[tuple[PatientSample, DosePrediction | None]], slices: Sequence[int]
) -> list[_Column]:
    """Los mapas que tiene al menos un paciente, con su escala."""
    real = [sample.dose_gy for sample, _ in cases]
    predicted = [None if prediction is None else prediction.mean_gy for _, prediction in cases]
    std = [None if prediction is None else prediction.std_gy for _, prediction in cases]
    error = [
        None if dose is None or mean is None else np.abs(mean - dose)
        for dose, mean in zip(real, predicted, strict=True)
    ]
    columns = []
    for title, volumes, colors, top_gy in (
        ("Dosis real", real, DOSE_COLORS, DOSE_TOP_GY),
        ("Dosis predicha", predicted, DOSE_COLORS, DOSE_TOP_GY),
        ("Error absoluto", error, ERROR_COLORS, None),
        ("Incertidumbre (σ)", std, STD_COLORS, None),
    ):
        shown = [
            _plane(volume, index)[_plane(sample.possible_dose_mask, index)]
            for volume, index, (sample, _) in zip(volumes, slices, cases, strict=True)
            if volume is not None
        ]
        if shown:
            values = np.concatenate(shown)
            top_gy = _round_top(values) if top_gy is None else top_gy
            exceeds = bool(values.max(initial=0) > top_gy)
            columns.append(_Column(title, volumes, colors, top_gy, exceeds))
    return columns


def _round_top(values: NDArray[np.floating]) -> float:
    """Percentil 99 hacia arriba, hasta un número redondo: unos pocos vóxeles no fijan la escala."""
    top = np.percentile(values, 99) if values.size else 0
    return float(next((value for value in ROUND_TOPS_GY if value >= top), ROUND_TOPS_GY[-1]))


def _plane(volume: NDArray, index: int) -> NDArray:
    """Corte axial: las filas van de delante a atrás y las columnas, de derecha a izquierda."""
    if not 0 <= index < volume.shape[2]:
        raise ValueError(f"el corte {index} no existe: van de 0 a {volume.shape[2] - 1}")
    return volume[:, :, index]


def _extent(sample: PatientSample) -> tuple[float, float, float, float]:
    """Izquierda, derecha, abajo y arriba de la imagen, en mm. La fila 0 queda arriba."""
    rows, columns, _ = sample.ct.shape
    return 0, columns * sample.voxel_size_mm[1], rows * sample.voxel_size_mm[0], 0


def _region_box(sample: PatientSample, index: int) -> tuple[float, float, float, float]:
    """Rectángulo que ocupa la región válida: izquierda, derecha, delante y detrás, en mm."""
    region = _plane(sample.possible_dose_mask, index)
    if not region.any():
        region = np.ones_like(region)
    rows, columns = np.flatnonzero(region.any(axis=1)), np.flatnonzero(region.any(axis=0))
    height, width, _ = sample.voxel_size_mm
    return (
        columns[0] * width,
        (columns[-1] + 1) * width,
        rows[0] * height,
        (rows[-1] + 1) * height,
    )


def _frame(
    axes: Axes, sample: PatientSample, index: int, window_mm: tuple[float, float] | None
) -> None:
    """Centra el panel en el paciente y quita los ejes."""
    left, right, front, back = _region_box(sample, index)
    if window_mm is None:
        window_mm = (right - left + 2 * MARGIN_MM, back - front + 2 * MARGIN_MM)
    x, y = (left + right) / 2, (front + back) / 2
    axes.set(
        xlim=(x - window_mm[0] / 2, x + window_mm[0] / 2),
        ylim=(y + window_mm[1] / 2, y - window_mm[1] / 2),
        aspect="equal",
    )
    _clear(axes)


def _clear(axes: Axes) -> None:
    axes.set(xticks=[], yticks=[], facecolor="black")
    axes.spines[:].set_visible(False)


def _outline(
    axes: Axes,
    sample: PatientSample,
    plane: NDArray[np.bool_],
    color: str,
    width: float,
    halo: bool = True,
) -> None:
    """Dibuja el borde exacto de los vóxeles. `contour` lo cortaría en diagonal."""
    padded = np.pad(plane, 1)
    rows, columns = np.nonzero(padded[1:, 1:-1] != padded[:-1, 1:-1])
    across = np.stack([columns, rows, columns + 1, rows], axis=1)
    rows, columns = np.nonzero(padded[1:-1, 1:] != padded[1:-1, :-1])
    down = np.stack([columns, rows, columns, rows + 1], axis=1)
    height, step, _ = sample.voxel_size_mm
    edges = np.concatenate([across, down]).reshape(-1, 2, 2) * (step, height)
    if not len(edges):
        return
    if halo:
        axes.add_collection(
            LineCollection(edges, colors="black", linewidths=width + 0.8, capstyle="projecting")
        )
    axes.add_collection(
        LineCollection(edges, colors=color, linewidths=width, capstyle="projecting")
    )


def _halo(width: float = 1.2) -> list[withStroke]:
    """Borde negro para que el texto se lea sobre cualquier tejido."""
    return [withStroke(linewidth=width, foreground="black")]


def _draw_marks(axes: Axes) -> list[Text]:
    """Derecha (D) e izquierda (I) del paciente, y la escala. Devuelve los textos."""
    marks = [
        axes.text(
            x,
            0.97,
            side,
            transform=axes.transAxes,
            ha=align,
            va="top",
            fontsize=NORMAL,
            color="white",
            path_effects=_halo(),
        )
        for side, x, align in (("D", 0.03, "left"), ("I", 0.97, "right"))
    ]
    start, bottom = axes.get_xlim()[0] + MARGIN_MM / 2, axes.get_ylim()[0] - MARGIN_MM / 2
    end = start + SCALE_BAR_MM
    axes.plot([start, end], [bottom, bottom], color="white", linewidth=1.2, solid_capstyle="butt")
    length = axes.annotate(
        f"{SCALE_BAR_MM / 10:.0f} cm",
        (end, bottom),
        (2, -1),
        textcoords="offset points",
        va="bottom",
        fontsize=SMALL,
        color="white",
        path_effects=_halo(),
    )
    return [*marks, length]


def _write_names(axes: Axes, sample: PatientSample, index: int, texts: list[Text]) -> None:
    """Escribe el nombre de cada OAR junto a su contorno y lo aparta si pisa otro texto."""
    axes.apply_aspect()
    _, _, front, back = _region_box(sample, index)
    height, width, _ = sample.voxel_size_mm
    taken = [text.get_window_extent() for text in texts]
    for name in OARS:
        plane = _plane(sample.structures[name], index) if name in sample.structures else None
        if plane is None or not plane.any():
            continue
        rows = np.flatnonzero(plane.any(axis=1))
        # Hacia fuera del cuerpo: encima si está en la mitad de delante y debajo si no
        up = (rows.mean() + 0.5) * height < (front + back) / 2
        row = rows[0] if up else rows[-1]
        text = axes.annotate(
            ORGAN_NAMES[name],
            (
                (np.flatnonzero(plane[row]).mean() + 0.5) * width,
                (row if up else row + 1) * height,
            ),
            (0, 1.5 if up else -1.5),
            textcoords="offset points",
            ha="center",
            va="bottom" if up else "top",
            fontsize=SMALL,
            color="white",
            path_effects=_halo(),
        )
        _settle(text, taken, axes.get_window_extent(), up)
        taken.append(text.get_window_extent())


def _settle(text: Annotation, taken: Sequence[Bbox], panel: Bbox, up: bool) -> None:
    """Aparta un nombre de los demás textos: hacia fuera o, si no cabe en el panel, hacia dentro."""

    def move(pixels: float) -> None:
        text.xyann = (0, text.xyann[1] + pixels * 72 / text.figure.dpi)

    def avoid(upwards: bool) -> None:
        while hit := next((box for box in taken if text.get_window_extent().overlaps(box)), None):
            box = text.get_window_extent()
            move(hit.y1 - box.y0 + 1 if upwards else hit.y0 - box.y1 - 1)

    avoid(up)
    box = text.get_window_extent()
    outside = max(box.y1 - panel.y1, 0) if up else min(box.y0 - panel.y0, 0)
    if outside:
        move(-outside)
        avoid(not up)


def _layout(
    rows: int, columns: int, window_mm: tuple[float, float]
) -> tuple[Figure, NDArray[np.object_]]:
    """Rejilla de paneles con la forma de la ventana, y sitio debajo para las barras."""
    free = WIDTH - LEFT - RIGHT - (columns - 1) * GAP
    panel = min(free / columns, LARGEST_PANEL)
    height = panel * window_mm[1] / window_mm[0]
    total_width = LEFT + RIGHT + columns * panel + (columns - 1) * GAP
    total_height = TOP + BOTTOM + rows * height + (rows - 1) * GAP
    figure = Figure(figsize=(total_width, total_height), dpi=300)
    grid = figure.subplots(
        rows,
        columns,
        squeeze=False,
        gridspec_kw={
            "left": LEFT / total_width,
            "right": 1 - RIGHT / total_width,
            "top": 1 - TOP / total_height,
            "bottom": BOTTOM / total_height,
            "wspace": GAP / panel,
            "hspace": GAP / height,
        },
    )
    return figure, grid


def _leave_empty(axes: Axes) -> None:
    _clear(axes)
    axes.text(
        0.5,
        0.5,
        "no disponible",
        transform=axes.transAxes,
        ha="center",
        va="center",
        fontsize=NORMAL,
        color="#9c9c9c",
    )


def _add_bar(figure: Figure, panel: Axes, image: AxesImage, exceeds: bool) -> None:
    """Barra de color en Gy debajo de una columna. Termina en flecha si algún valor se sale."""
    width, height = figure.get_size_inches()
    box = panel.get_position()
    axes = figure.add_axes(
        (box.x0 + 0.06 / width, (BOTTOM - 0.12) / height, box.width - 0.12 / width, 0.06 / height),
        label="colorbar",
    )
    bar = figure.colorbar(
        image, cax=axes, orientation="horizontal", extend="max" if exceeds else "neither"
    )
    bar.outline.set_visible(False)
    bar.set_label("Gy", fontsize=NORMAL, color=GREY, labelpad=0.5)
    axes.tick_params(labelsize=5.5, length=2, width=0.5, colors=GREY, pad=1.5)


def _add_legend(figure: Figure, samples: Sequence[PatientSample], slices: Sequence[int]) -> None:
    """Nombra los PTV que aparecen en alguno de los cortes."""
    present = [
        name
        for name in TARGETS
        if any(
            name in sample.structures and sample.structures[name][:, :, index].any()
            for sample, index in zip(samples, slices, strict=True)
        )
    ]
    if not present:
        return
    width, height = figure.get_size_inches()
    figure.legend(
        [Line2D([], [], color=TARGET_COLORS[name], linewidth=1.6) for name in present],
        [TARGET_NAMES[name] for name in present],
        loc="center left",
        bbox_to_anchor=(LEFT / width, (BOTTOM - 0.13) / height),
        ncols=len(present),
        fontsize=5.5,
        frameon=False,
        borderaxespad=0,
        borderpad=0,
        handlelength=0.9,
        handletextpad=0.35,
        columnspacing=0.7,
    )
