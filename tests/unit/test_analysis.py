"""Pruebas del análisis exploratorio de pacientes OpenKBP preparados."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from radoptima.contracts import STRUCTURES, PatientSample
from radoptima.contracts.storage import save_sample
from radoptima.data.analysis import (
    analyze_samples,
    iter_prepared_samples,
    save_exploratory_analysis,
)
from radoptima.entrypoints import cli
from radoptima.reporting import exploratory
from radoptima.reporting.exploratory import generate_exploratory_report

CONFIGS = str(Path(__file__).resolve().parents[2] / "configs")


def _known_patient(
    number: int, split: str, *, scale: float = 1.0, larynx: bool = True, depth_mm: float = 10
) -> PatientSample:
    """Paciente de 100 vóxeles de 2×5×10 mm (0,1 cm³), con dosis elegidas a mano.

    El PTV70 tiene 21 vóxeles con dosis de 0 a 20 Gy; la laringe, dos con 30 y 50 Gy. Fuera de la
    región válida, de 40 vóxeles, la dosis es 0.
    """
    shape = (4, 5, 5)
    dose, valid = np.zeros(100), np.arange(100) < 40
    dose[:21], dose[30], dose[31] = np.arange(21), 30, 50
    structures = {"PTV70": np.arange(100) < 21}
    if larynx:
        structures["Larynx"] = np.isin(np.arange(100), (30, 31))
    return PatientSample(
        patient_id=f"pt_{number}",
        split=split,
        ct=np.zeros(shape, dtype=np.float32),
        dose_gy=(scale * dose).reshape(shape).astype(np.float32),
        possible_dose_mask=valid.reshape(shape),
        structures={name: mask.reshape(shape) for name, mask in structures.items()},
        voxel_size_mm=(2.0, 5.0, depth_mm),
    )


@pytest.fixture
def known_analysis():
    """Tres pacientes de entrenamiento, uno de validación y uno de test."""
    return analyze_samples(
        [
            _known_patient(1, "train"),
            _known_patient(2, "train", scale=1.1, larynx=False),
            _known_patient(3, "train", scale=1.5, depth_mm=30),
            _known_patient(4, "validation", scale=1.6),
            _known_patient(5, "test"),
        ]
    )


@pytest.fixture
def figures(known_analysis, monkeypatch, tmp_path):
    """Las figuras del informe, sin guardarlas, para mirar lo que dibujan."""
    drawn = {}
    monkeypatch.setattr(
        exploratory, "_save_figure", lambda fig, path: drawn.__setitem__(path.name[:2], fig)
    )
    generate_exploratory_report(known_analysis, tmp_path)
    yield drawn
    exploratory.plt.close("all")


def test_the_metrics_of_a_known_patient(known_analysis):
    row = known_analysis.patient_metrics.set_index("patient_id").loc["pt_1"]

    assert row["valid_region_fraction"] == pytest.approx(0.4)
    assert row["dose_mean_gy"] == pytest.approx((210 + 30 + 50) / 40)
    assert row["dose_max_gy"] == pytest.approx(50)
    assert row["PTV70_volume_cc"] == pytest.approx(2.1)
    # El 95 % del volumen recibe al menos el percentil 5
    assert row["PTV70_d95_gy"] == pytest.approx(1)
    assert (row["PTV70_dmean_gy"], row["PTV70_dmax_gy"]) == pytest.approx((10, 20))
    assert (row["Larynx_dmean_gy"], row["Larynx_dmax_gy"]) == pytest.approx((40, 50))
    assert not row["Mandible_present"]
    assert pd.isna(row["Mandible_dmean_gy"])


def test_the_tables_summarise_the_known_patients(known_analysis):
    """Los tres de entrenamiento no son simétricos: la media y la mediana no coinciden."""
    dose = known_analysis.dose_distribution.set_index(["cohort", "metric"])
    assert dose.loc[("train", "max"), "median_gy"] == pytest.approx(55)
    assert dose.loc[("train", "max"), "mean_gy"] == pytest.approx(60)
    assert dose.loc[("all", "max"), "median_gy"] == pytest.approx(65)
    assert dose.loc[("train", "mean"), "patients"] == 3

    presence = known_analysis.structure_presence.set_index(["cohort", "structure"])
    assert presence.loc[("train", "Larynx"), "present_percent"] == pytest.approx(200 / 3)
    assert presence.loc[("all", "Larynx"), "present_percent"] == pytest.approx(80)
    assert presence.loc[("all", "Mandible"), "present_percent"] == 0

    structures = known_analysis.structure_dose.set_index(["cohort", "structure"])
    assert structures.loc[("train", "PTV70"), "median_d95_gy"] == pytest.approx(1.1)
    assert structures.loc[("train", "Larynx"), "median_dmean_gy"] == pytest.approx(50)
    assert structures.loc[("train", "Larynx"), "median_dmax_gy"] == pytest.approx(62.5)


def test_the_presence_figure_draws_the_percentages_of_each_split(figures):
    (axes,) = figures["01"].axes

    larynx = STRUCTURES.index("Larynx")
    widths = [bars[larynx].get_width() for bars in axes.containers]
    assert widths == pytest.approx([200 / 3, 100, 100])
    assert [text.get_text() for text in axes.get_legend().get_texts()] == [
        "Entrenamiento (n=3)",
        "Validación (n=1)",
        "Test (n=1)",
    ]
    assert axes.get_yticklabels()[larynx].get_text() == "Laringe"


@pytest.mark.parametrize(("figure", "groups"), [("02", 3), ("03", 3), ("04", 2)])
def test_the_histograms_can_be_compared(figures, figure, groups):
    """Mismos intervalos para todos, y cada grupo suma el 100 % de sus pacientes."""
    for axes in figures[figure].axes:
        histograms = [patch.get_data() for patch in axes.patches]
        if not histograms:
            assert axes.get_title() in {"PTV63", "PTV56"}  # no los tiene ningún paciente
            continue
        assert len(histograms) == groups
        for histogram in histograms:
            np.testing.assert_array_equal(histogram.edges, histograms[0].edges)
            assert histogram.values.sum() == pytest.approx(100)


def test_the_histogram_counts_each_patient_in_its_interval(figures):
    axes = figures["04"].axes[1]
    train = axes.patches[0].get_data()

    filled = np.flatnonzero(train.values)
    assert train.values[filled] == pytest.approx([100 / 3] * 3)
    for index, value in zip(filled, (50, 55, 75), strict=True):
        assert train.edges[index] - 1e-4 <= value <= train.edges[index + 1] + 1e-4


def test_the_dose_figure_draws_the_median_of_each_split(figures):
    targets, _, maximum = figures["05"].axes

    d95 = [bars.lines[0].get_xdata()[0] for bars in targets.containers]
    assert d95 == pytest.approx([1.1, 1.6])
    larynx_max = [bars.lines[0].get_xdata()[0] for bars in maximum.containers]
    assert larynx_max == pytest.approx([62.5, 80])


def test_the_report_writes_the_numbers_of_the_tables(known_analysis, tmp_path):
    generate_exploratory_report(known_analysis, tmp_path)

    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "| Laringe | 4 | 1 | 80.0% |" in report
    assert "| PTV70 | Entrenamiento | 3 | 2.10 |" in report
    assert "| Máxima | Entrenamiento | 3 | 55.00 |" in report


def test_the_report_says_what_the_data_show(known_analysis, tmp_path):
    """Las conclusiones salen de las tablas: con otros pacientes dirían otra cosa."""
    generate_exploratory_report(known_analysis, tmp_path)

    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Laringe es la estructura cuya presencia más cambia" in report
    assert "67 % en entrenamiento, 100 % en validación y 100 % en test" in report
    assert "Con solo 1 pacientes en validación" in report
    assert "menos de la mitad de los pacientes: PTV63 (0 %)" in report
    assert "PTV70 va de 2.1 a 6.3 cm³" in report


def test_analysis_reports_structure_counts_ptv_volume_and_omits_test_dose(make_sample):
    train = make_sample(seed=1, split="train", missing=("Larynx",))
    validation = make_sample(seed=2, split="validation")
    test = make_sample(seed=3, split="test")
    result = analyze_samples([train, validation, test])

    larynx = result.structure_presence.query("cohort == 'all' and structure == 'Larynx'").iloc[0]
    ptv70 = result.ptv_volumes.query("cohort == 'train' and ptv == 'PTV70'").iloc[0]
    test_dose = result.patient_metrics.query("split == 'test'").iloc[0]

    expected_volume = (
        np.count_nonzero(train.structures["PTV70"]) * np.prod(train.voxel_size_mm) / 1000
    )
    assert (larynx["present"], larynx["missing"], larynx["patients"]) == (2, 1, 3)
    assert ptv70["median_cc"] == pytest.approx(expected_volume)
    assert pd.isna(test_dose["dose_mean_gy"])
    assert pd.isna(test_dose["PTV70_d95_gy"])
    assert set(result.dose_distribution["cohort"]) == {"train", "validation", "all"}
    assert set(result.structure_dose["cohort"]) == {"train", "validation", "all"}


def test_patient_loader_does_not_read_test_dose(make_sample, tmp_path: Path):
    sample = make_sample(seed=4, split="test")
    save_sample(sample, tmp_path / "test" / "pt_4.npz")

    loaded = next(iter_prepared_samples(tmp_path, splits=("test",)))

    assert loaded.dose_gy is None
    assert loaded.patient_id == sample.patient_id
    assert np.array_equal(loaded.structures["PTV70"], sample.structures["PTV70"])


def test_patient_loader_rejects_unknown_splits(tmp_path: Path):
    with pytest.raises(ValueError, match="Particiones desconocidas"):
        list(iter_prepared_samples(tmp_path, splits=("unknown",)))


def test_analysis_saves_tables_and_five_result_figures(make_sample, tmp_path: Path):
    analysis = analyze_samples(
        [
            make_sample(seed=1, split="train"),
            make_sample(seed=2, split="validation"),
            make_sample(seed=3, split="test"),
        ]
    )
    table_paths = save_exploratory_analysis(analysis, tmp_path / "tables")
    report_paths = generate_exploratory_report(analysis, tmp_path)

    assert len(table_paths) == 5
    assert (tmp_path / "tables" / "patient_metrics.csv").is_file()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 5
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "no se lee ni se calcula dosis del conjunto de test" in report
    assert "Babier" in report
    assert report_paths["report.md"].is_file()


def _analyze(folder: Path):
    paths = [f"paths.{name}='{(folder / name).as_posix()}'" for name in ("data", "results")]
    return CliRunner().invoke(cli.app, ["analyze", "--config-dir", CONFIGS, *paths])


def test_analyze_command_reads_the_prepared_patients(tmp_path: Path):
    """Con pacientes guardados como los deja `prepare`, y sin sustituir ninguna función."""
    for number, split in enumerate(("train", "validation", "test")):
        sample = _known_patient(number, split)
        save_sample(sample, tmp_path / "data" / "processed" / split / f"pt_{number}.npz")

    result = _analyze(tmp_path)

    output = tmp_path / "results" / "exploratory_analysis"
    assert result.exit_code == 0, result.output
    assert len(list((output / "figures").glob("*.png"))) == 5
    table = pd.read_csv(output / "tables" / "patient_metrics.csv").set_index("split")
    assert len(table) == 3
    assert table.loc["train", "dose_max_gy"] == pytest.approx(50)
    assert pd.isna(table.loc["test", "dose_mean_gy"])


def test_analyze_command_explains_that_patients_are_missing(tmp_path: Path):
    result = _analyze(tmp_path)

    assert result.exit_code == 1
    assert "radoptima prepare" in result.output
    assert not (tmp_path / "results").exists()
