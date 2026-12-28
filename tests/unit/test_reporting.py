"""T-028: qué evaluaciones entran en el informe, y los números y dibujos de cada tabla y figura."""

from dataclasses import replace

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from radoptima.contracts import DosePrediction
from radoptima.evaluation.statistics import compare_paired
from radoptima.evaluation.uncertainty_quality import reference_coverage
from radoptima.reporting import figures, report
from radoptima.reporting.results import Cost, Evaluation, Results, choose_patients
from radoptima.reporting.tables import build_tables

matplotlib.use("Agg")

PATIENTS = [f"pt_{number}" for number in range(1, 11)]
ERRORS = np.array([2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 5.0, 6.0])
LEVELS = (0.5, 0.95)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def make_evaluation(method="mc_dropout", errors=ERRORS, scores=ERRORS / 4, **changes):
    """Diez pacientes con métricas elegidas a mano. A los dos primeros les falta la laringe."""
    table = pd.DataFrame(
        {
            "dose_score": errors,
            "dvh_score": 2 * np.asarray(errors),
            "dvh/PTV70.D95": 1.0,
            "dvh/Larynx.mean": [np.nan, np.nan, *[3.0] * 8],
        },
        index=pd.Index(PATIENTS, name="patient_id"),
    )
    curves = {}
    if method != "deterministic":
        table["score.body"] = scores
        table["score.structures"] = 2 * np.asarray(scores)
        table["spearman_voxel"] = np.linspace(0.1, 0.55, 10)
        table["ause"], table["random_ause"] = 0.2, 0.6
        for suffix, shift in (("", 0), (".targets", 0.1), (".oars", -0.1)):
            table[f"coverage_50{suffix}"] = 0.4 + shift
            table[f"coverage_95{suffix}"] = 0.8 + shift
            table[f"interval_width_50{suffix}"] = 1.0
            table[f"interval_width_95{suffix}"] = 3 + 10 * shift
        curves["reliability"] = pd.DataFrame(
            {
                "patient_id": ["pt_1", "pt_1", "pt_2", "pt_2"],
                "group": [1, 2, 1, 2],
                "std": [1.0, 3.0, 2.0, 4.0],
                "error": [1.0, 2.0, 2.0, 5.0],
            }
        )
        curves["rejection"] = pd.DataFrame(
            {
                "patient_id": ["pt_1", "pt_1", "pt_2", "pt_2"],
                "fraction": [0.0, 0.5, 0.0, 0.5],
                "error": [4.0, 3.0, 2.0, 1.0],
                "ideal": [4.0, 1.0, 2.0, 0.0],
            }
        )
    fields = {
        "run_id": f"eval_{method}",
        "method": method,
        "n_samples": 1 if method == "deterministic" else 30,
        "patients": table,
        "networks": ("red_0",),
        "cost": Cost(1, 10.0, 7.5, "RTX 4060", 0.5, 2.0, "RTX 4060"),
    }
    return Evaluation(**(fields | curves | changes))


def perturb(evaluation, level, growth, kind="ct_noise", patients=PATIENTS):
    """La misma evaluación con una entrada perturbada: solo quedan las puntuaciones."""
    table = growth * evaluation.patients.loc[patients, ["score.body", "score.structures"]]
    changes = {"perturbation": kind, "level": level, "patients": table}
    run_id = f"{evaluation.run_id}_{kind}_{level}"
    return replace(evaluation, run_id=run_id, rejection=None, reliability=None, **changes)


def make_results(*evaluations, split="validation", score="body"):
    return Results(
        split=split,
        evaluations=evaluations or (make_evaluation("deterministic"), make_evaluation()),
        score=score,
        levels=LEVELS,
        high_error_fraction=0.4,
        resamples=50,
    )


def table_of(results, name):
    return next(table for table in build_tables(results) if table.name == name)


# --- Qué evaluaciones entran


def test_models_are_named_and_ordered_as_in_the_guide():
    ensemble = make_evaluation("ensemble", n_samples=5, run_id="a")
    calibrated = replace(ensemble, calibration="conformal", run_id="b")
    results = make_results(
        make_evaluation("tta", n_samples=18), calibrated, ensemble, make_evaluation("deterministic")
    )

    assert [e.name for e in results.clean] == [
        "U-Net base",
        "Ensemble (M=5)",
        "Ensemble (M=5) + conformal",
        "TTA (K=18)",
    ]
    assert [e.name for e in results.methods] == ["Ensemble (M=5)", "TTA (K=18)"]
    assert results.recalibrated(ensemble) == [calibrated]
    assert calibrated.slug == "ensemble_5_conformal"
    assert results.baseline.slug == "deterministic"


def test_ensembles_of_different_size_are_different_models():
    small = make_evaluation("ensemble", n_samples=3, run_id="a")
    big = replace(small, n_samples=5, run_id="b")
    calibrated = replace(big, calibration="scaling", run_id="c")
    results = make_results(make_evaluation("deterministic"), small, big, calibrated)

    assert [e.n_samples for e in results.methods] == [3, 5]
    assert results.recalibrated(small) == []
    assert results.recalibrated(big) == [calibrated]


def test_repeated_evaluations_are_rejected():
    base, first = make_evaluation("deterministic"), make_evaluation(run_id="una")
    with pytest.raises(ValueError, match=r"MC Dropout \(T=30\): otra y una.*report\.runs"):
        make_results(base, first, replace(first, run_id="otra"))
    noisy = perturb(first, 50, 1)
    with pytest.raises(ValueError, match="ct_noise=50"):
        make_results(base, first, noisy, replace(noisy, run_id="otra"))


def test_a_model_always_has_the_same_networks():
    """Con otra red, el cambio de `σ` no se debería solo a la perturbación o a recalibrar."""
    base, method = make_evaluation("deterministic"), make_evaluation(networks=("a", "b"))
    noisy = perturb(method, 50, 2)
    assert make_results(base, method, replace(noisy, networks=("b", "a")))  # el orden no importa
    calibrated = replace(method, calibration="scaling", run_id="b")
    for other in (noisy, calibrated):
        with pytest.raises(ValueError, match=r"redes distintas.*report\.runs"):
            make_results(base, method, replace(other, networks=("a", "c")))


def test_the_baseline_and_the_same_patients_are_needed():
    with pytest.raises(ValueError, match="línea base"):
        make_results(make_evaluation())
    base, method = make_evaluation("deterministic"), make_evaluation()
    with pytest.raises(ValueError, match=r"mismos pacientes: pt_10$"):
        make_results(base, replace(method, patients=method.patients.iloc[:-1]))


def test_unknown_scores_are_rejected():
    with pytest.raises(ValueError, match="«head»"):
        make_results(score="head")
    method = make_evaluation()
    incomplete = replace(method, patients=method.patients.drop(columns="score.structures"))
    with pytest.raises(ValueError, match="no tiene la puntuación «structures»"):
        make_results(make_evaluation("deterministic"), incomplete, score="structures")


def test_patients_are_chosen_with_a_fixed_rule():
    """Mediana 2,9: pt_5 y pt_6 están igual de cerca y gana el primero.

    A pt_1 y pt_2 les falta la laringe, y pt_2 está más cerca de la mediana.
    """
    chosen = choose_patients(make_evaluation("deterministic"))
    expected = {"típico": "pt_5", "difícil": "pt_10", "estructuras faltantes": "pt_2"}
    assert chosen == expected
    assert list(chosen) == list(expected)


def test_a_patient_is_never_chosen_twice():
    """El de más error es también el único al que le falta algo."""
    base = make_evaluation("deterministic", errors=ERRORS[::-1])
    base.patients["dvh/Larynx.mean"] = [np.nan, *[3.0] * 9]
    everything = {f"dvh/{name}.x": 1.0 for name in ("PTV63", "PTV56", "Brainstem", "SpinalCord")}
    everything |= {f"dvh/{n}.x": 1.0 for n in ("RightParotid", "LeftParotid", "Esophagus")}
    base = replace(base, patients=base.patients.assign(**everything, **{"dvh/Mandible.x": 1.0}))
    assert choose_patients(base) == {"típico": "pt_5", "difícil": "pt_1"}


def test_a_perturbation_uses_the_same_patients_in_every_level():
    """`drop_oars` deja fuera a algunos pacientes: tampoco pueden contar en el nivel 0."""
    base, method, kept = make_evaluation("deterministic"), make_evaluation(), PATIENTS[3:]
    levels = [perturb(method, k, 1 + k, "drop_oars", kept) for k in (2, 1)]
    (series,) = make_results(base, method, *levels).perturbation_series()

    assert series.levels.tolist() == [0, 1, 2]
    expected = np.outer(ERRORS[3:] / 4, [1, 2, 3])
    np.testing.assert_allclose(series.scores, expected)

    other = perturb(method, 3, 4, "drop_oars", PATIENTS[2:])
    with pytest.raises(ValueError, match="mismos pacientes"):
        list(make_results(base, method, *levels, other).perturbation_series())


def test_a_perturbation_needs_the_clean_evaluation():
    results = make_results(make_evaluation("deterministic"), perturb(make_evaluation(), 50, 2))
    with pytest.raises(ValueError, match="falta la evaluación sin perturbar"):
        build_tables(results)


# --- Tablas


def test_summary_has_the_numbers_of_the_guide():
    table = table_of(make_results(), "summary")
    base, method = table.data.iloc[0], table.data.iloc[1]

    assert method["dose_score"] == pytest.approx(3.26)
    assert method["dose_score.sd"] == pytest.approx(np.std(ERRORS, ddof=1))
    # Todos los errores DVH juntos: 10 de 1 Gy y 8 de 3 Gy
    assert method["dvh_score"] == pytest.approx((10 * 1 + 8 * 3) / 18)
    assert method["dvh_score.sd"] == pytest.approx(2 * np.std(ERRORS, ddof=1))
    assert method["spearman_voxel"] == pytest.approx(0.325)
    assert method["spearman_voxel.low"] < 0.325 < method["spearman_voxel.high"]
    assert method["coverage_95"] == pytest.approx(0.8)
    assert method["coverage_95.reference"] == pytest.approx(reference_coverage(0.95, 30))
    assert method["spearman_patient"] == pytest.approx(1)
    assert method["auroc_high_error"] == pytest.approx(1)
    assert pd.isna(base["coverage_95"])

    shown = table.display.set_index("Modelo")
    assert shown.loc["U-Net base", "Dose score (Gy)"] == "3.26 ± 1.28"
    assert shown.loc["U-Net base", "AUROC"] == "—"
    assert shown.loc["MC Dropout (T=30)", "Cobertura 95 %"] == "80.0 % [80.0, 80.0 %]"
    assert shown.loc["MC Dropout (T=30)", "Entrenamiento (h)"] == "10.0"


def test_the_score_of_the_patients_can_be_chosen():
    method = make_evaluation()
    method.patients["score.structures"] = ERRORS[::-1]
    base = make_evaluation("deterministic")
    for score, expected in (("body", 1), ("structures", 0)):
        data = table_of(make_results(base, method, score=score), "summary").data
        assert data["auroc_high_error"].iloc[1] == pytest.approx(expected)


def test_a_recalibrated_method_should_reach_the_promised_coverage():
    method = make_evaluation("ensemble", n_samples=5)
    recalibrated = replace(method, calibration="conformal", run_id="b")
    results = make_results(make_evaluation("deterministic"), method, recalibrated)

    reference = table_of(results, "summary").data["coverage_95.reference"]
    assert reference.iloc[1] == pytest.approx(0.852, abs=1e-3)
    assert reference.iloc[2] == 0.95

    data = table_of(results, "calibration").data.set_index(["model", "zone", "level"])
    assert data.loc[("Ensemble (M=5)", "targets", 0.95), "coverage"] == pytest.approx(0.9)
    assert data.loc[("Ensemble (M=5)", "oars", 0.5), "coverage"] == pytest.approx(0.3)
    for zone, width in (("body", 3), ("targets", 4), ("oars", 2)):
        assert data.loc[("Ensemble (M=5)", zone, 0.95), "interval_width"] == pytest.approx(width)
    assert data.loc[("Ensemble (M=5) + conformal", "body", 0.5), "reference"] == 0.5


def test_comparison_pairs_the_patients_and_leaves_recalibrations_out():
    """Con los pacientes en otro orden, el resultado es el mismo."""
    better = ERRORS - np.linspace(0.1, 0.5, 10)
    method = make_evaluation(errors=better)
    shuffled = replace(method, patients=method.patients.iloc[::-1])
    recalibrated = replace(method, calibration="scaling", run_id="b")
    results = make_results(make_evaluation("deterministic"), shuffled, recalibrated)
    data = table_of(results, "comparison").data.set_index("metric")

    expected = compare_paired(better, ERRORS)
    assert len(data) == 2
    assert data.loc["dose_score", "median_difference"] == pytest.approx(-0.3)
    assert data.loc["dose_score", "effect_size"] == -1
    assert data.loc["dose_score", "p_value"] == pytest.approx(expected.p_value)
    assert data.loc["dvh_score", "median_difference"] == pytest.approx(-0.6)


def test_dvh_errors_only_count_patients_with_the_structure():
    table = table_of(make_results(), "dvh_errors")
    larynx = table.data.set_index("structure").loc["Larynx"]
    assert (larynx["n_patients"], larynx["U-Net base"]) == (8, 3)
    assert table.display["Estructura"].tolist() == ["PTV70", "Laringe"]


def test_an_unknown_cost_is_not_a_zero():
    method = make_evaluation(cost=Cost(1, training_hours=None, seconds_per_patient=0.0))
    results = make_results(make_evaluation("deterministic"), method)
    shown = table_of(results, "cost").display.set_index("Modelo")

    assert shown.loc["U-Net base", "Memoria al entrenar (GB)"] == "7.5"
    assert shown.loc["MC Dropout (T=30)", "Entrenamiento (h)"] == "—"
    assert shown.loc["MC Dropout (T=30)", "GPU de inferencia"] == "—"
    assert shown.loc["MC Dropout (T=30)", "Inferencia (s/paciente)"] == "0.0"


def test_perturbations_say_how_much_sigma_grows():
    method = make_evaluation()
    levels = [perturb(method, level, growth) for level, growth in ((50, 1.5), (100, 3))]
    table = table_of(
        make_results(make_evaluation("deterministic"), method, *levels), "perturbations"
    )

    assert table.data["level"].tolist() == [0, 50, 100]
    assert table.data["growth"].tolist() == pytest.approx([1, 1.5, 3])
    assert table.data["score"].tolist() == pytest.approx([0.815, 1.2225, 2.445])
    assert table.data["spearman"].tolist() == pytest.approx([1, 1, 1])
    assert table.display["Crecimiento en el nivel máximo"].tolist() == ["×3.00"]


def test_a_sigma_that_never_changes_has_no_trend():
    """Sin cambios no hay correlación, y un paciente así no debe estropear el informe."""
    method = make_evaluation()
    same, higher = perturb(method, 50, 1), perturb(method, 50, 1)
    higher.patients.loc["pt_1", "score.body"] *= 2
    base = make_evaluation("deterministic")

    table = table_of(make_results(base, method, same), "perturbations")
    assert table.data["spearman"].isna().all()
    assert table.display["Spearman σ–nivel"].tolist() == ["—"]
    table = table_of(make_results(base, method, higher), "perturbations")
    assert table.data["spearman"].tolist() == pytest.approx([1, 1])


def test_with_only_the_baseline_there_are_no_empty_tables():
    tables = build_tables(make_results(make_evaluation("deterministic")))
    assert [table.name for table in tables] == ["summary", "dvh_errors", "cost"]


# --- Figuras


def lines(ax):
    """Las líneas de un panel, por su nombre en la leyenda."""
    return {line.get_label(): np.column_stack(line.get_data()) for line in ax.get_lines()}


@pytest.fixture
def two_methods():
    """El ensemble se equivoca el doble que MC Dropout y está recalibrado de dos formas."""
    ensemble = make_evaluation("ensemble", errors=2 * ERRORS, n_samples=5)
    better = ensemble.patients.assign(coverage_50=0.5, coverage_95=0.95)
    return make_results(
        make_evaluation("deterministic"),
        make_evaluation(),
        ensemble,
        replace(ensemble, calibration="conformal", run_id="b", patients=better),
        replace(ensemble, calibration="scaling", run_id="c"),
    )


def test_each_method_has_its_patients_and_its_voxels(two_methods):
    fig = figures.plot_error_vs_uncertainty(two_methods)
    top, bottom = fig.axes[:2], fig.axes[2:]

    numbers = "Spearman 1.00 · AUROC 1.00"
    assert [ax.get_title() for ax in top] == [
        f"MC Dropout (T=30)\n{numbers}",
        f"Ensemble (M=5)\n{numbers}",
    ]
    for ax, scale in zip(top, (1, 2), strict=True):
        rest, worst = (points.get_offsets() for points in ax.collections)
        np.testing.assert_allclose(worst, np.column_stack([ERRORS / 4, scale * ERRORS])[6:])
        assert len(rest) == 6
    # Cada grupo es la media de los pacientes: (1+2)/2 y (3+4)/2 de σ, con error 1,5 y 3,5
    groups, ideal = (np.column_stack(line.get_data()) for line in bottom[0].get_lines())
    np.testing.assert_allclose(groups, [[1.5, 1.5], [3.5, 3.5]])
    np.testing.assert_allclose(ideal, [[0, 0], [3.5, 3.5 * np.sqrt(2 / np.pi)]])
    assert top[0].get_ylim() == top[1].get_ylim()


def test_calibration_compares_before_and_after(two_methods):
    fig = figures.plot_calibration(two_methods)
    axes = np.reshape(fig.axes, (3, 2))

    dropout, ensemble = lines(axes[0, 0]), lines(axes[0, 1])
    np.testing.assert_allclose(dropout["Sin recalibrar"], [[50, 40], [95, 80]])
    assert not [name for name in dropout if name.startswith("Recalibrado")]
    np.testing.assert_allclose(ensemble["Recalibrado: conformal"], [[50, 50], [95, 95]])
    np.testing.assert_allclose(ensemble["Recalibrado: escalado"], [[50, 40], [95, 80]])
    reference = ensemble["Método perfecto con esas muestras"][:, 1]
    np.testing.assert_allclose(reference, [100 * reference_coverage(k, 5) for k in LEVELS])
    np.testing.assert_allclose(lines(axes[1, 0])["Sin recalibrar"][:, 1], [50, 90])  # PTV
    assert [ax.get_ylabel().split("\n")[0] for ax in axes[:, 0]] == ["Cuerpo", "PTV", "Órganos"]


def assert_nothing_is_cut(fig):
    """Todas las líneas caben enteras en su panel."""
    for ax in fig.axes:
        (left, right), (bottom, top) = ax.get_xlim(), ax.get_ylim()
        for name, points in lines(ax).items():
            if name != "Al azar":  # `axhline` mide lo ancho de 0 a 1
                assert left <= points[:, 0].min() <= points[:, 0].max() <= right, name
            assert bottom <= points[:, 1].min() <= points[:, 1].max() <= top, name


def test_the_highest_curves_fit_wherever_they_are(two_methods):
    """Los paneles comparten el eje, y la curva más alta no siempre está en el primero."""
    methods = two_methods.methods
    high = [replace(methods[1], rejection=methods[1].rejection * [1, 1, 5, 5])]
    base = [two_methods.baseline, methods[0]]
    levels = [perturb(methods[0], 50, 1.1), perturb(high[0], 5, 9, "shift_targets")]
    results = make_results(*base, *high, *levels)

    assert_nothing_is_cut(figures.plot_error_vs_uncertainty(results))
    assert_nothing_is_cut(figures.plot_calibration(results))
    assert_nothing_is_cut(figures.plot_rejection(results))
    assert_nothing_is_cut(figures.plot_perturbations(results))


def test_rejection_averages_the_patients(two_methods):
    fig = figures.plot_rejection(two_methods)
    curves = lines(fig.axes[0])
    np.testing.assert_allclose(curves["Por incertidumbre"], [[0, 3], [50, 2]])
    np.testing.assert_allclose(curves["Ideal: por error real"], [[0, 3], [50, 0.5]])
    assert curves["Al azar"][:, 1].tolist() == [3, 3]


def test_dvh_curves_are_of_the_real_and_the_predicted_dose(make_sample):
    sample = make_sample(missing=("Larynx",))
    region = sample.possible_dose_mask
    flat = DosePrediction(
        patient_id=sample.patient_id, method="deterministic", n_samples=1, mean_gy=40.0 * region
    )
    fig = figures.plot_dvh([(sample, flat)], ["típico"])
    targets, organs = fig.axes

    assert len(targets.get_lines()) == 2 * 3
    assert len(organs.get_lines()) == 2 * 6  # sin la laringe
    real, predicted = targets.get_lines()[:2]
    assert (real.get_linestyle(), predicted.get_linestyle()) == ("-", "--")
    doses, volume = predicted.get_data()
    np.testing.assert_allclose(volume, np.where(doses <= 40, 100, 0))
    dose = sample.dose_gy[sample.structures["PTV70"]]
    doses, volume = real.get_data()
    middle = np.searchsorted(doses, np.median(dose))
    assert volume[0] == 100
    assert volume[middle] == pytest.approx(100 * np.mean(dose >= doses[middle]))
    assert "Laringe" not in [text.get_text() for text in fig.legends[0].get_texts()]


def test_dvh_curves_reach_zero_even_with_hot_spots(make_sample):
    sample = make_sample()
    hot = DosePrediction(
        patient_id=sample.patient_id,
        method="deterministic",
        n_samples=1,
        mean_gy=90.0 * sample.possible_dose_mask,
    )
    for ax in figures.plot_dvh([(sample, hot)], ["típico"]).axes:
        assert ax.get_xlim()[1] > 90
        assert all(line.get_ydata()[-1] == 0 for line in ax.get_lines())


def test_perturbations_have_a_panel_each(two_methods):
    dropout, ensemble = two_methods.methods
    levels = [perturb(dropout, 50, 2), perturb(ensemble, 50, 3)]
    levels += [perturb(ensemble, 5, 4, "shift_targets")]
    fig = figures.plot_perturbations(
        replace(two_methods, evaluations=(*two_methods.evaluations, *levels))
    )
    noise, shift = fig.axes

    mean = ERRORS.mean() / 4
    np.testing.assert_allclose(lines(noise)["MC Dropout (T=30)"], [[0, mean], [50, 2 * mean]])
    np.testing.assert_allclose(lines(noise)["Ensemble (M=5)"], [[0, mean], [50, 3 * mean]])
    assert list(lines(shift)) == ["Ensemble (M=5)"]
    assert "mm" in shift.get_xlabel()
    assert [text.get_text() for text in noise.get_xticklabels()] == ["0", "50"]
    colors = {line.get_label(): line.get_color() for line in noise.get_lines()}
    assert shift.get_lines()[0].get_color() == colors["Ensemble (M=5)"]


def test_two_ensembles_can_be_told_apart_in_every_panel():
    """El color dice el método y el trazo, cuántas muestras: el mismo en todos los paneles."""
    small = make_evaluation("ensemble", n_samples=3, run_id="a")
    big = replace(small, n_samples=5, run_id="b")
    levels = [perturb(small, 50, 2), perturb(big, 50, 3), perturb(big, 5, 2, "shift_targets")]
    fig = figures.plot_perturbations(
        make_results(make_evaluation("deterministic"), small, big, *levels)
    )
    noise, shift = ({k.get_label(): k for k in ax.get_lines()} for ax in fig.axes)

    small_line, big_line = noise["Ensemble (M=3)"], noise["Ensemble (M=5)"]
    assert small_line.get_color() == big_line.get_color()
    assert small_line.get_linestyle() != big_line.get_linestyle()
    assert shift["Ensemble (M=5)"].get_linestyle() == big_line.get_linestyle()


# --- El documento


def write(results, folder, warnings=()):
    report.write_report(results, lambda *_: None, folder, warnings, {"Commit": "`abc`"})
    return (folder / "report.md").read_text(encoding="utf-8")


def test_without_volumes_only_the_patients_are_missing(two_methods, tmp_path):
    text = write(two_methods, tmp_path / "informe", ["Un aviso"])

    drawn = sorted(path.name for path in (tmp_path / "informe/figures").iterdir())
    names = ["02_error_vs_uncertainty", "03_calibration", "04_rejection"]
    assert drawn == [f"{name}.{kind}" for name in names for kind in ("pdf", "png")]
    assert all(f"figures/{name}.png" in text for name in names)
    assert "No están los cortes ni las curvas DVH" in text
    assert "- Un aviso" in text
    assert "típico, `pt_5`" in text
    assert "`eval_ensemble`" in text
    tables = {path.stem for path in (tmp_path / "informe/tables").iterdir()}
    assert tables == {"summary", "comparison", "dvh_errors", "cost", "calibration"}


@pytest.mark.usefixtures("without_figures")
def test_the_report_warns_about_misleading_numbers(two_methods, tmp_path):
    assert "su cobertura es optimista" in write(two_methods, tmp_path / "a")
    assert "optimista" not in write(replace(two_methods, split="test"), tmp_path / "b")
    assert "no usa la red de la línea base" not in write(two_methods, tmp_path / "c")

    slow = Cost(1, 30.0, 7.5, "Tesla T4", 0.5, 2.0, "Tesla T4")
    other = make_evaluation(networks=("red_1",), cost=slow)
    text = write(make_results(make_evaluation("deterministic"), other), tmp_path / "d")
    assert "Se entrenó en GPU distintas (RTX 4060, Tesla T4)" in text
    assert "Se predijo en GPU distintas" in text
    assert "MC Dropout (T=30) no usa la red de la línea base" in text


@pytest.mark.usefixtures("without_figures")
def test_reports_are_never_mixed(two_methods, tmp_path):
    write(two_methods, tmp_path / "informe")
    with pytest.raises(FileExistsError):
        write(two_methods, tmp_path / "informe")


def test_nothing_is_left_if_the_tables_fail(tmp_path):
    results = make_results(make_evaluation("deterministic"), perturb(make_evaluation(), 50, 2))
    with pytest.raises(ValueError, match="sin perturbar"):
        write(results, tmp_path / "informe")
    assert not (tmp_path / "informe").exists()
