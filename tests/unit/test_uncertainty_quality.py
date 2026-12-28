"""T-023 (SPEC-011): casos resueltos a mano y simulaciones con semilla fija."""

from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from radoptima.contracts import DosePrediction
from radoptima.evaluation.accuracy import evaluate_accuracy
from radoptima.evaluation.uncertainty_quality import (
    auroc,
    evaluate_uncertainty,
    high_error,
    perturbation_response,
    reference_coverage,
    rejection_curve,
    reliability_curve,
    spearman,
    summarize_uncertainty,
    uncertainty_scores,
)

LEVELS = (0.5, 0.8, 0.9, 0.95)


def predict(sample, mean=50.0, std=2.0, **changes):
    """Predicción con `μ` y `σ` dadas, que valen 0 fuera de la región válida."""
    region = sample.possible_dose_mask
    fields = {"patient_id": sample.patient_id, "method": "mc_dropout", "n_samples": 30}
    return DosePrediction(**(fields | {"mean_gy": mean * region, "std_gy": std * region} | changes))


@pytest.fixture
def noisy(make_sample):
    """Paciente cuya dosis real sale de N(μ, σ), con una σ distinta en cada vóxel."""

    def build(seed=0, size=32, spread=1.0):
        generator = np.random.default_rng(seed)
        std = generator.uniform(0.5, 4, (size,) * 3)
        dose = 50 + spread * std * generator.standard_normal(std.shape)
        sample = make_sample(size=size, seed=seed, dose_gy=dose)
        return sample, predict(sample, std=std)

    return build


def test_spearman_matches_scipy_with_ties():
    generator = np.random.default_rng(0)
    first, second = generator.integers(0, 6, (2, 200))
    assert spearman(first, second) == pytest.approx(spearmanr(first, second).statistic)
    assert np.isnan(spearman(np.ones(5), np.arange(5)))


def test_auroc_matches_a_case_solved_by_hand():
    # Pares positivo-negativo: 2 gana a 1 y empata con 2; 3 gana a los dos. 3,5 de 4
    assert auroc([1, 2, 2, 3], [0, 0, 1, 1]) == pytest.approx(3.5 / 4)
    assert np.isnan(auroc([1, 2], [1, 1]))
    assert np.isnan(auroc([1, 2], [0, 0]))


def test_auroc_matches_scikit_learn_with_ties():
    generator = np.random.default_rng(3)
    score, positive = generator.integers(0, 6, 80), generator.random(80) < 0.2
    assert auroc(score, positive) == pytest.approx(roc_auc_score(positive, score))


def test_rejection_curve_matches_a_case_solved_by_hand():
    curve = rejection_curve([3, 1, 4, 2], [10, 1, 5, 4])
    half = np.flatnonzero(np.isclose(curve.fractions, 0.5))
    assert curve.error[0] == curve.ideal[0] == 5  # sin descartar nada, el error medio
    assert curve.error[half] == pytest.approx((1 + 4) / 2)  # quedan los dos más seguros
    curve = rejection_curve([1, 2, 3, 4], [10, 1, 5, 4])
    assert curve.error[half] == pytest.approx((10 + 1) / 2)
    assert curve.ideal[half] == pytest.approx((1 + 4) / 2)


def test_ause_goes_from_perfect_to_worse_than_random():
    error = np.random.default_rng(1).exponential(size=500)
    perfect, useless = rejection_curve(error**2, error), rejection_curve(np.ones(500), error)
    assert perfect.ause == pytest.approx(0, abs=1e-12)
    assert useless.ause == pytest.approx(useless.random_ause)
    assert useless.random_ause > 0
    assert rejection_curve(-error, error).ause > useless.ause


def test_ause_does_not_depend_on_the_size_of_the_error():
    generator = np.random.default_rng(2)
    uncertainty, error = generator.exponential(size=(2, 300))
    curve, scaled = rejection_curve(uncertainty, error), rejection_curve(uncertainty, 7 * error)
    assert scaled.ause == pytest.approx(curve.ause)


def test_reliability_curve_matches_a_case_solved_by_hand():
    curve = reliability_curve([4, 1, 3, 2], [5, 1, 3, 1], groups=2)

    np.testing.assert_allclose(curve.std, [1.5, 3.5])
    np.testing.assert_allclose(curve.error, [1, 4])


def test_ties_are_shared_between_the_groups():
    """Sin repartirlos, el error de cada grupo dependería del orden de los vóxeles."""
    curve = reliability_curve([1, 1, 1, 1, 7, 7], [0, 2, 4, 6, 10, 20], groups=3)

    np.testing.assert_allclose(curve.std, [1, 1, 7])
    np.testing.assert_allclose(curve.error, [3, 3, 15])


@pytest.mark.parametrize("size", [7, 1000])
def test_the_groups_average_the_total_error(size):
    generator = np.random.default_rng(0)
    std, error = generator.gamma(2, 1, size), generator.gamma(2, 1, size)
    curve = reliability_curve(std, error)

    assert curve.std.size == curve.error.size == 20
    assert curve.std.mean() == pytest.approx(std.mean())
    assert curve.error.mean() == pytest.approx(error.mean())
    assert np.all(np.diff(curve.std) >= -1e-12)


def test_with_a_perfect_sigma_the_error_of_a_group_is_80_percent_of_it():
    generator = np.random.default_rng(0)
    std = generator.uniform(1, 5, 200_000)
    curve = reliability_curve(std, np.abs(std * generator.standard_normal(std.size)))

    np.testing.assert_allclose(curve.error / curve.std, np.sqrt(2 / np.pi), rtol=0.03)


def test_ties_give_the_average_of_every_order():
    uncertainty, error = np.array([0.0, 0, 0, 0, 5]), np.array([3.0, 0, 1, 7, 4])
    curves = [
        rejection_curve([*order, 5], error).error  # deshace el empate de todas las formas
        for order in permutations([0.1, 0.2, 0.3, 0.4])
    ]
    curve = rejection_curve(uncertainty, error).error
    np.testing.assert_allclose(curve, np.mean(curves, axis=0))
    shuffled = np.array([4, 2, 0, 3, 1])
    np.testing.assert_allclose(rejection_curve(uncertainty[shuffled], error[shuffled]).error, curve)


@pytest.mark.parametrize(
    ("uncertainty", "error", "message"),
    [
        ([], [], "no vacía"),
        ([1, 2], [1], "distinto"),
        ([1, 2], [0, 0], "error es 0"),
        ([1, np.nan], [1, 2], "finitos"),
    ],
)
def test_invalid_rejection_curves_are_rejected(uncertainty, error, message):
    with pytest.raises(ValueError, match=message):
        rejection_curve(uncertainty, error)


def test_coverage_is_nominal_when_the_dose_follows_the_prediction(noisy):
    result = evaluate_uncertainty(*noisy(), LEVELS)
    for level in LEVELS:
        assert result.coverage["body"][level] == pytest.approx(level, abs=0.015)
    assert result.metrics["coverage_95"] == result.coverage["body"][0.95]


def test_interval_width_is_twice_the_margin(sample):
    result = evaluate_uncertainty(sample, predict(sample, std=2.0 + sample.dose_gy), LEVELS)
    region = sample.possible_dose_mask
    expected = 2 * 1.959964 * (2.0 + sample.dose_gy[region].astype(float)).mean()
    assert result.interval_width["body"][0.95] == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("n_samples", [3, 5, 18, 30])
def test_reference_coverage_matches_a_simulation(n_samples):
    generator = np.random.default_rng(n_samples)
    samples = generator.standard_normal((100_000, n_samples))
    error = np.abs(generator.standard_normal(100_000) - samples.mean(axis=1))
    for level, z in [(0.5, 0.674490), (0.95, 1.959964)]:
        simulated = np.mean(error <= z * samples.std(axis=1, ddof=1))
        assert reference_coverage(level, n_samples) == pytest.approx(simulated, abs=0.01)


def test_reference_coverage_needs_several_samples():
    with pytest.raises(ValueError, match="2 muestras"):
        reference_coverage(0.95, 1)


def test_scaling_the_uncertainty_only_changes_the_intervals(noisy):
    sample, prediction = noisy()
    scaled = replace(prediction, std_gy=prediction.std_gy * 2)  # 2: sin errores de redondeo
    before, after = (evaluate_uncertainty(sample, p, LEVELS) for p in (prediction, scaled))
    assert after.spearman_voxel == before.spearman_voxel
    assert after.rejection.ause == before.rejection.ause
    assert after.coverage["body"][0.5] > before.coverage["body"][0.5]
    assert after.interval_width["body"][0.5] == pytest.approx(
        2 * before.interval_width["body"][0.5]
    )


def test_conformal_quantiles_replace_the_normal_ones(sample):
    calibrated = predict(sample, calibration={"q_90": 3.0})
    result = evaluate_uncertainty(sample, _varied(calibrated), [0.9])
    std = calibrated.std_gy[sample.possible_dose_mask]
    assert result.interval_width["body"][0.9] == pytest.approx(2 * 3 * std.mean(), rel=1e-3)
    with pytest.raises(ValueError, match="q_95"):
        evaluate_uncertainty(sample, _varied(calibrated), [0.9, 0.95])


def test_sigma_scaling_keeps_the_normal_quantiles(sample):
    prediction = _varied(predict(sample))
    scaled = replace(prediction, calibration={"sigma_scale": 1.7})
    results = [evaluate_uncertainty(sample, p, LEVELS) for p in (prediction, scaled)]
    assert results[0].coverage == results[1].coverage


def test_only_the_valid_region_counts(make_sample):
    sample = make_sample()
    region = sample.possible_dose_mask
    outside = make_sample(dose_gy=np.where(region, sample.dose_gy, 60))
    results = [evaluate_uncertainty(s, _varied(predict(s)), LEVELS) for s in (sample, outside)]
    assert results[0].metrics == results[1].metrics
    assert results[0].n_voxels == region.sum()


def test_a_good_global_coverage_does_not_hide_a_bad_one_in_the_target(noisy):
    sample, prediction = noisy()
    targets = np.any([sample.structures[name] for name in ("PTV70", "PTV63", "PTV56")], axis=0)
    wrong = np.where(targets, sample.dose_gy + 40, sample.dose_gy)
    result = evaluate_uncertainty(replace(sample, dose_gy=wrong), prediction, LEVELS)
    assert result.coverage["body"][0.95] > 0.9
    assert result.coverage["targets"][0.95] < 0.01
    assert result.coverage["oars"][0.95] == pytest.approx(0.95, abs=0.04)
    assert result.metrics["coverage_95.targets"] == result.coverage["targets"][0.95]


def test_zones_without_structures_are_left_out(make_sample):
    sample = make_sample(missing=("PTV70", "PTV63", "PTV56"))
    result = evaluate_uncertainty(sample, _varied(predict(sample)), LEVELS)
    assert set(result.coverage) == {"body", "oars"}


def test_scores_are_the_mean_uncertainty(sample):
    region = sample.possible_dose_mask
    structures = np.any(list(sample.structures.values()), axis=0) & region
    scores = uncertainty_scores(sample, predict(sample, std=np.where(structures, 6.0, 1.0)))
    assert scores["structures"] == pytest.approx(6)
    assert scores["body"] == pytest.approx(1 + 5 * structures.sum() / region.sum())


def test_the_curve_starts_at_the_official_dose_score(noisy):
    sample, prediction = noisy()
    result = evaluate_uncertainty(sample, prediction, LEVELS)
    assert result.dose_score == evaluate_accuracy(sample, prediction).dose_score
    assert result.rejection.error[0] == pytest.approx(result.dose_score)
    assert 0.3 < result.spearman_voxel < 0.7  # el techo de una σ perfecta (SPEC-011, §8)


def test_wrong_inputs_are_explained(sample, make_sample):
    prediction = _varied(predict(sample))
    deterministic = predict(sample, n_samples=1, std_gy=None, method="deterministic")
    with pytest.raises(ValueError, match="deterministic no tiene incertidumbre"):
        evaluate_uncertainty(sample, deterministic, LEVELS)
    with pytest.raises(ValueError, match="es de pt_0, no de pt_1"):
        evaluate_uncertainty(make_sample(seed=1), prediction, LEVELS)
    with pytest.raises(ValueError, match="no tiene dosis"):
        evaluate_uncertainty(make_sample(dose_gy=None), prediction, LEVELS)
    with pytest.raises(ValueError, match="pt_0: Spearman no está definido"):
        evaluate_uncertainty(sample, predict(sample), LEVELS)
    with pytest.raises(ValueError, match=r"1\.5 no está entre 0 y 1"):
        evaluate_uncertainty(sample, prediction, [1.5])


def test_high_error_marks_the_worst_patients():
    marked = high_error([3, 9, 1, 8, 2, 7, 4, 5, 6, 0], 0.2)
    assert np.flatnonzero(marked).tolist() == [1, 3]
    assert high_error([1, 2, 3], 0.1).tolist() == [False, False, True]  # uno como mínimo
    with pytest.raises(ValueError, match="fracción"):
        high_error([1, 2, 3], 1)


def test_summary_describes_the_cohort(noisy):
    # Cada paciente se equivoca más que el anterior, y su σ media también es mayor
    patients = []
    for seed in range(12):
        sample, prediction = noisy(seed=seed, size=16, spread=1 + seed / 4)
        prediction = replace(prediction, std_gy=prediction.std_gy * np.float32(1 + seed / 10))
        patients.append(evaluate_uncertainty(sample, prediction, LEVELS))
    summary = summarize_uncertainty(patients, high_error_fraction=0.5, resamples=300)
    assert summary["spearman_patient.body"].estimate == pytest.approx(1, abs=0.05)
    assert summary["auroc_high_error.structures"].estimate == pytest.approx(1, abs=0.05)
    assert summary["ause_patient.body"].estimate == pytest.approx(0, abs=0.02)
    spearmans = [patient.spearman_voxel for patient in patients]
    assert summary["spearman_voxel"].estimate == pytest.approx(np.mean(spearmans))
    for interval in summary.values():
        assert interval.low <= interval.high
        assert interval.level == 0.95


def test_pooled_coverage_weights_patients_by_their_voxels(noisy):
    small, large = (evaluate_uncertainty(*noisy(size=size), LEVELS) for size in (16, 32))
    small = replace(small, coverage={"body": {0.95: 0.0}}, interval_width={}, scores={})
    large = replace(large, coverage={"body": {0.95: 1.0}}, interval_width={}, scores={})
    summary = summarize_uncertainty([small, large], high_error_fraction=0.5, resamples=50)
    assert summary["coverage_95"].estimate == pytest.approx(0.5)
    share = large.n_voxels / (small.n_voxels + large.n_voxels)
    assert summary["coverage_95.pooled"].estimate == pytest.approx(share)


def test_a_patient_without_a_zone_does_not_spoil_the_summary(noisy):
    patients = [evaluate_uncertainty(*noisy(seed=seed, size=16), LEVELS) for seed in range(9)]
    first = patients[0]
    coverage = {"body": first.coverage["body"]}
    scores = {"body": first.scores["body"]}
    patients[0] = replace(first, coverage=coverage, interval_width=coverage, scores=scores)
    summary = summarize_uncertainty(patients, high_error_fraction=0.5, resamples=50)
    others = [patient.coverage["targets"][0.95] for patient in patients[1:]]
    assert summary["coverage_95.targets"].estimate == pytest.approx(np.mean(others))
    assert np.isfinite(summary["spearman_patient.structures"].estimate)


def test_summary_needs_patients():
    with pytest.raises(ValueError, match="No hay pacientes"):
        summarize_uncertainty([], high_error_fraction=0.2)


def test_perturbation_response_tells_a_large_growth_from_a_tiny_one():
    base = np.array([[1.0], [4.0]])
    tiny = perturbation_response([0, 1, 2], base * [1, 1.01, 1.02])
    large = perturbation_response([0, 1, 2], base * [1, 2, 3])
    np.testing.assert_allclose(tiny.spearman, [1, 1])
    np.testing.assert_allclose(large.spearman, [1, 1])
    np.testing.assert_allclose(tiny.growth[:, -1], [1.02, 1.02])
    np.testing.assert_allclose(large.growth, [[1, 2, 3], [1, 2, 3]])
    assert perturbation_response([0, 1, 2], [[3, 2, 1]]).spearman[0] == pytest.approx(-1)


@pytest.mark.parametrize(
    ("levels", "scores", "message"),
    [
        ([1, 2], [[1, 2]], "nivel 0"),
        ([0, 1], [[1, 2, 3]], "niveles"),
        ([0, 1], [[0, 2]], "mayor que 0"),
    ],
)
def test_invalid_perturbation_curves_are_rejected(levels, scores, message):
    with pytest.raises(ValueError, match=message):
        perturbation_response(levels, scores)


def _varied(prediction):
    """La misma predicción con una σ que cambia un poco: con una constante no hay Spearman."""
    ramp = np.linspace(0.999, 1.001, prediction.std_gy.size).reshape(prediction.std_gy.shape)
    return replace(prediction, std_gy=prediction.std_gy * ramp)
