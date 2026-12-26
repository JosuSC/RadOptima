"""T-024 (SPEC-012): casos resueltos a mano y pacientes simulados con semilla fija."""

from dataclasses import replace

import numpy as np
import pytest

from radoptima.contracts import DosePrediction
from radoptima.evaluation.uncertainty_quality import auroc, evaluate_uncertainty, high_error
from radoptima.uncertainty import Conformal, SigmaScaling
from radoptima.uncertainty.recalibration import covering_factor

LEVELS = (0.5, 0.8, 0.9, 0.95)
OFFSET = 0.1
METHODS = [
    pytest.param(SigmaScaling(level=0.95, sigma_offset=OFFSET), id="scaling"),
    pytest.param(Conformal(levels=LEVELS, sigma_offset=OFFSET), id="conformal"),
]


@pytest.fixture
def cohort(make_sample):
    """Pacientes con `μ` y `σ` de `n_samples` predicciones. `σ` se queda corta, y más en unos.

    `zeros` es la fracción de vóxeles donde todas las predicciones valen 0 y la dosis real, no.
    """

    def build(count, first=0, n_samples=3, zeros=0.0, split="validation"):
        predictions, samples = [], []
        for seed in range(first, first + count):
            generator = np.random.default_rng(seed)
            shape = (16,) * 3
            spread = generator.uniform(0.5, 4, shape)
            draws = 50 + spread * generator.standard_normal((n_samples, *shape))
            error = 1.5 * np.exp(0.25 * generator.standard_normal())
            dose = 50 + error * spread * generator.standard_normal(shape)
            clipped = generator.random(shape) < zeros
            draws[:, clipped] = 0
            dose[clipped] = np.abs(generator.normal(0, 0.3, np.count_nonzero(clipped)))
            sample = make_sample(seed=seed, split=split, dose_gy=dose)
            samples.append(sample)
            predictions.append(_prediction(sample, draws.mean(0), draws.std(0, ddof=1), n_samples))
        return predictions, samples

    return build


@pytest.fixture
def exact(make_sample):
    """Un paciente por cada valor de `ratios`: su error es siempre ese número de `σ + σ₀`."""

    def build(*ratios):
        predictions, samples = [], []
        for seed, ratio in enumerate(ratios):
            std = np.full((16,) * 3, 1.9)
            sample = make_sample(seed=seed, split="validation", dose_gy=50 + ratio * (std + OFFSET))
            samples.append(sample)
            predictions.append(_prediction(sample, np.full(std.shape, 50.0), std))
        return predictions, samples

    return build


def test_factor_matches_a_case_solved_by_hand():
    small, large = [1, 2, 3, 4], [10, 20]
    residuals = [np.array(values, dtype=np.float32) for values in (small, large)]
    # Cada paciente pesa la mitad: con k = 4 se cubre todo el primero y nada del segundo
    assert covering_factor(residuals, 0.25) == 2
    assert covering_factor(residuals, 0.5) == 4
    assert covering_factor(residuals, 0.75) == 10
    assert covering_factor(residuals, 1) == 20


def test_factor_matches_sorting_every_voxel():
    generator = np.random.default_rng(0)
    sizes = generator.integers(50, 5000, 12)
    residuals = [np.sort(generator.exponential(2, n).astype(np.float32)) for n in sizes]
    values = np.concatenate(residuals)
    order = np.argsort(values)
    weights = np.concatenate([np.full(n, 1 / n / len(sizes)) for n in sizes])[order]
    for coverage in LEVELS:
        expected = values[order][np.searchsorted(np.cumsum(weights), coverage)]
        assert covering_factor(residuals, coverage) == expected


def test_large_patients_weigh_the_same():
    generator = np.random.default_rng(0)
    first, second = (np.sort(generator.exponential(s, 500)).astype(np.float32) for s in (1, 5))
    ten_times = np.repeat(first, 10)
    assert covering_factor([ten_times, second], 0.9) == covering_factor([first, second], 0.9)


def test_factor_is_zero_when_there_is_no_error():
    assert covering_factor([np.array([0, 0, 1], dtype=np.float32)], 0.5) == 0


def test_conformal_corrects_for_the_number_of_patients(exact):
    method = Conformal(levels=(0.5, 0.8), sigma_offset=OFFSET).fit(*exact(1, 2, 3, 4))
    # Con 4 pacientes se busca un 62,5 % y un 100 %, en lugar de un 50 % y un 80 %
    assert method.calibration["q_50"] == pytest.approx(3)
    assert method.calibration["q_80"] == pytest.approx(4)
    assert method.calibration["sigma_offset"] == OFFSET


def test_conformal_needs_enough_patients_for_the_level(cohort):
    method = Conformal(levels=LEVELS, sigma_offset=OFFSET)
    with pytest.raises(ValueError, match="al menos 19 pacientes y hay 18"):
        method.fit(*cohort(18))
    assert np.isfinite(method.fit(*cohort(19)).calibration["q_95"])


def test_scaling_reaches_its_level_in_validation(cohort):
    predictions, samples = cohort(40)
    method = SigmaScaling(level=0.95, sigma_offset=OFFSET).fit(predictions, samples)
    assert _coverage(method, predictions, samples)[0.95] == pytest.approx(0.95, abs=1e-3)
    assert set(method.calibration) == {"sigma_scale", "sigma_offset"}


@pytest.mark.parametrize("n_samples", [3, 30])
def test_conformal_covers_new_patients_at_every_level(cohort, n_samples):
    # La garantía es una media, también sobre los pacientes con los que se ajusta: varias rondas.
    # Con 300 da 51, 82, 92 y 97 %; con las 5 de aquí oscila hasta 1 punto, y menos al 95 %
    rounds = []
    for first in range(0, 400, 80):
        method = Conformal(levels=LEVELS, sigma_offset=OFFSET)
        method = method.fit(*cohort(40, first, n_samples))
        coverage = _coverage(method, *cohort(40, first + 40, n_samples, split="test"))
        rounds.append([coverage[level] for level in LEVELS])
    average = np.mean(rounds, axis=0)
    assert (average >= np.subtract(LEVELS, 0.02)).all(), average
    assert (average <= np.add(LEVELS, 0.05)).all(), average  # tampoco cubre de más
    assert average[-1] > 0.96  # sin la corrección se quedaría en el 95 %


def test_the_offset_makes_voxels_without_uncertainty_coverable(cohort):
    predictions, samples = cohort(40, zeros=0.1)
    method = Conformal(levels=LEVELS, sigma_offset=OFFSET).fit(predictions, samples)
    assert method.zero_std_fraction == pytest.approx(0.1, abs=0.01)
    assert _coverage(method, predictions, samples)[0.95] >= 0.95
    with pytest.raises(ValueError, match="sigma_offset"):
        Conformal(levels=LEVELS, sigma_offset=0).fit(predictions, samples)


@pytest.mark.parametrize("method", METHODS)
def test_recalibrating_only_changes_the_intervals(cohort, method):
    predictions, samples = cohort(20, zeros=0.05)
    method = method.fit(predictions, samples)
    before, after = [], []
    for prediction, sample in zip(predictions, samples, strict=True):
        original = prediction.std_gy.copy()
        recalibrated = method.transform(prediction, sample.possible_dose_mask)
        np.testing.assert_array_equal(prediction.std_gy, original)
        assert prediction.calibration is None
        np.testing.assert_array_equal(recalibrated.mean_gy, prediction.mean_gy)
        assert not recalibrated.std_gy[~sample.possible_dose_mask].any()  # C3
        assert recalibrated.calibration == method.calibration
        before.append(evaluate_uncertainty(sample, prediction, LEVELS))
        after.append(evaluate_uncertainty(sample, recalibrated, LEVELS))
    for old, new in zip(before, after, strict=True):
        assert new.spearman_voxel == pytest.approx(old.spearman_voxel, abs=1e-6)
        assert new.rejection.ause == pytest.approx(old.rejection.ause, abs=1e-6)
        assert new.interval_width["body"][0.95] > old.interval_width["body"][0.95]
    failed = high_error([patient.dose_score for patient in before], 0.2)
    scores = [[patient.scores["body"] for patient in patients] for patients in (before, after)]
    assert auroc(scores[1], failed) == auroc(scores[0], failed)


def test_patients_can_be_read_one_at_a_time(cohort):
    predictions, samples = cohort(3)
    method = SigmaScaling(level=0.95, sigma_offset=OFFSET)
    assert method.fit(iter(predictions), iter(samples)) == method.fit(predictions, samples)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    ("on_sample", "on_prediction", "message"),
    [
        ({"split": "test"}, {}, "validación"),
        ({"split": "train"}, {}, "validación"),
        ({"dose_gy": None}, {}, "dosis de referencia"),
        ({}, {"std_gy": None, "n_samples": 1}, "no tiene incertidumbre"),
        ({}, {"calibration": {"q_95": 3.0}}, "ya está recalibrada"),
        ({}, {"patient_id": "pt_99"}, "pt_99"),
    ],
)
def test_wrong_patients_are_rejected(cohort, method, on_sample, on_prediction, message):
    predictions, samples = cohort(20)
    samples[7] = replace(samples[7], **on_sample)
    predictions[7] = replace(predictions[7], **on_prediction)
    with pytest.raises(ValueError, match=message):
        method.fit(predictions, samples)


@pytest.mark.parametrize("method", METHODS)
def test_mistakes_are_explained(cohort, method):
    (prediction, *_), (sample, *_) = cohort(1)
    region = sample.possible_dose_mask
    with pytest.raises(ValueError, match="fit"):
        method.transform(prediction, region)
    with pytest.raises(ValueError, match="No hay pacientes"):
        method.fit([], [])
    fitted = method.fit(*cohort(20))
    with pytest.raises(ValueError, match="ya está recalibrada"):
        fitted.transform(fitted.transform(prediction, region), region)
    with pytest.raises(ValueError, match="no tiene incertidumbre"):
        fitted.transform(replace(prediction, std_gy=None, n_samples=1), region)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: SigmaScaling(level=1, sigma_offset=OFFSET), "entre 0 y 1"),
        (lambda: Conformal(levels=(0.5, 95), sigma_offset=OFFSET), "entre 0 y 1"),
        (lambda: Conformal(levels=(), sigma_offset=OFFSET), "niveles"),
        (lambda: SigmaScaling(level=0.95, sigma_offset=-0.1), "sigma_offset"),
    ],
)
def test_wrong_options_are_rejected(build, message):
    with pytest.raises(ValueError, match=message):
        build()


def _prediction(sample, mean, std, n_samples=30):
    region = sample.possible_dose_mask
    return DosePrediction(
        patient_id=sample.patient_id,
        method="mc_dropout",
        n_samples=n_samples,
        mean_gy=mean * region,
        std_gy=std * region,
    )


def _coverage(method, predictions, samples):
    """Cobertura media de los pacientes una vez recalibrados, medida con las métricas de T-023."""
    coverages = [
        evaluate_uncertainty(
            sample, method.transform(prediction, sample.possible_dose_mask), LEVELS
        ).coverage["body"]
        for prediction, sample in zip(predictions, samples, strict=True)
    ]
    return {level: np.mean([coverage[level] for coverage in coverages]) for level in LEVELS}
