"""T-026: casos resueltos a mano y simulaciones con semilla fija."""

import numpy as np
import pytest
from scipy.stats import spearmanr

from radoptima.evaluation.statistics import (
    bootstrap_interval,
    compare_paired,
    compare_to_baseline,
    holm,
)


def test_holm_matches_a_case_solved_by_hand():
    # Ordenados: 0,005·4  0,01·3  0,03·2  0,04·1 (que no puede ser menor que el anterior)
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(holm([0.6, 0.7]), [1, 1])
    assert holm([]).size == 0


def test_all_patients_improving_gives_the_smallest_exact_p_value():
    result = compare_paired([1.0, 2.0, 3.0, 4.0, 5.0], [1.1, 2.2, 3.3, 4.4, 5.5])
    assert result.p_value == pytest.approx(2 / 2**5)
    assert result.effect_size == -1
    assert result.median_difference == pytest.approx(-0.3)
    assert result.n_patients == 5


def test_effect_size_matches_a_case_solved_by_hand():
    # Diferencias 1, -2, 3, 4: rangos a favor 1 + 3 + 4 y en contra 2, sobre un total de 10
    result = compare_paired([1, -2, 3, 4], [0, 0, 0, 0])
    assert result.effect_size == pytest.approx((8 - 2) / 10)


def test_identical_methods_show_no_difference():
    result = compare_paired([2.0, 3.0, 4.0], [2.0, 3.0, 4.0])
    assert (result.p_value, result.effect_size, result.median_difference) == (1, 0, 0)


def test_unchanged_patients_count_but_do_not_break_the_test():
    result = compare_paired([1, 2, 3, 4, 5, 9], [2, 3, 4, 5, 6, 9])
    assert result.n_patients == 6
    assert result.effect_size == -1


def test_every_method_is_compared_with_the_baseline_and_corrected():
    generator = np.random.default_rng(0)
    base = generator.normal(3, 0.5, 40)
    scores = {
        "deterministic": base,
        "ensemble": base - 0.3 + generator.normal(0, 0.1, 40),
        "tta": base + generator.normal(0, 0.1, 40),
    }
    results = compare_to_baseline(scores, "deterministic")
    assert list(results) == ["ensemble", "tta"]
    assert results["ensemble"].p_adjusted < 0.001
    assert results["ensemble"].median_difference == pytest.approx(-0.3, abs=0.05)
    assert results["ensemble"].p_adjusted == pytest.approx(2 * results["ensemble"].p_value)
    assert results["tta"].p_adjusted > 0.05


def test_false_positives_stay_near_five_percent():
    generator = np.random.default_rng(1)
    noise = generator.standard_t(3, size=(1000, 40))
    rate = np.mean([compare_paired(row, np.zeros(40)).p_value < 0.05 for row in noise])
    assert 0.03 < rate < 0.07


def test_interval_covers_the_true_value_about_95_percent_of_the_time():
    generator = np.random.default_rng(2)
    hits = [
        interval.low <= 10 <= interval.high
        for row in generator.normal(10, 2, size=(400, 40))
        for interval in [bootstrap_interval(np.mean, row, n_resamples=400)]
    ]
    assert 0.90 < np.mean(hits) < 0.98


def test_patients_are_resampled_together():
    values = np.random.default_rng(3).normal(size=30)
    interval = bootstrap_interval(
        lambda x, y: spearmanr(x, y).statistic, values, values**3, n_resamples=200
    )
    assert (interval.estimate, interval.low, interval.high) == pytest.approx((1, 1, 1))


def test_interval_is_repeatable_and_grows_with_the_level():
    values = np.random.default_rng(4).normal(size=40)
    narrow = bootstrap_interval(np.median, values, level=0.5, seed=7)
    wide = bootstrap_interval(np.median, values, level=0.95, seed=7)
    assert narrow == bootstrap_interval(np.median, values, level=0.5, seed=7)
    assert wide.low < narrow.low < narrow.estimate < narrow.high < wide.high


def positive_rate(labels):
    """Imita a un AUROC: no existe si en la muestra falta una de las dos clases."""
    return labels.mean() if 0 < labels.sum() < labels.size else np.nan


def test_rare_undefined_resamples_are_ignored_but_many_are_an_error():
    enough = np.repeat([1, 0], [8, 32])  # el 20 % de los 40 pacientes de validación
    interval = bootstrap_interval(positive_rate, enough)
    assert interval.low < 0.2 < interval.high
    with pytest.raises(ValueError, match="muy pocos casos"):
        bootstrap_interval(positive_rate, np.repeat([1, 0], [1, 39]))


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (([1, 2], [1, 2, 3]), "distinto número de pacientes"),
        (([], []), "no vacía"),
        (([1, np.nan], [1, 2]), "no son finitos"),
        (([[1, 2]], [[1, 2]]), "un valor por paciente"),
    ],
)
def test_invalid_data_is_rejected(data, message):
    with pytest.raises(ValueError, match=message):
        compare_paired(*data)
    with pytest.raises(ValueError, match=message):
        bootstrap_interval(lambda x, y: 0.0, *data)


def test_impossible_confidence_level_is_rejected():
    with pytest.raises(ValueError, match="level"):
        bootstrap_interval(np.mean, [1, 2, 3], level=95)
