"""T-013: *dose score* y *DVH score*, con los valores que da el código oficial de OpenKBP."""

import numpy as np
import pytest

from radoptima.contracts import DosePrediction, PatientAccuracy
from radoptima.evaluation.accuracy import (
    dvh_curve,
    dvh_metrics,
    evaluate_accuracy,
    summarize_accuracy,
)

# Calculados con `provided_code/dose_evaluation_class.py` (revisión ce625e62) para el paciente
# sintético de 128³ sin laringe y la predicción de `test_scores_match_the_official_code`
OFFICIAL_DOSE_SCORE = 1.53992
OFFICIAL_DVH_ERRORS = {
    "PTV70.D99": 4.97136,
    "PTV70.D95": 4.99401,
    "PTV70.D1": 5.9493,
    "PTV63.D99": 1.71002,
    "PTV63.D95": 1.92731,
    "PTV63.D1": 4.62032,
    "PTV56.D99": 1.71002,
    "PTV56.D95": 1.92731,
    "PTV56.D1": 4.62032,
    "Brainstem.mean": 1.00756,
    "Brainstem.D0.1cc": 2.11947,
    "SpinalCord.mean": 2.23841,
    "SpinalCord.D0.1cc": 3.59376,
    "RightParotid.mean": 2.17378,
    "RightParotid.D0.1cc": 3.50581,
    "LeftParotid.mean": 2.17378,
    "LeftParotid.D0.1cc": 3.50581,
    "Esophagus.mean": 1.3998,
    "Esophagus.D0.1cc": 2.61881,
    "Mandible.mean": 3.12022,
    "Mandible.D0.1cc": 4.46786,
}


def predict(sample, dose, **changes):
    fields = {"patient_id": sample.patient_id, "method": "deterministic", "n_samples": 1}
    return DosePrediction(**(fields | {"mean_gy": dose} | changes))


def test_scores_match_the_official_code(make_sample):
    sample = make_sample(size=128, missing=("Larynx",))
    dose = np.float32(0.9) * sample.dose_gy + sample.possible_dose_mask
    accuracy = evaluate_accuracy(sample, predict(sample, dose))
    assert accuracy.dose_score == pytest.approx(OFFICIAL_DOSE_SCORE, abs=2e-5)
    assert accuracy.dvh_errors == pytest.approx(OFFICIAL_DVH_ERRORS, abs=2e-5)


def test_perfect_prediction_scores_zero(sample):
    accuracy = evaluate_accuracy(sample, predict(sample, sample.dose_gy))
    assert accuracy.dose_score == 0
    assert accuracy.dvh_score == 0


def test_dose_score_is_the_mean_error_in_the_valid_region(sample):
    accuracy = evaluate_accuracy(
        sample, predict(sample, sample.dose_gy + sample.possible_dose_mask)
    )
    assert accuracy.dose_score == pytest.approx(1, abs=1e-5)


def test_missing_structures_are_not_evaluated(make_sample):
    sample = make_sample(missing=("PTV63", "Larynx"))
    names = evaluate_accuracy(sample, predict(sample, sample.dose_gy)).dvh_errors
    assert {name.split(".")[0] for name in names} == set(sample.structures)


def test_structures_count_whole_even_outside_the_valid_region(make_sample):
    # Media parótida fuera de la región: ahí la dosis es 0 y cuenta en la media
    organ = np.zeros((16, 16, 16), dtype=bool)
    organ[4:8, 4, 4] = True
    region = np.ones_like(organ)
    region[4:6] = False
    sample = make_sample(
        structures={"LeftParotid": organ}, possible_dose_mask=region, dose_gy=20.0 * region
    )
    assert dvh_metrics(sample.dose_gy, sample)["LeftParotid.mean"] == pytest.approx(10)


# 0,1 cm³ son 0,1 vóxeles de 10 mm (se usa 1) y 3,7 de 3 mm (se usan 4)
@pytest.mark.parametrize(("voxel_mm", "hottest_voxels"), [(10.0, 1), (3.0, 4)])
def test_hottest_volume_depends_on_the_voxel_size(make_sample, voxel_mm, hottest_voxels):
    organ = np.zeros((16, 16, 16), dtype=bool)
    organ[0, 0, :10] = True
    dose = np.zeros_like(organ, dtype=float)
    dose[0, 0, :10] = np.arange(10)
    sample = make_sample(structures={"Larynx": organ}, voxel_size_mm=(voxel_mm,) * 3)
    expected = np.percentile(np.arange(10), 100 - hottest_voxels * 10)
    assert dvh_metrics(dose, sample)["Larynx.D0.1cc"] == pytest.approx(expected)


def test_organ_smaller_than_the_hottest_volume_does_not_fail(make_sample):
    organ = np.zeros((16, 16, 16), dtype=bool)
    organ[0, 0, :2] = True
    sample = make_sample(structures={"Larynx": organ}, voxel_size_mm=(2, 2, 2))
    dose = np.where(organ, 5.0, 0)
    assert dvh_metrics(dose, sample)["Larynx.D0.1cc"] == 5


def test_cohort_dvh_score_pools_every_error():
    patients = [
        PatientAccuracy("pt_1", 2.0, {"Larynx.mean": 1.0, "PTV70.D1": 2.0, "PTV70.D99": 3.0}),
        PatientAccuracy("pt_2", 4.0, {"PTV70.D1": 6.0}),
    ]
    cohort = summarize_accuracy(patients)
    assert cohort.n_patients == 2
    assert cohort.dose_score == 3
    assert cohort.dvh_score == 3  # (1 + 2 + 3 + 6) / 4; la media de los dos pacientes sería 4
    assert cohort.dvh_errors == {"Larynx.mean": 1, "PTV70.D1": 4, "PTV70.D99": 3}


def test_wrong_patients_are_rejected(sample, make_sample):
    with pytest.raises(ValueError, match="es de pt_9, no de pt_0"):
        evaluate_accuracy(sample, predict(sample, sample.dose_gy, patient_id="pt_9"))
    with pytest.raises(ValueError, match="pt_0 no tiene dosis"):
        evaluate_accuracy(make_sample(dose_gy=None), predict(sample, sample.dose_gy))
    with pytest.raises(ValueError, match="No hay pacientes"):
        summarize_accuracy([])


def test_dvh_curve_matches_a_case_solved_by_hand():
    """Cuatro vóxeles de 10, 20, 30 y 40 Gy; el de 99 Gy no es de la estructura."""
    dose = np.array([10.0, 20, 30, 40, 99])
    curve = dvh_curve(dose, dose < 50, np.array([0, 10, 10.1, 40, 50]))

    np.testing.assert_allclose(curve, [100, 100, 75, 25, 0])


def test_dvh_curve_needs_a_structure():
    with pytest.raises(ValueError, match="no tiene vóxeles"):
        dvh_curve(np.ones(3), np.zeros(3, dtype=bool), np.arange(3))
