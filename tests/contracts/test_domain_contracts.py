"""Invariantes de C1, C2 y C3."""

import dataclasses

import numpy as np
import pytest

from radoptima.domain.contracts import (
    Case,
    ClinicalCriterion,
    Objective,
    ObjectiveFunction,
    Prescription,
    Structure,
)


def test_valid_case_is_accepted_and_immutable(case):
    assert case.influence_matrix.shape == (6, 4)
    with pytest.raises(dataclasses.FrozenInstanceError):
        case.site = "lung"


def test_beamlets_must_match_matrix_columns(case_fields):
    case_fields["beams"] = case_fields["beams"][:1]
    with pytest.raises(ValueError, match="columnas"):
        Case(**case_fields)


@pytest.mark.parametrize("index", [-1, 6])
def test_voxels_must_be_inside_the_matrix(case_fields, index):
    broken = Structure("PTV", np.array([0, index]), 1.0, "PTV")
    case_fields["structures"] = {**case_fields["structures"], "PTV": broken}
    with pytest.raises(ValueError, match="fuera de la matriz"):
        Case(**case_fields)


def test_criteria_must_reference_known_structures(case_fields):
    case_fields["criteria"] = (ClinicalCriterion("Bladder", "Dmean", 40.0),)
    with pytest.raises(ValueError, match="Bladder"):
        Case(**case_fields)


def test_case_id_needs_its_dataset(case_fields):
    case_fields["case_id"] = "001"
    with pytest.raises(ValueError, match="case_id"):
        Case(**case_fields)


@pytest.mark.parametrize("metric", ["Dmax", "Dmean", "D95%", "D0.03cc", "V20Gy"])
def test_known_metrics_are_accepted(metric):
    assert ClinicalCriterion("PTV", metric, 1.0).metric == metric


@pytest.mark.parametrize("metric", ["D95", "V20", "dmax", "Dmean ", ""])
def test_unknown_metrics_are_rejected(metric):
    with pytest.raises(ValueError, match="Métrica"):
        ClinicalCriterion("PTV", metric, 1.0)


@pytest.mark.parametrize("weight", [0.0, -1.0, float("nan"), float("inf")])
def test_weights_must_be_finite_and_positive(weight):
    with pytest.raises(ValueError, match="peso"):
        Objective(ObjectiveFunction.QUADRATIC, weight, "Rectum")


def test_dose_is_required_only_when_it_makes_sense():
    assert Objective(ObjectiveFunction.QUADRATIC_OVER, 1.0, "PTV", dose=60.0).active
    with pytest.raises(ValueError, match="necesita"):
        Objective(ObjectiveFunction.QUADRATIC_OVER, 1.0, "PTV")
    with pytest.raises(ValueError, match="no admite"):
        Objective(ObjectiveFunction.QUADRATIC, 1.0, "Rectum", dose=10.0)


def test_only_smoothness_has_no_structure():
    assert Objective(ObjectiveFunction.SMOOTHNESS, 1.0).structure is None
    with pytest.raises(ValueError, match="sin estructura"):
        Objective(ObjectiveFunction.QUADRATIC, 1.0)
    with pytest.raises(ValueError, match="sin estructura"):
        Objective(ObjectiveFunction.SMOOTHNESS, 1.0, "PTV")


def test_dose_volume_objectives_are_not_optimizable():
    assert not {"dvh", "gEUD"} & {function.value for function in ObjectiveFunction}


def test_prescription_must_be_positive():
    with pytest.raises(ValueError, match="positivas"):
        Prescription(0.0, 30, "PTV")
