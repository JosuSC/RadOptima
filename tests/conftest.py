"""Casos sintéticos: diminutos, deterministas y sin datos reales."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from radoptima.domain.contracts import (
    Beam,
    Case,
    ClinicalCriterion,
    Prescription,
    Provenance,
    Structure,
)


@pytest.fixture
def case_fields() -> dict:
    """Campos válidos de un caso con 6 vóxeles, 4 beamlets y 2 haces."""
    dense = np.abs(np.random.default_rng(0).normal(size=(6, 4)))
    return {
        "case_id": "synthetic:001",
        "site": "prostate",
        "prescription": Prescription(dose_gy=60.0, fractions=30, target="PTV"),
        "structures": {
            "PTV": Structure("PTV", np.array([0, 1, 2]), 3.0, "PTV"),
            "Rectum": Structure("Rectum", np.array([3, 4]), 2.0, "RECTUM"),
        },
        "influence_matrix": csr_matrix(dense),
        "beams": (Beam(0, 0.0, 0.0, 0.0, 0, 2), Beam(1, 90.0, 0.0, 0.0, 2, 2)),
        "criteria": (ClinicalCriterion("Rectum", "V40Gy", 35.0),),
        "provenance": Provenance("synthetic", "1", "CC0", "tests"),
    }


@pytest.fixture
def case(case_fields: dict) -> Case:
    return Case(**case_fields)
