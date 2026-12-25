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
            "PTV": Structure(
                name="PTV",
                original_name="PTV",
                voxel_indices=np.array([0, 1, 2]),
                voxel_volumes_cc=np.array([1.0, 1.0, 1.0]),
                volume_cc=3.0,
                fraction_in_grid=1.0,
            ),
            # El segundo vóxel es del borde, y un cuarto del órgano queda sin calcular
            "Rectum": Structure(
                name="Rectum",
                original_name="RECTUM",
                voxel_indices=np.array([3, 4]),
                voxel_volumes_cc=np.array([1.0, 0.5]),
                volume_cc=2.0,
                fraction_in_grid=0.75,
            ),
        },
        "voxel_positions_mm": np.array([[10.0 * i, 0.0, 0.0] for i in range(6)]),
        "influence_matrix": csr_matrix(dense),
        "beams": (Beam(0, 0.0, 0.0, 0.0, 0, 2), Beam(1, 90.0, 0.0, 0.0, 2, 2)),
        "criteria": (ClinicalCriterion("Rectum", "V40Gy", 35.0),),
        "provenance": Provenance("synthetic", "1", "CC0", "tests"),
    }


@pytest.fixture
def case(case_fields: dict) -> Case:
    return Case(**case_fields)
