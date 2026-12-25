"""T-022: qué cambia cada perturbación, qué respeta y que los niveles están anidados."""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import yaml

from radoptima.contracts import OARS, TARGETS
from radoptima.data.perturbations import PERTURBATIONS, perturb

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "perturbation" / "default.yaml"
LEVELS = {"ct_noise": 100, "drop_oars": 2, "shift_targets": 12}


def same_masks(first, second, names):
    return all(np.array_equal(first.structures[name], second.structures[name]) for name in names)


def center_mm(sample, name):
    return np.argwhere(sample.structures[name]).mean(axis=0) * sample.voxel_size_mm


def test_configured_levels_match_the_code_and_increase():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert set(config) == set(PERTURBATIONS)
    assert all(levels == sorted(set(levels)) and levels[0] > 0 for levels in config.values())


@pytest.mark.parametrize("kind", PERTURBATIONS)
def test_reference_dose_and_region_never_change(sample, kind):
    changed = perturb(sample, kind, LEVELS[kind])
    np.testing.assert_array_equal(changed.dose_gy, sample.dose_gy)
    np.testing.assert_array_equal(changed.possible_dose_mask, sample.possible_dose_mask)
    assert (changed.patient_id, changed.voxel_size_mm) == (sample.patient_id, sample.voxel_size_mm)


@pytest.mark.parametrize("kind", PERTURBATIONS)
def test_level_zero_changes_nothing(sample, kind):
    assert perturb(sample, kind, 0) is sample


def test_noise_has_the_requested_strength_and_only_touches_the_ct(make_sample):
    sample = make_sample(size=32)
    changed = perturb(sample, "ct_noise", 100)
    noise = changed.ct - sample.ct
    assert noise.std() == pytest.approx(100, rel=0.02)
    assert abs(noise.mean()) < 2
    assert same_masks(changed, sample, sample.structures)


def test_noise_levels_are_nested(sample):
    weak, strong = (perturb(sample, "ct_noise", level).ct - sample.ct for level in (50, 200))
    np.testing.assert_allclose(strong, 4 * weak, atol=1e-2)


def test_dropped_organs_are_nested_and_targets_stay(sample):
    dropped = [
        set(perturb(sample, "drop_oars", level).missing_structures)
        for level in range(1, len(OARS) + 1)
    ]
    assert [len(names) for names in dropped] == list(range(1, len(OARS) + 1))
    assert all(small < large for small, large in pairwise(dropped))
    assert dropped[-1] == set(OARS)
    survivor = perturb(sample, "drop_oars", 3)
    assert same_masks(survivor, sample, survivor.structures)


def test_shift_moves_all_targets_together_by_the_requested_distance(make_sample):
    # Vóxeles de distinto tamaño: si se ignorara, la distancia en mm saldría mal
    sample = make_sample(size=48, voxel_size_mm=(2.0, 4.0, 3.0))
    changed = perturb(sample, "shift_targets", 12)
    moves = [center_mm(changed, name) - center_mm(sample, name) for name in TARGETS]
    np.testing.assert_allclose(moves[1], moves[0], atol=1e-9)
    np.testing.assert_allclose(moves[2], moves[0], atol=1e-9)
    assert moves[0][2] == 0
    assert np.hypot(*moves[0][:2]) == pytest.approx(12, abs=np.hypot(1.0, 2.0))
    assert same_masks(changed, sample, OARS)


def test_shift_keeps_its_direction_when_the_level_grows(make_sample):
    sample = make_sample(size=48, voxel_size_mm=(1.0, 1.0, 1.0))
    small, large = (
        center_mm(perturb(sample, "shift_targets", level), "PTV70") - center_mm(sample, "PTV70")
        for level in (4, 8)
    )
    assert small @ large / np.linalg.norm(small) / np.linalg.norm(large) > 0.97


def test_a_shifted_target_never_reappears_on_the_other_side(make_sample):
    sample = make_sample(size=32, voxel_size_mm=(1.0, 1.0, 1.0))
    for seed in range(12):
        changed = perturb(sample, "shift_targets", 11, seed=seed)
        target = changed.structures["PTV70"]
        assert (target <= sample.possible_dose_mask).all()
        spread = np.ptp(np.argwhere(target), axis=0)
        assert (spread <= np.ptp(np.argwhere(sample.structures["PTV70"]), axis=0)).all()


@pytest.mark.parametrize("kind", PERTURBATIONS)
def test_same_seed_repeats_and_each_patient_is_different(make_sample, kind):
    def fingerprint(patient, seed):
        sample = make_sample(size=32, patient_id=patient)
        changed = perturb(sample, kind, LEVELS[kind], seed=seed)
        return changed.ct.tobytes() + b"".join(
            name.encode() + mask.tobytes() for name, mask in changed.structures.items()
        )

    assert fingerprint("pt_1", 3) == fingerprint("pt_1", 3)
    assert len({fingerprint(f"pt_{number}", 3) for number in range(6)}) > 1
    assert len({fingerprint("pt_1", seed) for seed in range(6)}) > 1


@pytest.mark.parametrize(
    ("kind", "level", "message"),
    [
        ("blur", 1, "kind: «blur»"),
        ("ct_noise", -1, "negativo"),
        ("drop_oars", 1.5, "no se pueden borrar 1.5"),
        ("drop_oars", 6, "que tiene 5"),
        ("shift_targets", 500, "sale de la región válida"),
    ],
)
def test_impossible_levels_are_rejected(make_sample, kind, level, message):
    sample = make_sample(missing=("Larynx", "Esophagus"))
    with pytest.raises(ValueError, match=message):
        perturb(sample, kind, level)
