"""T-010: tensor de entrada y aumento de datos."""

from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import ndimage

from radoptima.data import augmentation
from radoptima.data.augmentation import AugmentationSettings, TrainingCase, augment
from radoptima.data.tensors import TensorSpec, build_input, build_target, restore_dose

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
ALWAYS = AugmentationSettings(
    probability=1, flip_lr=True, flip_si=True, rotation_deg=20, translation_vox=3
)
OFF = AugmentationSettings(
    probability=1, flip_lr=False, flip_si=False, rotation_deg=0, translation_vox=0
)


@pytest.fixture
def spec():
    config = yaml.safe_load((CONFIGS / "dataset" / "openkbp.yaml").read_text(encoding="utf-8"))
    return TensorSpec(**{field.name: config[field.name] for field in fields(TensorSpec)})


def make_case(sample, spec):
    mask = sample.possible_dose_mask[np.newaxis]
    return TrainingCase(build_input(sample, spec), build_target(sample, spec), mask)


def test_channels_follow_the_contract(make_sample, spec):
    sample = make_sample(missing=("PTV63", "Larynx"))
    inputs = build_input(sample, spec)
    assert inputs.shape == (9, 16, 16, 16)
    assert inputs.dtype == np.float32
    np.testing.assert_allclose(inputs[0], sample.ct.clip(0, 4095) / 4095, rtol=1e-6)
    assert np.unique(inputs[1]).tolist() == pytest.approx([0, 56 / 70, 1])
    assert (inputs[1][sample.structures["PTV56"]] == np.float32(56 / 70)).all()
    for channel, name in enumerate(spec.oars, start=2):
        expected = sample.structures.get(name, np.zeros_like(sample.possible_dose_mask))
        np.testing.assert_array_equal(inputs[channel], expected)
    assert not inputs[spec.channel_of("Larynx")].any()


def test_ct_is_clipped(make_sample, spec):
    ct = np.full((16, 16, 16), 30000.0)
    ct[0] = -50
    channel = build_input(make_sample(ct=ct), spec)[0]
    assert (channel[0] == 0).all()
    assert (channel[1:] == 1).all()


def test_highest_prescription_wins_where_targets_touch(sample, make_sample, spec):
    structures = dict(sample.structures)
    structures["PTV56"] = structures["PTV56"] | structures["PTV70"]
    inputs = build_input(make_sample(structures=structures), spec)
    assert (inputs[1][sample.structures["PTV70"]] == 1).all()


def test_dose_survives_the_round_trip(sample, spec):
    target = build_target(sample, spec)
    assert target.shape == (1, 16, 16, 16)
    assert target.max() <= 1
    np.testing.assert_allclose(restore_dose(target[0], sample, spec), sample.dose_gy, rtol=1e-6)


def test_restored_dose_is_never_negative_and_stays_inside_the_region(sample, spec):
    output = np.where(np.arange(16) % 2, 0.5, -0.5) * np.ones((16, 16, 1), np.float32)
    dose = restore_dose(output, sample, spec)
    assert set(np.unique(dose)) == {0, 35}
    assert not dose[~sample.possible_dose_mask].any()


def test_patient_without_dose_has_no_target(make_sample, spec):
    with pytest.raises(ValueError, match="pt_0 no tiene dosis"):
        build_target(make_sample(dose_gy=None), spec)


def test_mirror_swaps_the_parotids(sample, spec):
    inputs = build_input(sample, spec)
    mirrored = augmentation.mirror_input(inputs, spec)
    right, left = spec.channel_of("RightParotid"), spec.channel_of("LeftParotid")
    np.testing.assert_array_equal(mirrored[right], inputs[left][:, ::-1])
    np.testing.assert_array_equal(mirrored[left], inputs[right][:, ::-1])
    cord = spec.channel_of("SpinalCord")
    np.testing.assert_array_equal(mirrored[cord], inputs[cord][:, ::-1])
    np.testing.assert_array_equal(augmentation.mirror_input(mirrored, spec), inputs)


def make_random_case():
    # El paciente sintético es casi simétrico de cabeza a pies: no notaría algunos fallos
    generator = np.random.default_rng(0)
    inputs = generator.random((9, 6, 6, 6), dtype=np.float32)
    target = generator.random((1, 6, 6, 6), dtype=np.float32)
    return TrainingCase(inputs, target, generator.random((1, 6, 6, 6)) > 0.5)


def test_superior_inferior_flip_reverses_the_slices_and_keeps_the_channels(spec):
    case = make_random_case()
    flipped = augment(case, spec, replace(OFF, flip_si=True), np.random.default_rng(0))
    for volume, original in zip(flipped, case, strict=True):
        np.testing.assert_array_equal(volume, original[..., ::-1])


def test_each_flip_is_drawn_on_its_own(spec):
    case = make_random_case()
    settings = replace(OFF, probability=0.5, flip_lr=True, flip_si=True)
    results = [augment(case, spec, settings, np.random.default_rng(s)).target for s in range(40)]
    for axes in ((), (-2,), (-1,), (-2, -1)):
        assert any(np.array_equal(target, np.flip(case.target, axes)) for target in results)


@pytest.mark.parametrize("angle", [-33, 5, 90])
def test_rotation_matches_scipy(angle):
    volume = np.random.default_rng(0).random((15, 15, 4)).astype(np.float32)
    ours = augmentation.rotate(volume, angle, smooth=True)
    scipy = ndimage.rotate(volume, angle, axes=(1, 0), reshape=False, order=1, prefilter=False)
    # Cerca del borde cada uno trata a su manera lo que entra de fuera
    inside = np.hypot(*np.mgrid[-7:8, -7:8]) < 6
    np.testing.assert_allclose(ours[inside], scipy[inside], atol=1e-5)
    nearest = augmentation.rotate(volume > 0.5, angle, smooth=False)
    assert nearest.dtype == bool


@pytest.mark.parametrize("smooth", [True, False])
def test_what_enters_from_outside_when_rotating_is_zero(smooth):
    rotated = augmentation.rotate(np.ones((15, 15, 2), np.float32), 45, smooth=smooth)
    assert (rotated[7, 7] == 1).all()
    assert not rotated[[0, 0, -1, -1], [0, -1, 0, -1]].any()


def test_translation_moves_whole_voxels_and_fills_with_zeros():
    volume = np.arange(1, 28).reshape(3, 3, 3)
    moved = augmentation.translate(volume, (1, -1, 0))
    np.testing.assert_array_equal(moved[1:, :2], volume[:2, 1:])
    assert not moved[0].any()
    assert not moved[:, 2].any()


@pytest.mark.parametrize("seed", range(5))
def test_input_dose_and_region_move_together(make_sample, spec, seed):
    # Dosis y TC proporcionales y órganos dentro de la región: así se nota cualquier desajuste
    sample = make_sample(size=24)
    region = sample.structures["PTV70"] | sample.structures["Mandible"]
    ct = np.where(region, 2000 + 50 * np.arange(24), 0)
    sample = make_sample(size=24, ct=ct, dose_gy=ct / 100, possible_dose_mask=region)
    case = augment(make_case(sample, spec), spec, ALWAYS, np.random.default_rng(seed))
    np.testing.assert_allclose(case.inputs[0] * 4095 / 100, case.target[0] * 70, atol=1e-3)
    organs = (case.inputs[1] == 1) | (case.inputs[spec.channel_of("Mandible")] == 1)
    np.testing.assert_array_equal(organs, case.mask[0])
    assert set(np.unique(case.inputs[2:])) == {0, 1}
    assert case.mask.dtype == bool
    assert not np.array_equal(case.mask[0], region)


def test_translation_never_cuts_the_valid_region(sample, spec):
    settings = replace(OFF, translation_vox=16)
    case = make_case(sample, spec)
    sizes = {
        augment(case, spec, settings, np.random.default_rng(seed)).mask.sum() for seed in range(50)
    }
    assert sizes == {sample.possible_dose_mask.sum()}


def test_same_generator_gives_the_same_case(sample, spec):
    case = make_case(sample, spec)
    first, second, other = (
        augment(case, spec, ALWAYS, np.random.default_rng(seed)) for seed in (1, 1, 2)
    )
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))
    assert not np.array_equal(first.inputs, other.inputs)


def test_transformations_can_be_turned_off(sample, spec):
    case = make_case(sample, spec)
    never = replace(ALWAYS, probability=0)
    for settings in (OFF, never):
        same = augment(case, spec, settings, np.random.default_rng(0))
        assert all(np.array_equal(a, b) for a, b in zip(case, same, strict=True))
