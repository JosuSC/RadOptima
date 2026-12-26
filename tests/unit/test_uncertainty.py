"""T-018 a T-020: MC Dropout, TTA y ensemble, con redes diminutas en CPU."""

from dataclasses import fields
from itertools import islice
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from radoptima.data.augmentation import SpatialTransform
from radoptima.data.tensors import CT_CHANNEL, TensorSpec, build_input
from radoptima.models import UNet3D
from radoptima.uncertainty import (
    TTA,
    Deterministic,
    DoseNetwork,
    Ensemble,
    MCDropout,
    combine,
    one_at_a_time,
)

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@pytest.fixture
def spec():
    config = yaml.safe_load((CONFIGS / "dataset" / "openkbp.yaml").read_text(encoding="utf-8"))
    return TensorSpec(**{field.name: config[field.name] for field in fields(TensorSpec)})


@pytest.fixture
def make_network(spec):
    def make(seed=0, dropout=0.3, norm="instance"):
        torch.manual_seed(seed)
        model = UNet3D(
            in_channels=9,
            levels=2,
            base_channels=4,
            norm=norm,
            dropout=dropout,
            dropout_in=["bottleneck", "decoder"],
        )
        nn.init.constant_(model.head.bias, 0.5)  # dosis positivas: que no las recorte el 0
        return DoseNetwork(model, spec, half_precision=False)

    return make


@pytest.fixture
def copy_network(spec):
    """Red que copia el mapa de PTV, y por tanto respeta cualquier transformación."""

    class Copy(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(()))

        def forward(self, x):
            return x[:, CT_CHANNEL + 1 : CT_CHANNEL + 2] * self.scale

    return DoseNetwork(Copy(), spec, half_precision=False)


def test_mean_and_deviation_follow_the_guide(sample):
    doses = np.random.default_rng(0).random((5, 16, 16, 16)).astype(np.float32) * 70
    prediction = combine(sample, "prueba", iter(doses))
    region = sample.possible_dose_mask
    mean = sum(doses.astype(float)) / 5
    deviation = np.sqrt(sum((dose - mean) ** 2 for dose in doses) / 4)
    np.testing.assert_allclose(prediction.mean_gy[region], mean[region], rtol=1e-5)
    np.testing.assert_allclose(prediction.std_gy[region], deviation[region], rtol=1e-5)
    assert not prediction.mean_gy[~region].any()
    assert not prediction.std_gy[~region].any()
    assert (prediction.method, prediction.n_samples) == ("prueba", 5)


def test_voxels_without_a_prediction_use_the_others(sample):
    doses = [np.full((16, 16, 16), value, dtype=np.float32) for value in (1, 3, 8)]
    doses[2][8, 8, 8] = np.nan
    prediction = combine(sample, "prueba", doses)
    assert prediction.mean_gy[8, 8, 8] == 2
    assert prediction.std_gy[8, 8, 8] == pytest.approx(np.sqrt(2))
    assert prediction.mean_gy[8, 8, 7] == 4
    doses[1][8, 8, 8] = np.nan
    with pytest.raises(ValueError, match="menos de dos predicciones"):
        combine(sample, "prueba", doses)


def test_baseline_is_one_pass_without_uncertainty(sample, make_network):
    network = make_network()
    network.model.train()
    first, second = (Deterministic(network).predict(sample) for _ in range(2))
    assert first.std_gy is None
    assert first.n_samples == 1
    np.testing.assert_array_equal(first.mean_gy, second.mean_gy)


@pytest.mark.parametrize("norm", ["instance", "batch"])
def test_mc_dropout_only_activates_dropout(sample, make_network, norm):
    network = make_network(norm=norm)
    before = {name: value.clone() for name, value in network.model.state_dict().items()}
    draws = MCDropout(network, samples=4, seed=0).doses(sample)
    first, second = islice(draws, 2)
    active = {type(layer) for layer in network.model.modules() if layer.training}
    assert active == {nn.Dropout3d}
    assert not np.array_equal(first, second)
    draws.close()
    assert not any(layer.training for layer in network.model.modules())
    after = network.model.state_dict()
    assert all(torch.equal(after[name], value) for name, value in before.items())


def test_mc_dropout_has_uncertainty_inside_the_valid_region(sample, make_network):
    prediction = MCDropout(make_network(), samples=6, seed=0).predict(sample)
    assert (prediction.method, prediction.n_samples) == ("mc_dropout", 6)
    assert (prediction.std_gy[sample.possible_dose_mask] > 0).mean() > 0.95


def test_mc_dropout_depends_on_the_seed_and_not_on_the_order(make_sample, make_network):
    first, second = make_sample(seed=1), make_sample(seed=2)
    method = MCDropout(make_network(), samples=3, seed=0)
    expected = method.predict(first).mean_gy
    method.predict(second)
    np.testing.assert_array_equal(method.predict(first).mean_gy, expected)
    other = MCDropout(make_network(), samples=3, seed=1).predict(first).mean_gy
    assert not np.array_equal(other, expected)


def test_more_passes_extend_the_same_ones(sample, make_network):
    few = list(MCDropout(make_network(), samples=2, seed=0).doses(sample))
    many = list(MCDropout(make_network(), samples=5, seed=0).doses(sample))
    assert all(np.array_equal(a, b) for a, b in zip(few, many[:2], strict=True))


def test_mc_dropout_needs_dropout(make_network):
    with pytest.raises(ValueError, match="no tiene dropout"):
        MCDropout(make_network(dropout=0.0), samples=3, seed=0)


def test_configured_transforms_are_eighteen_and_start_with_the_identity():
    config = yaml.safe_load((CONFIGS / "uncertainty" / "tta.yaml").read_text(encoding="utf-8"))
    assert config.pop("method") == "tta"
    transforms = one_at_a_time(**config)
    assert transforms[0] == SpatialTransform()
    assert len(set(transforms)) == 18
    assert sum(transform.flip_lr for transform in transforms) == 9
    assert sum(transform.rotation_deg != 0 for transform in transforms) == 4


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("shift", [(0, 0, 0), (2, -3, 1)])
def test_undo_puts_every_voxel_back(make_sample, spec, flip, shift):
    transform = SpatialTransform(flip_lr=flip, translation_vox=shift)
    volume = build_input(make_sample(), spec)[CT_CHANNEL] + 1
    inputs = np.repeat(volume[np.newaxis], 9, axis=0)
    restored = transform.undo(transform.apply_to_input(inputs, spec)[CT_CHANNEL], spec)
    missing = np.isnan(restored)
    np.testing.assert_array_equal(restored[~missing], volume[~missing])
    kept = np.prod([16 - abs(step) for step in shift])
    assert (~missing).sum() == kept


def test_undo_reverses_a_rotation_up_to_interpolation(spec):
    grid = np.mgrid[-1:1:32j, -1:1:32j, -1:1:4j]
    smooth = np.exp(-((grid[0] - 0.3) ** 2 + (grid[1] - 0.2) ** 2) * 4).astype(np.float32)
    inputs = np.repeat(smooth[np.newaxis], 9, axis=0)
    transform = SpatialTransform(flip_lr=True, rotation_deg=10)
    restored = transform.undo(transform.apply_to_input(inputs, spec)[CT_CHANNEL], spec)
    inside = np.isfinite(restored)
    assert inside.mean() > 0.85  # solo se pierden las esquinas
    assert np.isnan(restored[0, 0]).all()
    assert np.abs(restored - smooth)[inside].max() < 0.02


def test_tta_has_no_uncertainty_if_the_network_respects_the_transforms(sample, spec, copy_network):
    exact = one_at_a_time(True, [], [[2, 0, 0], [0, -2, 0], [0, 0, 1]])
    prediction = TTA(copy_network, exact).predict(sample)
    assert prediction.n_samples == 8
    assert prediction.std_gy.max() == pytest.approx(0, abs=1e-4)
    expected = build_input(sample, spec)[1] * 70 * sample.possible_dose_mask
    np.testing.assert_allclose(prediction.mean_gy, expected, atol=1e-4)


def test_tta_measures_what_the_network_does_not_respect(sample, make_network):
    transforms = one_at_a_time(True, [-5, 5], [[2, 0, 0]])
    network = make_network()
    network.model.train()
    prediction = TTA(network, transforms).predict(sample)
    assert (prediction.method, prediction.n_samples) == ("tta", 8)
    assert (prediction.std_gy[sample.possible_dose_mask] > 0).all()
    again = TTA(network, transforms).predict(sample)
    np.testing.assert_array_equal(again.std_gy, prediction.std_gy)  # sin dropout


def test_ensemble_of_equal_networks_has_no_uncertainty(sample, make_network):
    prediction = Ensemble([Deterministic(make_network(seed=0)) for _ in range(3)]).predict(sample)
    assert (prediction.method, prediction.n_samples) == ("ensemble", 3)
    assert prediction.std_gy.max() == pytest.approx(0, abs=1e-6)


def test_ensemble_combines_its_members(sample, make_network):
    members = [Deterministic(make_network(seed=seed)) for seed in range(3)]
    doses = np.stack([member.predict(sample).mean_gy for member in members]).astype(float)
    prediction = Ensemble(members, name="bagging").predict(sample)
    assert prediction.method == "bagging"
    np.testing.assert_allclose(prediction.mean_gy, doses.mean(axis=0), rtol=1e-5)
    np.testing.assert_allclose(prediction.std_gy, doses.std(axis=0, ddof=1), atol=1e-4)


def test_members_can_be_other_methods(sample, make_network):
    members = [MCDropout(make_network(seed=seed), samples=4, seed=seed) for seed in range(2)]
    assert Ensemble(members, name="ensemble+mc_dropout").predict(sample).n_samples == 8


def test_negative_outputs_are_never_a_dose(sample, make_network):
    network = make_network()
    nn.init.constant_(network.model.head.bias, -5)
    prediction = MCDropout(network, samples=3, seed=0).predict(sample)
    assert prediction.mean_gy.max() == 0
    assert prediction.std_gy.max() == 0
