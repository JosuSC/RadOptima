"""T-015: el bucle de entrenamiento, con redes y pacientes diminutos en CPU."""

import math
from dataclasses import fields, replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from radoptima.contracts import CohortAccuracy, save_sample
from radoptima.data.augmentation import AugmentationSettings
from radoptima.data.tensors import TensorSpec
from radoptima.models import UNet3D, load_checkpoint
from radoptima.training import BEST, LAST, TrainingSettings, fit, loop
from radoptima.training.dataset import EpochOrder, TrainingPatients, build_loader

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "dataset" / "openkbp.yaml"
AUGMENT = AugmentationSettings(
    probability=0.5, flip_lr=True, flip_si=True, rotation_deg=5, translation_vox=2
)
SETTINGS = TrainingSettings(
    epochs=4,
    batch_size=2,
    lr=1e-2,
    weight_decay=1e-4,
    mixed_precision=True,
    validate_every=1,
    workers=0,
    bootstrap=False,
    seed=3,
)


@pytest.fixture
def spec():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return TensorSpec(**{field.name: config[field.name] for field in fields(TensorSpec)})


@pytest.fixture
def patients(tmp_path, make_sample):
    paths = {"train": [], "validation": []}
    for seed, split in enumerate(["train"] * 5 + ["validation"] * 2):
        paths[split].append(tmp_path / split / f"pt_{seed}.npz")
        save_sample(make_sample(seed=seed, split=split), paths[split][-1])
    return paths


@pytest.fixture
def train(patients, spec, tmp_path):
    """Entrena en `tmp_path/<name>` y devuelve los informes de cada época."""

    def run(name="run", settings=SETTINGS, resume=None, **changes):
        model = resume.model if resume else make_model()
        paths = patients | changes
        folder = tmp_path / name
        return fit(
            model, paths["train"], paths["validation"], spec, AUGMENT, settings, folder, resume
        )

    return run


def make_model():
    torch.manual_seed(0)
    return UNet3D(
        in_channels=9,
        levels=2,
        base_channels=4,
        norm="instance",
        dropout=0.2,
        dropout_in=["bottleneck", "decoder"],
    )


def weights(path):
    return load_checkpoint(path).model.state_dict()


def fake_scores(monkeypatch, scores):
    # El DVH score va al revés: elegir por él daría otra época
    results = iter([CohortAccuracy(1, score, 10 - score, {"PTV70.D1": 1.0}) for score in scores])
    monkeypatch.setattr(loop, "validate", lambda *_, **__: next(results))


def test_loss_only_counts_the_valid_region_and_weighs_patients_equally():
    output, target = torch.zeros(2, 1, 4, 4, 4), torch.ones(2, 1, 4, 4, 4)
    target[0] = 3
    mask = torch.zeros_like(target, dtype=torch.bool)
    mask[0, ..., 0, 0] = True  # 4 vóxeles con error 3
    mask[1, ..., :2] = True  # 32 vóxeles con error 1
    target[~mask] = 100
    assert loop.masked_l1(output, target, mask).item() == pytest.approx((3 + 1) / 2)


def test_training_learns_and_reports_every_epoch(train, tmp_path):
    reports = list(train(settings=replace(SETTINGS, epochs=12)))
    assert [report.epoch for report in reports] == list(range(1, 13))
    assert reports[-1].train_loss < reports[0].train_loss / 2
    assert reports[-1].best_dose_score < reports[0].validation.dose_score / 2
    rates = [report.learning_rate for report in reports]
    assert rates[0] == pytest.approx(1e-2)
    assert all(later < earlier for earlier, later in pairwise(rates))
    assert rates[-1] < rates[0] / 10
    assert reports[0].validation.n_patients == 2
    assert reports[0].peak_memory_gb is None
    assert {file.name for file in (tmp_path / "run").iterdir()} == {BEST, LAST}


def test_weight_decay_shrinks_the_weights(train, tmp_path):
    def size(name):
        tensors = weights(tmp_path / name / LAST)
        return sum(value.square().sum().item() for value in tensors.values())

    list(train("free", settings=replace(SETTINGS, weight_decay=0.0)))
    list(train("decayed", settings=replace(SETTINGS, weight_decay=0.1)))
    assert size("decayed") < 0.95 * size("free")


def test_resumed_training_is_identical_to_an_uninterrupted_one(train, tmp_path):
    whole = list(train("whole"))
    cut = train("cut")
    next(cut), next(cut)
    cut.close()
    resumed = list(train("cut", resume=load_checkpoint(tmp_path / "cut" / LAST)))
    assert [report.epoch for report in resumed] == [3, 4]
    for report, expected in zip(resumed, whole[2:], strict=True):
        assert report.train_loss == expected.train_loss
        assert report.learning_rate == expected.learning_rate
        assert report.best_dose_score == expected.best_dose_score
    for name in (BEST, LAST):
        expected = weights(tmp_path / "whole" / name)
        obtained = weights(tmp_path / "cut" / name)
        assert all(torch.equal(obtained[key], value) for key, value in expected.items())


def test_best_checkpoint_is_the_epoch_with_the_best_validation(train, tmp_path, monkeypatch):
    fake_scores(monkeypatch, [3.0, 1.0, 2.0, 1.5])
    reports = list(train())
    assert [report.best_dose_score for report in reports] == [3, 1, 1, 1]
    assert load_checkpoint(tmp_path / "run" / BEST).epoch == 2
    assert load_checkpoint(tmp_path / "run" / LAST).epoch == 4


def test_best_score_survives_a_resume(train, tmp_path, monkeypatch):
    fake_scores(monkeypatch, [1.0, 2.0, 3.0, 4.0])
    cut = train()
    next(cut), next(cut)
    cut.close()
    list(train(resume=load_checkpoint(tmp_path / "run" / LAST)))
    assert load_checkpoint(tmp_path / "run" / BEST).epoch == 1


def test_validation_can_be_sparse_but_always_includes_the_last_epoch(train):
    reports = list(train(settings=replace(SETTINGS, epochs=5, validate_every=2)))
    assert [report.validation is not None for report in reports] == [False, True, False, True, True]


def test_validation_turns_dropout_off_and_training_turns_it_back_on(train, monkeypatch):
    modes = []
    forward = UNet3D.forward
    monkeypatch.setattr(
        UNet3D, "forward", lambda self, x: modes.append(self.training) or forward(self, x)
    )
    list(train(settings=replace(SETTINGS, epochs=2)))
    assert modes == ([True] * 3 + [False] * 2) * 2  # 5 pacientes en lotes de 2, y 2 de validación


def test_every_epoch_draws_its_own_order_and_dropout(train, monkeypatch):
    keys, seeds = [], []
    read, forward = TrainingPatients.__getitem__, UNet3D.forward
    monkeypatch.setattr(
        TrainingPatients, "__getitem__", lambda self, key: keys.append(key) or read(self, key)
    )
    monkeypatch.setattr(
        UNet3D, "forward", lambda self, x: seeds.append(torch.initial_seed()) or forward(self, x)
    )
    list(train())
    visits = [[index for epoch, index in keys if epoch == wanted] for wanted in (1, 2, 3, 4)]
    assert all(sorted(visit) == [0, 1, 2, 3, 4] for visit in visits)
    assert len({tuple(visit) for visit in visits}) > 1
    assert len(set(seeds)) == 4


def test_patients_of_another_split_are_rejected(train, patients):
    with pytest.raises(ValueError, match="pt_5 es de validation y aquí solo valen de train"):
        list(train(train=patients["validation"][:1]))
    with pytest.raises(ValueError, match="pt_0 es de train y aquí solo valen de validation"):
        list(train(validation=patients["train"][:1]))


def test_broken_loss_stops_and_keeps_the_last_good_epoch(train, tmp_path, monkeypatch):
    reports = train()
    next(reports)
    monkeypatch.setattr(loop, "masked_l1", lambda output, *_: output.sum() * math.nan)
    with pytest.raises(RuntimeError, match="Época 2: la pérdida es nan"):
        next(reports)
    assert load_checkpoint(tmp_path / "run" / LAST).epoch == 1


def test_loading_data_does_not_touch_the_dropout_randomness(patients, spec):
    # PyTorch sortea una semilla al crear los procesos de carga, pero no al reutilizarlos. Si la
    # tomara del generador global, el dropout dependería de cuántos hay y de si se ha reanudado
    cases = TrainingPatients(patients["train"], spec, AUGMENT, seed=0)
    loader = build_loader(cases, EpochOrder(5, 0, False), 2, workers=0, pin_memory=False)
    before = torch.get_rng_state()
    assert len(list(loader)) == 3
    assert torch.equal(torch.get_rng_state(), before)


def test_order_changes_every_epoch_and_depends_on_the_seed():
    def visit(seed, epoch, bootstrap=False):
        order = EpochOrder(50, seed, bootstrap)
        order.epoch = epoch
        assert all(key[0] == epoch for key in order)
        return [index for _, index in order]

    assert sorted(visit(0, 1)) == list(range(50))
    assert visit(0, 1) == visit(0, 1)
    assert len({tuple(visit(0, 1)), tuple(visit(0, 2)), tuple(visit(1, 1))}) == 3
    first, second = visit(0, 1, bootstrap=True), visit(0, 2, bootstrap=True)
    assert len(set(first)) < 50
    assert sorted(first) == sorted(second)  # la misma muestra en todas las épocas
    assert sorted(first) != sorted(visit(1, 1, bootstrap=True))


def test_augmentation_depends_on_the_epoch_and_not_on_the_order(patients, spec):
    settings = replace(AUGMENT, probability=1)
    cases = TrainingPatients(patients["train"], spec, settings, seed=0)
    first = cases[1, 0]
    cases[1, 1]
    assert torch.equal(cases[1, 0].inputs, first.inputs)
    assert not torch.equal(cases[2, 0].inputs, first.inputs)
    assert first.inputs.dtype == torch.float32
    assert first.mask.shape == (1, 16, 16, 16)
    assert np.isclose(first.target.max(), 1, atol=0.05)
