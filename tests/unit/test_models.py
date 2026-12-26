"""T-014: la U-Net y sus checkpoints, con redes y volúmenes diminutos en CPU."""

from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from radoptima.models import UNet3D, load_checkpoint, save_checkpoint

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "model" / "unet3d.yaml"
TINY = {
    "in_channels": 3,
    "levels": 2,
    "base_channels": 4,
    "norm": "instance",
    "dropout": 0.5,
    "dropout_in": ["bottleneck", "decoder"],
}


def make_model(seed=0, **changes):
    torch.manual_seed(seed)
    return UNet3D(**(TINY | changes))


def make_input(size=8, batch=1):
    return torch.randn(batch, TINY["in_channels"], size, size, size, generator=torch.manual_seed(1))


def places_with_dropout(model):
    names = [name for name, layer in model.named_modules() if isinstance(layer, nn.Dropout3d)]
    return {name.split(".")[0] for name in names}


def train_step(model, optimizer, x, target):
    optimizer.zero_grad()
    loss = (model(x) - target).abs().mean()
    loss.backward()
    optimizer.step()
    return loss.item()


def test_project_configuration_keeps_the_volume_size():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert config.pop("name") == "unet3d"
    with torch.device("meta"):  # solo calcula formas: no reserva memoria
        model = UNet3D(**config)
        output = model(torch.empty(1, 9, 128, 128, 128))
    assert output.shape == (1, 1, 128, 128, 128)
    assert model.bottleneck[0].out_channels == 256
    assert places_with_dropout(model) == {"bottleneck", "decoder"}


@pytest.mark.parametrize("norm", ["instance", "batch"])
def test_volumes_can_have_different_sides(norm):
    model = make_model(norm=norm)
    assert model(torch.randn(2, 3, 8, 12, 16)).shape == (2, 1, 8, 12, 16)


def test_each_voxel_only_affects_its_surroundings():
    # Si alguna rama girara o desplazara el volumen, el cambio aparecería también lejos
    model = make_model(levels=1, norm="batch").eval()
    x = make_input(size=32)
    touched = x.clone()
    touched[..., 3, 4, 5] += 10
    with torch.no_grad():
        changed = (model(touched) - model(x)).abs()[0, 0] > 1e-6
    assert changed[3, 4, 5]
    assert changed.nonzero().max() < 16


def test_skip_connections_carry_the_detail():
    # Con la rama profunda anulada, la entrada solo puede llegar a la salida por ellas
    model = make_model().eval()
    for parameter in model.upsample.parameters():
        nn.init.zeros_(parameter)
    with torch.no_grad():
        assert not torch.allclose(model(make_input()), model(2 * make_input() ** 2))


@pytest.mark.parametrize("places", [[], ["bottleneck"], ["decoder"]])
def test_dropout_is_only_where_it_is_asked_for(places):
    assert places_with_dropout(make_model(dropout_in=places)) == set(places)


def test_dropout_never_feeds_the_output_directly():
    last_block = list(make_model().decoder[-1])
    position = next(i for i, layer in enumerate(last_block) if isinstance(layer, nn.Dropout3d))
    assert any(isinstance(layer, nn.Conv3d) for layer in last_block[position:])


@pytest.mark.parametrize("norm", ["instance", "batch"])
def test_only_active_dropout_makes_the_output_change(norm):
    model, x = make_model(norm=norm).eval(), make_input()
    with torch.no_grad():
        reference = model(x)
        assert torch.equal(model(x), reference)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        for layer in model.modules():
            if isinstance(layer, nn.Dropout3d):
                layer.train()
        assert not torch.equal(model(x), model(x))
    after = model.state_dict()
    assert all(torch.equal(after[name], value) for name, value in before.items())


def test_every_parameter_learns_and_a_patient_can_be_memorized():
    model, x = make_model(dropout=0.0), make_input()
    target = x.mean(dim=1, keepdim=True).abs()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = train_step(model, optimizer, x, target)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    for _ in range(100):
        last = train_step(model, optimizer, x, target)
    assert last < first / 5


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"levels": 0}, "levels: 0"),
        ({"norm": "layer"}, "norm: «layer»"),
        ({"dropout_in": ["encoder"]}, "dropout_in: .'encoder'."),
    ],
)
def test_wrong_configuration_is_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        make_model(**changes)


def test_volume_that_cannot_be_halved_is_rejected():
    with pytest.raises(ValueError, match=r"\(10, 10, 10\) debe ser múltiplo de 4"):
        make_model()(make_input(size=10))


def test_loaded_model_predicts_the_same(tmp_path):
    model, x = make_model(norm="batch"), make_input()
    model(x)  # en modo entrenamiento: cambia las estadísticas de la normalización
    save_checkpoint(tmp_path / "run" / "best.pt", model, epoch=7)
    checkpoint = load_checkpoint(tmp_path / "run" / "best.pt")
    assert checkpoint.epoch == 7
    assert not checkpoint.model.training
    assert checkpoint.model.architecture == model.architecture
    with torch.no_grad():
        assert torch.equal(checkpoint.model(x), model.eval()(x))


def test_resumed_training_reaches_the_same_weights(tmp_path):
    x, target, path = make_input(), make_input()[:, :1], tmp_path / "last.pt"

    def new_optimizer(model):
        return torch.optim.Adam(model.parameters(), lr=1e-2)

    model = make_model(dropout=0.0)
    optimizer = new_optimizer(model)
    for _ in range(3):
        train_step(model, optimizer, x, target)
    save_checkpoint(path, model, 3, {"optimizer": optimizer.state_dict(), "best_score": 2.5})
    for _ in range(3):
        train_step(model, optimizer, x, target)

    checkpoint = load_checkpoint(path)
    assert checkpoint.training_state["best_score"] == 2.5
    resumed = checkpoint.model.train()
    optimizer = new_optimizer(resumed)
    optimizer.load_state_dict(checkpoint.training_state["optimizer"])
    for _ in range(3):
        train_step(resumed, optimizer, x, target)
    expected = model.state_dict()
    assert all(torch.equal(value, expected[name]) for name, value in resumed.state_dict().items())


def test_interrupted_save_keeps_the_previous_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "last.pt"
    save_checkpoint(path, make_model(), epoch=1)

    def interrupted(content, file):
        Path(file).write_bytes(b"a medias")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", interrupted)
    with pytest.raises(KeyboardInterrupt):
        save_checkpoint(path, make_model(seed=1), epoch=2)
    assert load_checkpoint(path).epoch == 1
    assert [file.name for file in tmp_path.iterdir()] == ["last.pt"]
