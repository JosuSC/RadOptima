"""C1 y C3: qué se acepta, qué se rechaza y que lo guardado se lee igual."""

import zipfile
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from radoptima.contracts import (
    OARS,
    TARGETS,
    DosePrediction,
    load_prediction,
    load_sample,
    save_prediction,
    save_sample,
)

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "dataset" / "openkbp.yaml"


@pytest.fixture
def prediction(sample):
    mean = sample.dose_gy + 1.5 * sample.possible_dose_mask
    std = 2.0 * sample.possible_dose_mask
    return DosePrediction(
        patient_id="pt_0", method="mc_dropout", n_samples=30, mean_gy=mean, std_gy=std
    )


def test_structure_names_match_the_configuration():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert tuple(config["targets"]) == TARGETS
    assert tuple(config["oars"]) == OARS


def test_sample_knows_its_missing_structures_and_voxel_volume(make_sample):
    sample = make_sample(missing=("PTV63", "Larynx"))
    assert sample.missing_structures == ("PTV63", "Larynx")
    assert sample.voxel_volume_cc == pytest.approx(0.0245)
    assert sample.ct.dtype == np.float32


def spoil(array, value):
    changed = np.array(array)
    changed[0, 0, 0] = value
    return changed


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: {"split": "dev"}, "split"),
        (lambda s: {"voxel_size_mm": (3.5, 0.0, 2.0)}, "voxel_size_mm"),
        (lambda s: {"ct": s.ct[0]}, "ct: tiene 2 dimensiones"),
        (lambda s: {"ct": spoil(s.ct, np.nan)}, "ct: hay valores que no son finitos"),
        (lambda s: {"dose_gy": s.dose_gy[1:]}, r"dose_gy: tiene forma \(15, 16, 16\)"),
        (lambda s: {"dose_gy": spoil(s.dose_gy, -1)}, "negativas"),
        (lambda s: {"possible_dose_mask": s.ct}, "possible_dose_mask: es float32"),
        (lambda s: {"structures": {"Lung": s.possible_dose_mask}}, "desconocidos.*Lung"),
        (lambda s: {"structures": {"Larynx": s.ct < 0}}, r"structures\[Larynx\].*vacía"),
    ],
)
def test_sample_rejects_invalid_data(sample, change, message):
    with pytest.raises(ValueError, match=message):
        replace(sample, **change(sample))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda p: {"n_samples": 0}, "n_samples"),
        (lambda p: {"n_samples": 1}, "std_gy: hace falta"),
        (lambda p: {"std_gy": None}, "std_gy: hace falta"),
        (lambda p: {"std_gy": spoil(p.std_gy, -0.1)}, "std_gy: hay desviaciones negativas"),
        (lambda p: {"std_gy": p.std_gy[1:]}, "std_gy: tiene forma"),
        (lambda p: {"mean_gy": spoil(p.mean_gy, np.inf)}, "mean_gy: hay valores que no son"),
    ],
)
def test_prediction_rejects_invalid_data(prediction, change, message):
    with pytest.raises(ValueError, match=message):
        replace(prediction, **change(prediction))


def test_objects_cannot_be_modified(sample, prediction):
    with pytest.raises(FrozenInstanceError):
        sample.split = "test"
    with pytest.raises(ValueError, match="read-only"):
        sample.dose_gy[0, 0, 0] = 1
    with pytest.raises(ValueError, match="read-only"):
        prediction.mean_gy[0, 0, 0] = 1
    with pytest.raises(TypeError):
        sample.structures["Larynx"] = sample.possible_dose_mask


@pytest.mark.parametrize("changes", [{}, {"missing": ("PTV56", "Mandible")}, {"dose_gy": None}])
def test_saved_sample_is_read_back_unchanged(tmp_path, make_sample, changes):
    sample = make_sample(**changes)
    path = tmp_path / "processed" / "pt_0.npz"
    save_sample(sample, path)
    loaded = load_sample(path)

    assert (loaded.patient_id, loaded.split) == (sample.patient_id, sample.split)
    assert loaded.voxel_size_mm == sample.voxel_size_mm
    assert loaded.missing_structures == sample.missing_structures
    np.testing.assert_array_equal(loaded.ct, sample.ct)
    np.testing.assert_array_equal(loaded.possible_dose_mask, sample.possible_dose_mask)
    for name, mask in sample.structures.items():
        np.testing.assert_array_equal(loaded.structures[name], mask)
    if sample.dose_gy is None:
        assert loaded.dose_gy is None
    else:
        np.testing.assert_array_equal(loaded.dose_gy, sample.dose_gy)


def test_a_sample_can_be_read_without_touching_its_dose(sample, tmp_path):
    """Con la dosis dañada en el archivo, solo se puede leer si de verdad no se toca (P7)."""
    path, damaged = tmp_path / "pt_0.npz", tmp_path / "damaged.npz"
    save_sample(sample, path)
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(damaged, "w") as target:
        for name in source.namelist():
            target.writestr(name, b"rota" if name == "dose_gy.npy" else source.read(name))

    loaded = load_sample(damaged, include_dose=False)

    assert loaded.dose_gy is None
    np.testing.assert_array_equal(loaded.ct, sample.ct)
    assert loaded.structures.keys() == sample.structures.keys()
    with pytest.raises(ValueError):
        load_sample(damaged)


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"calibration": {"scale": 1.4}},
        {"method": "deterministic", "n_samples": 1, "std_gy": None},
    ],
)
def test_saved_prediction_is_read_back_unchanged(tmp_path, sample, prediction, changes):
    prediction = replace(prediction, **changes)
    save_prediction(prediction, sample.possible_dose_mask, tmp_path / "pt_0.npz")
    loaded = load_prediction(tmp_path / "pt_0.npz")

    for name in ("patient_id", "method", "n_samples", "calibration"):
        assert getattr(loaded, name) == getattr(prediction, name)
    np.testing.assert_array_equal(loaded.mean_gy, prediction.mean_gy)
    if prediction.std_gy is None:
        assert loaded.std_gy is None
    else:
        np.testing.assert_array_equal(loaded.std_gy, prediction.std_gy)


def test_dose_outside_the_valid_region_is_not_saved_silently(tmp_path, sample, prediction):
    outside = replace(prediction, mean_gy=spoil(prediction.mean_gy, 3))
    with pytest.raises(ValueError, match="mean_gy: hay valores distintos de 0 fuera"):
        save_prediction(outside, sample.possible_dose_mask, tmp_path / "pt_0.npz")


def test_an_interrupted_write_leaves_no_file(tmp_path, sample, monkeypatch):
    def cut(file, **arrays):
        file.write(b"a medias")
        raise OSError("disco lleno")

    monkeypatch.setattr(np, "savez_compressed", cut)
    with pytest.raises(OSError, match="disco lleno"):
        save_sample(sample, tmp_path / "pt_0.npz")
    assert list(tmp_path.iterdir()) == []
