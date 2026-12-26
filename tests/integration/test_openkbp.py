"""T-009: el cargador, con pacientes sintéticos escritos en el formato de OpenKBP."""

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from radoptima.contracts import load_sample
from radoptima.data import openkbp
from radoptima.data.fetch import patient_folder
from radoptima.data.openkbp import load_patient, prepare_openkbp
from radoptima.entrypoints.cli import app

CONFIGS = str(Path(__file__).resolve().parents[2] / "configs")
GRID = (16, 16, 16)
SPLITS = {"train": 2, "validation": 1}


def write_patient(folder, sample):
    """Escribe un paciente como OpenKBP: solo los vóxeles que no son 0, por su índice."""
    folder.mkdir(parents=True)
    volumes = {"ct": sample.ct, "dose": sample.dose_gy}
    for name, volume in volumes.items():
        indices = np.flatnonzero(volume)
        rows = [f"{index},{volume.flat[index]!s}\n" for index in indices]
        (folder / f"{name}.csv").write_text(",data\n" + "".join(rows))
    for name, mask in {
        "possible_dose_mask": sample.possible_dose_mask,
        **sample.structures,
    }.items():
        rows = [f"{index},\n" for index in np.flatnonzero(mask)]
        (folder / f"{name}.csv").write_text(",data\n" + "".join(rows))
    np.savetxt(folder / "voxel_dimensions.csv", sample.voxel_size_mm)


def assert_same(read, sample):
    assert (read.patient_id, read.split) == (sample.patient_id, sample.split)
    assert read.voxel_size_mm == sample.voxel_size_mm
    np.testing.assert_array_equal(read.ct, sample.ct)
    np.testing.assert_array_equal(read.dose_gy, sample.dose_gy)
    np.testing.assert_array_equal(read.possible_dose_mask, sample.possible_dose_mask)
    assert list(read.structures) == list(sample.structures)
    for name, mask in sample.structures.items():
        np.testing.assert_array_equal(read.structures[name], mask)


@pytest.fixture
def raw(tmp_path, make_sample):
    """Copia diminuta de OpenKBP: dos pacientes de entrenamiento y uno de validación."""
    folder = tmp_path / "raw"
    for seed, split in enumerate(["train", "train", "validation"]):
        patient = make_sample(seed=seed, split=split)
        write_patient(folder / patient_folder(split) / patient.patient_id, patient)
    return folder


@pytest.mark.parametrize("missing", [(), ("PTV63", "Esophagus", "Larynx")])
def test_patient_is_read_as_it_was_written(tmp_path, make_sample, missing):
    sample = make_sample(missing=missing)
    write_patient(tmp_path / sample.patient_id, sample)
    read = load_patient(tmp_path / sample.patient_id, "train", GRID)
    assert_same(read, sample)
    assert read.missing_structures == missing


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("dose.csv", ",data\n4096,1.5\n", "dose.csv: hay índices fuera de la rejilla"),
        ("Larynx.csv", ",data\n-1,\n", "Larynx.csv: hay índices fuera de la rejilla"),
        ("dose.csv", ",data\n5,\n", "dose_gy: hay valores que no son finitos"),
        ("Larynx.csv", ",data\n", "Larynx.csv: está vacío"),
    ],
)
def test_broken_files_name_the_patient_and_the_problem(tmp_path, sample, name, content, message):
    write_patient(tmp_path / sample.patient_id, sample)
    (tmp_path / sample.patient_id / name).write_text(content)
    with pytest.raises(ValueError, match=rf"pt_0 \(train\): .*{message}"):
        load_patient(tmp_path / sample.patient_id, "train", GRID)


def test_prepare_continues_after_an_interruption(tmp_path, raw, make_sample, monkeypatch):
    processed = tmp_path / "processed"
    read = []

    def interrupted(folder, split, grid):
        if folder.name == "pt_1" and len(read) == 1:
            read.append("corte")
            raise KeyboardInterrupt
        read.append(folder.name)
        return load_patient(folder, split, grid)

    monkeypatch.setattr(openkbp, "load_patient", interrupted)
    with pytest.raises(KeyboardInterrupt):
        prepare_openkbp(raw, processed, SPLITS, GRID)
    prepare_openkbp(raw, processed, SPLITS, GRID)
    assert read == ["pt_0", "corte", "pt_1", "pt_2"]
    assert_same(load_sample(processed / "train" / "pt_1.npz"), make_sample(seed=1))
    assert_same(
        load_sample(processed / "validation" / "pt_2.npz"),
        make_sample(seed=2, split="validation"),
    )


def test_prepare_does_not_start_if_patients_are_missing(tmp_path, raw):
    with pytest.raises(ValueError, match="validation: hay 1 pacientes y deberían ser 2"):
        prepare_openkbp(raw, tmp_path / "processed", {"train": 2, "validation": 2}, GRID)
    assert not (tmp_path / "processed").exists()


def test_command_prepares_the_dataset_or_says_what_is_missing(tmp_path, raw):
    data = tmp_path / "data"
    arguments = ["prepare", "--config-dir", CONFIGS, f"paths.data='{data.as_posix()}'"]
    arguments += ["dataset.grid=[16,16,16]", "~dataset.splits.test"]
    arguments += ["dataset.splits.train=2", "dataset.splits.validation=1"]
    empty = CliRunner().invoke(app, arguments)
    assert empty.exit_code == 1
    assert "radoptima fetch" in empty.output

    (data / "raw").mkdir(parents=True)
    raw.rename(data / "raw" / "open-kbp")
    complete = CliRunner().invoke(app, arguments)
    assert complete.exit_code == 0, complete.output
    assert len(list((data / "processed").rglob("*.npz"))) == 3
