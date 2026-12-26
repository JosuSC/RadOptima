"""T-008: la descarga por lotes, contra un repositorio git local que imita a OpenKBP."""

import subprocess

import pytest

from radoptima.data import fetch
from radoptima.data.fetch import (
    REQUIRED_FILES,
    DownloadError,
    fetch_openkbp,
    patient_folder,
    verify_openkbp,
)

SPLITS = {"train": 3, "validation": 1, "test": 2}


def git(folder, *arguments):
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    command = ["git", "-C", str(folder), *identity, *arguments]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def remote(tmp_path):
    """Repositorio con 6 pacientes diminutos. Devuelve su URL y su revisión."""
    folder = tmp_path / "remote"
    folder.mkdir()
    git(folder, "init", "--quiet")
    git(folder, "config", "core.autocrlf", "false")
    git(folder, "config", "uploadpack.allowFilter", "true")
    git(folder, "config", "uploadpack.allowAnySHA1InWant", "true")
    (folder / "README.md").write_text("OpenKBP de mentira\n", newline="\n")
    number = 0
    for split, patients in SPLITS.items():
        for _ in range(patients):
            number += 1
            patient = folder / patient_folder(split) / f"pt_{number}"
            patient.mkdir(parents=True)
            for name in REQUIRED_FILES:
                (patient / name).write_text(f",data\n{number},1.5\n", newline="\n")
    git(folder, "add", ".")
    git(folder, "commit", "--quiet", "-m", "datos")
    return folder.as_uri(), git(folder, "rev-parse", "HEAD")


def test_download_is_complete_and_keeps_line_endings(tmp_path, remote):
    target = tmp_path / "data"
    fetch_openkbp(target, *remote, patients_per_batch=2, attempts=1)
    verify_openkbp(target, remote[1], SPLITS)
    assert (target / patient_folder("train") / "pt_1" / "ct.csv").read_bytes() == b",data\n1,1.5\n"


def cut_network(monkeypatch, *failing):
    """Hace fallar las descargas de lotes indicadas (1, 2, ...) y devuelve lo que pidió cada una."""
    original, requests = fetch._git, []

    def flaky(folder, *arguments, stdin=None):
        if stdin:
            requests.append(stdin)
            if len(requests) in failing:
                raise DownloadError("conexión cortada")
        return original(folder, *arguments, stdin=stdin)

    monkeypatch.setattr(fetch, "_git", flaky)
    return requests


def test_an_interrupted_download_continues(tmp_path, remote, monkeypatch):
    target = tmp_path / "data"
    requests = cut_network(monkeypatch, 3)
    with pytest.raises(DownloadError, match="cortada"):
        fetch_openkbp(target, *remote, patients_per_batch=2, attempts=1)
    with pytest.raises(DownloadError, match="faltan"):
        verify_openkbp(target, remote[1], SPLITS)

    # Son 4 lotes: los archivos sueltos y 3 de pacientes. Solo se piden el cortado y el último
    fetch_openkbp(target, *remote, patients_per_batch=2, attempts=1)
    verify_openkbp(target, remote[1], SPLITS)
    assert len(requests) == 3 + 2
    assert requests[2] == requests[3]

    fetch_openkbp(target, *remote, patients_per_batch=2, attempts=1)
    assert len(requests) == 5


def test_a_failed_batch_is_retried(tmp_path, remote, monkeypatch):
    requests = cut_network(monkeypatch, 1, 2)
    fetch_openkbp(tmp_path / "data", *remote, attempts=3, wait_s=0)
    verify_openkbp(tmp_path / "data", remote[1], SPLITS)
    assert requests[0] == requests[1] == requests[2]


def test_verification_detects_damage_and_missing_patients(tmp_path, remote):
    target = tmp_path / "data"
    fetch_openkbp(target, *remote, attempts=1)
    with pytest.raises(DownloadError, match="hay 3 pacientes y deberían ser 4"):
        verify_openkbp(target, remote[1], {"train": 4})
    (target / patient_folder("test") / "pt_5" / "dose.csv").write_text("estropeado")
    with pytest.raises(DownloadError, match=r"dañados.*pt_5/dose\.csv"):
        verify_openkbp(target, remote[1], SPLITS)
