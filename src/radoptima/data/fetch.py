"""Descarga OpenKBP por lotes de pacientes, para poder reanudar con una red inestable (T-008).

Un `git clone` normal empieza de cero si se corta. Aquí primero se baja solo la lista de archivos
de una revisión fija, y después el contenido, lote a lote. Git comprueba el hash de cada archivo.
"""

from __future__ import annotations

import logging
import subprocess
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

PATIENTS_ROOT = "provided-data"
REQUIRED_FILES = ("ct.csv", "dose.csv", "possible_dose_mask.csv", "voxel_dimensions.csv")


class DownloadError(RuntimeError):
    """La descarga no se pudo completar o no está íntegra."""


def patient_folder(split: str) -> str:
    """Carpeta de OpenKBP con los pacientes de una partición."""
    return f"{PATIENTS_ROOT}/{split}-pats"


def fetch_openkbp(
    target: Path,
    repo: str,
    revision: str,
    patients_per_batch: int = 1,
    attempts: int = 50,
    wait_s: float = 15.0,
) -> None:
    """Deja en `target` la revisión pedida. Si se corta, al repetirla continúa donde estaba."""
    target.mkdir(parents=True, exist_ok=True)
    _prepare_repository(target, repo)
    if not _has_revision(target, revision):
        _fetch(target, attempts, wait_s, "--depth=1", revision)

    blobs = _list_blobs(target, revision)
    done = set(_git(target, "ls-files", "-z").split("\0"))
    batches = list(_batches(list(blobs), patients_per_batch))
    for number, batch in enumerate(batches, start=1):
        if done.issuperset(batch):
            continue
        wanted = "\n".join(blobs[name] for name in batch)
        # Se piden antes del checkout: si los pide él, no ve los que acaba de bajar
        _fetch(target, attempts, wait_s, "--no-write-fetch-head", "--stdin", stdin=wanted)
        folders = sorted({_patient_of(name) or name for name in batch})
        _git(target, "checkout", "--quiet", revision, "--", *folders)
        logger.info("Lote %d de %d descargado", number, len(batches))


def verify_openkbp(target: Path, revision: str, splits: Mapping[str, int]) -> None:
    """Comprueba que no falta ni cambió ningún archivo y que están todos los pacientes."""
    changed = _git(target, "diff", "--name-only", revision).splitlines()
    if changed:
        raise DownloadError(
            f"{len(changed)} archivos faltan o están dañados, por ejemplo {changed[0]}"
        )
    for split, expected in splits.items():
        patients = sorted((target / patient_folder(split)).glob("pt_*"))
        if len(patients) != expected:
            raise DownloadError(f"{split}: hay {len(patients)} pacientes y deberían ser {expected}")
        for patient in patients:
            missing = [name for name in REQUIRED_FILES if not (patient / name).is_file()]
            if missing:
                raise DownloadError(f"{patient.name} ({split}) no tiene {', '.join(missing)}")


def _prepare_repository(target: Path, repo: str) -> None:
    if not (target / ".git").exists():
        _git(target, "init", "--quiet")
        _git(target, "remote", "add", "origin", repo)
    settings = {
        "core.autocrlf": "false",  # en Windows, git cambiaría los finales de línea de los CSV
        "remote.origin.promisor": "true",
        "remote.origin.partialclonefilter": "blob:none",
        "maintenance.auto": "false",  # no reempaqueta cientos de MB a mitad de la descarga
        "http.lowSpeedLimit": "500",  # corta una conexión muerta en lugar de esperar sin fin
        "http.lowSpeedTime": "120",
    }
    for name, value in settings.items():
        _git(target, "config", name, value)


def _has_revision(target: Path, revision: str) -> bool:
    head = target / ".git" / "FETCH_HEAD"
    return head.exists() and head.read_text(encoding="utf-8").startswith(revision)


def _list_blobs(target: Path, revision: str) -> dict[str, str]:
    """Ruta y hash de cada archivo de la revisión."""
    entries = _git(target, "ls-tree", "-r", "-z", revision).split("\0")[:-1]
    pairs = (entry.split("\t", 1) for entry in entries)
    return {name: details.split()[2] for details, name in pairs}


def _patient_of(name: str) -> str | None:
    """Carpeta del paciente al que pertenece un archivo, o `None` si no es de un paciente."""
    parts = name.split("/")
    is_patient = len(parts) > 3 and parts[0] == PATIENTS_ROOT
    return "/".join(parts[:3]) if is_patient else None


def _batches(files: Sequence[str], patients_per_batch: int) -> Iterator[list[str]]:
    """Primero los archivos sueltos y después los pacientes, de `patients_per_batch` en uno."""
    loose = [name for name in files if _patient_of(name) is None]
    if loose:
        yield loose
    patients: dict[str, list[str]] = {}
    for name in files:
        folder = _patient_of(name)
        if folder is not None:
            patients.setdefault(folder, []).append(name)
    folders = list(patients)
    for start in range(0, len(folders), patients_per_batch):
        chosen = folders[start : start + patients_per_batch]
        yield [name for folder in chosen for name in patients[folder]]


def _fetch(
    target: Path, attempts: int, wait_s: float, *arguments: str, stdin: str | None = None
) -> None:
    """Descarga de `origin`, y lo reintenta si falla la red."""
    command = ("fetch", "--quiet", "--no-tags", "--filter=blob:none", "origin", *arguments)
    for attempt in range(1, attempts + 1):
        try:
            _git(target, *command, stdin=stdin)
            return
        except DownloadError as error:
            if attempt == attempts:
                raise
            logger.warning("Intento %d de %d fallido: %s", attempt, attempts, error)
            time.sleep(wait_s)


def _git(target: Path, *arguments: str, stdin: str | None = None) -> str:
    # Bytes y no texto: en Windows, el modo texto cambia los finales de línea que recibe git
    result = subprocess.run(
        ["git", "-C", str(target), *arguments],
        capture_output=True,
        input=(stdin or "").encode(),
        check=False,
    )
    if result.returncode != 0:
        last = (result.stderr.decode(errors="replace").strip().splitlines() or ["sin mensaje"])[-1]
        raise DownloadError(f"git {arguments[0]}: {last}")
    return result.stdout.decode()
