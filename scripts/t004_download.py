"""Descarga los casos de la prueba de factibilidad (T-004) y verifica su integridad.

Es código puntual: la etapa `fetch` del pipeline (T-007) lo sustituirá. Solo usa la
biblioteca estándar, reanuda descargas a medias y escribe un manifiesto en `data/raw/`.

Uso: python scripts/t004_download.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from http.client import HTTPException
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
USER_AGENT = {"User-Agent": "radoptima-research"}
WORKERS = 8
RETRIES = 40
CHUNK = 1 << 20

HF_REPO = "PortPy-Project/PortPy_Dataset"
HF_REVISION = "336b356c4b3066ece5136ccd099c80f270b4f8c4"
HF_PATIENTS = ("Prostate_Patient_1", "Lung_Patient_10", "Prostate_Patient_2")

ZENODO_RECORD = "2708302"
ZENODO_FILES = ("Liver.zip",)


@dataclass(frozen=True)
class RemoteFile:
    """Un archivo remoto con su suma de comprobación oficial, si la fuente la publica."""

    url: str
    target: str
    size: int
    algorithm: str | None
    checksum: str | None


def get_json(url: str):
    """Lee un JSON público, con reintentos porque la red se corta a menudo."""
    request = urllib.request.Request(url, headers=USER_AGENT)
    for attempt in range(1, RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except (OSError, HTTPException, json.JSONDecodeError) as error:
            if attempt == RETRIES:
                raise
            print(f"reintento {attempt} del listado: {error}", flush=True)
            time.sleep(min(2**attempt, 30))


def list_portpy() -> list[RemoteFile]:
    """Lista los archivos de cada paciente.

    Incluye solo las matrices de los haces del planificador y omite los cortes de TC en DICOM,
    que son cientos de archivos y ya vienen en formato HDF5.
    """
    api = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/{HF_REVISION}/data"
    base = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}"
    files = []
    for patient in HF_PATIENTS:
        planner = get_json(f"{base}/data/{patient}/PlannerBeams.json")
        wanted = {f"Beam_{beam}_Data.h5" for beam in planner["IDs"]}
        entries = get_json(f"{api}/{patient}?recursive=1&limit=1000")
        for entry in sorted(entries, key=lambda e: e.get("size", 0)):  # lo pequeño, primero
            name = entry["path"].rsplit("/", 1)[-1]
            is_matrix = "/Beams/" in entry["path"] and name.endswith("_Data.h5")
            is_ct_slice = "/DicomFiles/" in entry["path"] and name.startswith("CT.")
            if entry["type"] != "file" or is_ct_slice or (is_matrix and name not in wanted):
                continue
            lfs = entry.get("lfs")
            files.append(
                RemoteFile(
                    url=f"{base}/{urllib.request.quote(entry['path'])}",
                    target=f"portpy/{entry['path']}",
                    size=entry["size"],
                    algorithm="sha256" if lfs else None,
                    checksum=lfs["oid"] if lfs else None,
                )
            )
    return files


def list_trots() -> list[RemoteFile]:
    """Lista los archivos elegidos del registro de TROTS en Zenodo."""
    record = get_json(f"https://zenodo.org/api/records/{ZENODO_RECORD}")
    files = []
    for entry in record["files"]:
        if entry["key"] in ZENODO_FILES:
            algorithm, checksum = entry["checksum"].split(":", 1)
            files.append(
                RemoteFile(
                    url=entry["links"]["self"],
                    target=f"trots/{entry['key']}",
                    size=entry["size"],
                    algorithm=algorithm,
                    checksum=checksum,
                )
            )
    return files


def digest(path: Path, algorithm: str) -> str:
    """Calcula la suma de comprobación de un archivo sin cargarlo entero en memoria."""
    accumulator = hashlib.new(algorithm)
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            accumulator.update(block)
    return accumulator.hexdigest()


def fetch(remote: RemoteFile) -> dict:
    """Descarga un archivo, reanudando si quedó a medias, y comprueba tamaño y suma."""
    target = RAW_DIR / remote.target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    if not (target.exists() and target.stat().st_size == remote.size):
        attempt = 0
        while attempt < RETRIES:
            done = partial.stat().st_size if partial.exists() else 0
            if done >= remote.size:
                break
            headers = dict(USER_AGENT)
            if done:
                headers["Range"] = f"bytes={done}-"
            try:
                request = urllib.request.Request(remote.url, headers=headers)
                with urllib.request.urlopen(request, timeout=60) as response:
                    mode = "ab" if done and response.status == 206 else "wb"
                    with partial.open(mode) as handle:
                        while block := response.read1(1 << 16):
                            handle.write(block)
                error = "conexión cerrada antes de tiempo"
            except (OSError, HTTPException) as failure:
                error = failure
            # Solo cuentan los intentos seguidos sin avanzar nada.
            now = partial.stat().st_size if partial.exists() else 0
            attempt = 0 if now > done else attempt + 1
            if now <= done:
                print(f"reintento {attempt} de {remote.target}: {error}", flush=True)
            if now < remote.size:
                time.sleep(min(2**attempt, 30))
        if remote.size == 0:
            partial.touch()
        if not partial.exists() or partial.stat().st_size != remote.size:
            raise RuntimeError("descarga incompleta")
        partial.replace(target)
    if remote.algorithm and digest(target, remote.algorithm) != remote.checksum:
        target.unlink()  # corrupto: la próxima ejecución lo baja de nuevo
        raise RuntimeError(f"Suma de comprobación incorrecta en {remote.target}")
    return asdict(remote)


def main() -> int:
    """Descarga todo y escribe el manifiesto."""
    files = list_portpy() + list_trots()  # en orden: el primer paciente se puede medir antes
    total = sum(remote.size for remote in files)
    print(f"{len(files)} archivos, {total / 1e9:.2f} GB", flush=True)
    start, done, manifest, failures = time.time(), 0, [], []
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = {pool.submit(fetch, remote): remote for remote in files}
        for job in as_completed(jobs):
            remote = jobs[job]
            try:
                manifest.append(job.result())
                done += remote.size
            except Exception as error:
                failures.append(f"{remote.target}: {error}")
            if remote.size > 5e7:
                rate = done / 1e6 / (time.time() - start)
                print(f"{done / 1e9:.2f}/{total / 1e9:.2f} GB, {rate:.1f} MB/s", flush=True)
    manifest.sort(key=lambda entry: entry["target"])
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "t004_manifest.json").write_text(
        json.dumps({"hf_revision": HF_REVISION, "files": manifest}, indent=2), encoding="utf-8"
    )
    print(f"Listo en {time.time() - start:.0f} s. Fallos: {len(failures)}", *failures, sep="\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
