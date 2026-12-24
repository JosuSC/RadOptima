"""Descarga los casos de la prueba de factibilidad (T-004) y verifica su integridad.

Es código puntual: la etapa `fetch` del pipeline (T-007) lo sustituirá. Reanuda descargas a medias
y escribe un manifiesto en `data/raw/`.

De cada haz baja todo menos la matriz completa (`inf_matrix_full`), que ocupa el 85 % del archivo y
no usamos. Para eso lee el HDF5 remoto por trozos, así que la suma de comprobación oficial, que es
del archivo entero, no se puede comprobar: se verifican los tamaños.

Uso: uv run python scripts/t004_download.py [paciente …]
Sin pacientes, baja los tres de la prueba y el paquete de TROTS. No se deben ejecutar dos a la vez
sobre los mismos pacientes.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import time
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from http.client import HTTPException
from pathlib import Path

import h5py
import numpy as np

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
USER_AGENT = {"User-Agent": "radoptima-research"}
WORKERS = 8
RETRIES = 40
CHUNK = 1 << 20
BLOCK = 1 << 18
SKIPPED_DATASET = "inf_matrix_full"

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


def list_portpy(patients: Sequence[str]) -> list[RemoteFile]:
    """Lista los archivos de cada paciente.

    Incluye solo las matrices de los haces del planificador. Omite los cortes de TC en DICOM, que
    son cientos de archivos y ya vienen en HDF5, y el plan VMAT, una técnica que no estudiamos.
    """
    api = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/{HF_REVISION}/data"
    base = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}"
    files = []
    for patient in patients:
        planner = get_json(f"{base}/data/{patient}/PlannerBeams.json")
        wanted = {f"Beam_{beam}_Data.h5" for beam in planner["IDs"]}
        entries = get_json(f"{api}/{patient}?recursive=1&limit=1000")
        for entry in sorted(entries, key=lambda e: e.get("size", 0)):  # lo pequeño, primero
            name = entry["path"].rsplit("/", 1)[-1]
            is_matrix = "/Beams/" in entry["path"] and name.endswith("_Data.h5")
            is_ct_slice = "/DicomFiles/" in entry["path"] and name.startswith("CT.")
            unused = is_ct_slice or "vmat" in name.lower() or (is_matrix and name not in wanted)
            if entry["type"] != "file" or unused:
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
            if done > remote.size:  # estropeado: dos descargas escribieron a la vez
                partial.unlink()
                done = 0
            if done == remote.size:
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


class RangeFile(io.RawIOBase):
    """Archivo remoto de solo lectura que pide por HTTP únicamente los trozos que se leen."""

    def __init__(self, url: str, size: int) -> None:
        self.url, self.size, self.position, self.blocks = url, size, 0, {}
        self.downloaded = 0

    def readable(self) -> bool:
        """Siempre se puede leer."""
        return True

    def seekable(self) -> bool:
        """Siempre se puede saltar a otra posición."""
        return True

    def tell(self) -> int:
        """Posición actual."""
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        """Cambia la posición sin descargar nada."""
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer) -> int:
        """Llena `buffer`, pidiendo solo los bloques que falten."""
        end = min(self.position + len(buffer), self.size)
        start = self.position
        while self.position < end:
            number, skip = divmod(self.position, BLOCK)
            if number not in self.blocks:
                first = number * BLOCK
                self.blocks[number] = self.fetch(first, min(first + BLOCK, self.size))
            piece = self.blocks[number][skip : skip + end - self.position]
            begin = self.position - start
            buffer[begin : begin + len(piece)] = piece
            self.position += len(piece)
        return self.position - start

    def fetch(self, start: int, end: int) -> bytes:
        """Descarga los bytes [start, end), reanudando tras cada corte."""
        content, attempt = bytearray(), 0
        while len(content) < end - start:
            before = len(content)
            headers = USER_AGENT | {"Range": f"bytes={start + before}-{end - 1}"}
            error = "conexión cerrada antes de tiempo"
            try:
                request = urllib.request.Request(self.url, headers=headers)
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        raise RuntimeError("el servidor no admite descargas parciales")
                    while block := response.read1(1 << 16):
                        content += block
            except (OSError, HTTPException) as failure:
                error = failure
            attempt = 0 if len(content) > before else attempt + 1
            if attempt == RETRIES:
                raise RuntimeError(f"descarga incompleta: {error}")
            if len(content) < end - start:
                time.sleep(min(2**attempt, 30))
        self.downloaded += len(content)
        return bytes(content)


def fetch_beam(remote: RemoteFile) -> dict:
    """Descarga un haz sin su matriz completa y lo guarda como un HDF5 más pequeño."""
    target = RAW_DIR / remote.target
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".tmp")
        source = RangeFile(remote.url, remote.size)
        with h5py.File(source, "r") as origin, h5py.File(partial, "w") as copy:

            def transfer(name: str, item) -> None:
                if not isinstance(item, h5py.Dataset) or name == SKIPPED_DATASET:
                    return
                offset, size = item.id.get_offset(), item.id.get_storage_size()
                if offset is not None and size > BLOCK:  # bloque continuo: en una petición
                    content = source.fetch(offset, offset + size)
                    copy[name] = np.frombuffer(content, item.dtype).reshape(item.shape)
                else:
                    copy[name] = item[()]

            origin.visititems(transfer)
        partial.replace(target)
        target.with_name(target.name + ".part").unlink(missing_ok=True)
    return asdict(remote) | {
        "algorithm": None,
        "checksum": None,
        "skipped": SKIPPED_DATASET,
        "local_size": target.stat().st_size,
    }


def is_beam_matrix(remote: RemoteFile) -> bool:
    """Indica si el archivo es la matriz de un haz."""
    return "/Beams/" in remote.target and remote.target.endswith("_Data.h5")


def main() -> int:
    """Descarga todo y escribe el manifiesto."""
    chosen = sys.argv[1:]
    # En orden: el primer paciente se puede medir antes de que lleguen los demás.
    files = list_portpy(chosen or HF_PATIENTS) + ([] if chosen else list_trots())
    total = sum(remote.size for remote in files)
    print(f"{len(files)} archivos, {total / 1e9:.2f} GB", flush=True)
    start, done, manifest, failures = time.time(), 0, [], []
    # Procesos y no hilos: h5py solo deja leer a un hilo a la vez.
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = {
            pool.submit(fetch_beam if is_beam_matrix(remote) else fetch, remote): remote
            for remote in files
        }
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
    path = RAW_DIR / "t004_manifest.json"
    previous = json.loads(path.read_text(encoding="utf-8"))["files"] if path.exists() else []
    renewed = {entry["target"] for entry in manifest}
    manifest += [entry for entry in previous if entry["target"] not in renewed]
    manifest.sort(key=lambda entry: entry["target"])
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"hf_revision": HF_REVISION, "files": manifest}, indent=2), encoding="utf-8"
    )
    print(f"Listo en {time.time() - start:.0f} s. Fallos: {len(failures)}", *failures, sep="\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
