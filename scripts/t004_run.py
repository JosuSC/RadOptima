"""Mide cuánto mejora `S` al cambiar los pesos (T-004) en varios pacientes, de principio a fin.

Por cada paciente: descarga, prepara el problema, resuelve 64 planes en la GPU y los puntúa.
Mientras calcula uno, descarga los siguientes. Si se corta, al repetirlo se salta los terminados.

Lo usan el portátil y el cuaderno `notebooks/2026-12-24_josue_t004-nube.ipynb`. PortPy y PyTorch
pueden estar en entornos distintos: `--gpu-python` es el intérprete que tiene PyTorch con CUDA.

Uso: python scripts/t004_run.py [paciente …] [--gpu-python python3] [--clean]
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
SCORES = ROOT / "results" / "t004" / "puntuaciones.jsonl"
INTERIM = ROOT / "data" / "interim"
# Sorteados con semilla 0 del grupo oficial de entrenamiento, cuatro por sitio.
PATIENTS = (
    "Lung_Patient_130",
    "Prostate_Patient_68",
    "Lung_Patient_69",
    "Prostate_Patient_65",
    "Lung_Patient_13",
    "Prostate_Patient_54",
    "Lung_Patient_121",
    "Prostate_Patient_103",
)
DOWNLOAD_ATTEMPTS = 3
OUT_OF_MEMORY = -9  # Linux mata así al proceso que agota la memoria


def load_scores() -> dict[str, dict]:
    """Última puntuación guardada de cada paciente."""
    if not SCORES.exists():
        return {}
    records = map(json.loads, SCORES.read_text(encoding="utf-8").splitlines())
    return {record["patient"]: record for record in records if "score" in record}


def step(python: list[str], script: str, *arguments: str) -> str:
    """Ejecuta un programa de la prueba y devuelve su salida; si falla, enseña el final."""
    result = subprocess.run(
        [*python, "-W", "ignore", str(SCRIPTS / script), *arguments],
        cwd=ROOT,
        # Colab define un modo de gráficos que solo existe en su propio entorno.
        env=os.environ | {"PYTHONUTF8": "1", "MPLBACKEND": "Agg"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
    )
    if result.returncode:
        cause = " por falta de memoria RAM" if result.returncode == OUT_OF_MEMORY else ""
        detail = "\n".join(result.stdout.splitlines()[-15:])
        raise RuntimeError(f"{script} falló{cause}:\n{detail}")
    return result.stdout


class Downloader(threading.Thread):
    """Descarga los pacientes en orden, en segundo plano."""

    def __init__(self, patients: list[str]) -> None:
        super().__init__(daemon=True)
        self.ready = {patient: threading.Event() for patient in patients}
        self.errors: dict[str, str] = {}

    def run(self) -> None:
        """Descarga cada paciente, con reintentos."""
        for patient, ready in self.ready.items():
            for _ in range(DOWNLOAD_ATTEMPTS):
                try:
                    step([sys.executable], "t004_download.py", patient)
                    self.errors.pop(patient, None)
                    break
                except RuntimeError as error:
                    self.errors[patient] = str(error)
            ready.set()

    def wait(self, patient: str) -> None:
        """Espera a que un paciente esté completo."""
        self.ready[patient].wait()
        if patient in self.errors:
            raise RuntimeError(self.errors[patient])


def measure(patient: str, gpu_python: list[str]) -> str:
    """Prepara, resuelve y puntúa un paciente; devuelve lo que tardó cada paso."""
    times = []
    for name, python, *command in (
        ("preparar", [sys.executable], "t004_feasibility.py", patient, "none,1,1,1,1", "--dump"),
        ("resolver", gpu_python, "t004_gpu.py", patient, "--save"),
        ("puntuar", [sys.executable], "t004_score.py", patient),
    ):
        begin = time.perf_counter()
        step(python, *command)
        times.append(f"{name} {time.perf_counter() - begin:.0f} s")
    return ", ".join(times)


def clean(patient: str) -> None:
    """Borra los archivos intermedios de un paciente, que ocupan varios GB."""
    names = (f"t004/{patient}.pkl", f"t004_{patient}.npz", f"t004_{patient}_candidates.npz")
    for name in names:
        (INTERIM / name).unlink(missing_ok=True)


def show_table() -> None:
    """Resume la mejora de cada paciente."""
    print(f"\n{'Paciente':22s}{'S plantilla':>12s}{'S mejor':>9s}{'Mejora':>8s}  Incumplidos")
    for patient, record in sorted(load_scores().items()):
        score = record["score"]
        best = score.index(max(score))
        failed = [sum(value > 100.1 for value in row) for row in record["percent_of_limit"]]
        print(
            f"{patient:22s}{score[0]:12.2f}{score[best]:9.2f}{score[best] - score[0]:8.2f}"
            f"  {failed[0]} -> {failed[best]} de {len(record['criteria'])}"
        )


def main() -> int:
    """Mide los pacientes que falten."""
    parser = argparse.ArgumentParser()
    parser.add_argument("patients", nargs="*", default=PATIENTS)
    parser.add_argument("--gpu-python", help="intérprete con PyTorch; por defecto, este mismo")
    parser.add_argument("--clean", action="store_true", help="borra los intermedios al terminar")
    arguments = parser.parse_args()
    gpu_python = shlex.split(arguments.gpu_python or "") or [sys.executable]

    done = load_scores()
    pending = [patient for patient in arguments.patients if patient not in done]
    print(f"{len(pending)} pacientes por medir", flush=True)
    downloader = Downloader(pending)
    downloader.start()
    failures = 0
    for number, patient in enumerate(pending, 1):
        begin = time.perf_counter()
        try:
            downloader.wait(patient)
            waited = time.perf_counter() - begin
            times = measure(patient, gpu_python)
            print(
                f"[{number}/{len(pending)}] {patient}: esperar {waited:.0f} s, {times}", flush=True
            )
        except RuntimeError as error:
            failures += 1
            print(f"[{number}/{len(pending)}] {patient}: ERROR\n{error}", flush=True)
        if arguments.clean:
            clean(patient)
    show_table()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
