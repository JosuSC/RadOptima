"""Prueba de factibilidad (T-004): coste de un gradiente en CPU y GPU con PyTorch.

Evaluar varios candidatos θ a la vez comparte la matriz A, así que se mide con 1 y con 16. Usa el
problema que guarda `t004_feasibility.py --dump`. Necesita un Python con PyTorch y CUDA.

Uso: python scripts/t004_gpu.py Prostate_Patient_1
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "t004" / "gradientes.jsonl"
SECONDS = 4.0


def measure(problem, device: str, candidates: int) -> tuple[float, torch.Tensor]:
    """Milisegundos por gradiente de `candidates` problemas, y el gradiente para comparar."""
    shape = tuple(int(n) for n in problem["shape"])
    matrix = torch.sparse_csr_tensor(
        torch.from_numpy(problem["indptr"].astype(np.int32)),
        torch.from_numpy(problem["indices"].astype(np.int32)),
        torch.from_numpy(problem["data"]),
        size=shape,
        device=device,
    )
    transposed = matrix.to_sparse_csc().to(device)
    transposed = torch.sparse_csr_tensor(
        transposed.ccol_indices(), transposed.row_indices(), transposed.values(), size=shape[::-1]
    )
    column = lambda name: torch.from_numpy(problem[name]).to(device)[:, None]  # noqa: E731
    quadratic, over, under = column("quadratic"), column("over"), column("under")
    target, limit, penalty = column("target"), column("limit"), float(problem["penalty"])
    x = torch.full((shape[1], candidates), 0.5, device=device)

    def gradient() -> torch.Tensor:
        dose = matrix @ x
        slope = 2 * (
            quadratic * dose
            + over * (dose - target).clamp(min=0)
            - under * (target - dose).clamp(min=0)
            + penalty * (dose - limit).clamp(min=0)
        )
        return transposed @ slope

    def wait() -> None:
        if device == "cuda":
            torch.cuda.synchronize()

    result = gradient()
    wait()
    count, begin = 0, time.perf_counter()
    while time.perf_counter() - begin < SECONDS:
        result = gradient()
        wait()
        count += 1
    return 1000 * (time.perf_counter() - begin) / count, result[:, 0].cpu()


def main() -> None:
    """Mide y guarda el resultado."""
    patient = sys.argv[1]
    problem = dict(np.load(ROOT / "data" / "interim" / f"t004_{patient}.npz"))
    record, reference = {"patient": patient}, None
    for device in ("cpu", "cuda"):
        for candidates in (1, 16):
            milliseconds, result = measure(problem, device, candidates)
            reference = result if reference is None else reference
            error = float((result - reference).norm() / reference.norm())
            record[f"{device}_x{candidates}_ms"] = round(milliseconds, 2)
            record[f"{device}_x{candidates}_rel_error"] = float(f"{error:.1e}")
    record["gpu"] = torch.cuda.get_device_name()
    record["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
