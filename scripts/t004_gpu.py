"""Prueba de factibilidad (T-004): resolver varios candidatos θ a la vez con PyTorch.

Todos los candidatos comparten la matriz A, así que un lote cuesta poco más que uno solo. Mide el
coste de un gradiente y el tiempo de resolver con gradiente proyectado acelerado hasta quedar a un
0,1 % de la solución que guarda `t004_feasibility.py --dump`. Necesita un Python con PyTorch y CUDA.

Uso: python scripts/t004_gpu.py Prostate_Patient_1 [--check | --save]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "t004" / "gpu.jsonl"
TOLERANCE = 1e-3
MAX_ITERATIONS = 4000
CHECK_EVERY = 25
STALL_WINDOW = 200


class BatchProblem:
    """El problema de la plantilla para varios candidatos, uno por columna.

    El primer candidato lleva los pesos de la plantilla. En los demás, el peso de cada órgano y
    anillo se multiplica por un factor al azar entre 1/spread y spread.
    """

    def __init__(self, problem: dict, device: str, candidates: int, spread: float = 3) -> None:
        self.device = device
        rows, columns = (int(n) for n in problem["shape"])
        self.A = torch.sparse_csr_tensor(
            torch.from_numpy(problem["indptr"].astype(np.int32)),
            torch.from_numpy(problem["indices"].astype(np.int32)),
            torch.from_numpy(problem["data"]),
            size=(rows, columns),
            device=device,
        )
        by_column = self.A.to_sparse_csc()
        self.At = torch.sparse_csr_tensor(
            by_column.ccol_indices(),
            by_column.row_indices(),
            by_column.values(),
            size=(columns, rows),
        )
        span = np.log(spread)
        shape = (len(problem["term_names"]), candidates)
        self.factors = np.exp(np.random.default_rng(0).uniform(-span, span, shape))
        self.factors[:, 0] = 1
        weights = problem["term_rows"].T @ self.factors
        self.quadratic = torch.from_numpy(weights.astype(np.float32)).to(device)
        for name in ("over", "under", "target", "limit"):
            setattr(self, name, torch.from_numpy(problem[name]).to(device)[:, None])
        self.penalty = float(problem["penalty"])
        self.mean_rows = torch.from_numpy(problem["mean_rows"]).to(device)
        self.mean_limit = torch.from_numpy(problem["mean_limit"]).to(device)[:, None]
        self.mean_penalty = torch.from_numpy(problem["mean_penalty"]).to(device)[:, None]
        self.smooth = torch.from_numpy(problem["smooth"]).to(device)
        self.start = torch.zeros((columns, candidates), device=device)

    def value(self, x: torch.Tensor, dose: torch.Tensor) -> torch.Tensor:
        """Objetivo de cada candidato."""
        above, below = (dose - self.target).clamp(min=0), (self.target - dose).clamp(min=0)
        excess = (dose - self.limit).clamp(min=0)
        per_voxel = self.quadratic * dose**2 + self.over * above**2 + self.under * below**2
        per_voxel += self.penalty * excess**2
        mean_excess = (self.mean_rows @ dose - self.mean_limit).clamp(min=0)
        means = (self.mean_penalty * mean_excess**2).sum(0)
        return per_voxel.sum(0, dtype=torch.float64) + means + (x * (self.smooth @ x)).sum(0)

    def gradient(self, x: torch.Tensor, dose: torch.Tensor) -> torch.Tensor:
        """Gradiente de cada candidato, dada ya la dosis."""
        slope = (
            self.quadratic * dose
            + self.over * (dose - self.target).clamp(min=0)
            - self.under * (self.target - dose).clamp(min=0)
            + self.penalty * (dose - self.limit).clamp(min=0)
        )
        mean_excess = (self.mean_rows @ dose - self.mean_limit).clamp(min=0)
        slope += self.mean_rows.T @ (self.mean_penalty * mean_excess)
        return 2 * (self.At @ slope + self.smooth @ x)

    def wait(self) -> None:
        """Espera a que la GPU termine, para medir bien el tiempo."""
        if self.device == "cuda":
            torch.cuda.synchronize()


def time_gradient(problem: BatchProblem, seconds: float = 3.0) -> float:
    """Milisegundos por gradiente del lote completo."""
    x = problem.start + 0.5
    problem.gradient(x, problem.A @ x)
    problem.wait()
    count, begin = 0, time.perf_counter()
    while time.perf_counter() - begin < seconds:
        problem.gradient(x, problem.A @ x)
        problem.wait()
        count += 1
    return round(1000 * (time.perf_counter() - begin) / count, 2)


def solve(
    problem: BatchProblem, reference: float, limit: int = MAX_ITERATIONS, stall: float = 0
) -> dict:
    """Gradiente proyectado acelerado, con paso y reinicio propios de cada candidato.

    Para cuando el primer candidato llega a la tolerancia o al agotar `limit` iteraciones. Con
    `stall`, para cuando ningún candidato mejora más de esa fracción en `STALL_WINDOW` iteraciones.
    """
    x = y = problem.start
    dose_x = dose_y = problem.A @ x
    candidates = x.shape[1]
    momentum = torch.ones(candidates, device=x.device)
    curvature = torch.full((candidates,), 1.0, device=x.device)
    best = problem.value(x, dose_x)
    begin, products, history = time.perf_counter(), 0, []
    earlier = best
    for iteration in range(1, limit + 1):
        slope, value_y = problem.gradient(y, dose_y), problem.value(y, dose_y)
        while True:  # aumenta la curvatura de los candidatos cuyo paso es demasiado largo
            new = (y - slope / curvature).clamp(min=0)
            dose_new = problem.A @ new
            value_new = problem.value(new, dose_new)
            step = new - y
            model = value_y + (slope * step).sum(0) + 0.5 * curvature * (step**2).sum(0)
            products += 1
            too_long = value_new > model + 1e-6 * value_y.abs()
            if not bool(too_long.any()):
                break
            curvature = torch.where(too_long, 2 * curvature, curvature)
        worse = value_new > best
        following = (1 + (1 + 4 * momentum**2).sqrt()) / 2
        pull = torch.where(worse, 0.0, (momentum - 1) / following)
        momentum = torch.where(worse, 1.0, following)
        y, dose_y = new + pull * (new - x), dose_new + pull * (dose_new - dose_x)
        x, dose_x, best = new, dose_new, value_new
        curvature = 0.95 * curvature
        if iteration % CHECK_EVERY == 0:
            gap = float(best[0]) / reference - 1
            history.append((iteration, round(time.perf_counter() - begin, 2), round(gap, 5)))
            if gap <= TOLERANCE and limit == MAX_ITERATIONS and not stall:
                break
        if stall and iteration % STALL_WINDOW == 0:
            if bool(((earlier - best) <= stall * best).all()):
                break
            earlier = best
    problem.wait()
    return {
        "seconds": round(time.perf_counter() - begin, 2),
        "iterations": iteration,
        "products": products,
        "gap": history[-1][2],
        "history": history[:: max(1, len(history) // 8)],
        "values": best.tolist(),
        "x": x,
    }


def check_batch(data: dict, reference: float) -> None:
    """Comprueba que todo el lote converge: lo compara con el mismo lote y muchas iteraciones."""
    problem = BatchProblem(data, "cuda", 16)
    short = np.array(solve(problem, reference)["values"])
    long = np.array(solve(problem, reference, limit=2500)["values"])
    print("distancia al óptimo de cada candidato (%):", np.round(100 * (short / long - 1), 2))


def save_candidates(data: dict, reference: float, patient: str) -> None:
    """Resuelve 64 candidatos con pesos muy distintos y los guarda para `t004_score.py`."""
    problem = BatchProblem(data, "cuda", 64, spread=10)
    result = solve(problem, reference, limit=4000, stall=5e-4)
    target = ROOT / "data" / "interim" / f"t004_{patient}_candidates.npz"
    np.savez(target, x=result["x"].cpu().numpy(), factors=problem.factors, names=data["term_names"])
    print(
        "64 candidatos en", result["seconds"], "s e", result["iterations"], "iteraciones;", end=" "
    )
    print("distancia del primero:", result["gap"])


def main() -> None:
    """Mide y guarda el resultado."""
    patient = sys.argv[1]
    data = dict(np.load(ROOT / "data" / "interim" / f"t004_{patient}.npz"))
    reference = float(data["reference"])
    if "--check" in sys.argv:
        check_batch(data, reference)
        return
    if "--save" in sys.argv:
        save_candidates(data, reference, patient)
        return
    record = {"patient": patient, "reference": reference, "gpu": torch.cuda.get_device_name()}
    for device, candidates in (("cpu", 1), ("cuda", 1), ("cuda", 16), ("cuda", 64)):
        problem = BatchProblem(data, device, candidates)
        name = f"{device}_x{candidates}"
        record[f"{name}_gradient_ms"] = time_gradient(problem)
        if device == "cuda":
            record[f"{name}_solve"] = solve(problem, reference)
        if device == "cuda":
            del record[f"{name}_solve"]["values"], record[f"{name}_solve"]["x"]
        print(name, record[f"{name}_gradient_ms"], record.get(f"{name}_solve", ""), flush=True)
    record["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
