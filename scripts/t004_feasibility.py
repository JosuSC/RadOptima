"""Prueba de factibilidad (T-004): cuánto cuesta optimizar un paciente real en este equipo.

Cada llamada mide un paciente, una resolución y un solver en su propio proceso, para que la
memoria pico sea la suya, y añade una línea a `results/t004/mediciones.jsonl`. El problema es el
de la plantilla de PortPy para el protocolo del paciente.

Uso: uv run --group feasibility python scripts/t004_feasibility.py Prostate_Patient_1
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import portpy.photon as pp
import psutil
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "portpy" / "data"
OUTPUT = ROOT / "results" / "t004" / "mediciones.jsonl"
PROTOCOLS = {"Prostate": "Prostate_26Fx", "Lung": "Lung_2Gy_30Fx"}


class DoseProblem:
    """El problema de la plantilla escrito por vóxel, con los límites de dosis como penalización.

    Un gradiente cuesta dos productos por la matriz A, que es lo que costaría en el solver rápido.
    """

    def __init__(self, opt: pp.Optimization, matrix, template: dict, penalty: float) -> None:
        self.A = matrix.A.tocsr().astype(np.float32)
        self.At = self.A.T.tocsr()
        self.fractions = opt.clinical_criteria.get_num_of_fractions()
        voxels = self.A.shape[0]
        self.quadratic = np.zeros(voxels, np.float32)
        self.over = np.zeros(voxels, np.float32)
        self.under = np.zeros(voxels, np.float32)
        self.target = np.zeros(voxels, np.float32)
        self.smooth = []
        present = opt.my_plan.structures.get_structures()
        for term in template["objective_functions"]:
            if term["type"] == "smoothness-quadratic":
                qx, qy, rows, cols = opt.get_smoothness_matrix(matrix.beamlets_dict)
                self.smooth = [(qx, 0.6 * term["weight"] / cols), (qy, 0.4 * term["weight"] / rows)]
                continue
            if term["structure_name"] not in present:
                continue
            index = matrix.get_opt_voxels_idx(term["structure_name"])
            if len(index) == 0:
                continue
            weight = term["weight"] / len(index)
            if term["type"] == "quadratic":
                self.quadratic[index] += weight
                continue
            key = opt.matching_keys(term, "dose")
            self.target[index] = opt.dose_to_gy(key, term[key]) / self.fractions
            (self.over if term["type"] == "quadratic-overdose" else self.under)[index] += weight
        self.limit = self._max_dose(opt, matrix, template, present)
        self.penalty = penalty / voxels

    def _max_dose(self, opt, matrix, template, present) -> np.ndarray:
        limit = np.full(self.A.shape[0], np.inf, np.float32)
        overrides = {c["parameters"]["structure_name"]: c for c in template["constraints"]}
        criteria = [
            c
            for c in opt.clinical_criteria.get_criteria()
            if c["type"] == "max_dose" and c["parameters"]["structure_name"] not in overrides
        ]
        for criterion in [*criteria, *overrides.values()]:
            name = criterion["parameters"]["structure_name"]
            key = opt.matching_keys(criterion["constraints"], "limit")
            if not key or name in ("GTV", "CTV") or name not in present:
                continue
            index = matrix.get_opt_voxels_idx(name)
            dose = opt.dose_to_gy(key, criterion["constraints"][key]) / self.fractions
            limit[index] = np.minimum(limit[index], dose)
        return limit

    def objective(self, x: np.ndarray, with_penalty: bool = True) -> tuple[float, np.ndarray]:
        """Valor y gradiente del objetivo."""
        dose = self.A @ x.astype(np.float32)
        above = np.maximum(dose - self.target, 0)
        below = np.maximum(self.target - dose, 0)
        excess = np.maximum(dose - self.limit, 0) if with_penalty else np.zeros_like(dose)
        value = float(
            self.quadratic @ dose**2
            + self.over @ above**2
            + self.under @ below**2
            + self.penalty * (excess @ excess)
        )
        slope = 2 * (self.quadratic * dose + self.over * above - self.under * below)
        gradient = (self.At @ (slope + 2 * self.penalty * excess)).astype(float)
        for operator, weight in self.smooth:
            step = operator @ x
            value += weight * float(step @ step)
            gradient += 2 * weight * (operator.T @ step)
        return value, gradient


def count_criteria(plan, solution, criteria) -> tuple[int, int]:
    """Cuenta los criterios con límite que se cumplen, sobre la matriz original."""
    met = total = 0
    present = plan.structures.get_structures()
    prescription = plan.get_prescription()
    fractions = criteria.get_num_of_fractions()
    evaluate = pp.Evaluation
    for item in criteria.get_criteria():
        parameters, bounds = item["parameters"], item["constraints"]
        name = parameters["structure_name"]
        if name not in present or len(plan.inf_matrix.get_opt_voxels_idx(name)) == 0:
            continue
        if "limit_volume_perc" in bounds:
            value = evaluate.get_volume(solution, name, parameters["dose_gy"] / fractions)
            limit = bounds["limit_volume_perc"]
        elif "limit_dose_gy" in bounds or "limit_dose_perc" in bounds:
            limit = bounds.get(
                "limit_dose_gy", bounds.get("limit_dose_perc", 0) * prescription / 100
            )
            if item["type"] == "max_dose":
                value = evaluate.get_max_dose(solution, name) * fractions
            elif item["type"] == "mean_dose":
                value = evaluate.get_mean_dose(solution, name) * fractions
            else:
                volume = parameters.get("volume_perc")
                if volume is None:
                    size = plan.structures.get_volume_cc(name)
                    volume = min(100.0, 100 * parameters["volume_cc"] / size)
                value = evaluate.get_dose(solution, name, volume) * fractions
        else:
            continue
        total += 1
        met += value <= limit * 1.001
    return met, total


def load(patient: str):
    """Carga un paciente con los haces del planificador y su plantilla."""
    data = pp.DataExplorer(data_dir=str(DATA_DIR))
    data.patient_id = patient
    protocol = PROTOCOLS[patient.split("_")[0]]
    ct, structs, beams = pp.CT(data), pp.Structures(data), pp.Beams(data)
    criteria = pp.ClinicalCriteria(data, protocol_name=protocol)
    template = data.load_config_opt_params(protocol_name=protocol)
    structs.create_opt_structures(opt_params=template, clinical_criteria=criteria)
    matrix = pp.InfluenceMatrix(ct=ct, structs=structs, beams=beams)
    plan = pp.Plan(
        ct=ct, structs=structs, beams=beams, inf_matrix=matrix, clinical_criteria=criteria
    )
    return ct, beams, plan, criteria, template


def solve_cvxpy(opt, solver: str, limit_s: float) -> tuple[np.ndarray, dict]:
    """Resuelve con CVXPY, el solver de referencia."""
    opt.create_cvxpy_problem()
    options = {"time_limit": limit_s} if solver == "CLARABEL" else {"time_limit_secs": limit_s}
    solution, problem = opt.solve(return_cvxpy_prob=True, solver=solver, **options)
    stats = problem.solver_stats
    return np.asarray(solution["optimal_intensity"]), {
        "status": problem.status,
        "solver_s": round(stats.solve_time or 0, 2),
        "iterations": stats.num_iters,
    }


def solve_lbfgs(problem: DoseProblem, start: np.ndarray, iterations: int):
    """Resuelve con gradiente proyectado de memoria limitada."""
    begin = time.perf_counter()
    result = minimize(
        problem.objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, None)] * len(start),
        options={"maxiter": iterations, "maxfun": 2 * iterations, "ftol": 1e-9, "gtol": 1e-9},
    )
    seconds = time.perf_counter() - begin
    return result.x, {
        "status": result.message,
        "solver_s": round(seconds, 2),
        "iterations": int(result.nit),
        "ms_per_gradient": round(1000 * seconds / result.nfev, 1),
    }


def main() -> None:
    """Mide un caso y guarda el resultado."""
    parser = argparse.ArgumentParser()
    parser.add_argument("patient")
    parser.add_argument("--solver", choices=["CLARABEL", "SCS", "lbfgs"], default="lbfgs")
    parser.add_argument("--beamlets", type=int, default=0, help="factor sobre el beamlet más fino")
    parser.add_argument("--voxels", type=int, nargs=3, default=None, help="factores x y z del TC")
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--limit", type=float, default=600, help="segundos máximos del solver")
    parser.add_argument("--dump", action="store_true", help="guarda el problema para medir la GPU")
    arguments = parser.parse_args()

    folder = DATA_DIR / arguments.patient
    begin = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        ct, beams, plan, criteria, template = load(arguments.patient)
        load_s = time.perf_counter() - begin
        reduced = plan.inf_matrix
        options = {}
        if arguments.beamlets:
            options["beamlet_width_mm"] = beams.get_finest_beamlet_width() * arguments.beamlets
            options["beamlet_height_mm"] = beams.get_finest_beamlet_height() * arguments.beamlets
        if arguments.voxels:
            pairs = zip(ct.get_ct_res_xyz_mm(), arguments.voxels, strict=True)
            options["opt_vox_xyz_res_mm"] = [size * factor for size, factor in pairs]
        if options:
            reduced = plan.inf_matrix.create_down_sample(**options)
        opt = pp.Optimization(
            plan, inf_matrix=reduced, opt_params=template, clinical_criteria=criteria
        )
        begin = time.perf_counter()
        problem = DoseProblem(opt, reduced, template, penalty=1e6)
        if arguments.dump:
            target = ROOT / "data" / "interim" / f"t004_{arguments.patient}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                target,
                data=problem.A.data,
                indices=problem.A.indices,
                indptr=problem.A.indptr,
                shape=problem.A.shape,
                quadratic=problem.quadratic,
                over=problem.over,
                under=problem.under,
                target=problem.target,
                limit=problem.limit,
                penalty=problem.penalty,
            )
        if arguments.solver == "lbfgs":
            size = reduced.A.shape[1]
            x, record = solve_lbfgs(problem, np.zeros(size), arguments.iterations)
            changed = json.loads(json.dumps(template))
            for term in changed["objective_functions"]:
                if term.get("structure_name") in ("RECTUM", "BLADDER", "ESOPHAGUS", "HEART"):
                    term["weight"] *= 3
            again = DoseProblem(opt, reduced, changed, penalty=1e6)
            _, warm = solve_lbfgs(again, x, arguments.iterations)
            _, cold = solve_lbfgs(again, np.zeros(size), arguments.iterations)
            record["new_weights_warm_s"] = warm["solver_s"]
            record["new_weights_cold_s"] = cold["solver_s"]
        else:
            x, record = solve_cvxpy(opt, arguments.solver, arguments.limit)
        optimize_s = time.perf_counter() - begin
        solution = {"optimal_intensity": x, "inf_matrix": reduced}
        if options:
            solution = reduced.sol_change_inf_matrix(solution, inf_matrix=plan.inf_matrix)
        met, total = count_criteria(plan, solution, criteria)
        dose = plan.inf_matrix.A @ solution["optimal_intensity"]
        ptv = dose[plan.inf_matrix.get_opt_voxels_idx("PTV")]
        excess = problem.A @ x.astype(np.float32) - problem.limit
        record |= {
            "objective": round(problem.objective(x, with_penalty=False)[0], 2),
            "max_excess_gy": round(float(excess.max()) * problem.fractions, 2),
            "ptv_d95_pct": round(
                100
                * pp.Evaluation.get_dose(solution, "PTV", 95)
                * problem.fractions
                / plan.get_prescription(),
                1,
            ),
            "ptv_dmax_pct": round(
                100 * float(ptv.max()) * problem.fractions / plan.get_prescription(), 1
            ),
            "criteria_met": f"{met}/{total}",
        }
    record = {
        "patient": arguments.patient,
        "solver": arguments.solver,
        "beamlet_factor": arguments.beamlets,
        "voxel_factor": arguments.voxels,
        "voxels": reduced.A.shape[0],
        "beamlets": reduced.A.shape[1],
        "nonzeros_millions": round(reduced.A.nnz / 1e6, 1),
        "matrix_mb": round(problem.A.data.nbytes * 2 / 1e6),
        "disk_gb": round(sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e9, 2),
        "load_s": round(load_s, 1),
        "optimize_total_s": round(optimize_s, 1),
        "peak_ram_gb": round(psutil.Process().memory_info().peak_wset / 1e9, 1),
        **record,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(re.sub(r'", "|, "', "\n", json.dumps(record, ensure_ascii=False)))


if __name__ == "__main__":
    main()
