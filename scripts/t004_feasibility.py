"""Prueba de factibilidad (T-004): cuánto cuesta optimizar un paciente real en este equipo.

Cada llamada mide un paciente con una o varias configuraciones y añade una línea por cada una a
`results/t004/mediciones.jsonl`. El problema es el de la plantilla de PortPy para el protocolo del
paciente. Preparar un paciente tarda minutos, así que la primera llamada lo guarda en
`data/interim/` y las demás lo reutilizan.

Una configuración es `solver,beamlets,x,y,z`: el solver y los factores de reducción. Por ejemplo,
`lbfgs,1,1,1,1` es la resolución completa y `CLARABEL,1,2,2,1` agrupa vóxeles de 2 × 2 × 1.
`lbfgs@1e8` cambia la penalización por superar un límite de dosis máxima o media. El solver
`none` no resuelve nada: con `--dump`, solo guarda el problema para la GPU.

Uso: uv run --group feasibility python scripts/t004_feasibility.py Prostate_Patient_1 lbfgs,1,1,1,1
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import pickle
import threading
import time
from pathlib import Path

import numpy as np
import portpy.photon as pp
import psutil
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "portpy" / "data"
CACHE_DIR = ROOT / "data" / "interim" / "t004"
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
        self.smooth, self.terms = [], []
        present = opt.my_plan.structures.get_structures()
        for term in template["objective_functions"]:
            if term["type"] == "smoothness-quadratic":
                qx, qy, rows, cols = opt.get_smoothness_matrix(matrix.beamlets_dict)
                weights = (0.6 * term["weight"] / cols, 0.4 * term["weight"] / rows)
                # PortPy las da densas y de enteros, y así multiplicarlas domina el tiempo.
                operators = [csr_matrix(operator, dtype=float) for operator in (qx, qy)]
                self.smooth = [(q, q.T.tocsr(), w) for q, w in zip(operators, weights, strict=True)]
                continue
            if term["structure_name"] not in present:
                continue
            index = matrix.get_opt_voxels_idx(term["structure_name"])
            if len(index) == 0:
                continue
            weight = term["weight"] / len(index)
            if term["type"] == "quadratic":
                self.quadratic[index] += weight
                self.terms.append((term["structure_name"], index, weight))
                continue
            key = opt.matching_keys(term, "dose")
            self.target[index] = opt.dose_to_gy(key, term[key]) / self.fractions
            (self.over if term["type"] == "quadratic-overdose" else self.under)[index] += weight
        self.limit = self._max_dose(opt, matrix, template, present)
        self.penalty = penalty / voxels
        self._mean_dose(opt, matrix, template, present)

    @staticmethod
    def _constraints(opt, template, present, kind: str) -> list[tuple[str, float]]:
        """Límites que PortPy impone: los clínicos, salvo los que la plantilla sustituye."""
        overrides = [c for c in template["constraints"] if c["type"] == kind]
        replaced = {c["parameters"]["structure_name"] for c in overrides}
        clinical = [
            c
            for c in opt.clinical_criteria.get_criteria()
            if c["type"] == kind and c["parameters"]["structure_name"] not in replaced
        ]
        limits = []
        for constraint in [*clinical, *overrides]:
            name = constraint["parameters"]["structure_name"]
            key = opt.matching_keys(constraint["constraints"], "limit")
            if key and name in present and name not in ("GTV", "CTV"):
                limits.append((name, opt.dose_to_gy(key, constraint["constraints"][key])))
        return limits

    def _max_dose(self, opt, matrix, template, present) -> np.ndarray:
        limit = np.full(self.A.shape[0], np.inf, np.float32)
        for name, dose in self._constraints(opt, template, present, "max_dose"):
            index = matrix.get_opt_voxels_idx(name)
            limit[index] = np.minimum(limit[index], dose / self.fractions)
        return limit

    def _mean_dose(self, opt, matrix, template, present) -> None:
        """Una fila por límite de dosis media, con el volumen de cada vóxel como peso."""
        rows, limits, weights = [], [], []
        for name, dose in self._constraints(opt, template, present, "mean_dose"):
            index = matrix.get_opt_voxels_idx(name)
            if len(index) == 0:
                continue
            volume = np.asarray(matrix.get_opt_voxels_volume_cc(name), dtype=np.float32)
            row = np.zeros(self.A.shape[0], np.float32)
            row[index] = volume / volume.sum()
            rows.append(row)
            inside = matrix.get_fraction_of_vol_in_calc_box(name)
            limits.append(dose / inside / self.fractions)
            weights.append(self.penalty * len(index))
        self.mean_rows = np.array(rows, np.float32).reshape(len(rows), self.A.shape[0])
        self.mean_limit = np.array(limits, np.float32)
        self.mean_penalty = np.array(weights, np.float32)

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
        slope += 2 * self.penalty * excess
        if with_penalty:
            mean_excess = np.maximum(self.mean_rows @ dose - self.mean_limit, 0)
            value += float(self.mean_penalty @ mean_excess**2)
            slope += 2 * (self.mean_penalty * mean_excess) @ self.mean_rows
        gradient = (self.At @ slope).astype(float)
        for operator, transposed, weight in self.smooth:
            step = operator @ x
            value += weight * float(step @ step)
            gradient += 2 * weight * (transposed @ step)
        return value, gradient


def criteria_ratios(plan, solution, criteria) -> dict[str, float]:
    """Valor de cada criterio clínico dividido por su límite: 1 o menos significa cumplido."""
    ratios = {}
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
        detail = "/".join(str(v) for k, v in parameters.items() if k != "structure_name")
        ratios[" ".join([name, item["type"], detail]).strip()] = float(value) / limit
    return ratios


def expand_cropped(self, struct_name=None, margin_mm=None, new_struct_name=None, **options):
    """Sustituye a `Structures.expand`: dilata solo la caja que rodea a la estructura.

    Da el mismo resultado, porque la dilatación no puede salir de esa caja, y evita recorrer los
    más de cien millones de vóxeles del TC en cada paso.
    """
    mask = options.get("mask_3d")
    if mask is None:
        position = self.structures_dict["name"].index(struct_name)
        mask = self.structures_dict["structure_mask_3d"][position]
    if margin_mm <= 0 or not mask.any():
        return ORIGINAL_EXPAND(self, struct_name, margin_mm, new_struct_name, **options)
    # Mismas iteraciones que PortPy: todas crecen en x e y, y solo la primera tanda en z.
    in_x, _, in_z = np.maximum(
        np.round(margin_mm / np.asarray(self._ct_voxel_resolution_xyz_mm)), 1
    )
    rounds = max(1, int(in_x / in_z))
    per_round = max(1, round(in_x / rounds))
    growth = (per_round, rounds * per_round, rounds * per_round)
    box = []
    for axis in range(3):
        others = tuple(other for other in range(3) if other != axis)
        used = np.flatnonzero(mask.any(axis=others))
        box.append(slice(max(0, used[0] - growth[axis]), used[-1] + 1 + growth[axis]))
    result = np.zeros_like(mask)
    result[tuple(box)] = ORIGINAL_EXPAND(
        self, margin_mm=margin_mm, mask_3d=mask[tuple(box)], return_mask=True
    )
    if new_struct_name in self.structures_dict["name"]:
        self.modify_structure(struct_name=struct_name, mask_3d=result)
    elif new_struct_name is not None:
        self.create_structure(new_struct_name=new_struct_name, mask_3d=result)
    return result if options.get("return_mask") else None


ORIGINAL_EXPAND = pp.Structures.expand


def load(patient: str, beam_ids: list[int] | None):
    """Carga un paciente y su plantilla, por defecto con los haces del planificador."""
    data = pp.DataExplorer(data_dir=str(DATA_DIR))
    data.patient_id = patient
    protocol = PROTOCOLS[patient.split("_")[0]]
    ct, structs, beams = pp.CT(data), pp.Structures(data), pp.Beams(data, beam_ids=beam_ids)
    criteria = pp.ClinicalCriteria(data, protocol_name=protocol)
    template = data.load_config_opt_params(protocol_name=protocol)
    pp.Structures.expand = expand_cropped
    structs.create_opt_structures(opt_params=template, clinical_criteria=criteria)
    matrix = pp.InfluenceMatrix(ct=ct, structs=structs, beams=beams)
    plan = pp.Plan(
        ct=ct, structs=structs, beams=beams, inf_matrix=matrix, clinical_criteria=criteria
    )
    return plan, criteria, template


def load_cached(patient: str, beam_ids: list[int] | None):
    """Devuelve el paciente preparado y lo que tardó en prepararse la primera vez."""
    suffix = "_" + "-".join(map(str, beam_ids)) if beam_ids else ""
    path = CACHE_DIR / f"{patient}{suffix}.pkl"
    if not path.exists():
        begin = time.perf_counter()
        prepared = load(patient, beam_ids)
        seconds = time.perf_counter() - begin
        masks = prepared[0].structures.structures_dict["structure_mask_3d"]
        masks[:] = [np.asarray(mask).astype(np.uint8) for mask in masks]
        voxel_map = prepared[0].inf_matrix.opt_voxels_dict["ct_to_dose_voxel_map"]
        voxel_map[:] = [np.asarray(part).astype(np.int32) for part in voxel_map]
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")
        with partial.open("wb") as handle:
            pickle.dump((prepared, seconds), handle, protocol=5)
        partial.replace(path)
    with path.open("rb") as handle:  # archivo propio, creado por esta misma función
        return pickle.load(handle)


class MemoryPeak:
    """Memoria que añade un bloque de código, muestreada cada 50 ms."""

    def __enter__(self):
        self._process, self._stop = psutil.Process(), threading.Event()
        self._base = self._peak = self._process.memory_info().rss
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def _sample(self) -> None:
        while not self._stop.wait(0.05):
            self._peak = max(self._peak, self._process.memory_info().rss)

    def __exit__(self, *_) -> None:
        self._stop.set()
        self._thread.join()
        self.gigabytes = round((self._peak - self._base) / 1e9, 2)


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


def reduce_matrix(plan, beamlets: int, voxels: list[int]):
    """Agrupa beamlets y vóxeles; con todos los factores a 1 devuelve la matriz original."""
    original, options = plan.inf_matrix, {}
    if beamlets > 1:
        # Las dos medidas a la vez: si una coincide con la original, PortPy ignora la reducción.
        options["beamlet_width_mm"] = original.beamlet_width_mm * beamlets
        options["beamlet_height_mm"] = original.beamlet_height_mm * beamlets
    if max(voxels) > 1:
        grid = original.opt_voxels_dict["dose_voxel_resolution_xyz_mm"]
        options["opt_vox_xyz_res_mm"] = [n * mm for n, mm in zip(voxels, grid, strict=True)]
    if not options:
        return original
    reduced = original.create_down_sample(**options)
    if reduced.A.shape[1] != reduced.beamlets_dict[-1]["end_beamlet_idx"] + 1:
        raise RuntimeError("PortPy no redujo la matriz como se pidió")
    return reduced


def evaluate(plan, criteria, problem: DoseProblem, x: np.ndarray, reduced) -> dict:
    """Evalúa el plan sobre la matriz original, aunque se haya optimizado con la reducida."""
    solution = {"optimal_intensity": x, "inf_matrix": reduced}
    if reduced is not plan.inf_matrix:
        solution = reduced.sol_change_inf_matrix(solution, inf_matrix=plan.inf_matrix)
    dose = plan.inf_matrix.A @ solution["optimal_intensity"]  # Gy por fracción
    solution["dose_1d"] = dose
    ratios = criteria_ratios(plan, solution, criteria)
    to_percent = 100 * problem.fractions / plan.get_prescription()
    tumor = dose[plan.inf_matrix.get_opt_voxels_idx("PTV")]
    optimized = problem.A @ x.astype(np.float32)
    excess = optimized - problem.limit
    mean_excess = problem.mean_rows @ optimized - problem.mean_limit
    return {
        "objective": round(problem.objective(x, with_penalty=False)[0], 2),
        "max_excess_gy": round(float(excess.max()) * problem.fractions, 2),
        "mean_excess_gy": round(float(mean_excess.max(initial=-np.inf)) * problem.fractions, 2),
        "ptv_d95_pct": round(to_percent * float(pp.Evaluation.get_dose(solution, "PTV", 95)), 1),
        "ptv_dmax_pct": round(to_percent * float(tumor.max()), 1),
        "criteria_met": f"{sum(r <= 1.001 for r in ratios.values())}/{len(ratios)}",
    }


def run(plan, criteria, template, reduced, solver: str, arguments) -> dict:
    """Optimiza con una configuración y devuelve sus medidas."""
    solver, _, penalty = solver.partition("@")
    penalty = float(penalty or 1e8)
    opt = pp.Optimization(plan, inf_matrix=reduced, opt_params=template, clinical_criteria=criteria)
    begin = time.perf_counter()
    problem = DoseProblem(opt, reduced, template, penalty)
    build_s = time.perf_counter() - begin
    if solver == "none":
        dump(problem, None, arguments.patient)
        return {"voxels": reduced.A.shape[0], "nonzeros_millions": round(reduced.A.nnz / 1e6, 2)}
    with MemoryPeak() as memory:
        if solver == "lbfgs":
            size = reduced.A.shape[1]
            x, record = solve_lbfgs(problem, np.zeros(size), arguments.iterations)
            if arguments.dump:
                dump(problem, x, arguments.patient)
            changed = json.loads(json.dumps(template))
            for term in changed["objective_functions"]:
                if term.get("structure_name") in ("RECTUM", "BLADDER", "ESOPHAGUS", "HEART"):
                    term["weight"] *= 3
            again = DoseProblem(opt, reduced, changed, penalty)
            _, warm = solve_lbfgs(again, x, arguments.iterations)
            _, cold = solve_lbfgs(again, np.zeros(size), arguments.iterations)
            record["new_weights_warm_s"] = warm["solver_s"]
            record["new_weights_cold_s"] = cold["solver_s"]
        else:
            begin = time.perf_counter()
            x, record = solve_cvxpy(opt, solver, arguments.limit)
            record["with_modeling_s"] = round(time.perf_counter() - begin, 2)
    return {
        "voxels": reduced.A.shape[0],
        "beamlets": reduced.A.shape[1],
        "nonzeros_millions": round(reduced.A.nnz / 1e6, 2),
        "matrix_mb": round(problem.A.data.nbytes * 2 / 1e6),
        "build_s": round(build_s, 2),
        "solver_ram_gb": memory.gigabytes,
        **record,
        **evaluate(plan, criteria, problem, x, reduced),
    }


def dump(problem: DoseProblem, x: np.ndarray | None, patient: str) -> None:
    """Guarda el problema para `t004_gpu.py`, con el óptimo de referencia si hay solución."""
    target = ROOT / "data" / "interim" / f"t004_{patient}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    names = ("quadratic", "over", "under", "target", "limit", "penalty")
    names += ("mean_rows", "mean_limit", "mean_penalty")
    matrix = {name: getattr(problem.A, name) for name in ("data", "indices", "indptr", "shape")}
    smooth = sum(
        weight * (transposed @ operator) for operator, transposed, weight in problem.smooth
    )
    term_rows = np.zeros((len(problem.terms), problem.A.shape[0]), np.float32)
    for row, (_, index, weight) in zip(term_rows, problem.terms, strict=True):
        row[index] = weight
    np.savez(
        target,
        term_names=np.array([name for name, _, _ in problem.terms]),
        term_rows=term_rows,
        **matrix,
        **{name: getattr(problem, name) for name in names},
        smooth=smooth.toarray().astype(np.float32),
        reference=np.nan if x is None else problem.objective(x)[0],
    )


def main() -> None:
    """Mide las configuraciones pedidas y guarda cada resultado en cuanto termina."""
    parser = argparse.ArgumentParser()
    parser.add_argument("patient")
    parser.add_argument("runs", nargs="+", help="solver,beamlets,x,y,z")
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--limit", type=float, default=600, help="segundos máximos del solver")
    parser.add_argument("--beams", type=int, nargs="+", help="solo estos haces, para depurar")
    parser.add_argument(
        "--dump", action="store_true", help="guarda el problema de `lbfgs` para la GPU"
    )
    arguments = parser.parse_args()

    silence = io.StringIO()  # PortPy escribe mucho por pantalla
    begin = time.perf_counter()
    with contextlib.redirect_stdout(silence):
        (plan, criteria, template), prepare_s = load_cached(arguments.patient, arguments.beams)
    common = {
        "patient": arguments.patient,
        "beams": len(plan.beams.get_all_beam_ids()),
        "prepare_s": round(prepare_s, 1),
        "load_s": round(time.perf_counter() - begin, 1),
    }
    print(json.dumps(common), flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    matrices = {}
    for text in arguments.runs:
        solver, *factors = text.split(",")
        beamlets, *voxels = map(int, factors)
        with contextlib.redirect_stdout(silence):
            if (key := (beamlets, *voxels)) not in matrices:
                matrices[key] = reduce_matrix(plan, beamlets, voxels)
            measures = run(plan, criteria, template, matrices[key], solver, arguments)
        record = {**common, "solver": solver, "beamlet_factor": beamlets, "voxel_factor": voxels}
        record |= measures
        with OUTPUT.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(text, json.dumps(measures, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
