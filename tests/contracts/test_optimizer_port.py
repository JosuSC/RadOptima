"""P3: forma del puerto `Optimizer`."""

from radoptima.ports.protocols import Optimizer


class SinglePlanSolver:
    def optimize(self, case, params, warm_start=None): ...


class BatchSolver(SinglePlanSolver):
    def optimize_batch(self, case, candidates, warm_start=None): ...


def test_a_solver_must_also_solve_batches():
    assert isinstance(BatchSolver(), Optimizer)
    assert not isinstance(SinglePlanSolver(), Optimizer)
