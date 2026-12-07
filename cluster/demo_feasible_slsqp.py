"""Stop a feasibility polish as soon as its independent acceptance gate passes."""
import numpy as np
from scipy.optimize import minimize, OptimizeResult


def minimize_until_feasible(fun, x0, *, is_feasible, **kwargs):
    class FeasibleCandidate(Exception):
        def __init__(self, x, iterations):
            self.x = np.array(x, copy=True)
            self.iterations = iterations

    iterations = 0

    def check(x):
        nonlocal iterations
        iterations += 1
        if is_feasible(x):
            raise FeasibleCandidate(x, iterations)

    try:
        return minimize(fun, x0, callback=check, **kwargs)
    except FeasibleCandidate as candidate:
        return OptimizeResult(x=candidate.x, nit=candidate.iterations,
                              success=True, message='Physical acceptance gate passed')
