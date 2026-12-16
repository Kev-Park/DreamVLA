"""Standalone AnyTO example: torque-limited inverted pendulum swing-up in ~45 lines with zero external assets."""
import casadi as ca
import numpy as np
from anyto import NLP, add_hs_defects, jerk_sq, run_ipopt_nlp


def solve_pendulum_swingup(n: int = 24, tau_max: float = 3.5, verbose: bool = False):
    m, L, g = 1.0, 0.5, 9.81
    I = m * L * L
    nlp = NLP()
    Q = nlp.var(1, n + 1)
    Qm = nlp.var(1, n)
    V = nlp.var(1, n + 1)
    Vm = nlp.var(1, n)
    A = nlp.var(1, n + 1)
    Am = nlp.var(1, n)
    T = nlp.var(1, lb=0.8, ub=3.5)
    integ = lambda q, dq: q + dq

    def dyn(q, v, a):
        tau = I * a + m * g * L * ca.sin(q)
        return [(tau / tau_max, -1.0, 1.0)]

    nlp.subject_to(dyn, [Q, V, A])
    nlp.subject_to(dyn, [Qm, Vm, Am])
    nlp.subject_to(
        lambda q0, qm, q1, v0, vm, v1, a0, am, a1, t: (
            rows := [],
            add_hs_defects(rows, q0, qm, q1, v0, vm, v1, a0, am, a1, t / n, integ),
        )[0],
        [Q[:, :-1], Qm, Q[:, 1:], V[:, :-1], Vm, V[:, 1:], A[:, :-1], Am, A[:, 1:], T],
    )
    nlp.minimize(
        lambda a0, am, a1, t: 1e-2 * jerk_sq(a0, am, a1, t / n) + 1e-3 * (a0**2 + 4 * am**2 + a1**2) * (t / n),
        [A[:, :-1], Am, A[:, 1:], T],
    )
    nlp.bound(Q[:, 0], 0.0, 0.0)
    nlp.bound(V[:, 0], 0.0, 0.0)
    nlp.bound(Q[:, -1], np.pi, np.pi)
    nlp.bound(V[:, -1], 0.0, 0.0)

    x0 = np.zeros(nlp.nx)
    s_n, s_m = np.linspace(0.0, 1.0, n + 1), (np.arange(n) + 0.5) / n
    x0[Q] = np.pi * s_n - 1.2 * np.sin(2.0 * np.pi * s_n)
    x0[Qm] = np.pi * s_m - 1.2 * np.sin(2.0 * np.pi * s_m)
    x0[T] = 2.0
    x_sol, meta = run_ipopt_nlp(nlp, x0, tag='pendulum', max_iter=200, verbose=verbose)
    return x_sol, meta


if __name__ == '__main__':
    _, meta = solve_pendulum_swingup(verbose=False)
    print('Solved standalone AnyTO pendulum swing-up:', meta)
    assert meta['ok'], meta
