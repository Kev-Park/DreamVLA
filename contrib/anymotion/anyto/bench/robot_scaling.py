"""Real-robot load / FK / RNEA / CRBA / AD scaling benchmark (8 robots, 6-29 DoF).

Run from repo root:
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. .venv/bin/python anyto/bench/robot_scaling.py . outputs/anyto/bench/robot_scaling.json
"""
import json
import sys
import time
from pathlib import Path

import casadi as ca
import numpy as np

from anyto import Robot, jit_batch

ROBOTS = ['l2w', 'as2w', 'l2', 'as2', 'beni', 'tron2_wf', 'tron2_sf', 'g1']
N, REP = 250, 7


def med(fn, rep=REP):
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def bench_fn(fun, args_np):
    scalar = med(lambda: [fun(*(a[k] for a in args_np)) for k in range(N)], rep=3)
    vm_map = fun.map(N)
    targs = [np.ascontiguousarray(a.T) for a in args_np]
    vm = med(lambda: vm_map(*targs))
    t0 = time.perf_counter()
    b = jit_batch(fun, opt='-O3')
    b(*args_np)
    t_cc = time.perf_counter() - t0
    jit = med(lambda: b(*args_np))
    ref = np.asarray(vm_map(*targs), float).T
    err = float(np.max(np.abs(np.asarray(b(*args_np)).reshape(ref.shape) - ref)))
    return dict(
        n_instr=int(fun.n_instructions()),
        scalar_ms=scalar * 1e3,
        vm_map_ms=vm * 1e3,
        jit_ms=jit * 1e3,
        first_call_s=t_cc,
        speedup_vs_scalar=scalar / jit,
        speedup_vs_map=vm / jit,
        max_abs_err=err,
    )


def main():
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / 'outputs' / 'anyto' / 'bench' / 'robot_scaling.json'
    rows = []
    for name in ROBOTS:
        cfg = root / 'assets' / name / 'robot.json'
        t0 = time.perf_counter()
        rb = Robot(cfg)
        t_cold = time.perf_counter() - t0
        t_warm = med(lambda: Robot(cfg), rep=5)
        t, rng = rb.tree, np.random.default_rng(0)
        Q = np.tile(t.neutral(), (N, 1))
        Q[:, rb.iq] = rng.uniform(-0.3, 0.3, (N, rb.nj))
        V, A = rng.normal(0, 1, (N, rb.nv)), rng.normal(0, 1, (N, rb.nv))
        q, v, a = ca.SX.sym('q', t.nq), ca.SX.sym('v', t.nv), ca.SX.sym('a', t.nv)
        tb = time.perf_counter()
        _, op, of = t.sx_frames_fk(q)
        fk = ca.Function('fk', [q], [ca.vertcat(*op, *of)])
        rnea = ca.Function('rnea', [q, v, a], [t.sx_rnea(q, v, a)])
        crba = ca.Function('crba', [q], [ca.vec(t.sx_crba(q))])
        t_build = time.perf_counter() - tb
        ts0 = time.perf_counter()
        inv = rb.symbolic()['inv_dyn']
        t_sym = time.perf_counter() - ts0
        xs = [inv.sx_in(i) for i in range(inv.n_in())]
        x = ca.vertcat(*xs)
        r = inv.call(xs)[0]
        lam = ca.SX.sym('lam', r.numel())
        tj = time.perf_counter()
        J = ca.jacobian(r, x)
        fj = ca.Function('J', [x], [J])
        t_j = time.perf_counter() - tj
        th = time.perf_counter()
        H, _ = ca.hessian(ca.dot(lam, r), x)
        fh = ca.Function('H', [x, lam], [H])
        t_h = time.perf_counter() - th
        ad = dict(
            n_x=int(x.numel()),
            n_res=int(r.numel()),
            inv_dyn_instr=int(inv.n_instructions()),
            jac_nnz=int(J.nnz()),
            jac_instr=int(fj.n_instructions()),
            jac_build_s=t_j,
            hess_nnz=int(H.nnz()),
            hess_instr=int(fh.n_instructions()),
            hess_build_s=t_h,
        )
        rows.append(dict(
            robot=name,
            nj=rb.nj,
            nq=t.nq,
            nv=t.nv,
            mass_kg=float(rb.mass),
            n_contact_pts=rb.npts,
            load_cold_ms=t_cold * 1e3,
            load_warm_ms=t_warm * 1e3,
            sx_build_ms=t_build * 1e3,
            symbolic_build_ms=t_sym * 1e3,
            fk=bench_fn(fk, [Q]),
            rnea=bench_fn(rnea, [Q, V, A]),
            crba=bench_fn(crba, [Q]),
            ad=ad,
        ))
        print(json.dumps(rows[-1]), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(n_samples=N, robots=rows), indent=2) + '\n')


if __name__ == '__main__':
    main()
