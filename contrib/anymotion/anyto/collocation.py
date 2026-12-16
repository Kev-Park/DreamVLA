"""Generic multi-phase & coupled multi-body Hermite-Simpson transcription, IPOPT solver, and 250 Hz dense sampler."""
import time
import casadi as ca
import numpy as np
from .dynamics import G
from .math import (
    SA, SL, SV, TAU_MARGIN, VEL_MARGIN,
    align_quat_hemi, eval_hermite_batch, eval_quad, fd_vel_acc, poly, ry_rz_quat,
)
from .nlp import NLP
from .robot import Robot


def alloc_body_vars(nlp: NLP, r, n: int, *, prev: dict | None = None, continuous_v: bool = True,
                    tau_margin: float = TAU_MARGIN, vel_margin: float = VEL_MARGIN, sv: float = SV,
                    has_u: bool = True, pos_bounds=None, quat_bound: float | None = None,
                    vel_bound: float | None = None, key_map: dict[str, str] | None = None) -> dict:
    km = key_map or {k: k for k in ('Q', 'Qm', 'Vs', 'Vms', 'As', 'Ams', 'Un', 'Um')}
    Q = nlp.var(r.nq, n + 1) if prev is None else np.hstack([prev[km['Q']][:, -1:], nlp.var(r.nq, n)])
    Qm = nlp.var(r.nq, n)
    Vs = nlp.var(r.nv, n + 1) if (prev is None or not continuous_v) else np.hstack([prev[km['Vs']][:, -1:], nlp.var(r.nv, n)])
    Vms, As, Ams = nlp.var(r.nv, n), nlp.var(r.nv, n + 1), nlp.var(r.nv, n)
    out = {km['Q']: Q, km['Qm']: Qm, km['Vs']: Vs, km['Vms']: Vms, km['As']: As, km['Ams']: Ams}
    if has_u and getattr(r, 'nj', 0) > 0:
        out[km['Un']] = nlp.var(r.nj, n + 1, lb=-tau_margin, ub=tau_margin)
        out[km['Um']] = nlp.var(r.nj, n, lb=-tau_margin, ub=tau_margin)
    has_j = hasattr(r, 'iq') and len(getattr(r, 'iq', ())) > 0
    if has_j:
        fin = np.isfinite(r.qlo) & np.isfinite(r.qhi)
        lim, qlo, qhi = r.iq[fin], r.qlo[fin], r.qhi[fin]
    for X, V in ((Q, Vs), (Qm, Vms)):
        if has_j:
            if len(lim):
                nlp.bound(X[lim], qlo[:, None], qhi[:, None])
            nlp.bound(V[r.iv], -vel_margin * r.w_max[:, None] / sv, vel_margin * r.w_max[:, None] / sv)
        if pos_bounds is not None:
            pb_ = list(zip(*pos_bounds)) if len(pos_bounds) == 2 and len(pos_bounds[0]) == 3 else pos_bounds
            for ax, (lo, hi) in enumerate(pb_):
                nlp.bound(X[ax], lo, hi)
        if quat_bound is not None:
            nlp.bound(X[3:7], -quat_bound, quat_bound)
        if vel_bound is not None:
            nlp.bound(V, -vel_bound, vel_bound)
    return out


def add_hs_defects(rows: list, q0, qm, q1, v0, vm, v1, a0, am, a1, h, integ: ca.Function, sv: float | None = None):
    (qe, ve, _), (qmp, vmp, _) = poly(q0, v0, a0, am, a1, h, 1.0, integ), poly(q0, v0, a0, am, a1, h, 0.5, integ)
    s = 1.0 if sv is None else sv
    rows.extend([((v1 - ve) / s, 0.0, 0.0), (q1 - qe, 0.0, 0.0), ((vm - vmp) / s, 0.0, 0.0), (qm - qmp, 0.0, 0.0)])


def ballistic_flight_guess(r: Robot, com_fn, q0: np.ndarray, q1: np.ndarray, n: int, T: float,
                           th0: float, th1: float, psi0: float = 0.0, psi1: float = 0.0,
                           q_tuck: np.ndarray | None = None, amp: float = 0.85, twist_win=None,
                           wt_shape=None, I_params: tuple[float, float] = (4.2, 2.4), v0=None):
    c0, c1 = np.array(com_fn(q0)).ravel(), np.array(com_fn(q1)).ravel()
    vx, vy, vz = (c1[0] - c0[0]) / T, (c1[1] - c0[1]) / T, (c1[2] - c0[2] + 0.5 * G * T ** 2) / T
    ta = np.linspace(0.0, T, n + 1)
    sa = ta / T
    wt = wt_shape(sa) if wt_shape is not None else np.sin(np.pi * sa) ** 2
    if abs(th1 - th0) > 1.0:
        inv_I = 1.0 / (I_params[0] - I_params[1] * wt)
        prog = np.concatenate(([0.0], np.cumsum(0.5 * (inv_I[:-1] + inv_I[1:]))))
        prog /= prog[-1]
    else:
        prog = 3 * sa ** 2 - 2 * sa ** 3
    th = th0 + (th1 - th0) * prog
    u_p = np.clip((sa - twist_win[0]) / (twist_win[1] - twist_win[0]), 0.0, 1.0) if twist_win else sa
    psi = psi0 + (psi1 - psi0) * (3 * u_p ** 2 - 2 * u_p ** 3)
    Q, prev_q = np.zeros((r.nq, n + 1)), q0[3:7].copy()
    for k in range(n + 1):
        p_des = np.array([c0[0] + vx * ta[k], c0[1] + vy * ta[k], c0[2] + vz * ta[k] - 0.5 * G * ta[k] ** 2])
        qt = align_quat_hemi(ry_rz_quat(float(th[k]), float(psi[k])), prev_q)
        prev_q = qt.copy()
        wb = 3 * sa[k] ** 2 - 2 * sa[k] ** 3
        qb = (1.0 - wb) * q0[r.iq] + wb * q1[r.iq]
        qj = np.clip(qb + amp * wt[k] * (q_tuck - qb), r.qlo + 0.02, r.qhi - 0.02) if q_tuck is not None else qb
        Q[:3, k], Q[3:7, k], Q[r.iq, k] = p_des, qt, qj
        Q[:3, k] += p_des - np.array(com_fn(Q[:, k])).ravel()
    Q[:, 0], Q[:, -1] = q0, q1
    Q[3:7, -1] = align_quat_hemi(Q[3:7, -1], prev_q)
    V, A = fd_vel_acc(r.tree, Q, ta, v0=v0)
    return Q, V, A


def default_ipopt_opts(max_iter: int = 1500, tol: float = 1e-6, verbose: bool = True, extra: dict | None = None) -> dict:
    return {
        'ipopt.max_iter': max_iter, 'ipopt.tol': tol, 'ipopt.print_level': 5 if verbose else 0, 'print_time': False,
        'ipopt.mu_strategy': 'monotone', 'ipopt.mumps_mem_percent': 4000,
        'ipopt.acceptable_tol': 1e-2, 'ipopt.acceptable_dual_inf_tol': 1e-2, 'ipopt.acceptable_compl_inf_tol': 1e-2,
        'ipopt.acceptable_constr_viol_tol': 1e-6, 'ipopt.acceptable_obj_change_tol': 5e-3, 'ipopt.acceptable_iter': 15,
        **(extra or {}),
    }


def run_ipopt_nlp(nlp: NLP, x0: np.ndarray, *, tag: str = 'anyto', max_iter: int = 1500, tol: float = 1e-6,
                  verbose: bool = True, ipopt: dict | None = None, clip_box: bool = False,
                  lam_x0: np.ndarray | None = None, lam_g0: np.ndarray | None = None,
                  return_duals: bool = False, solver=None) -> tuple[np.ndarray, dict]:
    if clip_box:
        lbx_all, ubx_all = np.concatenate(nlp.lbx), np.concatenate(nlp.ubx)
        free = np.isfinite(lbx_all) & np.isfinite(ubx_all) & ((ubx_all - lbx_all) > 4e-2)
        x0 = x0.copy()
        x0[free] = np.clip(x0[free], lbx_all[free] + 1.5e-2, ubx_all[free] - 1.5e-2)
    t0 = time.perf_counter()
    if solver is None:
        solver = nlp.solver(default_ipopt_opts(max_iter=max_iter, tol=tol, verbose=verbose, extra=ipopt))
    t_setup = time.perf_counter() - t0
    if verbose:
        print(f'[{tag}] compiled solver: nx={nlp.nx}, ng={len(nlp.lbg)}, setup={t_setup:.2f}s', flush=True)
    res = nlp.solve(solver, x0, lam_x0=lam_x0, lam_g0=lam_g0)
    t_wall = time.perf_counter() - t0
    stats = solver.stats()
    its = stats.get('iterations') or {}
    mu_hist = its.get('mu') or ()
    pr_hist = its.get('inf_pr') or ()
    meta = dict(
        ok=stats['return_status'] in ('Solve_Succeeded', 'Solved_To_Acceptable_Level'),
        status=stats['return_status'], iters=int(stats.get('iter_count', 0)),
        wall_s=t_wall, setup_s=t_setup, objective=float(res['f']), nx=int(nlp.nx), ng=int(len(nlp.lbg)),
        mu_last=float(mu_hist[-1]) if len(mu_hist) else float('nan'),
        inf_pr_last=float(pr_hist[-1]) if len(pr_hist) else float('nan'),
    )
    if return_duals:
        meta['lam_x'] = np.array(res['lam_x']).ravel()
        meta['lam_g'] = np.array(res['lam_g']).ravel()
    return np.array(res['x']).ravel(), meta


def sample_coupled_250hz(sol: list[dict], body_specs: list[tuple], dt: float = 1.0 / 250.0, *,
                         n_cycles: int = 1, cycle_shift: np.ndarray | None = None,
                         force_specs: list[tuple] | None = None, on_sample=None) -> dict:
    """Vectorized dense sampler: per-phase batched 4th-order Hermite-Simpson + SO(3) Magnus states and quadratic forces."""
    T_cyc = sum(p['T'] for p in sol)
    cyc_edges = np.concatenate(([0.0], np.cumsum([p['T'] for p in sol])))
    T_total = n_cycles * T_cyc
    t_grid = np.arange(0.0, T_total + 1e-9, dt)
    if t_grid[-1] < T_total - 1e-6:
        t_grid = np.append(t_grid, T_total)
    N = len(t_grid)
    cyc = np.minimum((t_grid / T_cyc).astype(int), n_cycles - 1) if n_cycles > 1 else np.zeros(N, int)
    t_cyc = np.clip(t_grid - cyc * T_cyc, 0.0, T_cyc)
    ip_all = np.clip(np.searchsorted(cyc_edges, t_cyc, side='right') - 1, 0, len(sol) - 1)
    K, FR, H = np.zeros(N, int), np.zeros(N), np.zeros(N)
    out = {'t': t_grid}
    for sfx, tree, *_ in body_specs:
        out[f'Q{sfx}'], out[f'V{sfx}'], out[f'A{sfx}'] = np.zeros((N, tree.nq)), np.zeros((N, tree.nv)), np.zeros((N, tree.nv))
    for out_k, _, _, dim in (force_specs or ()):
        out[out_k] = np.zeros((N, dim)) if dim > 1 else np.zeros(N)
    shift_vec = np.zeros(3) if cycle_shift is None else np.asarray(cycle_shift, float)
    q0_key = body_specs[0][2]
    for ip, item in enumerate(sol):
        m = np.flatnonzero(ip_all == ip)
        if not len(m):
            continue
        n = item[q0_key].shape[1] - 1
        h = item['T'] / n
        t_loc = np.clip(t_cyc[m] - cyc_edges[ip], 0.0, item['T'])
        k = np.minimum((t_loc / h).astype(int), n - 1)
        frac = np.clip((t_loc - k * h) / h, 0.0, 1.0)
        K[m], FR[m], H[m] = k, frac, h
        for sfx, tree, qk, vk, ak, amk, do_shift in body_specs:
            q, v, a = eval_hermite_batch(item[qk][:, k].T, item[vk][:, k].T, item[ak][:, k].T, item[amk][:, k].T,
                                         item[ak][:, k + 1].T, np.full(len(m), h), frac,
                                         floating_base=getattr(tree, 'has_free_base', None))
            if do_shift:
                q[:, :3] += cyc[m, None] * shift_vec
            out[f'Q{sfx}'][m], out[f'V{sfx}'][m], out[f'A{sfx}'][m] = q, v, a
        for out_k, fk, fmk, dim in (force_specs or ()):
            arr = item.get(fk)
            if arr is not None and arr.size > 0:
                val = eval_quad(arr, item[fmk], k, frac)
                out[out_k][m] = val[0] if dim == 1 else val.T
    if on_sample is not None:
        for gi in range(N):
            on_sample(out, gi, int(cyc[gi]), int(ip_all[gi]), sol[ip_all[gi]], int(K[gi]), float(FR[gi]), float(H[gi]), float(t_grid[gi]))
    all_edges = np.concatenate(([0.0], np.cumsum([item['T'] for _ in range(n_cycles) for item in sol])))
    out.update(modes=[sol[i].get('mode', sol[i].get('fly_mode', '')) for i in ip_all],
               phase_names=[f'c{c}_{sol[i]["name"]}' if n_cycles > 1 else sol[i]['name'] for c, i in zip(cyc, ip_all)],
               phase_idx=cyc * len(sol) + ip_all, cycle_idx=cyc,
               phase_edges=all_edges, cycle_duration=T_cyc, n_cycles=n_cycles)
    return out


def sample_multiphase_250hz(r: Robot, sol: list[dict], dt: float = 1.0 / 250.0, *, force_channels=None, assign_force_fn=None) -> dict:
    def _on(out, gi, cyc, ip, p, k, frac, h, tg):
        if p['L'].shape[0] > 0 and assign_force_fn is not None:
            assign_force_fn(out, gi, p['mode'], eval_quad(p['L'], p['Lm'], k, frac))
    out = sample_coupled_250hz(sol, [('', r.tree, 'Q', 'V', 'A', 'Am', False)], dt=dt,
                               force_specs=[(k, '__none__', '__none__', dim) for k, dim in (force_channels or {}).items()], on_sample=_on)
    out['impacts'] = {p['name']: p['P_imp'] for p in sol if p['P_imp'] is not None}
    return out
