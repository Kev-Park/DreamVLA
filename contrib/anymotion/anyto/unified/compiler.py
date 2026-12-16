"""Unified multi-body, multi-phase contact-graph TO compiler built on anyto.NLP.

Every cost term is dimensionless under Froude scaling (m, h_ref, g): L_c = h_ref, T_c = sqrt(h_ref / g),
V_c = sqrt(g h_ref), Omega_c = sqrt(g / h_ref), A_lin = g, A_ang = g / h_ref, F_c = m g, P_c = m V_c, and
stage integrands are weighted by h / T_c. Exact sagittal-mirror bodies are transcribed in the reduced subspace
q = Eq qr, v = Ev vr, u = Eu ur; non-mirror bodies use identity operators through the same code path.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import casadi as ca
import numpy as np

from anyto.collocation import alloc_body_vars, default_ipopt_opts, run_ipopt_nlp
from anyto.dynamics import G, _quat_to_mat_sx
from anyto.math import (
    INF, RING_NODES, cone, eval_hermite_batch, fd_vel_acc, friction_pyramid, huber_jerk, jerk_sq, mirror_sym_cost,
    poly, quad, quat_dist_sq, quat_err,
)
from anyto.nlp import NLP, jit_batch

from .spec import (
    BodySpec, BodyVelGoal, BoxGoal, ContactSpec, CustomKnotConstraint, DimensionlessCostCfg, FrameDiffGoal,
    FrameGoal, JointBox, MidpointGoal, MotionSpec, OrientFix, PhaseSpec, PostureHint, QuatCone, RefTrackGoal,
    RotEntry, SpinGoal, StateFix,
)

L_, R_ = np.s_[:, :-1], np.s_[:, 1:]
SIMPSON = ((1.0 / 6.0, L_), (4.0 / 6.0, None), (1.0 / 6.0, R_))   # (weight, knot slice | None = midpoint)


def _surface_basis(normal) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.asarray(normal, float) / max(float(np.linalg.norm(normal)), 1e-12)
    t1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    t1 = t1 / max(float(np.linalg.norm(t1)), 1e-12)
    return t1, np.cross(n, t1), n


def _oriented_friction_pyramid(f: ca.SX, mu: float, normal) -> ca.SX:
    t1, t2, n = _surface_basis(normal)
    if abs(n[0]) < 1e-12 and abs(n[1]) < 1e-12 and n[2] > 1.0 - 1e-12:
        return friction_pyramid(f, mu)
    R = ca.DM(np.vstack([t1, t2, n]))
    return friction_pyramid(ca.vertcat(*[R @ f[3 * i:3 * i + 3] for i in range(f.shape[0] // 3)]), mu)


def _bar_cone_sx(f_s: ca.SX, cap_n: float, mu: float, sl: float, eps_rel: float = 1.4e-2) -> ca.SX:
    cap_s = float(cap_n) / float(sl)
    r2 = f_s[0] ** 2 + f_s[2] ** 2
    return ca.vertcat(cap_s ** 2 - r2, (mu ** 2) * (r2 + (eps_rel * cap_s) ** 2) - f_s[1] ** 2)


def _knots(at: int | str | slice, n: int) -> slice:
    if isinstance(at, slice):
        return at
    if isinstance(at, str):
        return {'start': slice(0, 1), 'end': slice(n, n + 1), 'mid': slice(n // 2, n // 2 + 1), 'all': slice(0, n + 1)}[at]
    k = int(at) + (n + 1 if int(at) < 0 else 0)
    return slice(k, k + 1)


def _mirror_point_map(r) -> list[int]:
    P = np.array([r.tree.frame_placements(r.tree.neutral())[3][f] for e in r.ee for f in e.points])
    out = [int(np.argmin(np.linalg.norm(P - p * [1, -1, 1], axis=1))) for p in P]
    assert all(np.linalg.norm(P[j] - P[i] * [1, -1, 1]) < 1e-3 for i, j in enumerate(out)), 'Force points not sagittally symmetric'
    return out


def _mirror_keep_idx(Eq, q_keep, fn_eval, q_ref):
    """Rows of a mirrored clearance fn that stay distinct on the symmetric subspace (drops exact mirror duplicates)."""
    if fn_eval is None:
        return None
    rng, vals = np.random.default_rng(7), []
    for k in range(4):
        qr = q_ref[q_keep].copy()
        if k > 0:
            ang = float(rng.uniform(-0.8, 0.8))
            c, s = np.cos(0.5 * ang), np.sin(0.5 * ang)
            qr[2], qr[3] = qr[2] * c + qr[3] * s, qr[3] * c - qr[2] * s
            qr[4:] += rng.uniform(-0.15, 0.15, len(qr) - 4)
        vals.append(np.array(fn_eval(Eq @ qr)).ravel())
    M, keep = np.stack(vals, axis=1), []
    for i in range(len(M)):
        if not any(np.allclose(M[i], M[j], atol=1e-8, rtol=1e-7) for j in keep):
            keep.append(i)
    return keep


def _build_mirror_subspace(b: BodySpec) -> dict[str, Any]:
    r = b.robot
    nj, nq, nv = r.nj, r.nq, r.nv
    if not (b.mirror_subspace and r.mirror):
        ident = lambda x: x
        return dict(is_mir=False, q_keep=np.arange(nq), v_keep=np.arange(nv), qk=slice(None), vk=slice(None),
                    q_map={i: i for i in range(nq)}, v_map={i: i for i in range(nv)},
                    Eq=None, Ev=None, Eu=None, Eq_op=ident, Ev_op=ident, Eu_op=ident, base_rows=slice(0, 6),
                    indep_iv=r.iv, iv_r=r.iv, wmax_r=r.w_max, taumax_r=r.tau_max)
    indep_j = [i for i, j, s in r.mirror if i < j or (i == j and s > 0)]
    mir_of = {i: (j, s) for i, j, s in r.mirror}
    j_src = [(indep_j.index(k), 1.0) if k in indep_j
             else ((indep_j.index(mir_of[k][0]), float(mir_of[k][1])) if mir_of[k][0] in indep_j else (-1, 0.0)) for k in range(nj)]
    nq_r, nv_r = 4 + len(indep_j), 3 + len(indep_j)
    q_keep = np.array([0, 2, 4, 6] + [int(r.iq[i]) for i in indep_j], dtype=int)
    v_keep = np.array([0, 2, 4] + [int(r.iv[i]) for i in indep_j], dtype=int)
    Eq, Ev, Eu = np.zeros((nq, nq_r)), np.zeros((nv, nv_r)), np.zeros((nj, len(indep_j)))
    Eq[[0, 2, 4, 6], range(4)] = Ev[[0, 2, 4], range(3)] = 1.0
    for kf, (idx_r, sgn) in enumerate(j_src):
        if idx_r >= 0:
            Eq[r.iq[kf], 4 + idx_r] = Ev[r.iv[kf], 3 + idx_r] = Eu[kf, idx_r] = sgn
    assert np.allclose(Eq @ b.q_nom[q_keep], b.q_nom, atol=1e-5), f'Body {b.name} q_nom is not sagittally symmetric'
    Eq_dm, Ev_dm, Eu_dm = ca.DM(Eq), ca.DM(Ev), ca.DM(Eu)
    indep_fin = np.array([k for k, i in enumerate(indep_j) if np.isfinite(r.qlo[i])], dtype=int)
    indep_arr = np.asarray(indep_j, dtype=int)[indep_fin]
    mlo = lambda i: r.qlo[mir_of[i][0]] if mir_of[i][1] > 0 else -r.qhi[mir_of[i][0]]
    mhi = lambda i: r.qhi[mir_of[i][0]] if mir_of[i][1] > 0 else -r.qlo[mir_of[i][0]]
    return dict(
        is_mir=True, nq_r=nq_r, nv_r=nv_r, nj_r=len(indep_j), q_keep=q_keep, v_keep=v_keep, qk=q_keep.tolist(), vk=v_keep.tolist(),
        q_map={int(kf): kr for kr, kf in enumerate(q_keep)}, v_map={int(kf): kr for kr, kf in enumerate(v_keep)},
        Eq=Eq, Ev=Ev, Eu=Eu, Eq_op=lambda x: Eq_dm @ x, Ev_op=lambda x: Ev_dm @ x, Eu_op=lambda x: Eu_dm @ x,
        lim_r=4 + indep_fin, indep_fin_full=indep_arr,
        qlo_r=np.array([max(r.qlo[i], mlo(i)) for i in indep_arr], float), qhi_r=np.array([min(r.qhi[i], mhi(i)) for i in indep_arr], float),
        wmax_r=np.array([min(r.w_max[i], r.w_max[mir_of[i][0]]) for i in indep_j], float),
        taumax_r=np.array([min(r.tau_max[i], r.tau_max[mir_of[i][0]]) for i in indep_j], float),
        indep_iv=[int(r.iv[i]) for i in indep_j], iv_r=np.arange(3, nv_r, dtype=int),
        base_rows=[0, 2, 4], pt_mir=_mirror_point_map(r) if len(r.ee) else None,
    )


def _build_body_sym(b: BodySpec, spec: MotionSpec | None = None) -> dict[str, Any]:
    r, t = b.robot, b.robot.tree
    q, v, a = ca.SX.sym('q', r.nq), ca.SX.sym('v', r.nv), ca.SX.sym('a', r.nv)
    dv, dq = ca.SX.sym('dv', r.nv), ca.SX.sym('dq', r.nv)
    oMi_R, oMi_p, oMf_p = t.sx_frames_fk(q)
    z0 = ca.SX.zeros(r.nv)
    R_base = _quat_to_mat_sx(q[3:7])
    L_c = b.resolved_h_ref()                                             # Froude characteristic scales
    V_c, Omega_c = float(np.sqrt(G * L_c)), float(np.sqrt(G / L_c))
    nja = max(r.nv - 6, 0)
    if b.compact_fn is not None:
        compact_fn = b.compact_fn
    elif r.nj > 0:
        tuck_ee = None
        if spec is not None:
            ee_sets = [set().union(*(c.ee_indices for c in p_.contacts if c.body == b.name and c.kind == 'ee')) for p_ in spec.phases]
            nonempty = [es for es in ee_sets if es]
            if nonempty:
                common = sorted(nonempty[0] & nonempty[-1])
                tuck_ee = tuple(common) if common else tuple(sorted(set().union(*nonempty)))
        compact_fn = r.compactness_fn(tuck_ee) if tuck_ee is not None else r.compactness_fn()
    else:
        compact_fn = lambda qj: 0.0
    fin = np.isfinite(r.qlo) & np.isfinite(r.qhi)
    fin_idx, whl_idx = np.flatnonzero(fin), np.flatnonzero(~fin)
    np_idx = np.array([k for k, ji in enumerate(fin_idx) if abs(r.joint_axes[ji, 1]) < 0.5], dtype=int)
    com_num = sum(float(iner.mass) * (oMi_p[j] + oMi_R[j] @ ca.DM(iner.lever))
                  for j, iner in enumerate(t.inertias) if iner.mass > 1e-9)
    com_expr = com_num / float(r.mass)
    dq_v = ca.substitute(ca.jtimes(t.sx_integrate(q, dv), dv, v), dv, z0)
    vcom_expr = ca.jtimes(com_expr, q, dq_v)
    return dict(
        q=q, v=v, a=a, dv=dv, oMf_p=oMf_p, rnea=t.sx_rnea(q, v, a), M_dv=t.sx_rnea(q, z0, dv) - t.sx_rnea(q, z0, z0),
        jac=lambda fid: t.sx_frame_jacobian_lwa(oMi_R, oMi_p, oMf_p[fid], fid),
        integ=ca.Function(f'integ_{b.name}', [q, dq], [t.sx_integrate(q, dq)]),
        base_rot=ca.Function(f'base_rot_{b.name}', [q], [R_base]),
        omega_world=ca.Function(f'omega_w_{b.name}', [q, v], [R_base @ v[3:6]]),
        com_vel=ca.Function(f'com_vel_{b.name}', [q, v], [com_expr, vcom_expr]),
        L_c=L_c, T_c=float(np.sqrt(L_c / G)), V_c=V_c, Omega_c=Omega_c, F_c=float(r.mass * G), P_c=float(r.mass * V_c),
        L_scale=float(r.mass * L_c * V_c), a_char_dm=ca.DM([G] * 3 + [G / L_c] * (3 + nja)),
        Lj_fn=r.joint_momentum_fn() if r.nj > 0 else None,
        cm_fn=(r.centroidal_momentum_fn() if (r.nj > 0 and hasattr(r, 'centroidal_momentum_fn') and getattr(r.tree, 'has_free_base', r.nq == r.nv + 1 and r.nv >= 6)) else None),
        compact_fn=compact_fn,
        c_scale=b.compact_scale if b.compact_scale is not None else (max(float(compact_fn(b.q_nom[r.iq])), 1e-5) if r.nj > 0 else 1.0),
        fin_idx=fin_idx, fin_iq=r.iq[fin_idx], fin_iv=r.iv[fin_idx], whl_idx=whl_idx, whl_iv=r.iv[whl_idx],
        post_s=np.minimum((r.qhi[fin_idx] - r.qlo[fin_idx]) / 2.0, 1.0),
        mir_pairs=[(i, j, s) for i, j, s in (r.mirror or []) if i < j and fin[i] and fin[j]],
        mid_anti=[i for i, j, s in (r.mirror or []) if i == j and s < 0 and fin[i]],
        np_idx=np_idx, np_iq=r.iq[fin_idx][np_idx], np_iv=r.iv[fin_idx][np_idx], sub=_build_mirror_subspace(b),
    )


def _ee_pts(r, c: ContactSpec, e: int) -> list[int]:
    return [r.fslice[e].start] if e in c.pt_only else list(range(r.fslice[e].start, r.fslice[e].stop))


def _ee_mirror_info(r, c: ContactSpec, sub: dict[str, Any]) -> dict[str, Any] | None:
    if not (sub['is_mir'] and c.kind == 'ee'):
        return None
    twin = {e for e in c.ee_indices if r.ee_mirror[e] < e and r.ee_mirror[e] in c.ee_indices}
    pts_r = [i for e in c.ee_indices if e not in twin for i in _ee_pts(r, c, e)]
    all_pts = [i for e in c.ee_indices for i in _ee_pts(r, c, e)]
    pt_src = {i: (pts_r.index(i), (1.0, 1.0, 1.0)) if i in pts_r else (pts_r.index(sub['pt_mir'][i]), (1.0, -1.0, 1.0)) for i in all_pts}
    mult = np.zeros(len(pts_r), dtype=float)
    for j, _ in pt_src.values():
        mult[j] += 1.0
    return dict(twin=twin, pts_r=pts_r, all_pts=all_pts, pt_src=pt_src, mult=mult)


def _contact_nf(r, c: ContactSpec, ee_mir: dict | None) -> int:
    if c.nf_override is not None:
        return int(c.nf_override)
    if c.kind == 'ee':
        return 3 * len(ee_mir['pts_r'] if ee_mir is not None else [i for e in c.ee_indices for i in _ee_pts(r, c, e)])
    if c.kind in ('surface', 'bar_grip', 'coupled'):
        return 3 * len(c.frame_ids)
    if c.kind == 'tether':
        return len(c.frame_ids)
    raise ValueError(f'Unknown ContactSpec kind: {c.kind!r}')


def _contact_wrench(s: dict, r, c: ContactSpec, f: ca.SX, sgn: float, ee_mir: dict | None) -> ca.SX:
    """Generalized force of contact c on body s (sgn = -1 for body A / +1 for body B of a coupled contact)."""
    jac, out = s['jac'], ca.SX.zeros(r.nv)
    if c.kind == 'coupled':
        wfn = c.wrench_fn if sgn < 0 else c.wrench_fn_b
        if wfn is not None:
            return wfn(s['q'], f)
        return sgn * sum((jac(fid)[:3, :].T @ f[3 * i:3 * i + 3] for i, fid in enumerate(c.frame_ids if sgn < 0 else c.frame_ids_b)), out)
    if c.wrench_fn is not None:
        return c.wrench_fn(s['q'], f)
    if c.kind == 'ee':
        # Wheel frames sit at the hub: the ground force acts one radius below it (world -z), adding the r x f moment.
        pt_frames = [(fid, e.radius if e.kind == 'wheel' else 0.0) for e in r.ee for fid in e.points]

        def pt_wrench(i, fi):
            fid, rad = pt_frames[i]
            return jac(fid).T @ ca.vertcat(fi, ca.cross(ca.DM([0.0, 0.0, -rad]), fi)) if rad else jac(fid)[:3, :].T @ fi
        if ee_mir is not None:
            return sum((pt_wrench(i, ca.vertcat(*[sg * f[3 * j + ax] for ax, sg in enumerate(sgns)])) for i, (j, sgns) in ee_mir['pt_src'].items()), out)
        return sum((pt_wrench(i, f[3 * k:3 * k + 3]) for k, i in enumerate(i for e in c.ee_indices for i in _ee_pts(r, c, e))), out)
    if c.kind in ('surface', 'bar_grip'):
        return sum((jac(fid)[:3, :].T @ f[3 * k:3 * k + 3] for k, fid in enumerate(c.frame_ids)), out)
    if c.kind == 'tether':
        anc, Lc = ca.DM(np.asarray(c.anchor_world, float)), max(float(c.cable_length), 1e-6)
        return sum((jac(fid)[:3, :].T @ (f[k] * (anc - s['oMf_p'][fid]) / Lc) for k, fid in enumerate(c.frame_ids)), out)
    raise ValueError(f'Unexpected contact kind: {c.kind!r}')


def _prev_body_fids(prev: dict | None, bn: str, body_has_imp: dict[str, bool]) -> tuple[set[int], bool]:
    """Frames of body bn already held by the previous phase (their first-node rows would duplicate the shared knot)."""
    fids, has_svfn = set(), False
    if prev is None or body_has_imp[bn]:
        return fids, has_svfn
    for pc in prev['p'].contacts:
        if pc.body == bn and pc.kind in ('surface', 'bar_grip', 'coupled'):
            fids.update(pc.frame_ids)
            fids.update(pc.vel_frame_ids)
            has_svfn = has_svfn or (pc.surface_vel_fn is not None)
        elif pc.kind == 'coupled' and pc.body_b == bn:
            fids.update(pc.frame_ids_b)
    return fids, has_svfn


def _alloc_phase_body(nlp: NLP, b: BodySpec, sub: dict, n: int, prev_b: dict | None, has_imp: bool, has_spin: bool,
                      cost: DimensionlessCostCfg) -> dict:
    if sub['is_mir']:
        nq_r, nv_r, nj_r = sub['nq_r'], sub['nv_r'], sub['nj_r']
        carry = lambda key, rows, keep: nlp.var(rows, n + 1) if not keep else np.hstack([prev_b[key][:, -1:], nlp.var(rows, n)])
        u_lim = dict(lb=-cost.tau_margin, ub=cost.tau_margin)
        bv = dict(Q=carry('Q', nq_r, prev_b is not None), Qm=nlp.var(nq_r, n),
                  Vs=carry('Vs', nv_r, prev_b is not None and not has_imp), Vms=nlp.var(nv_r, n),
                  As=nlp.var(nv_r, n + 1), Ams=nlp.var(nv_r, n), Un=nlp.var(nj_r, n + 1, **u_lim), Um=nlp.var(nj_r, n, **u_lim))
        w_lim = cost.vel_margin * sub['wmax_r'][:, None] / b.sv
        for X, V in ((bv['Q'], bv['Vs']), (bv['Qm'], bv['Vms'])):
            if len(sub['lim_r']):
                nlp.bound(X[sub['lim_r']], sub['qlo_r'][:, None], sub['qhi_r'][:, None])
            nlp.bound(V[sub['iv_r']], -w_lim, w_lim)
    else:
        bv = alloc_body_vars(nlp, b.robot, n, prev=prev_b, continuous_v=not has_imp, tau_margin=cost.tau_margin,
                             vel_margin=cost.vel_margin, sv=b.sv, pos_bounds=b.pos_bounds, quat_bound=b.quat_bound, vel_bound=b.vel_bound)
    if has_spin:
        bv['W'] = nlp.var(1, n + 1) if prev_b is None else np.hstack([prev_b['W'][:, -1:], nlp.var(1, n)])
    return bv


def _alloc_phase_contact(nlp: NLP, b: BodySpec, sub: dict, c: ContactSpec, n: int, has_imp: bool) -> dict:
    ee_mir = _ee_mirror_info(b.robot, c, sub)
    nf, sl = _contact_nf(b.robot, c, ee_mir), (c.force_scale if c.force_scale is not None else b.sl)
    col = lambda x: np.asarray(x, float)[:, None] / sl if np.ndim(x) else float(x) / sl
    if c.f_bounds is not None:
        f_lb, f_ub = col(c.f_bounds[0]), col(c.f_bounds[1])
        p_lb, p_ub = f_lb, f_ub
    elif c.kind == 'tether':
        f_lb, f_ub, p_lb, p_ub = c.tension_min_n / sl, c.tension_max_n / sl, 0.0, c.tension_max_n / sl
    else:
        f_lb = f_ub = p_lb = p_ub = None
    lim = lambda lo, hi: dict(lb=-INF if lo is None else lo, ub=INF if hi is None else hi)
    empty = lambda m: np.zeros((0, m), dtype=int)
    return dict(spec=c, nf=nf, sl=sl, ee_mir=ee_mir,
                F=nlp.var(nf, n + 1, **lim(f_lb, f_ub)) if nf else empty(n + 1), Fm=nlp.var(nf, n, **lim(f_lb, f_ub)) if nf else empty(n),
                P_imp=nlp.var(nf, 1, **lim(p_lb, p_ub)) if (has_imp and nf) else None)


def _full_state(b: BodySpec, sub: dict, qr, vrs, *ars):
    """Reduced, scaled decision columns -> full physical (q, v, a...)."""
    return (sub['Eq_op'](qr), sub['Ev_op'](b.sv * vrs), *(sub['Ev_op'](b.sa * x) for x in ars))


def _add_body_dynamics(nlp: NLP, b: BodySpec, s: dict, bv: dict, inv_fn: ca.Function, f_names: list[str],
                       cvars: dict, T_var, w_grd: np.ndarray, n: int, cost: DimensionlessCostCfg, sg: SpinGoal | None,
                       int_nodes: tuple[float, ...], int_intervals: np.ndarray | None = None):
    """Inverse-dynamics + PMSM envelope at knots and midpoints, 4th-order Hermite-Simpson-Magnus defects, spin
    integral, and torque / speed / envelope / base-residual rows at the interior envelope nodes INT_NODES."""
    r, sub, mg = b.robot, s['sub'], s['F_c']
    sls = [cvars[cn]['sl'] for cn in f_names]
    rb = cost.res_box if b.res_box is None else b.res_box
    iv, tmax, wmax = sub['indep_iv'], sub['taumax_r'], sub['wmax_r']

    def dyn(qr, vrs, ars, *rest):
        ur, fs = (rest[0], rest[1:]) if r.nj > 0 else (None, rest)
        q, v, a = _full_state(b, sub, qr, vrs, ars)
        res = inv_fn(q, v, a, *(sl * f for sl, f in zip(sls, fs)))
        rows = [(res[sub['base_rows']] / mg, 0.0, 0.0)]
        if r.nj > 0:
            rows.append((res[iv] / tmax - ur, 0.0, 0.0))
            if cost.motor_knee is not None:
                rows.append(((1.0 - cost.motor_knee) * ur + (b.sv * vrs)[sub['iv_r']] / wmax, -cost.env_margin, cost.env_margin))
        return rows

    for X, V, A, U, F in (('Q', 'Vs', 'As', 'Un', 'F'), ('Qm', 'Vms', 'Ams', 'Um', 'Fm')):
        nlp.subject_to(dyn, [bv[X], bv[V], bv[A]] + ([bv[U]] if r.nj > 0 else []) + [cvars[cn][F] for cn in f_names])

    qk, vk, integ = sub['qk'], sub['vk'], s['integ']
    is_free = getattr(r.tree, 'has_free_base', r.nq == r.nv + 1 and r.nv >= 6)
    omega_w = s['omega_world']

    def hs(q0r, qmr, q1r, v0r, vmr, v1r, a0r, amr, a1r, *rest):
        if sg is not None:
            w0, w1, t, wk, ax = rest
        else:
            w0, w1, ax = None, None, None
            t, wk = rest
        h = t * wk
        q0, v0, a0, am, a1 = _full_state(b, sub, q0r, v0r, a0r, amr, a1r)
        (qe, ve, _), (qmp, vmp, _) = (poly(q0, v0, a0, am, a1, h, f, integ, floating_base=is_free) for f in (1.0, 0.5))
        rows = [(v1r - ve[vk] / b.sv, 0.0, 0.0), (q1r - qe[qk], 0.0, 0.0), (vmr - vmp[vk] / b.sv, 0.0, 0.0), (qmr - qmp[qk], 0.0, 0.0)]
        if sg is not None:
            qm, vm = _full_state(b, sub, qmr, vmr)
            q1, v1 = _full_state(b, sub, q1r, v1r)
            s0 = ca.dot(ax, omega_w(q0, v0))
            sm = ca.dot(ax, omega_w(qm, vm))
            s1 = ca.dot(ax, omega_w(q1, v1))
            rows.append((w1 - w0 - (h / 6.0) * (s0 + 4.0 * sm + s1), 0.0, 0.0))
        return rows

    hs_args = [bv['Q'][L_], bv['Qm'], bv['Q'][R_], bv['Vs'][L_], bv['Vms'], bv['Vs'][R_], bv['As'][L_], bv['Ams'], bv['As'][R_]]
    hs_params = [w_grd[None]] + ([np.asarray(sg.axis, float)] if sg is not None else [])
    nlp.subject_to(hs, hs_args + ([bv['W'][L_], bv['W'][R_]] if sg is not None else []) + [T_var], params=hs_params)

    # Exact ballistic centroidal momentum conservation (Newton's 1st law + dH_com/dt = 0) in airborne zero-contact phases:
    # eliminates inter-knot Hermite-Simpson Nyquist pumping of phantom mid-air torque and lift while preserving LICQ & band sparsity.
    if len(f_names) == 0 and is_free and s.get('cm_fn') is not None and (cost.w_mom > 0 or cost.mom_tol is not None):
        cm_fn = s['cm_fn']
        p_ax = [0, 2] if sub['is_mir'] else [0, 1, 2]
        h_ax = [1] if sub['is_mir'] else [0, 1, 2]
        g_vec = ca.DM([0.0, 0.0, -s['F_c']])
        g_acc = ca.DM([0.0, 0.0, -0.5 * G])
        inv_m = 1.0 / float(r.mass)
        if cost.w_mom > 0:
            def mom_step(q0r, qmr, q1r, v0r, vmr, v1r, t, wk):
                h = t * wk
                _, P0, H0 = cm_fn(*_full_state(b, sub, q0r, v0r))
                _, Pm, Hm = cm_fn(*_full_state(b, sub, qmr, vmr))
                _, P1, H1 = cm_fn(*_full_state(b, sub, q1r, v1r))
                ePm = (Pm - P0 - 0.5 * g_vec * h)[p_ax] / s['P_c']
                eP1 = (P1 - P0 - g_vec * h)[p_ax] / s['P_c']
                eHm = (Hm - H0)[h_ax] / s['L_scale']
                eH1 = (H1 - H0)[h_ax] / s['L_scale']
                return cost.w_mom * (ca.sumsqr(ePm) + ca.sumsqr(eP1) + ca.sumsqr(eHm) + ca.sumsqr(eH1))

            nlp.minimize(mom_step, [bv['Q'][L_], bv['Qm'], bv['Q'][R_], bv['Vs'][L_], bv['Vms'], bv['Vs'][R_], T_var], params=[w_grd[None]])

        def _mom_end_errs(q0r, v0r, qTr, vTr, t):
            c0, P0, H0 = cm_fn(*_full_state(b, sub, q0r, v0r))
            cT, PT, HT = cm_fn(*_full_state(b, sub, qTr, vTr))
            eP = (PT - P0 - g_vec * t)[p_ax] / s['P_c']
            eC = (cT - c0 - (P0 * inv_m) * t - g_acc * (t ** 2))[p_ax] / s['L_c']
            eH = (HT - H0)[h_ax] / s['L_scale']
            return eP, eC, eH

        end_args = [bv['Q'][:, 0:1], bv['Vs'][:, 0:1], bv['Q'][:, -1:], bv['Vs'][:, -1:], T_var]
        if cost.w_mom > 0:
            nlp.minimize(lambda q0r, v0r, qTr, vTr, t: cost.w_mom * sum(ca.sumsqr(e) for e in _mom_end_errs(q0r, v0r, qTr, vTr, t)), end_args)
        if cost.mom_tol is not None:
            mt = float(cost.mom_tol)
            nlp.subject_to(lambda q0r, v0r, qTr, vTr, t: [(ca.vertcat(*_mom_end_errs(q0r, v0r, qTr, vTr, t)), -mt, mt)], end_args)

    idx_env = np.arange(n, dtype=int) if int_intervals is None else np.asarray(int_intervals, dtype=int)
    if int_nodes and len(idx_env) > 0:
        ni, n_env = len(int_nodes), len(idx_env)
        idx_env_r = idx_env + 1
        fq_g = np.repeat(np.asarray(int_nodes, float), n_env)[None]
        wk_rep = np.tile(w_grd[None, idx_env], (1, ni))
        br_idx = list(range(*sub['base_rows'].indices(r.nv))) if isinstance(sub['base_rows'], slice) else list(sub['base_rows'])
        n_br = len(br_idx)
        r_dim_s = ca.DM([1.0 if idx < 3 else 1.0 / s['L_c'] for idx in br_idx])
        use_r_int = (cost.w_res_int > 0 and n_br > 0)
        rep = lambda arr: np.tile(arr, (1, ni))
        R_int = (nlp.var(n_br, ni * n_env, lb=-rb if rb is not None else -INF, ub=rb if rb is not None else INF)
                 if use_r_int else None)
        if use_r_int:
            bv['R_int'] = R_int
            bv['R_int_iv'] = idx_env

        def env(q0r, v0r, a0r, amr, a1r, t, *rest):
            if use_r_int:
                r_int, ftrips, wk, fq = rest[0], rest[1:-2], rest[-2], rest[-1]
            else:
                r_int, ftrips, wk, fq = None, rest[:-2], rest[-2], rest[-1]
            qq, vq, aq = poly(*_full_state(b, sub, q0r, v0r, a0r, amr, a1r), t * wk, fq, integ, floating_base=is_free)
            rq = inv_fn(qq, vq, aq, *(sl * quad(*ftrips[3 * i:3 * i + 3], fq) for i, sl in enumerate(sls)))
            rows = []
            if r.nj > 0:
                uq, wq = rq[iv] / tmax, vq[iv] / wmax
                rows += [(uq, -cost.tau_margin, cost.tau_margin), (wq, -cost.vel_margin, cost.vel_margin)]
                if cost.motor_knee is not None:
                    rows.append(((1.0 - cost.motor_knee) * uq + wq, -cost.env_margin, cost.env_margin))
            if use_r_int:
                rows.append(((rq[sub['base_rows']] / mg) * r_dim_s - r_int, 0.0, 0.0))
            elif rb is not None:
                rows.append(((rq[sub['base_rows']] / mg) * r_dim_s, -rb, rb))
            return rows

        f_trips = [rep(x) for cn in f_names for x in (cvars[cn]['F'][:, idx_env], cvars[cn]['Fm'][:, idx_env], cvars[cn]['F'][:, idx_env_r])]
        int_args = ([rep(bv['Q'][:, idx_env]), rep(bv['Vs'][:, idx_env]), rep(bv['As'][:, idx_env]),
                     rep(bv['Ams'][:, idx_env]), rep(bv['As'][:, idx_env_r]), T_var]
                    + ([R_int] if use_r_int else []) + f_trips)
        nlp.subject_to(env, int_args, params=[wk_rep, fq_g])
        if use_r_int:
            nlp.minimize(lambda r_i, t, wk: (t * wk / s['T_c']) * (cost.w_res_int / ni) * ca.sumsqr(r_i) / n_br,
                         [R_int, T_var], params=[wk_rep])

    # Dimensionless Newtonian ballistic CoM penalty for airborne (zero-contact) floating-base phases:
    # active ONLY when interior RNEA nodes are omitted (coarse Stage-1 solve) so Stage 1 avoids phantom
    # flight lift without adding dense cross-phase Hessian coupling when interior collocation is active.
    if cost.w_res_int > 0 and len(f_names) == 0 and is_free and not (int_nodes and len(idx_env) > 0):
        ax_b = [0, 2] if sub['is_mir'] else [0, 1, 2]
        k_mid = n // 2
        f_mid = float(np.sum(w_grd[:k_mid]))
        g_dm = ca.DM([0.0, 0.0, -G])

        def ballistic_cost(q0r, v0r, qmr, q1r, v1r, t):
            q0, v0 = _full_state(b, sub, q0r, v0r)
            qm = sub['Eq_op'](qmr)
            q1, v1 = _full_state(b, sub, q1r, v1r)
            p0, vc0 = s['com_vel'](q0, v0)
            pm, _ = s['com_vel'](qm, v0)
            p1, vc1 = s['com_vel'](q1, v1)
            tm = f_mid * t
            dv_e = (vc1 - vc0 - g_dm * t)[ax_b] / s['V_c']
            dp_e = (p1 - p0 - vc0 * t - 0.5 * g_dm * (t ** 2))[ax_b] / s['L_c']
            val = ca.sumsqr(dv_e) + ca.sumsqr(dp_e)
            if 0 < k_mid < n:
                dp_m = (pm - p0 - vc0 * tm - 0.5 * g_dm * (tm ** 2))[ax_b] / s['L_c']
                val = val + ca.sumsqr(dp_m)
            return (0.02 * cost.w_res_int) * val

        nlp.minimize(ballistic_cost, [bv['Q'][:, 0:1], bv['Vs'][:, 0:1], bv['Q'][:, k_mid:k_mid + 1],
                                      bv['Q'][:, -1:], bv['Vs'][:, -1:], T_var])


def _add_contact_constraints(nlp: NLP, c: ContactSpec, cv: dict, bodies: dict[str, BodySpec], bsym: dict, body_vars: dict,
                             prev: dict | None, nxt_contacts: tuple[ContactSpec, ...], ip: int, n_phases: int, n: int,
                             body_has_imp: dict[str, bool], T_var, w_grd: np.ndarray, cost: DimensionlessCostCfg):
    k_arr, ALL = np.arange(n + 1), np.ones(n + 1, bool)
    start_fixed, first_node = (k_arr == 0) & (ip == 0), (k_arr == 0) & (ip > 0)
    nf_if = lambda cond: ~first_node if cond else ALL           # skip the knot shared with the previous phase
    base_p = ~start_fixed if c.skip_start_fixed else ALL
    base_v = base_p & (~((k_arr == n) & (ip == n_phases - 1)) if c.skip_end_fixed_v else ALL)
    b, s, bv = bodies[c.body], bsym[c.body], body_vars[c.body]

    def at_knots_and_mids(fn, knots, mids, params=None):         # knots get node masks; midpoints are always active
        nlp.subject_to(lambda *a: fn(*a, lambda m: m), knots, params=params)
        nlp.subject_to(lambda *a: fn(*a, None), mids, params=params)

    if c.kind == 'ee':
        r, sub, ee_mir = b.robot, s['sub'], cv['ee_mir']
        kin, pt_vel = r.symbolic()['kin'], r.symbolic()['pt_vel']
        prev_ee = {e for pc in (prev['p'].contacts if prev else ()) if pc.body == c.body and pc.kind == 'ee' for e in pc.ee_indices}
        nxt_ee = {e for nc in nxt_contacts if nc.body == c.body and nc.kind == 'ee' for e in nc.ee_indices}
        twin = ee_mir['twin'] if ee_mir is not None else set()

        def ee_pt(qr, vrs, f, mu_p, msk):
            m = msk or (lambda _: True)
            q, v = _full_state(b, sub, qr, vrs)
            z, cv_all = kin(q, v)
            rows = []
            for e in range(len(r.ee)):
                if e in twin:
                    continue
                if e not in c.ee_indices:
                    rows.append((z[r.fslice[e]], 0.0, INF, m(~(first_node | ((k_arr == n) & (e in nxt_ee))))))
                    continue
                prev_e = (k_arr == 0) & (e in prev_ee)
                on_p, on_v = m(base_p & ~prev_e), m(base_v & ~prev_e)
                k0, k1 = r.fslice[e].start, r.fslice[e].stop
                if e in c.pt_only:
                    rows += [(pt_vel(q, v)[3 * e:3 * e + 3], 0.0, 0.0, on_v), (z[k0:k0 + 1], -c.z_st_box, c.z_st_box, on_p)]
                    if k1 > k0 + 1:
                        rows.append((z[k0 + 1:k1], 0.0, INF, on_p))
                else:
                    cv_e = cv_all[r.cslice[e]]
                    rows += ([(cv_e[[0, 2]], 0.0, 0.0, on_v), (cv_e[1], -1e-3, 1e-3, on_v)] if r.ee[e].kind == 'wheel' else [(cv_e, 0.0, 0.0, on_v)])
                    rows.append((z[k0:k0 + r.ee[e].rank], -c.z_st_box, c.z_st_box, on_p))
            if cv['nf'] > 0:
                rows.append((cone(f, mu_p), 0.0, INF))
            return rows

        at_knots_and_mids(ee_pt, [bv['Q'], bv['Vs'], cv['F']], [bv['Qm'], bv['Vms'], cv['Fm']], params=[np.array([float(c.friction)])])

        # Optional declarative in-place wheel/pad horizontal rolling cap (roll_box * L_c, translation-invariant)
        if c.roll_box is not None and r.symbolic().get('hub_pos') is not None:
            r_ee = getattr(r, 'ee', ())
            whl_ees = [e for e in range(len(r_ee)) if r_ee[e].kind == 'wheel']
            act_w = [k_ for k_, e in enumerate(whl_ees) if e in c.ee_indices and e not in twin]
            if act_w:
                hp_fn = r.symbolic()['hub_pos']
                rows_w = [j for k_ in act_w for j in (2 * k_, 2 * k_ + 1)]
                tol_r = float(c.roll_box) * float(s['L_c'])
                anchor_end = (ip == n_phases - 1)
                q_anc = bv['Q'][:, -1:] if anchor_end else bv['Q'][:, 0:1]
                q_chk = bv['Q'][:, :-1] if anchor_end else bv['Q'][:, 1:]
                def _hub_box(qr, qref, _fn=hp_fn, _rw=rows_w, _tr=tol_r):
                    return [(_fn(sub['Eq_op'](qr))[_rw] - _fn(sub['Eq_op'](qref))[_rw], -_tr, _tr)]
                nlp.subject_to(_hub_box, [q_chk, np.repeat(q_anc, q_chk.shape[1], axis=1)])
                nlp.subject_to(_hub_box, [bv['Qm'], np.repeat(q_anc, bv['Qm'].shape[1], axis=1)])

        # Gauss-Legendre RING_NODES cubic-ringing contact-velocity damping: ||v_c / (V_c, Omega_c)||^2 * h / T_c
        active = [e for e in c.ee_indices if e not in twin]
        if cost.w_cv_int > 0 and active:
            terms = [(2.0 if (ee_mir is not None and r.ee_mirror[e] != e and r.ee_mirror[e] in c.ee_indices) else 1.0,
                      e in c.pt_only, slice(3 * e, 3 * e + 3) if e in c.pt_only else r.cslice[e],
                      ca.DM([s['V_c']] * 3 + ([] if e in c.pt_only else [s['Omega_c']] * max(r.ee[e].m - 3, 0)))) for e in active]

            is_free_ee = getattr(r.tree, 'has_free_base', r.nq == r.nv + 1 and r.nv >= 6)

            def ring(q0r, v0r, a0r, amr, a1r, t, wk):
                acc = 0.0
                for fq in RING_NODES:
                    qq, vq, _ = poly(*_full_state(b, sub, q0r, v0r, a0r, amr, a1r), t * wk, fq, s['integ'], floating_base=is_free_ee)
                    cva, pva = kin(qq, vq)[1], pt_vel(qq, vq) if any(t_[1] for t_ in terms) else None
                    acc += sum(wt * ca.sumsqr((pva if is_p else cva)[sl_e] / sc) for wt, is_p, sl_e, sc in terms)
                return (0.5 * cost.w_cv_int * (t * wk / s['T_c'])) * acc

            nlp.minimize(ring, [bv['Q'][L_], bv['Vs'][L_], bv['As'][L_], bv['Ams'], bv['As'][R_], T_var], params=[w_grd[None]])
        return

    oMf_p, jac, sv = s['oMf_p'], s['jac'], b.sv
    pf_ids, prev_svfn = _prev_body_fids(prev, c.body, body_has_imp)

    if c.kind == 'surface':
        vel_fids = c.vel_frame_ids or c.frame_ids
        vdim = 6 if c.vel_frame_ids else 3
        kin = ca.Function(f'surf_{c.name}_p{ip}', [s['q'], s['v']], [
            ca.vertcat(*[oMf_p[f] for f in c.frame_ids]),
            ca.vertcat(*[oMf_p[f] for f in c.extra_disk_frame_ids]) if c.extra_disk_frame_ids else ca.SX(0, 1),
            ca.vertcat(*[jac(f)[:vdim, :] @ s['v'] for f in vel_fids])])
        p0 = ca.DM([0.0, 0.0, float(c.z_plane)] if c.plane_point is None else np.asarray(c.plane_point, float))
        nrm = ca.DM(_surface_basis(c.plane_normal)[2])
        cont = prev is not None and not body_has_imp[c.body]
        cap = cont and ((c.surface_pos_fn is not None and prev_svfn) or (len(c.frame_ids) > 0 and all(f in pf_ids for f in c.frame_ids)))
        cav = cont and ((c.surface_vel_fn is not None and prev_svfn) or (len(vel_fids) > 0 and all(f in pf_ids for f in vel_fids)))
        disk_row = lambda p, m: ((p[0] - c.disk[0]) ** 2 + (p[1] - c.disk[1]) ** 2, -INF, c.disk[2] ** 2, m)

        def surf_pt(q, vs, f, msk):
            m = msk or (lambda _: True)
            pos_m = (lambda base: m((k_arr == 0) & base) if msk else None) if c.pos_at_start_only else m   # None = row skipped
            fp, ep, fv = kin(q, sv * vs)
            bm = m(base_p & nf_if(cap))
            rows = [(c.ori_fn(q), c.ori_min, INF, bm)] if c.ori_fn is not None else []
            if c.surface_pos_fn is not None:
                if (pm := pos_m(base_p & nf_if(cap))) is not None:
                    rows.append((c.surface_pos_fn(q), -c.pos_tol, c.pos_tol, pm))
            else:
                for i, fid in enumerate(c.frame_ids):
                    if (pm := pos_m(base_p & nf_if(fid in pf_ids))) is None:
                        continue
                    pf = fp[3 * i:3 * i + 3]
                    if c.pin_xyz is not None:
                        rows.append((pf - ca.DM(list(c.pin_xyz[i])), -c.pin_tol, c.pin_tol, pm))
                        continue
                    rows.append((ca.dot(pf - p0, nrm), -c.pos_tol, c.pos_tol, pm))
                    if c.disk is not None:
                        rows.append(disk_row(pf, pm))
                    rows += [(pf[ax], lo, hi, pm) for ax, (lo, hi) in [*enumerate(c.box_xy or ()), *enumerate(c.box_xyz or ())]]
                    if c.pin_xy is not None:
                        rows += [(pf[ax] - c.pin_xy[i][ax], -c.pin_tol, c.pin_tol, pm) for ax in (0, 1)]
            if c.disk is not None:
                rows += [disk_row(ep[3 * i:3 * i + 3], bm) for i in range(len(c.extra_disk_frame_ids))]
            rows.append((c.surface_cone_fn(q, f) if c.surface_cone_fn is not None else _oriented_friction_pyramid(f, c.friction, c.plane_normal), 0.0, INF))
            if c.surface_vel_fn is not None:
                rows.append((c.surface_vel_fn(q, sv * vs) / sv, 0.0, 0.0, m(base_v & nf_if(cav))))
            else:
                rows += [(fv[vdim * i:vdim * (i + 1)] / sv, 0.0, 0.0, m(base_v & nf_if(fid in pf_ids))) for i, fid in enumerate(vel_fids)]
            return rows

        at_knots_and_mids(surf_pt, [bv['Q'], bv['Vs'], cv['F']], [bv['Qm'], bv['Vms'], cv['Fm']])

    elif c.kind == 'tether':
        anc, Lc = ca.DM(np.asarray(c.anchor_world, float)), max(float(c.cable_length), 1e-6)
        kin = ca.Function(f'teth_{c.name}_p{ip}', [s['q'], s['v']], [
            ca.vertcat(*[ca.sumsqr(oMf_p[f] - anc) - Lc ** 2 for f in c.frame_ids]),
            ca.vertcat(*[ca.dot(oMf_p[f] - anc, jac(f)[:3, :] @ s['v']) / Lc for f in c.frame_ids])])
        dtol = 2.0 * Lc * c.cable_tol

        def teth_pt(q, vs, msk):
            bm = msk(base_p) if msk else True
            d2, rv = kin(q, sv * vs)
            return [(d2, -dtol, dtol, bm), (rv / sv, 0.0, 0.0, bm)] + ([(c.ori_fn(q), c.ori_min, INF, bm)] if c.ori_fn is not None else [])

        at_knots_and_mids(teth_pt, [bv['Q'], bv['Vs']], [bv['Qm'], bv['Vms']])

    elif c.kind == 'bar_grip':
        kin = ca.Function(f'bar_{c.name}_p{ip}', [s['q'], s['v']], [
            ca.vertcat(*[oMf_p[f] for f in c.frame_ids]), ca.vertcat(*[jac(f)[:3, :] @ s['v'] for f in c.frame_ids])])
        cont_all = len(c.frame_ids) > 0 and all(f in pf_ids for f in c.frame_ids)
        bx, _, bz = c.bar_center

        def bar_pt(q, vs, f, msk):
            m = msk or (lambda _: True)
            hp, hv = kin(q, sv * vs)
            rows = [(c.ori_fn(q), c.ori_min, INF, m(base_p & nf_if(cont_all)))] if c.ori_fn is not None else []
            for i, fid in enumerate(c.frame_ids):
                hm, p = m(base_p & nf_if(fid in pf_ids)), hp[3 * i:3 * i + 3]
                rows += [(p[0] - bx, -c.pos_tol, c.pos_tol, hm), (p[2] - bz, -c.pos_tol, c.pos_tol, hm)]
                if i < len(c.y_bounds):
                    rows.append((p[1], c.y_bounds[i][0], c.y_bounds[i][1], hm))
                rows += [(_bar_cone_sx(f[3 * i:3 * i + 3], c.grip_max_n, c.friction, cv['sl']), 0.0, INF), (hv[3 * i:3 * i + 3] / sv, 0.0, 0.0, hm)]
            return rows

        at_knots_and_mids(bar_pt, [bv['Q'], bv['Vs'], cv['F']], [bv['Qm'], bv['Vms'], cv['Fm']])

    elif c.kind == 'coupled':
        bb, sb, bvb = bodies[c.body_b], bsym[c.body_b], body_vars[c.body_b]
        pf_b, _ = _prev_body_fids(prev, c.body_b, body_has_imp)
        custom = c.pos_err_fn is not None and c.vel_err_fn is not None
        pairs = list(zip(c.frame_ids, c.frame_ids_b))
        pos_fn = c.pos_err_fn if custom else ca.Function(f'cpl_p_{c.name}_p{ip}', [s['q'], sb['q']], [
            ca.vertcat(*[oMf_p[fa] - sb['oMf_p'][fb] for fa, fb in pairs])])
        vel_fn = c.vel_err_fn if custom else ca.Function(f'cpl_v_{c.name}_p{ip}', [s['q'], s['v'], sb['q'], sb['v']], [
            ca.vertcat(*[jac(fa)[:3, :] @ s['v'] - sb['jac'](fb)[:3, :] @ sb['v'] for fa, fb in pairs])])

        def cpl_pt(qa, vas, qb, vbs, f, msk):
            m = msk or (lambda _: True)
            rows = [(pos_fn(qa, qb), -c.pos_tol, c.pos_tol, m(base_p))]
            ve = vel_fn(qa, sv * vas, qb, bb.sv * vbs) / sv
            if custom:
                rows.append((ve, 0.0, 0.0, m(base_v)))
            else:
                rows += [(ve[3 * i:3 * i + 3], 0.0, 0.0, m(base_v & nf_if(fa in pf_ids or fb in pf_b))) for i, (fa, fb) in enumerate(pairs)]
            if c.coupled_ori_fn is not None:
                ori = c.coupled_ori_fn(qa, qb)
                rows += [(ori[sl_o], lo, hi, m(base_p)) for sl_o, lo, hi in c.coupled_ori_bounds]
            rows.append((c.cone_fn(qb, f) if c.cone_fn is not None else friction_pyramid(f, c.friction), 0.0, INF))
            return rows

        at_knots_and_mids(cpl_pt, [bv['Q'], bv['Vs'], bvb['Q'], bvb['Vs'], cv['F']], [bv['Qm'], bv['Vms'], bvb['Qm'], bvb['Vms'], cv['Fm']])


_VALID_CLR_AT = ('nodes', 'mid', 'both', 'interior', 'all')


def _add_clearances(nlp: NLP, p: PhaseSpec, ip: int, bodies: dict[str, BodySpec], bsym: dict, body_vars: dict, T_var, w_grd: np.ndarray,
                    cost: DimensionlessCostCfg, clr_intervals: dict[tuple[int, int], Any] | None = None,
                    clr_slacks: dict[int, dict[str, Any]] | None = None):
    n = p.n
    for icl, cl in enumerate(p.clearances):
        if cl.at not in _VALID_CLR_AT:
            raise ValueError(f'Unknown ClearanceSpec.at={cl.at!r}; expected one of {_VALID_CLR_AT}')
        if cl.bodies:
            bn = cl.bodies
        elif len(bodies) == 1:
            bn = (next(iter(bodies)),)
        else:
            raise ValueError(f'ClearanceSpec requires explicit bodies in multi-body phase {p.name!r}')
        subs = [bsym[x]['sub'] for x in bn]
        keep = (_mirror_keep_idx(subs[0]['Eq'], subs[0]['q_keep'], cl.fn, bodies[bn[0]].q_nom)
                if (len(bn) == 1 and subs[0]['is_mir']) else None)
        clr = lambda *qs: (lambda val: val[keep] if keep is not None else val)(cl.fn(*qs))
        full_q = lambda *qrs: clr(*[sb['Eq_op'](q_) for sb, q_ in zip(subs, qrs)])
        ks = np.arange(n + 1)[cl.knot_slice] if cl.knot_slice is not None else np.arange(n + 1)
        if cl.at in ('nodes', 'both', 'all'):
            mask = ks != 0 if ((cl.skip_start_fixed and ip == 0) or (cl.skip_first and ip > 0)) else np.ones(len(ks), bool)
            if len(ks) > 0 and np.any(mask):
                nlp.subject_to(lambda *qs: [(full_q(*qs), cl.lb, INF, mask)], [body_vars[x]['Q'][:, ks] for x in bn])
        idx_iv = ks[ks < n] if cl.knot_slice is not None else np.arange(n)
        if cl.at in ('mid', 'both', 'all') and len(idx_iv) > 0:
            nlp.subject_to(lambda *qs: [(full_q(*qs), cl.lb, INF)], [body_vars[x]['Qm'][:, idx_iv] for x in bn])
        free_flags = [getattr(bodies[x].robot.tree, 'has_free_base', bodies[x].robot.nq == bodies[x].robot.nv + 1 and bodies[x].robot.nv >= 6) for x in bn]
        nb = len(bn)
        int_nodes = cost.int_nodes if p.int_nodes is None else p.int_nodes
        wants_int = cl.at in ('interior', 'all') or (clr_intervals is not None and (ip, icl) in clr_intervals)
        clr_entry = None if clr_intervals is None else clr_intervals.get((ip, icl))
        if clr_entry is None:
            idx_clr, comp_idx = (idx_iv, None) if clr_intervals is None else (np.zeros(0, dtype=int), None)
        elif isinstance(clr_entry, tuple):
            idx_clr, comp_idx = np.intersect1d(idx_iv, clr_entry[0]), clr_entry[1]
        else:
            idx_clr, comp_idx = np.intersect1d(idx_iv, clr_entry), None
        if wants_int and int_nodes and len(idx_clr) > 0 and (comp_idx is None or len(comp_idx) > 0):
            lb_int = cl.lb
            clr_int_fn = (lambda *qs, _fn=cl.fn, _ci=comp_idx: _fn(*qs)[_ci]) if comp_idx is not None else clr
            idx_r = idx_clr + 1
            if comp_idx is not None:
                # Auto-promoted inter-knot tunneling: enforce exact Hermite polynomial clearance at
                # quarter-knots (0.25, 0.75) with strong exact-L1/L2 dimensionless elastic slacks S_clr >= 0
                # (Froude degree 0) so warm-starts begin strictly feasible (inf_pr ~ 0, zero restoration)
                # and drive both chord and quartic-overshoot tunneling cleanly to zero.
                fq_pts = np.array([0.25, 0.75], dtype=float)
                ni, n_sel = len(fq_pts), len(idx_clr)
                fq_g = np.repeat(fq_pts, n_sel)[None]
                wk_iv = np.tile(w_grd[None, idx_clr], (1, ni))
                rep = lambda arr: np.tile(arr, (1, ni))

                lc_clr = float(bsym[bn[0]]['L_c'])
                s_ub = 0.5 * lc_clr
                S_clr = nlp.var(len(comp_idx), ni * n_sel, lb=0.0, ub=s_ub)
                if clr_slacks is not None:
                    clr_slacks[icl] = dict(var=S_clr, cl=cl, bn=bn, free_flags=free_flags,
                                           idx_clr=idx_clr, comp_idx=comp_idx, lb=lb_int, lc=lc_clr, ub=s_ub, fq_pts=fq_pts)

                def qchord_clr(*args, _lb=lb_int, _cfn=clr_int_fn, _nb=nb, _bn=bn, _ff=free_flags):
                    t, s_c, wk, fq = args[5 * _nb:5 * _nb + 4]
                    qs = [poly(*_full_state(bodies[x], bsym[x]['sub'], *args[5 * i:5 * i + 5]), t * wk, fq, bsym[x]['integ'], floating_base=_ff[i])[0]
                          for i, x in enumerate(_bn)]
                    return [(_cfn(*qs) + s_c, _lb, INF)]

                q_args = [rep(body_vars[x][key][:, s_]) for x in bn for key, s_ in (('Q', idx_clr), ('Vs', idx_clr), ('As', idx_clr), ('Ams', idx_clr), ('As', idx_r))]
                nlp.subject_to(qchord_clr, q_args + [T_var, S_clr], params=[wk_iv, fq_g])
                nlp.minimize(lambda s_c, lc=lc_clr: 1200.0 * ca.sum1(s_c / lc) + 12000.0 * ca.sumsqr(s_c / lc), [S_clr])
            else:
                ni, n_sel = len(int_nodes), len(idx_clr)
                fq_g = np.repeat(np.asarray(int_nodes, float), n_sel)[None]
                wk_iv = np.tile(w_grd[None, idx_clr], (1, ni))
                rep = lambda arr: np.tile(arr, (1, ni))

                def int_clr(*args, _lb=lb_int, _cfn=clr_int_fn, _nb=nb, _bn=bn, _ff=free_flags):
                    t, wk, fq = args[5 * _nb:5 * _nb + 3]
                    qs = [poly(*_full_state(bodies[x], bsym[x]['sub'], *args[5 * i:5 * i + 5]), t * wk, fq, bsym[x]['integ'], floating_base=_ff[i])[0]
                          for i, x in enumerate(_bn)]
                    return [(_cfn(*qs), _lb, INF)]

                args = [rep(body_vars[x][key][:, s_]) for x in bn for key, s_ in (('Q', idx_clr), ('Vs', idx_clr), ('As', idx_clr), ('Ams', idx_clr), ('As', idx_r))]
                nlp.subject_to(int_clr, args + [T_var], params=[wk_iv, fq_g])


def _add_goals(nlp: NLP, p: PhaseSpec, ip: int, bodies: dict[str, BodySpec], bsym: dict, body_vars: dict,
               cost: DimensionlessCostCfg) -> int:
    n, n_custom = p.n, 0
    col = lambda x: x[:, None] if np.ndim(x) == 1 else x
    idx_list = lambda idx: [idx] if isinstance(idx, int) else list(idx)
    for g in p.goals:
        if isinstance(g, CustomKnotConstraint):
            n_custom += 1
            sl = _knots(g.at, n)
            nlp.subject_to(g.fn, [x for bn in g.bodies for x in ([body_vars[bn]['Q'][:, sl]] + ([body_vars[bn]['Vs'][:, sl]] if g.uses_vel else []))])
            continue
        bv, sb, b = body_vars[g.body], bsym[g.body], bodies[g.body]
        sub, Eq = sb['sub'], sb['sub']['Eq_op']
        fin_ref = lambda q_ref_j: np.asarray(q_ref_j if len(q_ref_j) == len(sb['fin_iq']) else q_ref_j[sb['fin_idx']], float)
        if isinstance(g, PostureHint):
            fin_iq, qref, w = sb['fin_iq'].tolist(), ca.DM(fin_ref(g.q_ref_j)), cost.w_hint if g.weight is None else g.weight
            nlp.minimize(lambda qr: w * ca.sumsqr((Eq(qr)[fin_iq] - qref) / sb['post_s']) / max(len(fin_iq), 1), [bv['Q'][:, g.knot_slice]])
            continue
        if isinstance(g, RefTrackGoal):
            sl_r = slice(0, n + 1) if g.knot_slice is None else g.knot_slice
            ks_r = np.arange(n + 1)[sl_r]
            Q_raw = np.asarray(g.Q_ref, float)
            if Q_raw.ndim == 1:
                Q_tgt = np.repeat(Q_raw[:, None], len(ks_r), axis=1)
            else:
                Q_tgt = Q_raw[:, sl_r]
            if Q_tgt.shape[0] != b.robot.nq:
                raise ValueError(f'RefTrackGoal Q_ref rows ({Q_tgt.shape[0]}) != body {g.body} nq ({b.robot.nq})')
            fin_iq, post_s, L_c, k_cnt = sb['fin_iq'].tolist(), sb['post_s'], sb['L_c'], max(Q_tgt.shape[1], 1)
            p_ax = list(g.pos_axes)

            def ref_blk(qr, qref, wp=g.w_pos, wo=g.w_ori, wj=g.w_joint, lc=L_c, fiq=fin_iq, ps=post_s, kc=k_cnt, pax=p_ax):
                q = Eq(qr)
                c = 0.0
                if wp > 0 and pax:
                    c += wp * ca.sumsqr((q[pax] - qref[pax]) / lc)
                if wo > 0:
                    c += wo * quat_dist_sq(q[3:7], qref[3:7])
                if wj > 0 and fiq:
                    c += wj * ca.sumsqr((q[fiq] - qref[fiq]) / ps) / len(fiq)
                return c / kc

            nlp.minimize(ref_blk, [bv['Q'][:, sl_r]], params=[Q_tgt])
            continue
        sl, Q = _knots(g.at, n), bv['Q'][:, _knots(g.at, n)]
        if isinstance(g, StateFix):
            if g.q is not None:
                qv = np.asarray(g.q, float)[sub['q_keep']]
                nlp.bound(Q, qv[:, None], qv[:, None])
            if g.v is not None:
                vv = np.asarray(g.v, float)[sub['v_keep']] / b.sv
                nlp.bound(bv['Vs'][:, sl], col(vv), col(vv))
        elif isinstance(g, BoxGoal):
            idxs, lo, hi = idx_list(g.idx), np.asarray(g.lo, float), np.asarray(g.hi, float)
            if sub['is_mir']:
                imap = sub['v_map'] if g.is_vel else sub['q_map']
                kept = [(k, imap[i]) for k, i in enumerate(idxs) if i in imap]
                if not kept:
                    continue
                idxs = [i for _, i in kept]
                lo, hi = (x[[k for k, _ in kept]] if x.ndim else x for x in (lo, hi))
            scale = b.sv if g.is_vel else 1.0
            nlp.bound((bv['Vs'] if g.is_vel else bv['Q'])[idxs, sl], col(lo / scale), col(hi / scale))
        elif isinstance(g, QuatCone):
            qref = ca.DM(g.q_ref)
            dot = (lambda qr: ca.dot(Eq(qr)[3:7], qref) ** 2) if g.sign_invariant else (lambda qr: ca.dot(Eq(qr)[3:7], qref))
            nlp.subject_to(lambda qr: [(dot(qr), g.min_dot ** 2 if g.sign_invariant else g.min_dot, INF)], [Q])
        elif isinstance(g, OrientFix):
            qref = ca.DM(g.q_ref)
            err = (lambda qr: quat_err(qref, Eq(qr)[3:7])[1]) if sub['is_mir'] else (lambda qr: quat_err(qref, qr[3:7]))
            nlp.subject_to(lambda qr: [(err(qr), 0.0, 0.0)], [Q])
        elif isinstance(g, RotEntry):
            nlp.subject_to(lambda qr: [(sb['base_rot'](Eq(qr))[g.row, g.col], g.lo, g.hi)], [Q])
        elif isinstance(g, JointBox):
            if sub['is_mir']:
                if not len(sub['lim_r']):
                    continue
                qf = np.asarray(g.q_ref_j, float)
                fmap = {int(ji): k for k, ji in enumerate(sb['fin_idx'])}
                qref = qf[sub['indep_fin_full']] if len(qf) == b.robot.nj else np.array([qf[fmap[int(ji)]] for ji in sub['indep_fin_full']])
                rows = sub['lim_r'].tolist()
            else:
                qref, rows = fin_ref(g.q_ref_j), sb['fin_iq'].tolist()
            nlp.bound(bv['Q'][rows, sl], (qref - g.tol)[:, None], (qref + g.tol)[:, None])
        elif isinstance(g, (FrameGoal, FrameDiffGoal, MidpointGoal)):
            P = sb['oMf_p']
            if isinstance(g, FrameGoal):
                expr = P[g.frame_id]
            elif isinstance(g, FrameDiffGoal):
                expr = P[g.frame_a] - (sb['q'][:3] if g.frame_b is None else P[g.frame_b])
            else:
                expr = 0.5 * (P[g.frame_a] + P[g.frame_b])
            fn = ca.Function(f'goal_{g.body}_{type(g).__name__}_{ip}', [sb['q']], [expr[idx_list(g.idx)]])
            nlp.subject_to(lambda qr: [(fn(Eq(qr)), g.lo, g.hi)], [Q])
        elif isinstance(g, BodyVelGoal):
            fn = ca.Function(f'bv_{g.body}_{ip}', [sb['q'], sb['v']], [(sb['base_rot'](sb['q']).T @ sb['v'][:3])[idx_list(g.idx)]])
            nlp.subject_to(lambda qr, vrs: [(fn(*_full_state(b, sub, qr, vrs)), g.lo, g.hi)], [Q, bv['Vs'][:, sl]])
        else:
            raise TypeError(f'Unknown goal type: {type(g)}')
    return n_custom


def _contact_sup_jids(r, bname: str, contacts: tuple[ContactSpec, ...]) -> set[int]:
    """Kinematic-tree joint IDs along support paths to all active contact frames of body `bname`."""
    t = r.tree
    jids: set[int] = set()
    for c in contacts:
        if c.body != bname and not (c.kind == 'coupled' and c.body_b == bname):
            continue
        if c.kind == 'ee':
            for e in c.ee_indices:
                jids.update(t.supports[t.frames[r.ee[e].frame].parent_joint])
        else:
            fids = c.frame_ids if c.body == bname else c.frame_ids_b
            for fid in fids:
                jids.update(t.supports[t.frames[fid].parent_joint])
    return {j for j in jids if j > 0}


def _add_body_costs(nlp: NLP, p: PhaseSpec, b: BodySpec, s: dict, bv: dict, is_fl: bool,
                    body_contacts: list[tuple[ContactSpec, float]], w_grd: np.ndarray, T_var, cost: DimensionlessCostCfg,
                    sg: SpinGoal | None = None, adj_sup_jids: set[int] | None = None,
                    is_rest_start: bool = False, is_rest_end_imp: bool = False):
    """Merged Simpson-integrated dimensionless stage cost (weight h / T_c) plus interval jerk / acceleration / torque smoothness."""
    r, sub = b.robot, s['sub']
    nj, nv = r.nj, r.nv
    s_edges = np.cumsum(np.r_[0.0, w_grd])
    q_nom = p.q_nom_override.get(b.name, b.q_nom)
    _fin_q = lambda arr: np.asarray(arr[s['fin_iq']] if len(arr) == r.nq else arr, float)
    if isinstance(q_nom, tuple) and len(q_nom) == 2:
        q_nom_0, q_nom_1 = _fin_q(q_nom[0]), _fin_q(q_nom[1])
    else:
        q_nom_0 = q_nom_1 = _fin_q(q_nom)
    fin_iq, fin_iv, post_s, n_fin = s['fin_iq'].tolist(), s['fin_iv'].tolist(), s['post_s'], max(len(s['fin_iq']), 1)
    tuck = p.tuck_bodies.get(b.name)
    tuck_fn = tuck if callable(tuck) else None
    tuck_amp = 0.0 if (tuck is None or callable(tuck)) else float(tuck)
    has_tuck = tuck is not None
    sym_m = float(p.sym_scale.get(b.name, 1.0))
    np_m = float(p.np_scale.get(b.name, sym_m))
    swim_m = float(p.swim_scale.get(b.name, 1.0 if is_fl else 0.0))
    post_m = float(p.posture_scale.get(b.name, 1.0))
    has_swim = (swim_m > 0.0 and nj > 0)
    has_sym = (not sub['is_mir'] and b.use_symmetry_cost and sym_m > 0.0 and bool(s['mir_pairs'] or s['mid_anti']))
    has_np = (b.use_non_pitch_cost and np_m > 0.0 and len(s['np_idx']) > 0)
    has_spin_perp = (sg is not None and sg.pure_axis and is_fl and not sub['is_mir'] and cost.w_spin_perp > 0)
    has_spin_align = (has_spin_perp and sg.axis_body is not None and cost.w_spin_align > 0)
    scis_dz = 0.22 if is_fl else 0.32
    scis_w = cost.w_scissor_air if is_fl else 0.5 * cost.w_scissor_air
    has_scissor = (not sub['is_mir'] and b.use_symmetry_cost and sym_m > 0.0 and bool(s['mir_pairs']) and cost.w_scissor_air > 0)
    scis_dz_dm = ca.DM([scis_dz] * len(s['mir_pairs'])) if has_scissor else None
    r_ee = getattr(r, 'ee', ())
    whl_ees = [e for e in range(len(r_ee)) if r_ee[e].kind == 'wheel']
    act_whl_pos = ([k_ for k_, e in enumerate(whl_ees)
                    if any(c_.kind == 'ee' and e in c_.ee_indices for c_, _ in body_contacts)]
                   if (not is_fl and whl_ees) else [])
    hold_whl_pos = ([k_ for k_, e in enumerate(whl_ees)
                     if any(c_.kind == 'ee' and e in c_.ee_indices and c_.roll_box is not None for c_, _ in body_contacts)]
                    if (not is_fl and whl_ees) else [])
    roll_whl_pos = [k_ for k_ in act_whl_pos if k_ not in hold_whl_pos]
    roll_hub_rows = [j for k_ in roll_whl_pos for j in (2 * k_, 2 * k_ + 1)]
    hold_hub_rows = [j for k_ in hold_whl_pos for j in (2 * k_, 2 * k_ + 1)]
    hub_fn = r.symbolic().get('hub') if ((cost.w_hub > 0 and roll_whl_pos) or (cost.w_hub_hold > 0 and hold_whl_pos)) else None
    pad_wz_fn = r.symbolic().get('pad_wz') if (cost.w_pad_wz > 0 and hold_whl_pos) else None
    has_whl = len(s['whl_iv']) > 0
    whl_wmax_dm = ca.DM(r.w_max[s['whl_idx']]) if len(s['whl_idx']) else None
    V_c, Om_c = s['V_c'], s['Omega_c']
    n_np = max(len(s['np_idx']), 1)
    np_s_dm = ca.DM(np.minimum(post_s[s['np_idx']], 0.35)) if has_np else None
    w_np_v_eff = cost.w_np_v
    w_post_base = (cost.w_post_air if is_fl else cost.w_post) / n_fin
    w_qd_base = (cost.w_qd_air if is_fl else cost.w_qd) / max(nj, 1)
    w_whl_base = (cost.w_wheel_air if is_fl else cost.w_wheel) / max(len(s['whl_iv']), 1)
    w_bw_con = 0.0 if is_fl else cost.w_base_w_contact
    fin_wmax_dm = ca.DM(r.w_max[s['fin_idx']]) if fin_iq else None

    # Optional kinematic support-tree vs unloaded-limb per-joint floor (active only when w_free_post/w_free_qd > 0).
    if fin_iq:
        if adj_sup_jids and (cost.w_free_post > 0 or cost.w_free_qd > 0):
            jids_fin = [r.tree.get_joint_id(r.names[i]) for i in s['fin_idx']]
            free_m = np.array([jid not in adj_sup_jids for jid in jids_fin], dtype=bool)
        else:
            free_m = np.zeros(len(fin_iq), dtype=bool)
        j_qd_w = np.full(len(fin_iq), float(w_qd_base), dtype=float)
        if np.any(free_m) and cost.w_free_qd > 0:
            j_qd_w[free_m] = max(float(w_qd_base), float(cost.w_free_qd) / max(nj, 1))
        sqrt_jv_arr = np.sqrt(j_qd_w)
    else:
        free_m = None
        sqrt_jv_arr = None

    def stage(qr, vrs, ars, *rest):
        if nj > 0:
            ur, t = rest[0], rest[1]
            p_rest = rest[2:]
        else:
            ur, t = None, rest[0]
            p_rest = rest[1:]
        w_eff, bell_p, sv_start, sv_end = p_rest[0], p_rest[1], p_rest[2], p_rest[3]
        p_idx = 4
        if fin_iq:
            q_nom_j = p_rest[p_idx]; p_idx += 1
            sjp = p_rest[p_idx]; p_idx += 1
            sjv = p_rest[p_idx]; p_idx += 1
        else:
            q_nom_j = sjp = sjv = None
        sc = p_rest[p_idx]; p_idx += 1  # [post_m, sym_m, np_m, swim_m]
        ax_p = p_rest[p_idx] if has_spin_perp else None
        if has_spin_perp:
            p_idx += 1
        bax_p = p_rest[p_idx] if has_spin_align else None
        q, v, acc = _full_state(b, sub, qr, vrs, ars)
        c = cost.w_tuck * bell_p * s['compact_fn'](q[r.iq]) / s['c_scale'] if has_tuck else 0.0
        if nj > 0:
            c += cost.w_u * ca.sumsqr(sub['Eu_op'](ur)) / nj
        if fin_iq:
            c += sc[0] * ca.sumsqr(sjp * ((q[fin_iq] - q_nom_j) / post_s))
            c += ca.sumsqr(sjv * (v[fin_iv] / fin_wmax_dm))
            c += (sv_start + sv_end) * ca.sumsqr(v[fin_iv] / Om_c) / n_fin
        if has_swim:
            c += sc[3] * cost.w_swim * ca.sumsqr(s['Lj_fn'](q[r.iq], v[r.iv]) / s['L_scale'])
        if has_sym:
            sq_sym, sv_sym = mirror_sym_cost(q, v, r, s['mir_pairs'], s['mid_anti'])
            c += sc[1] * (cost.w_sym_q * sq_sym + cost.w_sym_v * sv_sym / (Om_c ** 2))
        if has_scissor:
            sc_d = ca.vertcat(*[q[r.iq[i]] - sgn * q[r.iq[j]] for i, j, sgn in s['mir_pairs']])
            sz = ca.sqrt(sc_d ** 2 + 1e-4) - scis_dz_dm
            mz = ca.fmax(sz, 0.0)
            sp = mz + ca.log(ca.exp(-12.0 * mz) + ca.exp(12.0 * (sz - mz))) / 12.0
            c += sc[1] * scis_w * ca.sumsqr(sp) / max(len(s['mir_pairs']), 1)
        if has_np:
            np_q_raw = q[s['np_iq'].tolist()]
            np_q = np_q_raw - q_nom_j[s['np_idx'].tolist()]
            c += sc[2] * (cost.w_np * ca.sumsqr(np_q / np_s_dm) + w_np_v_eff * ca.sumsqr(v[s['np_iv'].tolist()] / Om_c)) / n_np
            if cost.w_lat_q > 0:
                c += sc[2] * cost.w_lat_q * ca.sum1((np_q / 0.28) ** 4) / n_np
        if has_spin_perp:
            w_w = s['omega_world'](q, v)
            w_perp = w_w - ca.dot(ax_p, w_w) * ax_p
            c += cost.w_spin_perp * ca.sumsqr(w_perp / Om_c)
        if has_spin_align:
            c += cost.w_spin_align * (1.0 - ca.dot(ax_p, s['base_rot'](q) @ bax_p))
        if has_whl:
            w_qdv = v[s['whl_iv'].tolist()]
            if is_fl:
                c += w_whl_base * ca.sumsqr(w_qdv / Om_c)
            else:
                c += w_whl_base * ca.sumsqr(w_qdv / whl_wmax_dm) + sv_end * ca.sumsqr(w_qdv / Om_c)
        if hub_fn is not None:
            hv = hub_fn(q, v)
            if roll_hub_rows and cost.w_hub > 0:
                c += cost.w_hub * ca.sumsqr(hv[roll_hub_rows]) / (V_c ** 2)
            if hold_hub_rows and cost.w_hub_hold > 0:
                c += cost.w_hub_hold * ca.sumsqr(hv[hold_hub_rows]) / (V_c ** 2)
        if pad_wz_fn is not None:
            c += cost.w_pad_wz * ca.sumsqr(pad_wz_fn(q, v)[hold_whl_pos]) / (Om_c ** 2)
        c += cost.w_acc * ca.sumsqr(acc / s['a_char_dm']) / nv + cost.w_base_v * (ca.sumsqr(v[:3] / V_c) + ca.sumsqr(v[3:6] / Om_c))
        c += (w_bw_con + sv_start + sv_end) * ca.sumsqr(v[3:6] / Om_c) + sv_end * ca.sumsqr(v[:3] / V_c)
        if b.planar_lat_weight > 0:
            c += b.planar_lat_weight * ((q[1] / s['L_c']) ** 2 + (v[1] / V_c) ** 2 + (v[3] / Om_c) ** 2 + (v[5] / Om_c) ** 2)
        return (t / s['T_c']) * w_eff * c

    def _bell_vals(sk_arr: np.ndarray) -> np.ndarray:
        if not has_tuck:
            return np.zeros((1, len(sk_arr)))
        if tuck_fn is not None:
            return np.asarray([float(tuck_fn(float(x))) for x in sk_arr], float)[None]
        return (tuck_amp * np.sin(np.pi * sk_arr) ** 2)[None]

    def _qnom_vals(sk_arr: np.ndarray) -> np.ndarray:
        return (1.0 - sk_arr)[None, :] * q_nom_0[:, None] + sk_arr[None, :] * q_nom_1[:, None]

    def _sjp_vals(sk_arr: np.ndarray, bell_arr: np.ndarray) -> np.ndarray:
        sup_w = np.maximum(np.full(len(sk_arr), float(w_post_base), dtype=float) * (1.0 - (float(cost.tuck_relax) * bell_arr[0] if has_tuck else 0.0)), 0.0)
        mat = np.broadcast_to(sup_w[None, :], (len(fin_iq), len(sk_arr))).copy()
        if np.any(free_m) and cost.w_free_post > 0:
            mat[free_m, :] = np.maximum(mat[free_m, :], float(cost.w_free_post) / n_fin)
        return np.sqrt(mat)

    def _sv_start(sk_arr: np.ndarray) -> np.ndarray:
        if is_rest_start and cost.w_start_settle > 0:
            return (cost.w_start_settle * ((1.0 - sk_arr) ** 2))[None]
        return np.zeros((1, len(sk_arr)), dtype=float)

    def _sv_end(sk_arr: np.ndarray) -> np.ndarray:
        if is_rest_end_imp and cost.w_end_settle > 0:
            return (cost.w_end_settle * (0.2 + 2.5 * (sk_arr ** 2)))[None]
        return np.zeros((1, len(sk_arr)), dtype=float)

    sc_arr = np.array([post_m, sym_m, np_m, swim_m], float)
    spin_p = []
    if has_spin_perp:
        ax_u = np.asarray(sg.axis, float)
        spin_p.append(ax_u / max(float(np.linalg.norm(ax_u)), 1e-12))
    if has_spin_align:
        bax_u = np.asarray(sg.axis_body, float)
        spin_p.append(bax_u / max(float(np.linalg.norm(bax_u)), 1e-12))
    w_node = np.empty(p.n + 1, float)
    w_node[0] = w_grd[0] / 6.0
    w_node[-1] = w_grd[-1] / 6.0
    if p.n > 1:
        w_node[1:-1] = (w_grd[:-1] + w_grd[1:]) / 6.0
    s_mid = s_edges[:-1] + 0.5 * w_grd
    w_mid = (4.0 / 6.0) * w_grd

    # Merged L_+R_ knots (k=0..n) + midpoints (k=0..n-1): exact Simpson integral with 1/3 fewer stage-cost AD evaluations
    node_args = [bv['Q'], bv['Vs'], bv['As']] + ([bv['Un']] if nj > 0 else []) + [T_var]
    mid_args = [bv['Qm'], bv['Vms'], bv['Ams']] + ([bv['Um']] if nj > 0 else []) + [T_var]
    bell_node, bell_mid = _bell_vals(s_edges), _bell_vals(s_mid)
    fin_p_node = ([_qnom_vals(s_edges), _sjp_vals(s_edges, bell_node), sqrt_jv_arr] if fin_iq else [])
    fin_p_mid = ([_qnom_vals(s_mid), _sjp_vals(s_mid, bell_mid), sqrt_jv_arr] if fin_iq else [])
    node_p = [w_node[None], bell_node, _sv_start(s_edges), _sv_end(s_edges)] + fin_p_node + [sc_arr, *spin_p]
    mid_p = [w_mid[None], bell_mid, _sv_start(s_mid), _sv_end(s_mid)] + fin_p_mid + [sc_arr, *spin_p]
    nlp.minimize(stage, node_args, params=node_p)
    nlp.minimize(stage, mid_args, params=mid_p)

    sm_mult = float(cost.air_smooth_mult) if is_fl else 1.0

    def smooth(a0r, amr, a1r, *rest):
        if nj > 0:
            u_trip, t, wk, sm_m = rest[:3], rest[3], rest[4], rest[5]
        else:
            u_trip, t, wk, sm_m = None, rest[0], rest[1], rest[2]
        a0, am, a1 = (sub['Ev_op'](b.sa * x) / s['a_char_dm'] for x in (a0r, amr, a1r))
        j_raw = jerk_sq(a0, am, a1, t * wk / s['T_c'])
        c = cost.w_jerk * huber_jerk(j_raw / nv)
        c += (cost.w_da * ca.sumsqr(a1 - a0) + cost.w_am * ca.sumsqr(am - 0.5 * (a0 + a1))) / nv
        if u_trip is not None:
            u0, um, u1 = (sub['Eu_op'](u) for u in u_trip)
            c += cost.w_du * (ca.sumsqr(u1 - u0) + 2.0 * ca.sumsqr(um - 0.5 * (u0 + u1))) / nj
        return sm_m * c

    nlp.minimize(smooth, [bv['As'][L_], bv['Ams'], bv['As'][R_]] + ([bv['Un'][L_], bv['Um'], bv['Un'][R_]] if nj > 0 else []) + [T_var],
                 params=[w_grd[None], np.array([sm_mult], float)])

    # Translation-invariant Froude degree-0 touchdown collapse floor: allows up to 28% h_ref crouch, prevents butt-crash stops
    if is_rest_end_imp and cost.w_td_z > 0:
        L_c_v, w_tdz = float(s['L_c']), float(cost.w_td_z)
        def _td_z_floor(q0r, qTr):
            z0 = sub['Eq_op'](q0r)[2]
            zT = sub['Eq_op'](qTr)[2]
            sz = (zT - 0.28 * L_c_v - z0) / L_c_v
            mz = ca.fmax(sz, 0.0)
            sp = mz + ca.log(ca.exp(-16.0 * mz) + ca.exp(16.0 * (sz - mz))) / 16.0
            return w_tdz * (sp ** 2)
        nlp.minimize(_td_z_floor, [bv['Q'][:, 0:1], bv['Q'][:, -1:]])


def _impact_cone(c: ContactSpec, cv: dict, body_vars: dict, bsym: dict):
    """(fn, extra leading args) for the impulse cone of contact c, or None."""
    qb0 = lambda bn: [body_vars[bn]['Q'][:, 0:1]]
    if c.impact_cone_fn is not None:
        return ((lambda qb, pi: c.impact_cone_fn(qb, pi)), qb0(c.body_b)) if (c.kind == 'coupled' and c.body_b) else (c.impact_cone_fn, [])
    if c.kind == 'ee':
        return (lambda pi: friction_pyramid(pi, c.friction)), []
    if c.kind == 'surface':
        return (c.surface_cone_fn, qb0(c.body)) if c.surface_cone_fn is not None else ((lambda pi: _oriented_friction_pyramid(pi, c.friction, c.plane_normal)), [])
    if c.kind == 'bar_grip':
        cap = float(c.impact_cap_ns) if c.impact_cap_ns is not None else float(c.grip_max_n * bsym[c.body]['T_c'])
        return (lambda pi: ca.vertcat(*[_bar_cone_sx(pi[3 * i:3 * i + 3], cap, c.friction, cv['sl']) for i in range(len(c.frame_ids))])), []
    if c.kind == 'coupled' and c.cone_fn is not None:
        return c.cone_fn, qb0(c.body_b)
    return None


@dataclass
class CompiledMotion:
    spec: MotionSpec
    nlp: NLP
    phases: list[dict[str, Any]]
    body_syms: dict[str, dict[str, Any]]
    inv_dyn_fns: list[dict[str, tuple[ca.Function, list[str]]]]
    telemetry: dict[str, Any] = field(default_factory=dict)


def compile_motion(spec: MotionSpec, *, int_intervals: dict[tuple[int, str], np.ndarray] | None = None,
                   clr_intervals: dict[tuple[int, int], np.ndarray] | None = None) -> CompiledMotion:
    """Compile a declarative MotionSpec into a sparse block-deduplicated CasADi NLP."""
    cost: DimensionlessCostCfg = spec.cost
    bodies = {b.name: b for b in spec.bodies}
    bsym = {b.name: _build_body_sym(b, spec) for b in spec.bodies}
    spin_by_body = {sg.body: sg for sg in spec.spin_goals}
    T_c0 = bsym[spec.bodies[0].name]['T_c']
    nlp, ph_list, inv_dyn_fns, n_custom, n_phases = NLP(), [], [], 0, len(spec.phases)
    prev_airborne = {bn: False for bn in bodies}
    ph_sup_jids = [{b.name: _contact_sup_jids(b.robot, b.name, p_.contacts) for b in spec.bodies} for p_ in spec.phases]

    for ip, p in enumerate(spec.phases):
        n, prev = p.n, (ph_list[-1] if ip > 0 else None)
        body_contacts = {bn: [] for bn in bodies}
        for c in p.contacts:
            if c.kind == 'coupled':
                assert c.body_b is not None and len(c.frame_ids) == len(c.frame_ids_b), f'Invalid coupled contact {c.name!r}'
                body_contacts[c.body_b].append((c, +1.0))
            body_contacts[c.body].append((c, -1.0 if c.kind == 'coupled' else +1.0))
        is_airborne = {bn: not body_contacts[bn] for bn in bodies}
        involved = lambda c: (c.body, c.body_b) if c.kind == 'coupled' else (c.body,)
        c_imp = {c.name: bool(c.impact) if c.impact is not None else (ip > 0 and any(prev_airborne[x] for x in involved(c))) for c in p.contacts}
        body_has_imp = {bn: any(c_imp[c.name] for c in p.contacts if bn in involved(c)) for bn in bodies}
        c_imp = {c.name: c_imp[c.name] or any(body_has_imp[x] for x in involved(c) if x) for c in p.contacts}

        T_var = nlp.var(1, lb=p.T[0], ub=p.T[1])
        w_grd = np.asarray(p.grid_weights, float) if p.grid_weights is not None else np.full(n, 1.0 / n)
        w_grd = w_grd / w_grd.sum()
        active = [b for b in spec.bodies if b.name not in p.inactive_bodies]
        body_vars = {b.name: _alloc_phase_body(nlp, b, bsym[b.name]['sub'], n, prev['bodies'].get(b.name) if prev else None,
                                               body_has_imp[b.name], b.name in spin_by_body, cost) for b in active}
        cvars = {c.name: _alloc_phase_contact(nlp, bodies[c.body], bsym[c.body]['sub'], c, n, c_imp[c.name]) for c in p.contacts}
        ph_list.append(dict(p=p, ip=ip, T=T_var, w_grd=w_grd, bodies=body_vars, contacts=cvars,
                            body_has_imp=body_has_imp, is_airborne=is_airborne, clr_slacks={}))

        # 1. Per-body inverse dynamics and impact (M dv = J^T P) functions
        inv_fns, imp_fns = {}, {}
        for b in active:
            s, f_syms, f_names, p_syms, p_names = bsym[b.name], [], [], [], []
            wrench, imp = ca.SX.zeros(b.robot.nv), ca.SX.zeros(b.robot.nv)
            for c, sgn in body_contacts[b.name]:
                cv = cvars[c.name]
                if cv['nf'] == 0:
                    continue
                f_syms.append(ca.SX.sym(f'f_{c.name}', cv['nf'])); f_names.append(c.name)
                wrench += _contact_wrench(s, b.robot, c, f_syms[-1], sgn, cv['ee_mir'])
                if body_has_imp[b.name] and cv['P_imp'] is not None:
                    p_syms.append(ca.SX.sym(f'p_{c.name}', cv['nf'])); p_names.append(c.name)
                    imp += _contact_wrench(s, b.robot, c, p_syms[-1], sgn, cv['ee_mir'])
            inv_fns[b.name] = (ca.Function(f'inv_{b.name}_p{ip}', [s['q'], s['v'], s['a']] + f_syms, [s['rnea'] - wrench]), f_names)
            if body_has_imp[b.name]:
                imp_fns[b.name] = (ca.Function(f'imp_{b.name}_p{ip}', [s['q'], s['dv']] + p_syms, [s['M_dv'] - imp]), p_names)
        inv_dyn_fns.append(inv_fns)

        # 2. Impact equations (normalized by P_c = m V_c), impulse cones and dimensionless impulse cost
        for b in active:
            if not body_has_imp[b.name] or prev is None or b.name not in prev['bodies']:
                continue
            imp_fn, p_names = imp_fns[b.name]
            sub, sls, P_c = bsym[b.name]['sub'], [cvars[cn]['sl'] for cn in p_names], bsym[b.name]['P_c']
            nlp.subject_to(lambda qt, vm, vp, *ps: [(imp_fn(sub['Eq_op'](qt), sub['Ev_op'](b.sv * (vp - vm)), *(sl * x for sl, x in zip(sls, ps)))[sub['vk']] / P_c, 0.0, 0.0)],
                           [body_vars[b.name]['Q'][:, 0:1], prev['bodies'][b.name]['Vs'][:, -1:], body_vars[b.name]['Vs'][:, 0:1]] + [cvars[cn]['P_imp'] for cn in p_names])
        for c in p.contacts:
            cv = cvars[c.name]
            if cv['P_imp'] is None:
                continue
            sr = bsym[c.body_b if (c.kind == 'coupled' and c.body_b) else c.body]
            w_imp = cost.w_imp if c.impact_weight is None else c.impact_weight
            if w_imp > 0:
                ps_vec = np.full(cv['nf'], cv['sl'] / sr['P_c'], dtype=float)
                for ch in c.moment_channels:
                    ps_vec[ch] /= sr['L_c']
                if cv['ee_mir'] is not None:
                    ps_vec *= np.repeat(np.sqrt(cv['ee_mir']['mult']), 3)
                ps_dm = ca.DM(ps_vec)
                mom_set = set(c.moment_channels)
                f_triples = ([k for k in range(cv['nf'] // 3) if not ({3 * k, 3 * k + 1, 3 * k + 2} & mom_set)]
                             if (c.nf_override is None and c.kind in ('ee', 'surface', 'bar_grip', 'coupled')) else [])
                if len(f_triples) > 1:
                    M_net = np.zeros((3, cv['nf']), dtype=float)
                    if cv['ee_mir'] is not None:
                        ft_set = set(f_triples)
                        for j_idx, signs in cv['ee_mir']['pt_src'].values():
                            if j_idx in ft_set:
                                for ax_i in range(3):
                                    M_net[ax_i, 3 * j_idx + ax_i] += float(signs[ax_i]) * (cv['sl'] / sr['P_c'])
                    else:
                        for k in f_triples:
                            for ax_i in range(3):
                                M_net[ax_i, 3 * k + ax_i] = cv['sl'] / sr['P_c']
                    M_net_dm = ca.DM(M_net)
                    nlp.minimize(lambda pi, m_=M_net_dm, s_=ps_dm, wi=w_imp: wi * (ca.sumsqr(m_ @ pi) + 0.15 * ca.sumsqr(s_ * pi)), [cv['P_imp']])
                else:
                    nlp.minimize(lambda pi, s_=ps_dm, wi=w_imp: wi * ca.sumsqr(s_ * pi), [cv['P_imp']])
            if (ic := _impact_cone(c, cv, body_vars, bsym)) is not None:
                nlp.subject_to(lambda *a: [(ic[0](*a), 0.0, INF)], ic[1] + [cv['P_imp']])

        # 3. Dynamics, collocation defects, interior envelopes, contacts, clearances, goals, costs
        ph_int_nodes = cost.int_nodes if p.int_nodes is None else p.int_nodes
        for b in active:
            inv_fn, f_names = inv_fns[b.name]
            iv_sel = None if int_intervals is None else int_intervals.get((ip, b.name), np.zeros(0, dtype=int))
            _add_body_dynamics(nlp, b, bsym[b.name], body_vars[b.name], inv_fn, f_names, cvars, T_var, w_grd, n, cost,
                               spin_by_body.get(b.name), ph_int_nodes, int_intervals=iv_sel)
        nxt = spec.phases[ip + 1].contacts if ip + 1 < n_phases else ()
        for c in p.contacts:
            _add_contact_constraints(nlp, c, cvars[c.name], bodies, bsym, body_vars, prev, nxt, ip, n_phases, n, body_has_imp, T_var, w_grd, cost)
        _add_clearances(nlp, p, ip, bodies, bsym, body_vars, T_var, w_grd, cost,
                        clr_intervals=clr_intervals, clr_slacks=ph_list[-1]['clr_slacks'])
        n_custom += _add_goals(nlp, p, ip, bodies, bsym, body_vars, cost)
        for b in active:
            adj_sup = ph_sup_jids[ip][b.name] | (ph_sup_jids[ip - 1][b.name] if ip > 0 else set()) | (ph_sup_jids[ip + 1][b.name] if ip + 1 < n_phases else set())
            is_rs = (ip == 0 and not is_airborne[b.name]
                     and any(isinstance(g, StateFix) and g.body == b.name and g.v is not None and g.at in ('start', 0) and np.allclose(g.v, 0.0) for g in p.goals))
            is_rei = (body_has_imp[b.name] and not is_airborne[b.name]
                      and any(isinstance(g, StateFix) and g.body == b.name and g.v is not None and g.at in ('end', n) and np.allclose(g.v, 0.0) for g in p.goals))
            _add_body_costs(nlp, p, b, bsym[b.name], body_vars[b.name], is_airborne[b.name], body_contacts[b.name], w_grd, T_var, cost,
                            sg=spin_by_body.get(b.name), adj_sup_jids=adj_sup, is_rest_start=is_rs, is_rest_end_imp=is_rei)
        w_f_node = np.empty(n + 1, float)
        w_f_node[0] = w_grd[0] / 6.0
        w_f_node[-1] = w_grd[-1] / 6.0
        if n > 1:
            w_f_node[1:-1] = (w_grd[:-1] + w_grd[1:]) / 6.0
        w_f_mid = (4.0 / 6.0) * w_grd
        for c in p.contacts:
            cv = cvars[c.name]
            if cv['nf'] == 0:
                continue
            sr = bsym[c.body_b if (c.kind == 'coupled' and c.body_b) else c.body]
            fs_vec = np.full(cv['nf'], cv['sl'] / sr['F_c'], dtype=float)                # force in units of F_c = m g
            for ch in c.moment_channels:
                fs_vec[ch] /= sr['L_c']                                                   # moments in units of m g L_c
            if cv['ee_mir'] is not None:
                fs_vec *= np.repeat(np.sqrt(cv['ee_mir']['mult']), 3)                     # twin-contact weight 2.0
                nf_full = int(round(3 * cv['ee_mir']['mult'].sum()))
            else:
                nf_full = cv['nf']
            fs_dm = ca.DM(fs_vec)
            f_cost = lambda f, t, w, s_=fs_dm, tc=sr['T_c']: (t / tc) * w * cost.w_force * ca.sumsqr(s_ * f)
            nlp.minimize(f_cost, [cv['F'], T_var], params=[w_f_node[None]])
            nlp.minimize(f_cost, [cv['Fm'], T_var], params=[w_f_mid[None]])
            nlp.minimize(lambda f0, fm, f1, s_=fs_dm, nff=nf_full: cost.w_df * (ca.sumsqr(s_ * (f1 - f0)) + 2.0 * ca.sumsqr(s_ * (fm - 0.5 * (f0 + f1)))) / nff,
                         [cv['F'][L_], cv['Fm'], cv['F'][R_]])
            # Contact-count-invariant shock-free touchdown force ramp on impact landings (Froude degree 0):
            # penalizes instantaneous net-GRF slams ||sum_p F_p(k=0) / F_c||^2 so limbs naturally flex to absorb momentum.
            if c_imp[c.name] and cost.w_td_f > 0:
                mom_s = set(c.moment_channels)
                ft_f = ([k for k in range(cv['nf'] // 3) if not ({3 * k, 3 * k + 1, 3 * k + 2} & mom_s)]
                        if (c.nf_override is None and c.kind in ('ee', 'surface', 'bar_grip', 'coupled')) else [])
                if len(ft_f) > 1:
                    Mf = np.zeros((3, cv['nf']), dtype=float)
                    if cv['ee_mir'] is not None:
                        fts = set(ft_f)
                        for j_i, sgs in cv['ee_mir']['pt_src'].values():
                            if j_i in fts:
                                for ax_i in range(3):
                                    Mf[ax_i, 3 * j_i + ax_i] += float(sgs[ax_i]) * (cv['sl'] / sr['F_c'])
                    else:
                        for k_i in ft_f:
                            for ax_i in range(3):
                                Mf[ax_i, 3 * k_i + ax_i] = cv['sl'] / sr['F_c']
                    Mf_dm = ca.DM(Mf)
                    nlp.minimize(lambda f0, m_=Mf_dm, s_=fs_dm: cost.w_td_f * (ca.sumsqr(m_ @ f0) + 0.15 * ca.sumsqr(s_ * f0)), [cv['F'][:, 0:1]])
                else:
                    nlp.minimize(lambda f0, s_=fs_dm: cost.w_td_f * ca.sumsqr(s_ * f0), [cv['F'][:, 0:1]])
        if cost.w_time > 0:
            nlp.minimize(lambda t: cost.w_time * t / T_c0, [T_var])
        prev_airborne = is_airborne

    # 4. Global accumulated-spin and periodic boundary constraints
    for sg in spec.spin_goals:
        nlp.bound(ph_list[0]['bodies'][sg.body]['W'][:, 0], 0.0, 0.0)
        end_pad = max(sg.td_tol, sg.tol)
        w_lo = min(0.0, sg.theta) - (end_pad if sg.theta < 0 else sg.anti_windup)
        w_hi = max(0.0, sg.theta) + (sg.anti_windup if sg.theta < 0 else end_pad)
        fl_i = next((i for i, d in enumerate(ph_list) if d['is_airborne'].get(sg.body)), None)
        for i_ph, d in enumerate(ph_list):
            nlp.bound(d['bodies'][sg.body]['W'], w_lo, w_hi)
            if sg.pre_tol is not None and fl_i is not None and i_ph < fl_i and abs(sg.theta) > 1e-3:
                pre_lo = -sg.anti_windup if sg.theta > 0 else -sg.pre_tol
                pre_hi = sg.pre_tol if sg.theta > 0 else sg.anti_windup
                nlp.bound(d['bodies'][sg.body]['W'], pre_lo, pre_hi)
        nlp.bound(ph_list[-1]['bodies'][sg.body]['W'][:, -1], sg.theta - sg.tol, sg.theta + sg.tol)
    lbx_all = np.concatenate(nlp.lbx) if nlp.lbx else np.zeros(0)
    ubx_all = np.concatenate(nlp.ubx) if nlp.ubx else np.zeros(0)

    def _quat_pinned_at(d_ph: dict, body_name: str) -> bool:
        sb = bsym[body_name]
        q_map = sb['sub']['q_map']
        q_vars = [d_ph['bodies'][body_name]['Q'][q_map[i], 0] for i in (3, 4, 5, 6) if i in q_map]
        return bool(q_vars) and all(abs(ubx_all[idx] - lbx_all[idx]) <= 1e-12 for idx in q_vars)

    periodic_bodies = {pg.body for pg in spec.periodic_goals}
    for b in spec.bodies:
        if b.name in periodic_bodies:
            continue
        if not getattr(b.robot.tree, 'has_free_base', b.robot.nq == b.robot.nv + 1 and b.robot.nv >= 6):
            continue
        first_ph = next((d for d in ph_list if b.name in d['bodies']), None)
        if first_ph is None or _quat_pinned_at(first_ph, b.name):
            continue
        sb = bsym[b.name]
        nlp.subject_to(lambda qr, eq=sb['sub']['Eq_op']: [(ca.sumsqr(eq(qr)[3:7]) - 1.0, 0.0, 0.0)],
                       [first_ph['bodies'][b.name]['Q'][:, 0:1]])

    for pg in spec.periodic_goals:
        b0, b1, sb = ph_list[0]['bodies'][pg.body], ph_list[-1]['bodies'][pg.body], bsym[pg.body]
        shift = ca.DM(np.asarray(pg.shift_xyz, float))
        q_idx = sb['fin_iq'].tolist() if pg.ignore_continuous else bodies[pg.body].robot.iq.tolist()
        q0_fixed = _quat_pinned_at(ph_list[0], pg.body)

        def per_q(q0r, q1r):
            q0, q1 = sb['sub']['Eq_op'](q0r), sb['sub']['Eq_op'](q1r)
            va, wa, vb, wb = q0[3:6], q0[6], q1[3:6], q1[6]
            rows = [(q1[:3] - q0[:3] - shift, 0.0, 0.0), (wa * vb - wb * va - ca.cross(va, vb), 0.0, 0.0), (ca.dot(q0[3:7], q1[3:7]), 0.5, INF)]
            rows += [] if q0_fixed else [(ca.sumsqr(q0[3:7]) - 1.0, 0.0, 0.0)]
            return rows + ([(q1[q_idx] - q0[q_idx], 0.0, 0.0)] if q_idx else [])

        nlp.subject_to(per_q, [b0['Q'][:, 0:1], b1['Q'][:, -1:]])
        nlp.subject_to(lambda v0, v1: [(v1 - v0, 0.0, 0.0)], [b0['Vs'][:, 0:1], b1['Vs'][:, -1:]])
        if pg.match_acc:
            nlp.subject_to(lambda a0, a1: [(a1 - a0, 0.0, 0.0)], [b0['As'][:, 0:1], b1['As'][:, -1:]])
        if pg.match_forces:
            for cn, cv0 in ph_list[0]['contacts'].items():
                cv1 = ph_list[-1]['contacts'].get(cn)
                if cv1 is not None and cv0['nf'] > 0 and cv0['nf'] == cv1['nf'] and cv0['spec'].body == pg.body:
                    nlp.subject_to(lambda f0, f1: [(f1 - f0, 0.0, 0.0)], [cv0['F'][:, 0:1], cv1['F'][:, -1:]])

    telemetry = dict(n_bodies=len(spec.bodies), n_phases=n_phases, n_contacts=sum(len(p.contacts) for p in spec.phases),
                     n_clearances=sum(len(p.clearances) for p in spec.phases), n_goals=sum(len(p.goals) for p in spec.phases),
                     n_custom_constraints=n_custom, nx=nlp.nx)
    return CompiledMotion(spec=spec, nlp=nlp, phases=ph_list, body_syms=bsym, inv_dyn_fns=inv_dyn_fns, telemetry=telemetry)


def _expand_ee_mir_force(ee_mir: dict[str, Any], f_r: np.ndarray) -> np.ndarray:
    out = np.zeros((3 * len(ee_mir['all_pts']),) + f_r.shape[1:])
    for k, pt in enumerate(ee_mir['all_pts']):
        j, sgn = ee_mir['pt_src'][pt]
        out[3 * k:3 * k + 3] = np.asarray(sgn).reshape((3,) + (1,) * (f_r.ndim - 1)) * f_r[3 * j:3 * j + 3]
    return out


def unpack_motion(compiled: CompiledMotion, x: np.ndarray) -> list[dict[str, Any]]:
    """Unpack flat IPOPT solution vector into per-phase, per-body, and per-contact physical arrays."""
    out = []
    for d in compiled.phases:
        p = d['p']
        bodies_out = {}
        for b in compiled.spec.bodies:
            if b.name not in d['bodies']:
                continue
            bv, sub = d['bodies'][b.name], compiled.body_syms[b.name]['sub']
            E = (lambda M, y: M @ y) if sub['is_mir'] else (lambda M, y: y)
            bd = dict(Q=E(sub['Eq'], x[bv['Q']]), V=E(sub['Ev'], b.sv * x[bv['Vs']]), A=E(sub['Ev'], b.sa * x[bv['As']]),
                      Am=E(sub['Ev'], b.sa * x[bv['Ams']]),
                      U=E(sub['Eu'], x[bv['Un']]) if 'Un' in bv else np.zeros((0, p.n + 1)), Um=E(sub['Eu'], x[bv['Um']]) if 'Um' in bv else np.zeros((0, p.n)))
            if 'W' in bv:
                bd['W'] = x[bv['W']].ravel()
            bodies_out[b.name] = bd
        contacts_out = {}
        for cn, cv in d['contacts'].items():
            F = cv['sl'] * x[cv['F']] if cv['nf'] else np.zeros((0, p.n + 1))
            Fm = cv['sl'] * x[cv['Fm']] if cv['nf'] else np.zeros((0, p.n))
            P = cv['sl'] * x[cv['P_imp']].ravel() if cv['P_imp'] is not None else None
            em = cv['ee_mir']
            contacts_out[cn] = (dict(F=_expand_ee_mir_force(em, F), Fm=_expand_ee_mir_force(em, Fm), F_red=F, Fm_red=Fm,
                                     P_imp=_expand_ee_mir_force(em, P) if P is not None else None)
                                if (em is not None and cv['nf']) else dict(F=F, Fm=Fm, P_imp=P))
        out.append(dict(name=p.name, mode=p.metadata.get('mode', p.name), T=float(x[d['T']][0]), w_grd=d['w_grd'],
                        bodies=bodies_out, contacts=contacts_out))
    return out


def pack_initial_guess(compiled: CompiledMotion, guess: list[dict[str, Any]], *, u_clip: float = 0.92) -> np.ndarray:
    """Pack per-phase initial guesses; midpoint states come from the collocation polynomial and torques from RNEA."""
    x0, spec = np.zeros(compiled.nlp.nx), compiled.spec
    for d, g in zip(compiled.phases, guess):
        x0[d['T']] = float(g['T'])
        for b in spec.bodies:
            if b.name not in d['bodies']:
                continue
            bv, sub = d['bodies'][b.name], compiled.body_syms[b.name]['sub']
            gb = g['bodies'][b.name] if 'bodies' in g else g
            A = gb['A']
            Am = gb['Am'] if gb.get('Am') is not None else 0.5 * (A[:, :-1] + A[:, 1:])
            qk, vk = sub['q_keep'], sub['v_keep']
            x0[bv['Q']], x0[bv['Vs']], x0[bv['As']], x0[bv['Ams']] = gb['Q'][qk], gb['V'][vk] / b.sv, A[vk] / b.sa, Am[vk] / b.sa
            if 'W' in bv and gb.get('W') is not None:
                x0[bv['W']] = np.asarray(gb['W'], float).reshape(1, -1)
        for cn, cv in d['contacts'].items():
            gc, em = g.get('contacts', {}).get(cn, {}), cv['ee_mir']
            n_all = 3 * len(em['all_pts']) if em is not None else -1
            red = lambda arr: arr[[3 * em['all_pts'].index(pt) + ax for pt in em['pts_r'] for ax in range(3)]] if arr.shape[0] == n_all else arr
            if cv['nf'] > 0 and gc.get('F') is not None and gc['F'].size > 0:
                F_s = red(gc['F']) / cv['sl']
                Fm = gc.get('Fm')
                x0[cv['F']] = F_s
                x0[cv['Fm']] = red(Fm) / cv['sl'] if (Fm is not None and Fm.size > 0) else 0.5 * (F_s[:, :-1] + F_s[:, 1:])
            if cv['P_imp'] is not None and gc.get('P_imp') is not None:
                x0[cv['P_imp']] = red(np.asarray(gc['P_imp'], float).ravel()).reshape(-1, 1) / cv['sl']
    for ip, (d, item) in enumerate(zip(compiled.phases, unpack_motion(compiled, x0))):
        n, h = d['p'].n, item['T'] * d['w_grd'][None]
        for b in spec.bodies:
            if b.name not in d['bodies']:
                continue
            r, bv, sb, ib = b.robot, d['bodies'][b.name], compiled.body_syms[b.name], item['bodies'][b.name]
            sub = sb['sub']
            is_free_g = getattr(r.tree, 'has_free_base', r.nq == r.nv + 1 and r.nv >= 6)
            qm, vm, _ = (np.array(y) for y in poly(ib['Q'][:, :-1], ib['V'][:, :-1], ib['A'][:, :-1], ib['Am'], ib['A'][:, 1:], h, 0.5, sb['integ'].map(n), floating_base=is_free_g))
            x0[bv['Qm']], x0[bv['Vms']] = qm[sub['q_keep']], vm[sub['v_keep']] / b.sv
            if r.nj > 0:
                inv_fn, f_names = compiled.inv_dyn_fns[ip][b.name]
                fc = lambda key: [item['contacts'][cn].get(f'{key}_red', item['contacts'][cn][key]) for cn in f_names]
                tmax = sub['taumax_r'][:, None]
                x0[bv['Un']] = np.clip(np.array(inv_fn.map(n + 1)(ib['Q'], ib['V'], ib['A'], *fc('F')))[sub['indep_iv']] / tmax, -u_clip, u_clip)
                x0[bv['Um']] = np.clip(np.array(inv_fn.map(n)(qm, vm, ib['Am'], *fc('Fm')))[sub['indep_iv']] / tmax, -u_clip, u_clip)
    _init_clr_slacks(compiled, x0)
    return x0


def _init_clr_slacks(compiled: CompiledMotion, x: np.ndarray) -> None:
    """Initialize elastic Hermite quarter-knot clearance slacks S_clr so every promoted constraint is strictly feasible at iter 0."""
    has_slacks = any(d.get('clr_slacks') for d in compiled.phases)
    if not has_slacks:
        return

    bodies_map = {b.name: b for b in compiled.spec.bodies}
    for d in compiled.phases:
        slacks = d.get('clr_slacks')
        if not slacks:
            continue
        T = float(np.asarray(x[d['T']]).ravel()[0])
        h_vec = T * d['w_grd']
        for cs in slacks.values():
            idx = cs['idx_clr']
            fq_pts = cs['fq_pts']
            ni, n_sel = len(fq_pts), len(idx)
            iv_rep = np.tile(idx, ni)
            f_rep = np.repeat(fq_pts, n_sel)
            h_rep = h_vec[iv_rep]
            q_cols = []
            for bn, is_free in zip(cs['bn'], cs['free_flags']):
                bv, sub, b = d['bodies'][bn], compiled.body_syms[bn]['sub'], bodies_map[bn]
                E = (lambda M, y: M @ y) if sub['is_mir'] else (lambda M, y: y)
                Q = E(sub['Eq'], x[bv['Q']])
                V = E(sub['Ev'], x[bv['Vs']] * b.sv)
                A = E(sub['Ev'], x[bv['As']] * b.sa)
                Am = E(sub['Ev'], x[bv['Ams']] * b.sa)
                Q_e, _, _ = eval_hermite_batch(
                    Q[:, iv_rep].T, V[:, iv_rep].T, A[:, iv_rep].T,
                    Am[:, iv_rep].T, A[:, iv_rep + 1].T, h_rep, f_rep, floating_base=is_free
                )
                q_cols.append(Q_e)
            vals = jit_batch(cs['cl'].fn)(*q_cols)[:, cs['comp_idx']].T
            x[cs['var']] = np.clip(np.maximum(0.0, cs['lb'] - vals) + 1e-3, 1e-4, cs['ub'] - 1e-4)


def ref_track_guess(spec: MotionSpec, Q_refs: dict[str, list[np.ndarray]], phase_Ts: list[float]) -> list[dict[str, Any]]:
    """Build a dynamically consistent initial guess from per-phase reference trajectories Q_refs[body][ip] (nq, n+1)."""
    bodies = {b.name: b for b in spec.bodies}
    out = []
    for ip, (p, T) in enumerate(zip(spec.phases, phase_Ts)):
        w_grd = np.asarray(p.grid_weights, float) if p.grid_weights is not None else np.full(p.n, 1.0 / p.n)
        w_grd = w_grd / w_grd.sum()
        t_grid = float(T) * np.cumsum(np.r_[0.0, w_grd])
        b_out, c_out = {}, {}
        for b in spec.bodies:
            if b.name in p.inactive_bodies:
                continue
            Q = np.asarray(Q_refs[b.name][ip], float)
            V, A = fd_vel_acc(b.robot.tree, Q, t_grid)
            b_out[b.name] = dict(Q=Q, V=V, A=A, Am=0.5 * (A[:, :-1] + A[:, 1:]))
        for b in spec.bodies:
            if b.name in p.inactive_bodies:
                continue
            b_cs = [c for c in p.contacts if c.body == b.name and c.kind in ('ee', 'surface', 'bar_grip')]
            n_pts_tot = sum(len(c.frame_ids) if c.kind != 'ee' else sum(len(_ee_pts(b.robot, c, e)) for e in c.ee_indices) for c in b_cs)
            fz_pt = (b.robot.mass * G / n_pts_tot) if n_pts_tot > 0 else 0.0
            for c in b_cs:
                n_pts = len(c.frame_ids) if c.kind != 'ee' else sum(len(_ee_pts(b.robot, c, e)) for e in c.ee_indices)
                if n_pts == 0:
                    continue
                F = np.zeros((3 * n_pts, p.n + 1))
                F[2::3, :] = fz_pt
                c_out[c.name] = dict(F=F, Fm=0.5 * (F[:, :-1] + F[:, 1:]))
        out.append(dict(T=float(T), bodies=b_out, contacts=c_out))
    return out


def preflight_check(compiled: CompiledMotion, guess: list[dict[str, Any]], *, verbose: bool = True) -> list[str]:
    """Fast (<1 s) pre-solve sanity check: flags oversized interior grids and infeasible StateFix knots before IPOPT."""
    spec, warns = compiled.spec, []
    total_n = sum(p.n for p in spec.phases)
    max_ni = max((len(spec.cost.int_nodes if p.int_nodes is None else p.int_nodes) for p in spec.phases), default=0)
    est_ng = sum(int(np.sum(np.isfinite(lb) | np.isfinite(ub))) for _, _, lb, ub, is_c, *_ in compiled.nlp.blocks if not is_c)
    if est_ng > 80_000 or (total_n > 80 and max_ni >= 4):
        warns.append(f'large NLP (nx={compiled.nlp.nx}, est_ng={est_ng}, knots={total_n}, int_nodes={max_ni}): '
                     'consider per-phase PhaseSpec.int_nodes or solve_motion(..., two_stage=True)')
    bodies = {b.name: b for b in spec.bodies}
    for p in spec.phases:
        single_cls = [cl for cl in p.clearances if len(cl.bodies) == 1]
        for g in p.goals:
            if not (isinstance(g, StateFix) and g.q is not None):
                continue
            r = bodies[g.body].robot
            q = np.asarray(g.q, float)
            if r.nj > 0:
                qj = q[r.iq]
                lo_viol = np.maximum(r.qlo - qj, 0.0)
                hi_viol = np.maximum(qj - r.qhi, 0.0)
                v_max = float(max(np.max(lo_viol), np.max(hi_viol)))
                if v_max > 1e-4:
                    warns.append(f'{p.name} StateFix({g.body}, at={g.at}): joint limit violation {v_max:.4f} rad')
            for cl in single_cls:
                if cl.bodies[0] != g.body:
                    continue
                val = float(np.min(np.asarray(cl.fn(q), float)))
                if val < cl.lb - 1e-3:
                    warns.append(f'{p.name} StateFix({g.body}, at={g.at}): clearance {val * 1e3:.1f} mm < lb {cl.lb * 1e3:.1f} mm')
    if verbose:
        for w in warns:
            print(f'[preflight:{spec.name}] WARNING: {w}', flush=True)
    return warns


def _audit_intervals_fast(compiled: CompiledMotion, sol: list[dict[str, Any]], *,
                          tau_pad: float = 0.012, env_pad: float = 0.012, vel_pad: float = 0.008,
                          res_tol_mg: float = 0.04) -> tuple[dict[tuple[int, str], np.ndarray], dict[tuple[int, int], tuple[np.ndarray, np.ndarray | None]], float, float]:
    """Sub-millisecond 7-pt/interval batched audit finding intervals violating interior envelope, residual, or clearance."""
    spec, cost = compiled.spec, compiled.spec.cost
    f_eval = np.array([1.0 / 8.0, 2.0 / 8.0, 3.0 / 8.0, 4.0 / 8.0, 5.0 / 8.0, 6.0 / 8.0, 7.0 / 8.0])
    nf_e = len(f_eval)
    violated: dict[tuple[int, str], np.ndarray] = {}
    clr_viol: dict[tuple[int, int], tuple[np.ndarray, np.ndarray | None]] = {}
    max_viol = 0.0
    max_clr_viol = 0.0
    bodies_map = {b.name: b for b in spec.bodies}

    for ip, (d, ph_sol) in enumerate(zip(compiled.phases, sol)):
        p = d['p']
        ph_int = cost.int_nodes if p.int_nodes is None else p.int_nodes
        if not ph_int:
            continue
        n = p.n
        T = float(ph_sol['T'])
        h_vec = T * d['w_grd']
        iv_idx = np.repeat(np.arange(n, dtype=int), nf_e)
        f_rep = np.tile(f_eval, n)
        h_rep = h_vec[iv_idx]
        q_cache: dict[str, np.ndarray] = {}

        for b in spec.bodies:
            if b.name not in ph_sol['bodies']:
                continue
            r, sb = b.robot, compiled.body_syms[b.name]
            sub = sb['sub']
            ib = ph_sol['bodies'][b.name]
            is_free = getattr(r.tree, 'has_free_base', r.nq == r.nv + 1 and r.nv >= 6)
            Q_e, V_e, A_e = eval_hermite_batch(
                ib['Q'][:, iv_idx].T, ib['V'][:, iv_idx].T, ib['A'][:, iv_idx].T,
                ib['Am'][:, iv_idx].T, ib['A'][:, iv_idx + 1].T, h_rep, f_rep, floating_base=is_free
            )
            q_cache[b.name] = Q_e

            inv_fn, f_names = compiled.inv_dyn_fns[ip][b.name]
            f_arrs = []
            for cn in f_names:
                c_sol = ph_sol['contacts'][cn]
                F0 = c_sol.get('F_red', c_sol['F'])
                Fm = c_sol.get('Fm_red', c_sol['Fm'])
                sl = d['contacts'][cn]['sl']
                f0 = F0[:, iv_idx].T / sl
                fm = Fm[:, iv_idx].T / sl
                f1 = F0[:, iv_idx + 1].T / sl
                ff = f_rep[:, None]
                fq = (1.0 - ff) * (1.0 - 2.0 * ff) * f0 + 4.0 * ff * (1.0 - ff) * fm + ff * (2.0 * ff - 1.0) * f1
                f_arrs.append(fq * sl)

            rq = jit_batch(inv_fn)(Q_e, V_e, A_e, *f_arrs)  # (n*nf_e, nv)
            br_idx = list(range(*sub['base_rows'].indices(r.nv))) if isinstance(sub['base_rows'], slice) else list(sub['base_rows'])
            bad = np.zeros(n, dtype=bool)
            if br_idx:
                r_dim = np.array([1.0 if i < 3 else 1.0 / sb['L_c'] for i in br_idx])
                res_k = np.max(np.abs(rq[:, br_idx] / sb['F_c'] * r_dim), axis=1).reshape(n, nf_e).max(axis=1)
                bad |= (res_k > res_tol_mg)
                rb = cost.res_box if b.res_box is None else b.res_box
                if rb is not None:
                    max_viol = max(max_viol, float(np.max(res_k) - rb))
            if r.nj > 0:
                iv = sub['indep_iv']
                u_abs = np.max(np.abs(rq[:, iv] / sub['taumax_r']), axis=1).reshape(n, nf_e).max(axis=1)
                w_abs = np.max(np.abs(V_e[:, iv] / sub['wmax_r']), axis=1).reshape(n, nf_e).max(axis=1)
                bad |= (u_abs > cost.tau_margin + tau_pad) | (w_abs > cost.vel_margin + vel_pad)
                max_viol = max(max_viol, float(np.max(u_abs) - cost.tau_margin), float(np.max(w_abs) - cost.vel_margin))
                if cost.motor_knee is not None:
                    env_v = np.max(np.abs((1.0 - cost.motor_knee) * (rq[:, iv] / sub['taumax_r']) + V_e[:, iv] / sub['wmax_r']), axis=1).reshape(n, nf_e).max(axis=1)
                    bad |= (env_v > cost.env_margin + env_pad)
                    max_viol = max(max_viol, float(np.max(env_v) - cost.env_margin))
            if np.any(bad):
                violated[(ip, b.name)] = np.where(bad)[0]

        for icl, cl in enumerate(p.clearances):
            if cl.at not in ('mid', 'both', 'interior', 'all'):
                continue
            bn = cl.bodies if cl.bodies else ((next(iter(bodies_map)),) if len(bodies_map) == 1 else ())
            if not bn or any(x not in q_cache for x in bn):
                continue
            ks = np.arange(n + 1)[cl.knot_slice] if cl.knot_slice is not None else np.arange(n + 1)
            idx_iv = ks[ks < n] if cl.knot_slice is not None else np.arange(n)
            if len(idx_iv) == 0:
                continue
            rows = (idx_iv[:, None] * nf_e + np.arange(nf_e)[None, :]).ravel()
            vals = jit_batch(cl.fn)(*[q_cache[x][rows] for x in bn])
            v3 = vals.reshape(len(idx_iv), nf_e, -1)
            min_per_iv = v3.min(axis=(1, 2))
            tol_clr = 2e-4 if cl.at in ('interior', 'all') else 5e-3
            bad_mask = min_per_iv < (cl.lb - tol_clr)
            if np.any(bad_mask):
                bad_iv = idx_iv[bad_mask]
                comp_idx = None if cl.at in ('interior', 'all') else np.where(v3[bad_mask].min(axis=(0, 1)) < (cl.lb - tol_clr))[0]
                clr_viol[(ip, icl)] = (bad_iv, comp_idx)
                cv_m = float(cl.lb - np.min(min_per_iv))
                max_viol = max(max_viol, cv_m)
                max_clr_viol = max(max_clr_viol, cv_m)
    return violated, clr_viol, max_viol, max_clr_viol


def _map_primal_dual(c1: CompiledMotion, x1: np.ndarray, lam_x1: np.ndarray, lam_g1: np.ndarray,
                     c2: CompiledMotion, sol1: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transfer primal variables (x) and dual multipliers (lam_x, lam_g) from Stage 1 to Stage 2."""
    x2 = np.zeros(c2.nlp.nx)
    lx2 = np.zeros(c2.nlp.nx)
    for d1, d2 in zip(c1.phases, c2.phases):
        x2[d2['T']] = x1[d1['T']]
        lx2[d2['T']] = lam_x1[d1['T']]
        for bn, bv1 in d1['bodies'].items():
            bv2 = d2['bodies'][bn]
            for k in ('Q', 'Qm', 'Vs', 'Vms', 'As', 'Ams', 'Un', 'Um', 'W'):
                if k in bv1 and k in bv2:
                    x2[bv2[k]] = x1[bv1[k]]
                    lx2[bv2[k]] = lam_x1[bv1[k]]
        for cn, cv1 in d1['contacts'].items():
            cv2 = d2['contacts'][cn]
            for k in ('F', 'Fm', 'P_imp'):
                if cv1.get(k) is not None and cv2.get(k) is not None and cv1[k].size > 0:
                    x2[cv2[k]] = x1[cv1[k]]
                    lx2[cv2[k]] = lam_x1[cv1[k]]
    # Initialize any newly added R_int slacks to exact interior RNEA residuals
    spec, cost = c2.spec, c2.spec.cost
    for ip, (d2, ph_sol) in enumerate(zip(c2.phases, sol1)):
        p = d2['p']
        ph_int = cost.int_nodes if p.int_nodes is None else p.int_nodes
        if not ph_int:
            continue
        T = float(ph_sol['T'])
        h_vec = T * d2['w_grd']
        for b in spec.bodies:
            if b.name not in d2['bodies']:
                continue
            bv2 = d2['bodies'][b.name]
            if 'R_int' not in bv2:
                continue
            idx_env = bv2['R_int_iv']
            ni, n_env = len(ph_int), len(idx_env)
            iv_rep = np.tile(idx_env, ni)
            f_rep = np.repeat(np.asarray(ph_int, float), n_env)
            h_rep = h_vec[iv_rep]
            r, sb = b.robot, c2.body_syms[b.name]
            sub = sb['sub']
            ib = ph_sol['bodies'][b.name]
            is_free = getattr(r.tree, 'has_free_base', r.nq == r.nv + 1 and r.nv >= 6)
            Q_e, V_e, A_e = eval_hermite_batch(
                ib['Q'][:, iv_rep].T, ib['V'][:, iv_rep].T, ib['A'][:, iv_rep].T,
                ib['Am'][:, iv_rep].T, ib['A'][:, iv_rep + 1].T, h_rep, f_rep, floating_base=is_free
            )
            inv_fn, f_names = c2.inv_dyn_fns[ip][b.name]
            f_arrs = []
            for cn in f_names:
                c_sol = ph_sol['contacts'][cn]
                F0 = c_sol.get('F_red', c_sol['F'])
                Fm = c_sol.get('Fm_red', c_sol['Fm'])
                sl = d2['contacts'][cn]['sl']
                f0, fm, f1 = F0[:, iv_rep].T / sl, Fm[:, iv_rep].T / sl, F0[:, iv_rep + 1].T / sl
                ff = f_rep[:, None]
                fq = (1.0 - ff) * (1.0 - 2.0 * ff) * f0 + 4.0 * ff * (1.0 - ff) * fm + ff * (2.0 * ff - 1.0) * f1
                f_arrs.append(fq * sl)
            rq = jit_batch(inv_fn)(Q_e, V_e, A_e, *f_arrs)
            br_idx = list(range(*sub['base_rows'].indices(r.nv))) if isinstance(sub['base_rows'], slice) else list(sub['base_rows'])
            r_dim = np.array([1.0 if i < 3 else 1.0 / sb['L_c'] for i in br_idx])
            r_val = (rq[:, br_idx] / sb['F_c'] * r_dim).T
            rb = cost.res_box if b.res_box is None else b.res_box
            if rb is not None:
                r_val = np.clip(r_val, -rb + 1e-4, rb - 1e-4)
            x2[bv2['R_int']] = r_val
    _init_clr_slacks(c2, x2)
    # Transfer lam_g by exact ordered matching of (block_key, n_rows) when c2.nlp is already built
    if not hasattr(c2.nlp, 'lbg'):
        return x2, lx2, np.zeros(0)
    lg2 = np.zeros(len(c2.nlp.lbg))
    s1 = getattr(c1.nlp, 'block_g_slices', [])
    s2 = getattr(c2.nlp, 'block_g_slices', [])
    j = 0
    for k1, a1, b1 in s1:
        len1 = b1 - a1
        while j < len(s2):
            k2, a2, b2 = s2[j]
            j += 1
            if k2 == k1 and (b2 - a2) == len1:
                lg2[a2:b2] = lam_g1[a1:b1]
                break
    return x2, lx2, lg2


def solve_motion(compiled: CompiledMotion, guess: list[dict[str, Any]], *, max_iter: int = 2000, tol: float = 1e-6,
                 verbose: bool = True, ipopt: dict | None = None, clip_box: bool = False,
                 two_stage: bool = False, adaptive_int: bool = True,
                 stage1_max_iter: int | None = None, stage2_max_iter: int | None = None,
                 preflight: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Solve a CompiledMotion with IPOPT (optionally via primal-dual warm-started two-stage or adaptive interior refinement)."""
    warns = preflight_check(compiled, guess, verbose=verbose) if preflight else []
    spec = compiled.spec
    has_int = any((spec.cost.int_nodes if p.int_nodes is None else p.int_nodes) for p in spec.phases)
    has_exp_int_clr = any(cl.at in ('interior', 'all') for p in spec.phases for cl in p.clearances)
    use_adaptive = bool(adaptive_int and has_int and (not two_stage) and (not has_exp_int_clr)
                        and len(spec.bodies) == 1 and len(spec.phases) <= 4)
    warm_opts = {
        **(ipopt or {}),
        'ipopt.warm_start_init_point': 'yes',
        'ipopt.warm_start_bound_push': 1e-6,
        'ipopt.warm_start_mult_bound_push': 1e-6,
        'ipopt.warm_start_slack_bound_push': 1e-6,
        'ipopt.mu_init': 1e-6,
    }
    if use_adaptive:
        spec1 = replace(spec, cost=replace(spec.cost, int_nodes=()),
                        phases=tuple(replace(p, int_nodes=()) for p in spec.phases))
        c1 = compile_motion(spec1)
        default_s1 = 600 if c1.nlp.nx >= 12000 else 200
        s1_cap = stage1_max_iter if stage1_max_iter is not None else min(max_iter, default_s1)
        x1, m1 = run_ipopt_nlp(c1.nlp, pack_initial_guess(c1, guess), tag=f'unified:{spec.name}:s1',
                               max_iter=s1_cap, tol=max(tol, 1e-5), verbose=verbose,
                               ipopt=ipopt, clip_box=clip_box, return_duals=True)
        # Barrier-homotopy rescue: if tight default mu_init=0.1 traps Stage 1 in restoration local infeasibility,
        # retry once from the initial guess with larger interior barrier mu_init=1.0.
        s1_rescued = False
        s1_retry_iters = 0
        if (m1['status'] in ('Infeasible_Problem_Detected', 'Restoration_Failed')
                and (ipopt or {}).get('ipopt.mu_init') is None):
            s1_rescued = True
            s1_retry_iters += m1['iters']
            s1_retry_cap = min(max_iter, max(s1_cap, 1000))
            x1r, m1r = run_ipopt_nlp(c1.nlp, pack_initial_guess(c1, guess), tag=f'unified:{spec.name}:s1_mu1',
                                     max_iter=s1_retry_cap, tol=max(tol, 1e-5), verbose=verbose,
                                     ipopt={**(ipopt or {}), 'ipopt.mu_init': 1.0}, clip_box=clip_box, return_duals=True)
            m1r['wall_s'] += m1['wall_s']
            m1r['setup_s'] += m1['setup_s']
            m1r['iters'] += m1['iters']
            x1, m1 = x1r, m1r
        # Barrier-progress continuation: if Stage 1 hit its cap while actively polishing (mu < 1e-2, inf_pr < 5e-2),
        # finish Stage 1 to unlock the tight mu_init=1e-6 Stage-2 warm start; if stuck at initial barrier (mu >= 1e-2), switch immediately.
        if (stage1_max_iter is None and m1['status'] == 'Maximum_Iterations_Exceeded'
                and m1.get('mu_last', 1.0) < 1e-2 and m1.get('inf_pr_last', 1.0) < 5e-2
                and max_iter > (m1['iters'] - s1_retry_iters) + 20):
            s1_ext = min(200, max_iter - (m1['iters'] - s1_retry_iters))
            mu_c = max(min(float(m1['mu_last']), 1e-3), 1e-6)
            c1_extra = {
                **(ipopt or {}), 'ipopt.warm_start_init_point': 'yes',
                'ipopt.warm_start_bound_push': 1e-6, 'ipopt.warm_start_mult_bound_push': 1e-6,
                'ipopt.warm_start_slack_bound_push': 1e-6, 'ipopt.mu_init': mu_c,
            }
            x1, m1b = run_ipopt_nlp(c1.nlp, x1, tag=f'unified:{spec.name}:s1b',
                                    max_iter=s1_ext, tol=tol, verbose=verbose, ipopt=c1_extra,
                                    clip_box=False, lam_x0=m1['lam_x'], lam_g0=m1['lam_g'], return_duals=True)
            m1b['wall_s'] += m1['wall_s']
            m1b['setup_s'] += m1['setup_s']
            m1b['iters'] += m1['iters']
            m1 = m1b
        sol1 = unpack_motion(c1, x1)
        if m1['status'] == 'Infeasible_Problem_Detected':
            meta = {k: v for k, v in m1.items() if k not in ('lam_x', 'lam_g')}
            meta['stage1'] = dict(meta)
            meta['adaptive_active_intervals'] = 0
            sol = sol1
        else:
            viol, clr_viol, max_viol, max_clr_viol = _audit_intervals_fast(compiled, sol1)
            active_clr: dict[tuple[int, int], tuple[np.ndarray, np.ndarray | None]] = {}
            if m1['ok'] and clr_viol and max_clr_viol > 0.04:
                # Deep inter-knot clearance tunneling (> 4 cm): warm-start elastic quarter-chord Stage 1 from
                # converged sol1 (S_clr initialized -> inf_pr ~ 0 at iter 0) with fresh duals so IPOPT slides
                # smoothly out of tunneling homotopies without restoration traps.
                s1_clr = {k: (np.unique(ivs), None if comps is None else np.unique(comps)) for k, (ivs, comps) in clr_viol.items()}
                c1c = compile_motion(spec, int_intervals={}, clr_intervals=s1_clr)
                x1c_0, _, _ = _map_primal_dual(c1, x1, m1['lam_x'], m1['lam_g'], c1c, sol1)
                x1c, m1c = run_ipopt_nlp(c1c.nlp, x1c_0, tag=f'unified:{spec.name}:s1_clr',
                                         max_iter=min(stage1_max_iter or max_iter, 700), tol=max(tol, 1e-5),
                                         verbose=verbose, ipopt=ipopt, clip_box=False, return_duals=True)
                m1c['wall_s'] += m1['wall_s']
                m1c['setup_s'] += m1['setup_s']
                m1c['iters'] += m1['iters']
                if m1c['ok']:
                    s1_retry_iters += m1['iters']
                    c1, x1, m1, sol1 = c1c, x1c, m1c, unpack_motion(c1c, x1c)
                    active_clr.update(s1_clr)
                    viol, clr_viol, max_viol, max_clr_viol = _audit_intervals_fast(compiled, sol1)
            if not viol and not clr_viol and m1['ok']:
                meta = {k: v for k, v in m1.items() if k not in ('lam_x', 'lam_g')}
                meta['stage1'] = dict(meta)
                meta['adaptive_active_intervals'] = 0
                sol = sol1
            else:
                # Stage 2: enforce INT_NODES ONLY on violated dynamics & clearance intervals (+-1 neighbor) if Stage 1 converged;
                # if Stage 1 hit its iter cap unconverged, run full dynamics INT_NODES + selective clearance intervals.
                active_iv: dict[tuple[int, str], np.ndarray] = {}
                if m1['ok']:
                    for (ip_v, bn_v), ivs in viol.items():
                        n_ph = spec.phases[ip_v].n
                        active_iv[(ip_v, bn_v)] = np.unique(np.clip(np.concatenate([ivs - 1, ivs, ivs + 1]), 0, n_ph - 1))
                if not m1['ok']:
                    for ip_v, p_v in enumerate(spec.phases):
                        if spec.cost.int_nodes if p_v.int_nodes is None else p_v.int_nodes:
                            for b_v in spec.bodies:
                                if b_v.name not in p_v.inactive_bodies:
                                    active_iv[(ip_v, b_v.name)] = np.arange(p_v.n, dtype=int)
                            for icl_v, cl_v in enumerate(p_v.clearances):
                                if cl_v.at in ('interior', 'all'):
                                    ks_v = np.arange(p_v.n + 1)[cl_v.knot_slice] if cl_v.knot_slice is not None else np.arange(p_v.n + 1)
                                    iv_v = ks_v[ks_v < p_v.n] if cl_v.knot_slice is not None else np.arange(p_v.n)
                                    active_clr[(ip_v, icl_v)] = (iv_v, None)
                # Defer auto-promoted 'mid'/'both' clearance tunneling rows to Stage 3 when Stage-2 already
                # faces a large dynamics violation (> 0.35), so IPOPT resolves dynamics feasibility first.
                dyn_jump = any(len(v) > 0 for v in viol.values()) and max_viol > 0.35
                for (ip_v, icl_v), (ivs, comps) in clr_viol.items():
                    if dyn_jump and comps is not None:
                        continue
                    p_iv, p_c = active_clr.get((ip_v, icl_v), (np.zeros(0, int), np.zeros(0, int)))
                    m_iv = np.unique(np.concatenate([p_iv, ivs]))
                    m_c = None if (p_c is None or comps is None) else np.unique(np.concatenate([p_c, comps]))
                    active_clr[(ip_v, icl_v)] = (m_iv, m_c)
                c2 = compile_motion(spec, int_intervals=active_iv, clr_intervals=active_clr)
                # Only initialize Stage 2 from Stage 1 when Stage 1 genuinely converged without extreme
                # interior cheating (max_viol <= 0.65); an unconverged or wildly ringing Stage 1 iterate
                # poisons Stage 2 into a high-jerk ringing basin, so start clean from the initial guess.
                use_s1_init = bool(m1['ok'] and max_viol <= 0.65)
                use_warm = bool(use_s1_init and max_viol <= 0.35)
                if use_warm:
                    mu_s2, push_s2 = ((1e-6, 1e-6) if max_viol <= 0.02 else ((1e-4, 1e-4) if max_viol <= 0.15 else (1e-2, 1e-2)))
                    s2_extra = {
                        **(ipopt or {}),
                        'ipopt.warm_start_init_point': 'yes',
                        'ipopt.warm_start_bound_push': push_s2,
                        'ipopt.warm_start_mult_bound_push': push_s2,
                        'ipopt.warm_start_slack_bound_push': push_s2,
                        'ipopt.mu_init': mu_s2,
                    }
                else:
                    s2_extra = dict(ipopt or {})
                    if (not use_s1_init) and s1_rescued and s2_extra.get('ipopt.mu_init') is None:
                        s2_extra['ipopt.mu_init'] = 1.0
                s2_total = max(1, (stage2_max_iter or max_iter) - (m1['iters'] - s1_retry_iters))
                # Reserve budget for a wide-barrier cold retry if warm Stage 2 gets trapped in a Stage-1 basin
                s2_budget = max(300, int(0.55 * s2_total)) if (use_s1_init and s2_total >= 500) else s2_total
                s2_opts = default_ipopt_opts(max_iter=s2_budget, tol=tol, verbose=verbose, extra=s2_extra)
                s2_solver = c2.nlp.solver(s2_opts)
                if use_s1_init:
                    x2_0, lx2_0, lg2_0 = _map_primal_dual(c1, x1, m1['lam_x'], m1['lam_g'], c2, sol1)
                else:
                    x2_0, lx2_0, lg2_0 = pack_initial_guess(c2, guess), None, None
                x2, m2 = run_ipopt_nlp(c2.nlp, x2_0, tag=f'unified:{spec.name}:s2',
                                       max_iter=s2_budget, tol=tol, verbose=verbose,
                                       ipopt=s2_extra, clip_box=(not use_s1_init),
                                       lam_x0=(lx2_0 if use_warm else None), lam_g0=(lg2_0 if use_warm else None),
                                       return_duals=True, solver=s2_solver)
                # Universal local-minimum escape: if warm-started Stage 2 converged to an exploded ringing
                # objective (>4x Stage 1 and >160), try one clean cold start and keep the lower objective.
                if (use_s1_init and m2['ok'] and m2['objective'] > 160.0
                        and m2['objective'] > 4.0 * max(float(m1.get('objective', 0.0)), 10.0)):
                    s2e_budget = max(1, (stage2_max_iter or max_iter) - (m1['iters'] - s1_retry_iters) - m2['iters'])
                    if s2e_budget >= 250:
                        x2_cold = pack_initial_guess(c2, guess)
                        x2e, m2e = run_ipopt_nlp(c2.nlp, x2_cold, tag=f'unified:{spec.name}:s2_escape',
                                                 max_iter=s2e_budget, tol=tol, verbose=verbose,
                                                 ipopt=dict(ipopt or {}), clip_box=clip_box,
                                                 return_duals=True, solver=None)
                        m2['wall_s'] += m2e['wall_s']
                        m2['setup_s'] += m2e['setup_s']
                        m2['iters'] += m2e['iters']
                        if m2e['ok'] and m2e['objective'] < m2['objective']:
                            m2e['wall_s'], m2e['setup_s'], m2e['iters'] = m2['wall_s'], m2['setup_s'], m2['iters']
                            x2, m2 = x2e, m2e
                # If Stage 2 did not finish: when steadily converging (MaxIter with small inf_pr),
                # warm-continue with remaining budget; when trapped/infeasible, cold-retry with mu_init=1.0.
                if not m2['ok']:
                    s2r_budget = max(1, (stage2_max_iter or max_iter) - (m1['iters'] - s1_retry_iters) - m2['iters'])
                    if m2['status'] == 'Maximum_Iterations_Exceeded' and m2.get('inf_pr_last', INF) < 0.15 and s2r_budget >= 50:
                        mu_c2 = max(min(float(m2.get('mu_last', 1e-2)), 1e-2), 1e-6)
                        cont_opts = {
                            **(ipopt or {}),
                            'ipopt.warm_start_init_point': 'yes',
                            'ipopt.warm_start_bound_push': 1e-6,
                            'ipopt.warm_start_mult_bound_push': 1e-6,
                            'ipopt.warm_start_slack_bound_push': 1e-6,
                            'ipopt.mu_init': mu_c2,
                        }
                        x2r, m2r = run_ipopt_nlp(c2.nlp, x2, tag=f'unified:{spec.name}:s2_cont',
                                                 max_iter=s2r_budget, tol=tol, verbose=verbose,
                                                 ipopt=cont_opts, clip_box=False,
                                                 lam_x0=m2['lam_x'], lam_g0=m2['lam_g'],
                                                 return_duals=True, solver=None)
                        m2r['wall_s'] += m2['wall_s']
                        m2r['setup_s'] += m2['setup_s']
                        m2r['iters'] += m2['iters']
                        if m2r['ok'] or m2r.get('inf_pr_last', INF) < m2.get('inf_pr_last', INF):
                            x2, m2 = x2r, m2r
                    elif s2r_budget >= 200:
                        x2_cold = pack_initial_guess(c2, guess)
                        cold_opts = {**(ipopt or {}), 'ipopt.mu_init': 1.0}
                        x2r, m2r = run_ipopt_nlp(c2.nlp, x2_cold, tag=f'unified:{spec.name}:s2_cold',
                                                 max_iter=s2r_budget, tol=tol, verbose=verbose,
                                                 ipopt=cold_opts, clip_box=clip_box,
                                                 return_duals=True, solver=None)
                        m2r['wall_s'] += m2['wall_s']
                        m2r['setup_s'] += m2['setup_s']
                        m2r['iters'] += m2['iters']
                        if m2r['ok'] or m2r.get('inf_pr_last', INF) < m2.get('inf_pr_last', INF):
                            x2, m2 = x2r, m2r
                sol2 = unpack_motion(c2, x2)

                def _clr_covered(prev, new):
                    if prev is None:
                        return False
                    p_iv, p_c = prev
                    n_iv, n_c = new
                    if not set(n_iv.tolist()).issubset(set(p_iv.tolist())):
                        return False
                    return p_c is None or (n_c is not None and set(n_c.tolist()).issubset(set(p_c.tolist())))

                # Active-set verification passes (up to 2): promote any remaining interior dynamics/clearance
                # violations with reserved cold-start budget so trapped homotopies recover from iter 0.
                c_cur, x_cur, m_cur, sol_cur = c2, x2, m2, sol2
                extra_wall, extra_setup, extra_iters = 0.0, 0.0, 0
                for _vpass in range(2):
                    if not m_cur['ok']:
                        break
                    viol_v, clr_viol_v, max_viol_v, max_clr_viol_v = _audit_intervals_fast(compiled, sol_cur)
                    new_dyn = any(
                        not set(ivs.tolist()).issubset(set(active_iv.get(k, np.zeros(0, int)).tolist()))
                        for k, ivs in viol_v.items()
                    )
                    new_clr = any(not _clr_covered(active_clr.get(k), entry) for k, entry in clr_viol_v.items())
                    if not (new_dyn or new_clr):
                        break
                    for k, ivs in viol_v.items():
                        prev_iv = active_iv.get(k, np.zeros(0, int))
                        active_iv[k] = np.unique(np.concatenate([prev_iv, ivs]))
                    for k, (n_iv, n_c) in clr_viol_v.items():
                        p_iv, p_c = active_clr.get(k, (np.zeros(0, int), np.zeros(0, int)))
                        m_iv = np.unique(np.concatenate([p_iv, n_iv]))
                        m_c = None if (p_c is None or n_c is None) else np.unique(np.concatenate([p_c, n_c]))
                        active_clr[k] = (m_iv, m_c)
                    c3 = compile_motion(spec, int_intervals=active_iv, clr_intervals=active_clr)
                    s3_total = max(1, (stage2_max_iter or max_iter) - (m1['iters'] - s1_retry_iters) - m2['iters'] - extra_iters)
                    if s3_total < 20:
                        break
                    # Warm-start Stage-2 duals only for small polish violations (<= 0.02). Because auto-promoted
                    # quarter-chord clearances carry feasible elastic slacks S_clr (inf_pr ~ 0 at iter 0), give
                    # Stage 3 full primal-continuation budget with fresh duals instead of truncating early.
                    use_warm3 = bool(max_viol_v <= 0.02)
                    if s3_total >= 500:
                        s3_budget = max(350, int(0.65 * s3_total))
                    else:
                        s3_budget = s3_total
                    if use_warm3:
                        mu_s3, push_s3 = ((1e-6, 1e-6) if max_viol_v <= 0.005 else (1e-4, 1e-4))
                        s3_extra = {
                            **(ipopt or {}),
                            'ipopt.warm_start_init_point': 'yes',
                            'ipopt.warm_start_bound_push': push_s3,
                            'ipopt.warm_start_mult_bound_push': push_s3,
                            'ipopt.warm_start_slack_bound_push': push_s3,
                            'ipopt.mu_init': mu_s3,
                        }
                    else:
                        s3_extra = dict(ipopt or {})
                    s3_opts = default_ipopt_opts(max_iter=s3_budget, tol=tol, verbose=verbose, extra=s3_extra)
                    s3_solver = c3.nlp.solver(s3_opts)
                    x3_0, lx3_0, lg3_0 = _map_primal_dual(c_cur, x_cur, m_cur['lam_x'], m_cur['lam_g'], c3, sol_cur)
                    s3_tag = f'unified:{spec.name}:s{3 + _vpass}'
                    x3, m3 = run_ipopt_nlp(c3.nlp, x3_0, tag=s3_tag,
                                           max_iter=s3_budget, tol=tol, verbose=verbose,
                                           ipopt=s3_extra, clip_box=False,
                                           lam_x0=(lx3_0 if use_warm3 else None),
                                           lam_g0=(lg3_0 if use_warm3 else None),
                                           return_duals=True, solver=s3_solver)
                    if not m3['ok']:
                        s3r_budget = max(1, s3_total - m3['iters'])
                        has_act_iv = any(len(v) > 0 for v in active_iv.values())
                        if (m3['status'] == 'Maximum_Iterations_Exceeded'
                                and m3.get('inf_pr_last', INF) < 0.05 and m3.get('mu_last', 1.0) < 1e-2
                                and s3r_budget >= 50):
                            mu_c3 = max(min(float(m3.get('mu_last', 1e-2)), 1e-2), 1e-6)
                            cont3_opts = {
                                **(ipopt or {}),
                                'ipopt.warm_start_init_point': 'yes',
                                'ipopt.warm_start_bound_push': 1e-6,
                                'ipopt.warm_start_mult_bound_push': 1e-6,
                                'ipopt.warm_start_slack_bound_push': 1e-6,
                                'ipopt.mu_init': mu_c3,
                            }
                            x3r, m3r = run_ipopt_nlp(c3.nlp, x3, tag=f'{s3_tag}_cont',
                                                     max_iter=s3r_budget, tol=tol, verbose=verbose,
                                                     ipopt=cont3_opts, clip_box=False,
                                                     lam_x0=m3['lam_x'], lam_g0=m3['lam_g'],
                                                     return_duals=True, solver=None)
                            m3r['wall_s'] += m3['wall_s']
                            m3r['setup_s'] += m3['setup_s']
                            m3r['iters'] += m3['iters']
                            if m3r['ok'] or m3r.get('inf_pr_last', INF) < m3.get('inf_pr_last', INF):
                                x3, m3 = x3r, m3r
                        elif new_clr and has_act_iv and (s3r_budget >= 200 or max_viol_v > 0.04):
                            # Two-stage cold active-set restart: first solve with active clearances ONLY
                            # (omitting interior RNEA rows so IPOPT escapes deep inter-knot tunneling fast),
                            # then warm-start full c3 (interior dynamics + active clearances) from that basin.
                            s3_s1_cap = max(stage1_max_iter or max_iter, 800)
                            c3_s1 = compile_motion(spec, int_intervals={}, clr_intervals=active_clr)
                            if max_clr_viol_v > 0.04:
                                x3_s1_0 = pack_initial_guess(c3_s1, guess)
                                cold_opts = dict(ipopt or {})
                            else:
                                x3_s1_0, _, _ = _map_primal_dual(c_cur, x_cur, m_cur['lam_x'], m_cur['lam_g'], c3_s1, sol_cur)
                                cold_opts = {**(ipopt or {}), 'ipopt.mu_init': 1.0}
                            x3_s1, m3_s1 = run_ipopt_nlp(c3_s1.nlp, x3_s1_0,
                                                         tag=f'{s3_tag}_cold_s1', max_iter=s3_s1_cap,
                                                         tol=max(tol, 1e-5), verbose=verbose,
                                                         ipopt=cold_opts, clip_box=True, return_duals=True)
                            if m3_s1['ok']:
                                sol3_s1 = unpack_motion(c3_s1, x3_s1)
                                viol_31, _, max_viol_31, _ = _audit_intervals_fast(compiled, sol3_s1)
                                c3_tgt = c3
                                if any(not set(ivs.tolist()).issubset(set(active_iv.get(k, np.zeros(0, int)).tolist()))
                                       for k, ivs in viol_31.items()):
                                    for k, ivs in viol_31.items():
                                        n_ph = spec.phases[k[0]].n
                                        prev_iv = active_iv.get(k, np.zeros(0, int))
                                        active_iv[k] = np.unique(np.concatenate([prev_iv, np.clip(np.concatenate([ivs - 1, ivs, ivs + 1]), 0, n_ph - 1)]))
                                    c3_tgt = compile_motion(spec, int_intervals=active_iv, clr_intervals=active_clr)
                                use_w31 = bool(max_viol_31 <= 0.35)
                                if use_w31:
                                    mu_31, push_31 = ((1e-6, 1e-6) if max_viol_31 <= 0.02 else ((1e-4, 1e-4) if max_viol_31 <= 0.15 else (1e-2, 1e-2)))
                                    w31_extra = {
                                        **(ipopt or {}),
                                        'ipopt.warm_start_init_point': 'yes',
                                        'ipopt.warm_start_bound_push': push_31,
                                        'ipopt.warm_start_mult_bound_push': push_31,
                                        'ipopt.warm_start_slack_bound_push': push_31,
                                        'ipopt.mu_init': mu_31,
                                    }
                                else:
                                    w31_extra = dict(ipopt or {})
                                s3_s2_cap = max(500, (stage2_max_iter or max_iter) - m3_s1['iters'])
                                w31_solver = c3_tgt.nlp.solver(default_ipopt_opts(max_iter=s3_s2_cap, tol=tol, verbose=verbose, extra=w31_extra))
                                x3_w0, lx3_w0, lg3_w0 = _map_primal_dual(c3_s1, x3_s1, m3_s1['lam_x'], m3_s1['lam_g'], c3_tgt, sol3_s1)
                                x3r, m3r = run_ipopt_nlp(c3_tgt.nlp, x3_w0, tag=f'{s3_tag}_cold_s2',
                                                         max_iter=s3_s2_cap, tol=tol, verbose=verbose,
                                                         ipopt=w31_extra, clip_box=False,
                                                         lam_x0=(lx3_w0 if use_w31 else None),
                                                         lam_g0=(lg3_w0 if use_w31 else None),
                                                         return_duals=True, solver=w31_solver)
                                m3r['wall_s'] += m3['wall_s'] + m3_s1['wall_s']
                                m3r['setup_s'] += m3['setup_s'] + m3_s1['setup_s']
                                m3r['iters'] += m3['iters'] + m3_s1['iters']
                                if m3r['ok'] or m3r.get('inf_pr_last', INF) < m3.get('inf_pr_last', INF):
                                    c3, x3, m3 = c3_tgt, x3r, m3r
                            else:
                                m3['wall_s'] += m3_s1['wall_s']
                                m3['setup_s'] += m3_s1['setup_s']
                                m3['iters'] += m3_s1['iters']
                        elif s3r_budget >= 200:
                            x3_cold = pack_initial_guess(c3, guess)
                            cold_opts = {**(ipopt or {}), 'ipopt.mu_init': 1.0}
                            x3r, m3r = run_ipopt_nlp(c3.nlp, x3_cold, tag=f'{s3_tag}_cold',
                                                     max_iter=s3r_budget, tol=tol, verbose=verbose,
                                                     ipopt=cold_opts, clip_box=clip_box,
                                                     return_duals=True, solver=None)
                            m3r['wall_s'] += m3['wall_s']
                            m3r['setup_s'] += m3['setup_s']
                            m3r['iters'] += m3['iters']
                            if m3r['ok'] or m3r.get('inf_pr_last', INF) < m3.get('inf_pr_last', INF):
                                x3, m3 = x3r, m3r
                    extra_wall += m3['wall_s']
                    extra_setup += m3['setup_s']
                    extra_iters += m3['iters']
                    if m3['ok']:
                        c_cur, x_cur, m_cur = c3, x3, m3
                        sol_cur = unpack_motion(c3, x3)
                    else:
                        break
                sol = sol_cur
                meta = {k: v for k, v in m_cur.items() if k not in ('lam_x', 'lam_g')}
                meta['wall_s'] = m1['wall_s'] + m2['wall_s'] + extra_wall
                meta['setup_s'] = m1['setup_s'] + m2['setup_s'] + extra_setup
                meta['iters'] = m1['iters'] + m2['iters'] + extra_iters
                meta['stage1'] = {k: v for k, v in m1.items() if k not in ('lam_x', 'lam_g')}
                meta['adaptive_active_intervals'] = int(sum(len(v) for v in active_iv.values()))
                meta['adaptive_active_clr_intervals'] = int(sum(len(v[0] if isinstance(v, tuple) else v) for v in active_clr.values()))
    elif two_stage and has_int:
        spec1 = replace(spec, cost=replace(spec.cost, int_nodes=()),
                        phases=tuple(replace(p, int_nodes=()) for p in spec.phases))
        c1 = compile_motion(spec1)
        x1, m1 = run_ipopt_nlp(c1.nlp, pack_initial_guess(c1, guess), tag=f'unified:{spec.name}:s1',
                               max_iter=stage1_max_iter or max_iter, tol=max(tol, 1e-5), verbose=verbose,
                               ipopt=ipopt, clip_box=clip_box, return_duals=True)
        sol1 = unpack_motion(c1, x1)
        _, _, max_viol_2s, _ = _audit_intervals_fast(compiled, sol1)
        if m1['ok'] and max_viol_2s <= 0.05:
            s2_opts = default_ipopt_opts(max_iter=stage2_max_iter or max_iter, tol=tol, verbose=verbose, extra=warm_opts)
            s2_solver = compiled.nlp.solver(s2_opts)
            x2_0, lx2_0, lg2_0 = _map_primal_dual(c1, x1, m1['lam_x'], m1['lam_g'], compiled, sol1)
            x_sol, meta = run_ipopt_nlp(compiled.nlp, x2_0, tag=f'unified:{spec.name}:s2',
                                        max_iter=stage2_max_iter or max_iter, tol=tol, verbose=verbose,
                                        ipopt=warm_opts, clip_box=False, lam_x0=lx2_0, lam_g0=lg2_0, solver=s2_solver)
        else:
            x_sol, meta = run_ipopt_nlp(compiled.nlp, pack_initial_guess(compiled, sol1), tag=f'unified:{spec.name}:s2',
                                        max_iter=stage2_max_iter or max_iter, tol=tol, verbose=verbose,
                                        ipopt=ipopt, clip_box=clip_box)
        meta['wall_s'] = m1['wall_s'] + meta['wall_s']
        meta['setup_s'] = m1['setup_s'] + meta['setup_s']
        meta['iters'] = m1['iters'] + meta['iters']
        meta['stage1'] = {k: v for k, v in m1.items() if k not in ('lam_x', 'lam_g')}
        sol = unpack_motion(compiled, x_sol)
    else:
        x_sol, meta = run_ipopt_nlp(compiled.nlp, pack_initial_guess(compiled, guess), tag=f'unified:{spec.name}',
                                    max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt, clip_box=clip_box)
        sol = unpack_motion(compiled, x_sol)
    meta['phase_durations'] = {p['name']: p['T'] for p in sol}
    meta['telemetry'] = compiled.telemetry
    meta['preflight_warnings'] = warns
    return sol, meta
