"""Generic MuJoCo mj_geomDistance witness-point trajectory geometry refiner (Stage 1.5).

Kinematic MuJoCo collision-geom witness-point refiner (operates on MuJoCo collision primitives/geoms
via `mj_geomDistance`, not visual STL triangle meshes). Uses exact signed-distance witness points and
analytical `mj_jac` derivatives inside a sparse temporally coupled Gauss-Newton / active-set solver on
the native MuJoCo configuration manifold (`mj_integratePos` / `mj_differentiatePos`), with zero robot-,
body-, or task-specific assumptions. Note the dynamics trade-off: purely kinematic configuration edits
can perturb 250 Hz inverse-dynamics (RNEA) base-wrench residuals unless bounded by `w_track`/`w_smooth`
or followed by a Stage-1 re-solve.
Inspired by whole-trajectory MuJoCo SQP collision refinement in `roto` (https://github.com/qiayuanl/roto).
"""
from __future__ import annotations

import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .audit import tree_collision_pairs


def geom_distance_jacobian(mj_m, mj_d, g1: int, g2: int, *, distmax: float = 0.25) -> tuple[float, np.ndarray | None]:
    """Compute exact signed distance `d` and manifold Jacobian `dd/dq` in `R^{nv}` for geom pair `(g1, g2)`.

    Caller must have already executed `mujoco.mj_kinematics(mj_m, mj_d)` and `mujoco.mj_comPos(mj_m, mj_d)`.
    Returns `(d, None)` when `d >= distmax`.
    """
    import mujoco

    fromto = np.zeros(6, dtype=float)
    d = float(mujoco.mj_geomDistance(mj_m, mj_d, int(g1), int(g2), float(distmax), fromto))
    if d >= distmax - 1e-12:
        return d, None
    p1, p2 = fromto[:3], fromto[3:]
    diff = p1 - p2
    norm = float(np.linalg.norm(diff))
    if norm > 1e-12:
        n = (diff / norm) * (1.0 if d >= 0.0 else -1.0)
    else:
        # Degenerate touching/coincident witness points: for mjGEOM_PLANE use the exact plane outward
        # normal oriented from plane toward the other geom; otherwise fall back to geom-center separation.
        plane_t = int(mujoco.mjtGeom.mjGEOM_PLANE)
        t1, t2 = int(mj_m.geom_type[int(g1)]), int(mj_m.geom_type[int(g2)])
        if t1 == plane_t or t2 == plane_t:
            plane_id, sgn_g = (int(g2), 1.0) if t2 == plane_t else (int(g1), -1.0)
            n = sgn_g * mj_d.geom_xmat[plane_id].reshape(3, 3)[:, 2]
        else:
            c_diff = mj_d.geom_xpos[int(g1)] - mj_d.geom_xpos[int(g2)]
            cn = float(np.linalg.norm(c_diff))
            if cn < 1e-12:
                return d, np.zeros(mj_m.nv, dtype=float)
            n = c_diff / cn

    Jp1 = np.zeros((3, mj_m.nv), dtype=float)
    Jp2 = np.zeros((3, mj_m.nv), dtype=float)
    b1, b2 = int(mj_m.geom_bodyid[int(g1)]), int(mj_m.geom_bodyid[int(g2)])
    if b1 > 0:
        mujoco.mj_jac(mj_m, mj_d, Jp1, None, p1, b1)
    if b2 > 0:
        mujoco.mj_jac(mj_m, mj_d, Jp2, None, p2, b2)
    return d, n @ (Jp1 - Jp2)


def default_check_pairs(mj_m, *, min_hops: int = 3, exclude_geom_ids: set[int] | None = None,
                        include_env: bool = True, include_cross_body: bool = True,
                        include_self: bool = True) -> list[tuple[int, int]]:
    """Build generic collision-check geom pairs for any MuJoCo model (env + cross-body + tree self-collision)."""
    excl = set(exclude_geom_ids or ())
    env_geoms, dyn_geoms = [], []
    for gi in range(mj_m.ngeom):
        if gi in excl:
            continue
        if int(mj_m.geom_contype[gi]) == 0 and int(mj_m.geom_conaffinity[gi]) == 0:
            continue
        bid = int(mj_m.geom_bodyid[gi])
        if int(mj_m.body_weldid[bid]) == 0:
            env_geoms.append(gi)
        else:
            dyn_geoms.append(gi)

    pairs: set[tuple[int, int]] = set()
    if include_env:
        for gd in dyn_geoms:
            for ge in env_geoms:
                pairs.add((min(gd, ge), max(gd, ge)))
    if include_cross_body:
        root_ids = np.asarray(mj_m.body_rootid, dtype=int)
        for i, g1 in enumerate(dyn_geoms):
            r1 = int(root_ids[int(mj_m.geom_bodyid[g1])])
            for g2 in dyn_geoms[i + 1:]:
                if int(root_ids[int(mj_m.geom_bodyid[g2])]) != r1:
                    pairs.add((min(g1, g2), max(g1, g2)))
    if include_self:
        self_pairs, _ = tree_collision_pairs(mj_m, min_hops=min_hops, same_tree_only=True, exclude_geom_ids=excl)
        for g1, g2 in self_pairs:
            pairs.add((min(g1, g2), max(g1, g2)))
    return sorted(pairs)


def _limited_joint_info(mj_m):
    """Return `(q_adrs, v_adrs, lo, hi)` for all limited hinge/slide joints."""
    import mujoco

    q_adrs, v_adrs, lo, hi = [], [], [], []
    for ji in range(mj_m.njnt):
        jtype = int(mj_m.jnt_type[ji])
        if jtype not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        if not bool(mj_m.jnt_limited[ji]):
            continue
        q_adrs.append(int(mj_m.jnt_qposadr[ji]))
        v_adrs.append(int(mj_m.jnt_dofadr[ji]))
        lo.append(float(mj_m.jnt_range[ji, 0]))
        hi.append(float(mj_m.jnt_range[ji, 1]))
    return (np.asarray(q_adrs, dtype=int), np.asarray(v_adrs, dtype=int),
            np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))


def _clamp_joint_limits(Q: np.ndarray, q_adrs: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> None:
    if len(q_adrs) > 0:
        Q[:, q_adrs] = np.clip(Q[:, q_adrs], lo[None, :], hi[None, :])


def _active_candidate_pairs(mj_m, mj_d, pairs_arr: np.ndarray, rbound_sum: np.ndarray, detect_dist: float) -> np.ndarray:
    """Exact bounding-sphere broadphase filter: `||c1 - c2|| - r1 - r2 <= d_exact` guarantees zero false negatives."""
    if len(pairs_arr) == 0:
        return pairs_arr
    # Note: plane geoms have rbound == 0 (infinite extent), so always keep any pair containing a plane.
    c1 = mj_d.geom_xpos[pairs_arr[:, 0]]
    c2 = mj_d.geom_xpos[pairs_arr[:, 1]]
    dist_ub = np.linalg.norm(c1 - c2, axis=1) - rbound_sum
    keep = (rbound_sum < 0.0) | (dist_ub <= detect_dist)
    return pairs_arr[keep]


def _prepare_pair_bounds(mj_m, pairs: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    import mujoco

    if not pairs:
        return np.zeros((0, 2), dtype=int), np.zeros(0, dtype=float)
    arr = np.asarray(pairs, dtype=int)
    rb = np.asarray(mj_m.geom_rbound, dtype=float)
    rsum = rb[arr[:, 0]] + rb[arr[:, 1]]
    is_plane = (mj_m.geom_type[arr[:, 0]] == int(mujoco.mjtGeom.mjGEOM_PLANE)) | (
        mj_m.geom_type[arr[:, 1]] == int(mujoco.mjtGeom.mjGEOM_PLANE)
    )
    rsum = np.where(is_plane, -1.0, rsum)
    return arr, rsum


def _eval_penetrations(mj_m, mj_d, Q: np.ndarray, pairs_arr: np.ndarray, rbound_sum: np.ndarray,
                       margin: float, pair_skip_fn=None) -> tuple[float, float, int, tuple[int, int, int] | None]:
    """Evaluate worst penetration (`-d`), sum of squared `margin - d` violations, and active count."""
    import mujoco

    fromto = np.zeros(6, dtype=float)
    max_pen, viol_sq, n_act, worst = 0.0, 0.0, 0, None
    detect = margin + 0.02
    for t in range(len(Q)):
        mj_d.qpos[:] = Q[t]
        mujoco.mj_kinematics(mj_m, mj_d)
        for g1, g2 in _active_candidate_pairs(mj_m, mj_d, pairs_arr, rbound_sum, detect):
            g1i, g2i = int(g1), int(g2)
            if pair_skip_fn is not None and pair_skip_fn(t, g1i, g2i):
                continue
            d = float(mujoco.mj_geomDistance(mj_m, mj_d, g1i, g2i, detect, fromto))
            if d < margin:
                n_act += 1
                v = margin - d
                viol_sq += v * v
                if -d > max_pen:
                    max_pen = -d
                    worst = (t, g1i, g2i)
    return max_pen, viol_sq, n_act, worst


def _eval_merit(mj_m, mj_d, Q: np.ndarray, Q_ref: np.ndarray, pairs_arr: np.ndarray, rbound_sum: np.ndarray,
                margin: float, col_weight: float, w_track: float, w_pin_frame: float, w_smooth: float, w_limit: float,
                pinned: set[int], pin_points, q_adrs: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray,
                pair_skip_fn=None) -> tuple[float, float, float, float, int, tuple[int, int, int] | None]:
    """Evaluate exact regularized Gauss-Newton merit `0.5 * (reg + col_weight * viol_sq)` matching the linear system."""
    import mujoco

    T, nv = len(Q), int(mj_m.nv)
    fromto = np.zeros(6, dtype=float)
    e_ref = np.zeros(nv, dtype=float)
    reg_sq = 0.0
    max_pen, viol_sq, n_act, worst = 0.0, 0.0, 0, None
    detect = margin + 0.02

    for t in range(T):
        wt = w_pin_frame if t in pinned else w_track
        mujoco.mj_differentiatePos(mj_m, e_ref, 1.0, Q_ref[t], Q[t])
        reg_sq += wt * float(e_ref @ e_ref)
        if len(q_adrs) > 0:
            qv = Q[t, q_adrs]
            over = np.maximum(qv - q_hi, 0.0)
            under = np.maximum(q_lo - qv, 0.0)
            reg_sq += w_limit * float(over @ over + under @ under)
        mj_d.qpos[:] = Q[t]
        mujoco.mj_kinematics(mj_m, mj_d)
        if pin_points and t in pin_points:
            for bid, loc_p, tgt_w, wp in pin_points[t]:
                pw = mj_d.xpos[int(bid)] + mj_d.xmat[int(bid)].reshape(3, 3) @ np.asarray(loc_p, float)
                err = pw - np.asarray(tgt_w, float)
                reg_sq += float(wp) * float(err @ err)
        for g1, g2 in _active_candidate_pairs(mj_m, mj_d, pairs_arr, rbound_sum, detect):
            g1i, g2i = int(g1), int(g2)
            if pair_skip_fn is not None and pair_skip_fn(t, g1i, g2i):
                continue
            d = float(mujoco.mj_geomDistance(mj_m, mj_d, g1i, g2i, detect, fromto))
            if d < margin:
                n_act += 1
                v = margin - d
                viol_sq += v * v
                if -d > max_pen:
                    max_pen = -d
                    worst = (t, g1i, g2i)

    if w_smooth > 0.0 and T >= 3:
        dq_fwd = np.zeros((T - 1, nv), dtype=float)
        for t in range(T - 1):
            mujoco.mj_differentiatePos(mj_m, dq_fwd[t], 1.0, Q[t], Q[t + 1])
        r_sm = dq_fwd[1:] - dq_fwd[:-1]
        reg_sq += w_smooth * float(np.sum(r_sm * r_sm))

    merit = 0.5 * (reg_sq + col_weight * viol_sq)
    return merit, reg_sq, max_pen, viol_sq, n_act, worst


def refine_trajectory_mj(
    mj_m,
    Q_mj: np.ndarray,
    *,
    margin: float = 0.004,
    check_pairs: list[tuple[int, int]] | None = None,
    pair_skip_fn=None,
    exclude_geom_ids: set[int] | None = None,
    fixed_v_mask: np.ndarray | None = None,
    pin_frames: set[int] | tuple[int, ...] = (),
    pin_points: dict[int, list[tuple[int, np.ndarray, np.ndarray, float]]] | None = None,
    w_track: float = 1.0,
    w_smooth: float = 10.0,
    w_col: float = 400.0,
    w_pin_frame: float = 1e4,
    w_limit: float = 2000.0,
    max_iters: int = 12,
    step_max: float = 0.15,
    tol_pen: float = 5e-4,
    min_hops: int = 3,
) -> tuple[np.ndarray, dict]:
    """Refine a MuJoCo configuration trajectory `Q_mj (T, nq)` to clear collision-geom overlaps via `mj_geomDistance` SQP.

    This is a kinematic MuJoCo collision-geom witness-point refiner (it operates on the model's collision
    primitives/geoms, not visual STL triangle meshes). Because the Gauss-Newton step does not enforce
    inverse dynamics, large kinematic edits can increase 250 Hz RNEA base-wrench residuals; keep `w_track`
    and `w_smooth` active or re-verify dynamics after refinement.

    Args:
        mj_m: Compiled `mujoco.MjModel`.
        Q_mj: Initial configuration sequence of shape `(T, mj_m.nq)`.
        margin: Target minimum signed distance in meters (e.g. `0.004` for 4 mm clearance).
        check_pairs: Optional explicit list of `(g1, g2)` geom-id pairs; defaults to `default_check_pairs(mj_m)`.
        pair_skip_fn: Optional predicate `(t, g1, g2) -> bool` returning True to skip an expected contact pair at frame `t`.
        fixed_v_mask: Optional boolean array `(mj_m.nv,)` locking specified DoFs across all frames.
        pin_frames: Frame indices whose configurations are heavily anchored to their initial values.
        pin_points: Optional `{t: [(body_id, local_pos_3, world_target_3, weight), ...]}` world point anchors.
        w_track, w_smooth, w_col, w_pin_frame, w_limit: Objective weights.
        max_iters: Maximum outer Gauss-Newton / active-set iterations.
        step_max: Maximum infinity-norm tangent step per iteration (rad / m).
        tol_pen: Early-stop threshold on worst penetration (`-d`, meters).
    """
    import mujoco

    t0 = time.perf_counter()
    Q_ref = np.asarray(Q_mj, dtype=float).copy()
    if Q_ref.ndim != 2 or Q_ref.shape[1] != mj_m.nq:
        raise ValueError(f'Q_mj shape {Q_ref.shape} != (T, {mj_m.nq})')
    T, nv = len(Q_ref), int(mj_m.nv)
    pairs = list(check_pairs) if check_pairs is not None else default_check_pairs(
        mj_m, min_hops=min_hops, exclude_geom_ids=exclude_geom_ids
    )
    pairs_arr, rbound_sum = _prepare_pair_bounds(mj_m, pairs)
    mj_d = mujoco.MjData(mj_m)
    q_adrs, v_adrs, q_lo, q_hi = _limited_joint_info(mj_m)
    pinned = set(int(i) for i in pin_frames)
    fix_mask = np.zeros(nv, dtype=bool) if fixed_v_mask is None else np.asarray(fixed_v_mask, dtype=bool)
    if fix_mask.shape != (nv,):
        raise ValueError(f'fixed_v_mask shape {fix_mask.shape} != ({nv},)')

    Q = Q_ref.copy()
    _clamp_joint_limits(Q, q_adrs, q_lo, q_hi)
    col_weight = float(w_col)
    cur_merit, cur_reg, pen_before, vsq_before, n_act_before, worst_before = _eval_merit(
        mj_m, mj_d, Q, Q_ref, pairs_arr, rbound_sum, margin, col_weight,
        w_track, w_pin_frame, w_smooth, w_limit, pinned, pin_points, q_adrs, q_lo, q_hi, pair_skip_fn,
    )
    merit_before = cur_merit
    if n_act_before == 0 and pen_before <= tol_pen:
        return Q, dict(
            pen_before_mm=round(1e3 * pen_before, 3), pen_after_mm=round(1e3 * pen_before, 3),
            iters=0, wall_s=round(time.perf_counter() - t0, 3),
            n_active_before=0, n_active_after=0, worst_before=worst_before, worst_after=worst_before,
            merit_before=round(merit_before, 6), merit_after=round(cur_merit, 6),
        )

    # Pre-build sparse second-difference smoothness Laplacian: L_t = D2^T D2 over T frames (block scalar).
    eye_v = np.eye(nv, dtype=float)
    detect_dist = margin + 0.015
    iters_done = 0
    cur_pen, cur_vsq, cur_act, cur_worst = pen_before, vsq_before, n_act_before, worst_before

    for it in range(max_iters):
        iters_done = it + 1
        # Accumulate per-frame diagonal blocks H_diag[t] (nv, nv) and RHS g_vec[t] (nv,)
        H_diag = np.zeros((T, nv, nv), dtype=float)
        g_vec = np.zeros((T, nv), dtype=float)

        # 1) Tracking term + pinned frames + fixed DoFs + joint limit barrier
        e_ref = np.zeros(nv, dtype=float)
        for t in range(T):
            wt = w_pin_frame if t in pinned else w_track
            mujoco.mj_differentiatePos(mj_m, e_ref, 1.0, Q_ref[t], Q[t])
            H_diag[t] += wt * eye_v
            g_vec[t] -= wt * e_ref
            if np.any(fix_mask):
                H_diag[t, fix_mask, fix_mask] += 1e7
                g_vec[t, fix_mask] = 0.0
            if len(q_adrs) > 0:
                qv = Q[t, q_adrs]
                over = qv > q_hi
                under = qv < q_lo
                if np.any(over):
                    vi = v_adrs[over]
                    H_diag[t, vi, vi] += w_limit
                    g_vec[t, vi] -= w_limit * (qv[over] - q_hi[over])
                if np.any(under):
                    vi = v_adrs[under]
                    H_diag[t, vi, vi] += w_limit
                    g_vec[t, vi] -= w_limit * (qv[under] - q_lo[under])

        # 2) Second-order temporal smoothness: sum_{t=1..T-2} w_smooth || (q_{t+1}-q_t) - (q_t-q_{t-1}) + (d_{t+1}-2d_t+d_{t-1}) ||^2
        # Off-diagonal scalar multipliers for blocks (t, t+1) and (t, t+2).
        off1 = np.zeros(max(T - 1, 0), dtype=float)
        off2 = np.zeros(max(T - 2, 0), dtype=float)
        if w_smooth > 0.0 and T >= 3:
            dq_fwd = np.zeros((T - 1, nv), dtype=float)
            for t in range(T - 1):
                mujoco.mj_differentiatePos(mj_m, dq_fwd[t], 1.0, Q[t], Q[t + 1])
            for t in range(1, T - 1):
                r_sm = dq_fwd[t] - dq_fwd[t - 1]
                # c = [1, -2, 1] at (t-1, t, t+1)
                H_diag[t - 1] += (w_smooth * 1.0) * eye_v
                H_diag[t] += (w_smooth * 4.0) * eye_v
                H_diag[t + 1] += (w_smooth * 1.0) * eye_v
                off1[t - 1] += -2.0 * w_smooth
                off1[t] += -2.0 * w_smooth
                off2[t - 1] += 1.0 * w_smooth
                g_vec[t - 1] -= w_smooth * r_sm
                g_vec[t] += 2.0 * w_smooth * r_sm
                g_vec[t + 1] -= w_smooth * r_sm

        # 3) Active collision linearizations + optional world-point pins
        Jp_buf = np.zeros((3, nv), dtype=float)
        n_active_rows = 0
        for t in range(T):
            mj_d.qpos[:] = Q[t]
            mujoco.mj_kinematics(mj_m, mj_d)
            mujoco.mj_comPos(mj_m, mj_d)
            for g1, g2 in _active_candidate_pairs(mj_m, mj_d, pairs_arr, rbound_sum, detect_dist):
                g1i, g2i = int(g1), int(g2)
                if pair_skip_fn is not None and pair_skip_fn(t, g1i, g2i):
                    continue
                d_val, Jd = geom_distance_jacobian(mj_m, mj_d, g1i, g2i, distmax=detect_dist)
                if Jd is None or d_val >= margin:
                    continue
                if np.any(fix_mask):
                    Jd = Jd.copy()
                    Jd[fix_mask] = 0.0
                if float(Jd @ Jd) < 1e-12:
                    continue
                viol = margin - d_val
                H_diag[t] += col_weight * np.outer(Jd, Jd)
                g_vec[t] += col_weight * viol * Jd
                n_active_rows += 1
            if pin_points and t in pin_points:
                for bid, loc_p, tgt_w, wp in pin_points[t]:
                    pw = mj_d.xpos[int(bid)] + mj_d.xmat[int(bid)].reshape(3, 3) @ np.asarray(loc_p, float)
                    mujoco.mj_jac(mj_m, mj_d, Jp_buf, None, pw, int(bid))
                    Jpt = Jp_buf.copy()
                    if np.any(fix_mask):
                        Jpt[:, fix_mask] = 0.0
                    err = pw - np.asarray(tgt_w, float)
                    H_diag[t] += float(wp) * (Jpt.T @ Jpt)
                    g_vec[t] -= float(wp) * (Jpt.T @ err)

        if n_active_rows == 0:
            break

        # 4) Assemble sparse block-pentadiagonal SPD system and solve
        rows_i, cols_j, vals = [], [], []
        idx_v = np.arange(nv)
        rr_blk, cc_blk = np.broadcast_arrays(idx_v[:, None], idx_v[None, :])
        rr_f, cc_f = rr_blk.ravel(), cc_blk.ravel()
        for t in range(T):
            off = t * nv
            rows_i.append(off + rr_f)
            cols_j.append(off + cc_f)
            vals.append(H_diag[t].ravel())
        for t in range(len(off1)):
            if off1[t] == 0.0:
                continue
            r0, c0 = t * nv + idx_v, (t + 1) * nv + idx_v
            v_arr = np.full(nv, off1[t], dtype=float)
            rows_i.extend([r0, c0])
            cols_j.extend([c0, r0])
            vals.extend([v_arr, v_arr])
        for t in range(len(off2)):
            if off2[t] == 0.0:
                continue
            r0, c0 = t * nv + idx_v, (t + 2) * nv + idx_v
            v_arr = np.full(nv, off2[t], dtype=float)
            rows_i.extend([r0, c0])
            cols_j.extend([c0, r0])
            vals.extend([v_arr, v_arr])

        H = sparse.csc_matrix(
            (np.concatenate(vals), (np.concatenate(rows_i), np.concatenate(cols_j))),
            shape=(T * nv, T * nv),
        )
        delta = np.asarray(spsolve(H, g_vec.ravel()), dtype=float).reshape(T, nv)
        if np.any(fix_mask):
            delta[:, fix_mask] = 0.0
        max_step = float(np.max(np.abs(delta)))
        if max_step > step_max:
            delta *= (step_max / max_step)
        if max_step < 1e-6:
            if cur_pen > tol_pen and col_weight < w_col * 16.0:
                col_weight *= 4.0
                cur_merit = 0.5 * (cur_reg + col_weight * cur_vsq)
                continue
            break

        # 5) Backtracking line search on FULL regularized Gauss-Newton merit (tracking + smooth + pin + limit + col)
        best_state = None
        for alpha in (1.0, 0.5, 0.25, 0.125):
            Q_try = Q.copy()
            for t in range(T):
                mujoco.mj_integratePos(mj_m, Q_try[t], delta[t], float(alpha))
            _clamp_joint_limits(Q_try, q_adrs, q_lo, q_hi)
            m_try, reg_try, pen_try, vsq_try, act_try, worst_try = _eval_merit(
                mj_m, mj_d, Q_try, Q_ref, pairs_arr, rbound_sum, margin, col_weight,
                w_track, w_pin_frame, w_smooth, w_limit, pinned, pin_points, q_adrs, q_lo, q_hi, pair_skip_fn,
            )
            if best_state is None or m_try < best_state[0] - 1e-12:
                best_state = (m_try, reg_try, Q_try, pen_try, vsq_try, act_try, worst_try)
            if m_try < cur_merit * (1.0 - 1e-4):
                break

        if best_state is not None and best_state[0] < cur_merit - 1e-12:
            cur_merit, cur_reg, Q, cur_pen, cur_vsq, cur_act, cur_worst = best_state
            if cur_pen <= tol_pen and cur_act == 0:
                break
        else:
            # Escalate collision penalty if stalling with remaining penetration.
            if cur_pen > tol_pen and col_weight < w_col * 16.0:
                col_weight *= 4.0
                cur_merit = 0.5 * (cur_reg + col_weight * cur_vsq)
            else:
                break

    # Compute max deviation from input trajectory
    dq_dev = np.zeros((T, nv), dtype=float)
    for t in range(T):
        mujoco.mj_differentiatePos(mj_m, dq_dev[t], 1.0, Q_ref[t], Q[t])

    return Q, dict(
        pen_before_mm=round(1e3 * pen_before, 3),
        pen_after_mm=round(1e3 * cur_pen, 3),
        iters=iters_done,
        wall_s=round(time.perf_counter() - t0, 3),
        max_dq_rad=round(float(np.max(np.abs(dq_dev))), 4),
        n_active_before=int(n_act_before),
        n_active_after=int(cur_act),
        worst_before=worst_before,
        worst_after=cur_worst,
        merit_before=round(merit_before, 6),
        merit_after=round(cur_merit, 6),
    )
