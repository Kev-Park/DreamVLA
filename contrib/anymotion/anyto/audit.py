"""250 Hz physics, friction-cone, and MuJoCo geometry/visual/contact/provenance audit plus packet.npz export.

Kinematic-tree self-collision discovery, visual-mesh clearance, stance hover/slip quality, and
asset provenance helpers are inspired by `roto` (https://github.com/qiayuanl/roto).
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from .dynamics import G
from .math import MOTOR_KNEE
from .nlp import jit_batch
from .robot import Robot


def audit_body_step(r: Robot, res: np.ndarray, v: np.ndarray, mg: float | None = None):
    tau_ff = res[r.iv]
    u_s, w_s = tau_ff / r.tau_max, v[r.iv] / r.w_max
    return (
        float(np.linalg.norm(res[:6]) / (r.mass * G if mg is None else mg)),
        tau_ff,
        np.abs(u_s),
        np.abs(w_s),
        float(np.max(np.abs((1.0 - MOTOR_KNEE) * u_s + w_s))),
    )


def pyramid_cone_viol(f_vec: np.ndarray, mu: float, n_pts: int | None = None, *, inscribed: bool = True) -> float:
    n = len(f_vec) // 3 if n_pts is None else n_pts
    c_mu = mu / np.sqrt(2.0) if inscribed else mu
    cv = 0.0
    for i in range(n):
        fx, fy, fz = float(f_vec[3 * i]), float(f_vec[3 * i + 1]), float(f_vec[3 * i + 2])
        cv = max(cv, -fz, abs(fx) - c_mu * fz, abs(fy) - c_mu * fz) if inscribed else max(cv, -fz, float(np.hypot(fx, fy)) - c_mu * max(fz, 0.0))
    return cv


def mujoco_penetration_scan(mj_m, mj_d, qpos: np.ndarray, specs: list[tuple[set[int], set[int] | None, object]]) -> list[float]:
    import mujoco
    mj_d.qpos[:] = qpos
    mujoco.mj_forward(mj_m, mj_d)
    pens = [0.0] * len(specs)
    for ci in range(mj_d.ncon):
        con = mj_d.contact[ci]
        if con.dist >= 0.0:
            continue
        g1, g2, d_neg = con.geom1, con.geom2, -float(con.dist)
        for si, (ga, gb, skip_fn) in enumerate(specs):
            hit = ((g1 in ga) ^ (g2 in ga)) if gb is None else ((g1 in ga and g2 in gb) or (g2 in ga and g1 in gb))
            if hit and (skip_fn is None or not skip_fn(g1, g2)) and d_neg > pens[si]:
                pens[si] = d_neg
    return pens


def audit_mujoco_penetration(robot: Robot, Q: np.ndarray, *, xml_path=None,
                             exclude_geom_names: tuple[str, ...] = (),
                             floor_z: float = 0.0, stride: int = 1, enable_all_self_collision: bool = True) -> dict:
    """Standardized MuJoCo collision-geom audit (includes group=3 capsules & broadphase body bitmasks, excludes named proxies)."""
    import mujoco
    from pathlib import Path

    path = Path(xml_path if xml_path is not None else robot.mjcf_path).resolve()
    spec = mujoco.MjSpec.from_file(str(path))
    has_world_plane = any(
        g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms
    )
    if not has_world_plane:
        g = spec.worldbody.add_geom()
        g.name = '_audit_floor'
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.pos = [0.0, 0.0, float(floor_z)]
        g.size = [50.0, 50.0, 0.1]
        g.contype = 1
        g.conaffinity = 1
    mj_m = spec.compile()
    mj_d = mujoco.MjData(mj_m)

    excl = set(exclude_geom_names)
    world_geoms, rob_geoms = set(), set()
    for gi in range(mj_m.ngeom):
        gname = mujoco.mj_id2name(mj_m, mujoco.mjtObj.mjOBJ_GEOM, gi) or ''
        is_col = int(mj_m.geom_contype[gi]) != 0 or int(mj_m.geom_conaffinity[gi]) != 0
        if not is_col or gname in excl:
            mj_m.geom_contype[gi] = 0
            mj_m.geom_conaffinity[gi] = 0
            continue
        if int(mj_m.geom_bodyid[gi]) == 0:
            world_geoms.add(gi)
        else:
            rob_geoms.add(gi)
    if enable_all_self_collision:
        for gi in rob_geoms:
            mj_m.geom_contype[gi] = 1
            mj_m.geom_conaffinity[gi] = 1
            bid = int(mj_m.geom_bodyid[gi])
            mj_m.body_contype[bid] |= 1
            mj_m.body_conaffinity[bid] |= 1
            wb = int(mj_m.body_weldid[bid])
            mj_m.body_contype[wb] |= 1
            mj_m.body_conaffinity[wb] |= 1
        for gi in world_geoms:
            mj_m.geom_contype[gi] = 1
            mj_m.geom_conaffinity[gi] = 1

    Q_arr = np.asarray(Q, float)
    if Q_arr.ndim == 1:
        Q_arr = Q_arr[None, :]
    idxs = range(0, len(Q_arr), max(1, int(stride)))
    env_p, self_p = [], []
    env_pair, self_pair = None, None
    env_max = self_max = 0.0
    for i in idxs:
        mj_d.qpos[:len(robot.q_to_mj(Q_arr[i]))] = robot.q_to_mj(Q_arr[i])
        mujoco.mj_forward(mj_m, mj_d)
        pe = ps = 0.0
        for ci in range(mj_d.ncon):
            con = mj_d.contact[ci]
            if con.dist >= 0.0:
                continue
            g1, g2, dn = int(con.geom1), int(con.geom2), -float(con.dist)
            if (g1 in rob_geoms and g2 in world_geoms) or (g2 in rob_geoms and g1 in world_geoms):
                if dn > pe:
                    pe = dn
                if dn > env_max:
                    env_max = dn
                    env_pair = (mujoco.mj_id2name(mj_m, mujoco.mjtObj.mjOBJ_GEOM, g1) or str(g1),
                                mujoco.mj_id2name(mj_m, mujoco.mjtObj.mjOBJ_GEOM, g2) or str(g2))
            elif g1 in rob_geoms and g2 in rob_geoms:
                if dn > ps:
                    ps = dn
                if dn > self_max:
                    self_max = dn
                    self_pair = (mujoco.mj_id2name(mj_m, mujoco.mjtObj.mjOBJ_GEOM, g1) or str(g1),
                                 mujoco.mj_id2name(mj_m, mujoco.mjtObj.mjOBJ_GEOM, g2) or str(g2))
        env_p.append(pe)
        self_p.append(ps)
    return dict(
        env_pen_max_mm=round(1e3 * env_max, 3),
        env_pen_mean_mm=round(1e3 * float(np.mean(env_p)) if env_p else 0.0, 3),
        self_pen_max_mm=round(1e3 * self_max, 3),
        self_pen_mean_mm=round(1e3 * float(np.mean(self_p)) if self_p else 0.0, 3),
        env_worst_pair=env_pair,
        self_worst_pair=self_pair,
        n_samples=len(env_p),
        n_robot_geoms=len(rob_geoms),
    )


def q_to_mj(r: Robot, q: np.ndarray) -> np.ndarray:
    return r.q_to_mj(q)


def export_to_packet(robot: Robot, t: np.ndarray, Q: np.ndarray, V: np.ndarray, A: np.ndarray, tau_ff: np.ndarray,
                     phase_idx: np.ndarray, fps: float | None = None, extra: dict | None = None) -> dict:
    if fps is not None and len(t) > 2:
        idxs = np.array([int(np.argmin(np.abs(t - ts))) for ts in np.arange(0.0, float(t[-1]) + 1e-9, 1.0 / float(fps))], int)
        t, Q, V, A, tau_ff, phase_idx = t[idxs], Q[idxs], V[idxs], A[idxs], tau_ff[idxs], phase_idx[idxs]
    quat = Q[:, [6, 3, 4, 5]].copy()
    for i in range(1, len(quat)):
        if float(quat[i] @ quat[i - 1]) < 0.0:
            quat[i] *= -1.0
    return dict(
        joint_qidx=robot.iq, joint_vidx=robot.iv, time_s=np.asarray(t, float), root_position=np.asarray(Q[:, :3], float),
        root_quaternion_wxyz=quat, joint_names=np.array(robot.names), joint_position=np.asarray(Q[:, robot.iq], float),
        joint_velocity=np.asarray(V[:, robot.iv], float), joint_torque_ff=np.asarray(tau_ff, float),
        phase=np.asarray(phase_idx, int), root_lin_vel_world=np.asarray(V[:, :3], float),
        root_ang_vel_world=Rot.from_quat(Q[:, 3:7]).apply(V[:, 3:6]), gen_acc=np.asarray(A, float),
        kp=robot.pd[0] if hasattr(robot, 'pd') else np.zeros(robot.nj),
        kd=robot.pd[1] if hasattr(robot, 'pd') else np.zeros(robot.nj), tau_max=robot.tau_max, **(extra or {}),
    )


def dense_check(robot: Robot, dense: dict) -> dict:
    """JIT-batched 250 Hz torque ratio, PMSM envelope, base residual, clearance, and self-collision check."""
    fn, n = robot.symbolic(), len(dense['time_s'])
    Q, V = np.zeros((n, robot.nq)), np.zeros((n, robot.nv))
    Q[:, :3], Q[:, 3:7], Q[:, robot.iq] = dense['root_position'], dense['root_quaternion_wxyz'][:, [1, 2, 3, 0]], dense['joint_position']
    tau_r, w_r = np.abs(dense['joint_torque_ff']) / dense['tau_max'], np.abs(dense['joint_velocity']) / robot.w_max
    env = np.where((dense['joint_torque_ff'] * dense['joint_velocity']) > 0, (1 - MOTOR_KNEE) * tau_r + w_r, tau_r)
    V[:, :3], V[:, 3:6], V[:, robot.iv] = dense['root_lin_vel_world'], Rot.from_quat(Q[:, 3:7]).inv().apply(dense['root_ang_vel_world']), dense['joint_velocity']
    res = jit_batch(fn['inv_dyn'])(Q, V, dense['gen_acc'], dense['contact_force'])
    out = dict(
        tau_ratio_max=float(np.max(tau_r)), vel_ratio_max=float(np.max(w_r)),
        motor_env_max=float(np.max(env)), base_resid_mg=float(np.abs(res[:, :6]).max() / (robot.mass * G)),
    )
    if fn['clear'] is not None:
        out['clear_margin_m'] = float(np.min(jit_batch(fn['clear'])(Q))) - robot.clear_min
    if fn['selfcol'] is not None:
        out['selfcol_margin'] = float(np.min(jit_batch(fn['selfcol'])(Q)))
    return {k: round(v, 4) for k, v in out.items()}


def _body_tree_hops(parent_ids: np.ndarray, b1: int, b2: int, *,
                    body_pos: np.ndarray | None = None, min_link_len: float = 0.045) -> int:
    """Shortest edge distance between bodies `b1` and `b2` in a kinematic tree (999 if disconnected).

    When `body_pos` is supplied, consecutive co-located gimbal axes (`||body_pos[b]|| < min_link_len`,
    such as multi-axis spherical waists, shoulders, wrists, or ankles) collapse so each physical link
    contributes one hop and any contiguous multi-axis gimbal chain contributes at most one hop.
    """
    if b1 == b2:
        return 0
    p1: list[int] = []
    seen: dict[int, int] = {}
    cur = int(b1)
    while cur > 0 and cur not in seen:
        seen[cur] = len(p1)
        p1.append(cur)
        cur = int(parent_ids[cur])
    seen[cur] = len(p1)
    p2: list[int] = []
    cur = int(b2)
    while cur not in seen:
        if cur <= 0:
            return 999
        p2.append(cur)
        cur = int(parent_ids[cur])
    if cur == 0 and int(parent_ids[b1]) != 0 and int(parent_ids[b2]) != 0:
        # Both roots under worldbody: distinct floating/fixed subtrees.
        return 999
    i = seen[cur]
    if body_pos is None:
        return i + len(p2)
    path = p1[:i] + list(reversed(p2))
    hops, short_run = 0, 0
    for ch in path:
        if float(np.linalg.norm(body_pos[ch])) >= min_link_len:
            if short_run >= 2:
                hops += 1
            short_run = 0
            hops += 1
        else:
            short_run += 1
    if short_run >= 2:
        hops += 1
    return max(1, hops)


def tree_collision_pairs(mj_m, *, min_hops: int = 3, n_grid: int = 5, eps: float = 1e-4,
                         same_tree_only: bool = True, exclude_geom_ids: set[int] | None = None,
                         min_link_len: float = 0.045
                         ) -> tuple[list[tuple[int, int]], dict[tuple[int, int], float]]:
    """Discover non-adjacent collision geom pairs via gimbal-collapsed kinematic-tree hops and rest-clearance filtering.

    Returns `(pairs, rest_clearance)` where `pairs` are sorted `(g1, g2)` geom-id tuples separated by at least
    `min_hops` physical kinematic-tree hops that do not permanently self-overlap across joint sweeps, and
    `rest_clearance` maps each kept pair to its exact `mj_geomDistance` at `qpos0` (meters).
    """
    import mujoco

    excl = set(exclude_geom_ids or ())
    col_geoms = [
        gi for gi in range(mj_m.ngeom)
        if gi not in excl and int(mj_m.geom_bodyid[gi]) > 0
        and (int(mj_m.geom_contype[gi]) != 0 or int(mj_m.geom_conaffinity[gi]) != 0)
    ]
    parent_ids = np.asarray(mj_m.body_parentid, dtype=int)
    root_ids = np.asarray(mj_m.body_rootid, dtype=int)
    body_pos = np.asarray(mj_m.body_pos, dtype=float)

    candidates: list[tuple[int, int]] = []
    for idx_a, g1 in enumerate(col_geoms):
        b1 = int(mj_m.geom_bodyid[g1])
        for g2 in col_geoms[idx_a + 1:]:
            b2 = int(mj_m.geom_bodyid[g2])
            if b1 == b2:
                continue
            if same_tree_only and int(root_ids[b1]) != int(root_ids[b2]):
                continue
            hops = _body_tree_hops(parent_ids, b1, b2, body_pos=body_pos, min_link_len=min_link_len)
            if hops >= min_hops:
                candidates.append((g1, g2))

    if not candidates:
        return [], {}

    mj_d = mujoco.MjData(mj_m)
    q0 = np.array(mj_m.qpos0, dtype=float)
    mj_d.qpos[:] = q0
    mujoco.mj_kinematics(mj_m, mj_d)
    fromto = np.zeros(6, dtype=float)
    rest_d = {p: float(mujoco.mj_geomDistance(mj_m, mj_d, p[0], p[1], 10.0, fromto)) for p in candidates}

    # Probe hinge/slide joints across their ranges to distinguish always-overlapping static geometry from reachable collisions.
    probe_qs = [q0]
    if n_grid > 1:
        for ji in range(mj_m.njnt):
            jtype = int(mj_m.jnt_type[ji])
            if jtype not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                continue
            qadr = int(mj_m.jnt_qposadr[ji])
            lo, hi = (float(mj_m.jnt_range[ji, 0]), float(mj_m.jnt_range[ji, 1])) if bool(mj_m.jnt_limited[ji]) else (-np.pi, np.pi)
            for val in np.linspace(lo, hi, n_grid):
                qp = q0.copy()
                qp[qadr] = float(val)
                probe_qs.append(qp)

    d_min = dict(rest_d)
    d_max = dict(rest_d)
    for qp in probe_qs[1:]:
        mj_d.qpos[:] = qp
        mujoco.mj_kinematics(mj_m, mj_d)
        for p in candidates:
            if rest_d[p] >= -eps:
                continue
            dv = float(mujoco.mj_geomDistance(mj_m, mj_d, p[0], p[1], 10.0, fromto))
            if dv < d_min[p]:
                d_min[p] = dv
            if dv > d_max[p]:
                d_max[p] = dv

    kept: list[tuple[int, int]] = []
    rest_out: dict[tuple[int, int], float] = {}
    for p in candidates:
        # Filter only pairs permanently penetrating in neutral AND invariant across all single-joint sweeps.
        if rest_d[p] < -eps and d_max[p] < -eps and (d_max[p] - d_min[p]) < eps:
            continue
        kept.append(p)
        rest_out[p] = round(rest_d[p], 6)
    return kept, rest_out


def _pts_to_primitive_sdf(pts: np.ndarray, gtype: int, pos: np.ndarray, mat: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Exact signed distance from world points `(M, 3)` to a MuJoCo primitive geom (plane/box/sphere/capsule/cylinder)."""
    import mujoco

    gt = mujoco.mjtGeom
    pl = (pts - pos[None, :]) @ mat  # local frame (columns of mat are local axes)
    if gtype == int(gt.mjGEOM_PLANE):
        return pl[:, 2]
    if gtype == int(gt.mjGEOM_SPHERE):
        return np.linalg.norm(pl, axis=1) - float(size[0])
    if gtype == int(gt.mjGEOM_BOX):
        q = np.abs(pl) - size[None, :]
        return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(np.max(q, axis=1), 0.0)
    if gtype == int(gt.mjGEOM_CAPSULE):
        z_cl = np.clip(pl[:, 2], -float(size[1]), float(size[1]))
        d = pl.copy()
        d[:, 2] -= z_cl
        return np.linalg.norm(d, axis=1) - float(size[0])
    if gtype == int(gt.mjGEOM_CYLINDER):
        dr = np.hypot(pl[:, 0], pl[:, 1]) - float(size[0])
        dz = np.abs(pl[:, 2]) - float(size[1])
        return np.hypot(np.maximum(dr, 0.0), np.maximum(dz, 0.0)) + np.minimum(np.maximum(dr, dz), 0.0)
    return np.full(len(pts), np.inf, dtype=float)


def audit_visual_clearance(mj_m, Q_mj: np.ndarray, *, stride: int = 1,
                           env_body_ids: set[int] | None = None,
                           exclude_geom_names: tuple[str, ...] = ()) -> dict:
    """Convex-hull vertex-based lower-bound clearance audit of visual meshes against static environment primitives.

    Evaluates exact signed distances from each movable visual mesh's convex-hull vertices to static
    environment primitives (plane/box/sphere/capsule/cylinder) along `Q_mj`. Vertex-only sampling is
    exact for flat planes and provides a fast lower bound on edge/face penetration for curved/box obstacles.
    """
    import mujoco
    from scipy.spatial import ConvexHull

    gt = mujoco.mjtGeom
    excl = set(exclude_geom_names)
    prim_types = {int(gt.mjGEOM_PLANE), int(gt.mjGEOM_BOX), int(gt.mjGEOM_SPHERE),
                  int(gt.mjGEOM_CAPSULE), int(gt.mjGEOM_CYLINDER)}

    # Environment geoms: worldbody (0) + any explicitly named static arena bodies (no joints, body_weldid == 0).
    if env_body_ids is None:
        env_bodies = {bi for bi in range(mj_m.nbody) if int(mj_m.body_weldid[bi]) == 0}
    else:
        env_bodies = set(env_body_ids)

    env_geoms = []
    for gi in range(mj_m.ngeom):
        gname = mujoco.mj_id2name(mj_m, mujoco.mjtObj.mjOBJ_GEOM, gi) or f'geom_{gi}'
        if gname in excl:
            continue
        if int(mj_m.geom_bodyid[gi]) in env_bodies and int(mj_m.geom_type[gi]) in prim_types:
            if int(mj_m.geom_contype[gi]) != 0 or int(mj_m.geom_conaffinity[gi]) != 0:
                env_geoms.append((gi, gname))

    # Extract convex-hull vertices for each movable visual mesh geom.
    vis_meshes = []
    for gi in range(mj_m.ngeom):
        gname = mujoco.mj_id2name(mj_m, mujoco.mjtObj.mjOBJ_GEOM, gi) or f'geom_{gi}'
        if gname in excl or int(mj_m.geom_bodyid[gi]) in env_bodies:
            continue
        if int(mj_m.geom_type[gi]) != int(gt.mjGEOM_MESH):
            continue
        mid = int(mj_m.geom_dataid[gi])
        if mid < 0:
            continue
        v_adr, v_num = int(mj_m.mesh_vertadr[mid]), int(mj_m.mesh_vertnum[mid])
        verts = np.asarray(mj_m.mesh_vert[v_adr:v_adr + v_num], dtype=float)
        if len(verts) >= 4:
            try:
                verts = verts[np.unique(ConvexHull(verts).vertices)]
            except Exception:
                pass
        bname = mujoco.mj_id2name(mj_m, mujoco.mjtObj.mjOBJ_BODY, int(mj_m.geom_bodyid[gi])) or f'body_{mj_m.geom_bodyid[gi]}'
        vis_meshes.append((gi, f'{bname}/{gname}', verts))

    Q_arr = np.asarray(Q_mj, dtype=float)
    if Q_arr.ndim == 1:
        Q_arr = Q_arr[None, :]
    mj_d = mujoco.MjData(mj_m)
    idxs = range(0, len(Q_arr), max(1, int(stride)))
    frame_pens = []
    max_pen, worst_pair = 0.0, None

    # Pre-fetch static environment geom transforms once.
    mj_d.qpos[:Q_arr.shape[1]] = Q_arr[0]
    mujoco.mj_kinematics(mj_m, mj_d)
    env_data = [
        (gname, int(mj_m.geom_type[gi]), mj_d.geom_xpos[gi].copy(),
         mj_d.geom_xmat[gi].reshape(3, 3).copy(), mj_m.geom_size[gi].copy())
        for gi, gname in env_geoms
    ]

    if not vis_meshes or not env_data:
        return dict(
            visual_env_pen_max_mm=0.0, visual_env_pen_mean_mm=0.0, visual_env_worst_pair=None,
            n_visual_meshes=len(vis_meshes), n_env_primitives=len(env_data), n_samples=len(list(idxs)),
        )

    v_counts = [len(verts) for _, _, verts in vis_meshes]
    v_labels = [vlabel for _, vlabel, _ in vis_meshes]
    v_owner = np.concatenate([np.full(c, idx, dtype=int) for idx, c in enumerate(v_counts)])
    v_offsets = np.cumsum([0] + v_counts)
    pts_buf = np.empty((int(v_offsets[-1]), 3), dtype=float)

    for i in idxs:
        mj_d.qpos[:Q_arr.shape[1]] = Q_arr[i]
        mujoco.mj_kinematics(mj_m, mj_d)
        for m_idx, (gi, _, verts) in enumerate(vis_meshes):
            s0, s1 = int(v_offsets[m_idx]), int(v_offsets[m_idx + 1])
            pts_buf[s0:s1] = verts @ mj_d.geom_xmat[gi].reshape(3, 3).T + mj_d.geom_xpos[gi][None, :]
        fp = 0.0
        for ename, gtype, epos, emat, esize in env_data:
            ds = _pts_to_primitive_sdf(pts_buf, gtype, epos, emat, esize)
            k_min = int(np.argmin(ds))
            d_min = float(ds[k_min])
            if d_min < 0.0:
                pen = -d_min
                if pen > fp:
                    fp = pen
                if pen > max_pen:
                    max_pen = pen
                    worst_pair = (v_labels[int(v_owner[k_min])], ename)
        frame_pens.append(fp)

    return dict(
        visual_env_pen_max_mm=round(1e3 * max_pen, 3),
        visual_env_pen_mean_mm=round(1e3 * float(np.mean(frame_pens)) if frame_pens else 0.0, 3),
        visual_env_worst_pair=worst_pair,
        n_visual_meshes=len(vis_meshes),
        n_env_primitives=len(env_data),
        n_samples=len(frame_pens),
    )


def audit_contact_quality(robot: Robot, Q: np.ndarray, V: np.ndarray, contact_ee_mask: np.ndarray,
                          *, floor_z: float = 0.0) -> dict:
    """Measure stance contact hover (mm) and horizontal ground slip (cm/s) for any Robot trajectory.

    `contact_ee_mask` has shape `(N, len(robot.ee))` boolean indicating active ground contacts per frame.
    """
    import casadi as ca

    Q_arr, V_arr = np.asarray(Q, dtype=float), np.asarray(V, dtype=float)
    mask = np.asarray(contact_ee_mask, dtype=bool)
    if mask.shape != (len(Q_arr), len(robot.ee)):
        raise ValueError(f'contact_ee_mask shape {mask.shape} != {(len(Q_arr), len(robot.ee))}')
    t = robot.tree
    qs, vs = ca.SX.sym('q', t.nq), ca.SX.sym('v', t.nv)
    oMi_R, oMi_p, oMf_p = t.sx_frames_fk(qs)
    ee_fns = []
    for ee in robot.ee:
        r_off = float(ee.radius) if ee.kind == 'wheel' else 0.0
        z_exprs, vxy_exprs = [], []
        for fid in ee.points:
            z_exprs.append(oMf_p[fid][2] - r_off - float(floor_z))
            J = t.sx_frame_jacobian_lwa(oMi_R, oMi_p, oMf_p[fid], fid)
            v_lin = J[:3, :] @ vs
            if ee.kind == 'wheel':
                v_ang = J[3:6, :] @ vs
                v_lin = v_lin + ca.cross(v_ang, ca.DM([0.0, 0.0, -r_off]))
            vxy_exprs.append(ca.sqrt(v_lin[0] ** 2 + v_lin[1] ** 2 + 1e-24))
        ee_fns.append(ca.Function(f'cq_{ee.name}', [qs, vs], [ca.vertcat(*z_exprs), ca.vertcat(*vxy_exprs)]))

    hover_max, pen_max, slip_max = 0.0, 0.0, 0.0
    hover_vals, pen_vals, slip_vals = [], [], []
    for i in range(len(Q_arr)):
        active = np.where(mask[i])[0]
        if len(active) == 0:
            continue
        fh, fp, fs = 0.0, 0.0, 0.0
        for ei in active:
            zg, vxy = ee_fns[int(ei)](Q_arr[i], V_arr[i])
            z_arr = np.asarray(zg, dtype=float)
            fh = max(fh, float(np.max(np.maximum(z_arr, 0.0))))
            fp = max(fp, float(np.max(np.maximum(-z_arr, 0.0))))
            fs = max(fs, float(np.max(np.asarray(vxy, dtype=float))))
        hover_vals.append(fh)
        pen_vals.append(fp)
        slip_vals.append(fs)
        hover_max = max(hover_max, fh)
        pen_max = max(pen_max, fp)
        slip_max = max(slip_max, fs)
    return dict(
        hover_max_mm=round(1e3 * hover_max, 3),
        hover_mean_mm=round(1e3 * float(np.mean(hover_vals)) if hover_vals else 0.0, 3),
        pen_max_mm=round(1e3 * pen_max, 3),
        pen_mean_mm=round(1e3 * float(np.mean(pen_vals)) if pen_vals else 0.0, 3),
        ground_slip_max_cms=round(1e2 * slip_max, 3),
        ground_slip_mean_cms=round(1e2 * float(np.mean(slip_vals)) if slip_vals else 0.0, 3),
        n_contact_frames=len(hover_vals),
    )


def asset_fingerprints(mjcf_path) -> dict[str, str]:
    """Return deterministic MD5 fingerprints for an MJCF file, all `<include>` XMLs, and referenced local assets."""
    import hashlib
    import xml.etree.ElementTree as ET
    from pathlib import Path
    from .dynamics import mjcf_expand_includes

    path = Path(mjcf_path).resolve()
    included: list[Path] = []
    root = mjcf_expand_includes(ET.fromstring(path.read_text(encoding='utf-8')), path.parent, included_out=included)
    comp = root.find('compiler')
    meshdir = (comp.get('meshdir') or '') if comp is not None else ''
    texturedir = (comp.get('texturedir') or '') if comp is not None else ''

    out: dict[str, str] = {}
    out[path.name] = hashlib.md5(path.read_bytes()).hexdigest()
    for inc_p in included:
        if inc_p.is_file():
            key = str(inc_p.relative_to(path.parent)) if inc_p.is_relative_to(path.parent) else inc_p.name
            out[key] = hashlib.md5(inc_p.read_bytes()).hexdigest()

    def _add(rel_file: str, base_sub: str):
        p = (path.parent / base_sub / rel_file).resolve() if base_sub else (path.parent / rel_file).resolve()
        if not p.is_file():
            p = (path.parent / rel_file).resolve()
        if p.is_file():
            key = str(p.relative_to(path.parent)) if p.is_relative_to(path.parent) else p.name
            out[key] = hashlib.md5(p.read_bytes()).hexdigest()

    asset = root.find('asset')
    if asset is not None:
        for el in asset:
            f = el.get('file')
            if not f:
                continue
            sub = meshdir if el.tag == 'mesh' else (texturedir if el.tag in ('texture', 'hfield') else '')
            _add(f, sub)
    return dict(sorted(out.items()))
