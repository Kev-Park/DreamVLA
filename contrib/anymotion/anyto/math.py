"""Pure mathematical primitives: Lie-group quaternions, Hermite-Simpson polynomials, friction cones, and conservative SDFs."""
import casadi as ca
import numpy as np

INF = np.inf
SV, SA, SL = 5.0, 50.0, 100.0
MOTOR_KNEE = 0.70
JERK_CAP = 500.0
KS_BETA = 400.0
TAU_MARGIN, VEL_MARGIN, ENV_MARGIN, RES_BOX = 0.95, 0.98, 0.95, 0.25
INT_NODES = (1.0 / 6.0, 2.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0)
RING_NODES = (0.5 - 1.0 / (2.0 * np.sqrt(3.0)), 0.5 + 1.0 / (2.0 * np.sqrt(3.0)))


def poly(q0, v0, a0, am, a1, h, f, integ, *, floating_base: bool | None = None):
    """Quartic Hermite-Simpson state at fraction f of an interval. The free-base rotation increment carries the
    4th-order SO(3) Magnus commutator (s^2 / 12) w(0) x w(s) for body-frame dR/dt = R [w]x (O(h^5) local, O(h^4) global)."""
    c1, c2, s = (4 * am - 3 * a0 - a1) / h, 2 * (a0 + a1 - 2 * am) / h ** 2, f * h
    v = v0 + a0 * s + c1 * s ** 2 / 2 + c2 * s ** 3 / 3
    a = a0 + c1 * s + c2 * s ** 2
    dq = v0 * s + a0 * s ** 2 / 2 + c1 * s ** 3 / 6 + c2 * s ** 4 / 12
    is_free = (q0.shape[0] == v0.shape[0] + 1 and v0.shape[0] >= 6) if floating_base is None else bool(floating_base)
    if is_free:
        if isinstance(dq, (ca.SX, ca.MX, ca.DM)):
            dq = ca.vertcat(dq[:3], dq[3:6] + (s ** 2 / 12.0) * ca.cross(v0[3:6], v[3:6]), dq[6:])
        else:
            dq = np.concatenate([dq[:3], dq[3:6] + (s ** 2 / 12.0) * np.cross(v0[3:6], v[3:6], axis=0), dq[6:]], axis=0)
    return integ(q0, dq), v, a


def jerk_sq(a0, am, a1, h):
    c1, c2 = (4 * am - 3 * a0 - a1) / h, 2 * (a0 + a1 - 2 * am) / h ** 2
    return ca.sumsqr(c1) * h + 2 * ca.dot(c1, c2) * h ** 2 + 4 / 3 * ca.sumsqr(c2) * h ** 3


def huber_jerk(j_dimless, cap=JERK_CAP):
    return cap * (ca.sqrt(1.0 + 2.0 * j_dimless / cap) - 1.0)


def quad(f0, fm, f1, f):
    return 2 * (f - 0.5) * (f - 1) * f0 - 4 * f * (f - 1) * fm + 2 * f * (f - 0.5) * f1


def eval_quad(arr: np.ndarray, arrm: np.ndarray, k, frac) -> np.ndarray:
    """Quadratic Lagrange interpolant on interval k at frac; k / frac may be arrays (returns shape (dim, N))."""
    f0, fm, f1 = arr[:, k], arrm[:, k], arr[:, k + 1]
    return 2.0 * (frac - 0.5) * (frac - 1.0) * f0 - 4.0 * frac * (frac - 1.0) * fm + 2.0 * frac * (frac - 0.5) * f1


def eval_hermite_interval(tree, q0, v0, a0, am, a1, h: float, frac: float, *, floating_base: bool | None = None):
    """Single-sample numeric twin of poly() using the tree's Lie integrator."""
    c1, c2, s = (4.0 * am - 3.0 * a0 - a1) / h, 2.0 * (a0 + a1 - 2.0 * am) / h ** 2, frac * h
    v = v0 + a0 * s + 0.5 * c1 * s ** 2 + (c2 / 3.0) * s ** 3
    a = a0 + c1 * s + c2 * s ** 2
    dq = v0 * s + 0.5 * a0 * s ** 2 + (c1 / 6.0) * s ** 3 + (c2 / 12.0) * s ** 4
    is_free = getattr(tree, 'has_free_base', len(q0) == len(v0) + 1 and len(v0) >= 6) if floating_base is None else bool(floating_base)
    if is_free:
        dq[3:6] = dq[3:6] + (s ** 2 / 12.0) * np.cross(v0[3:6], v[3:6])
    return tree.integrate_num(q0, dq), v, a


def eval_hermite_batch(q0: np.ndarray, v0: np.ndarray, a0: np.ndarray, am: np.ndarray,
                       a1: np.ndarray, h: np.ndarray, frac: np.ndarray, *, floating_base: bool | None = None):
    """Vectorized 4th-order Hermite-Simpson + SO(3) Magnus evaluator over N samples of shape (N, nq)/(N, nv)."""
    h_ = np.asarray(h, float).reshape(-1, 1)
    s = np.asarray(frac, float).reshape(-1, 1) * h_
    s2 = s * s
    s3 = s2 * s
    c1 = (4.0 * am - 3.0 * a0 - a1) / h_
    c2 = 2.0 * (a0 + a1 - 2.0 * am) / (h_ * h_)
    v = v0 + a0 * s + 0.5 * c1 * s2 + (c2 / 3.0) * s3
    a = a0 + c1 * s + c2 * s2
    dq = v0 * s + 0.5 * a0 * s2 + (c1 / 6.0) * s3 + (c2 / 12.0) * (s2 * s2)
    is_free = (q0.shape[1] == v0.shape[1] + 1 and v0.shape[1] >= 6) if floating_base is None else bool(floating_base)
    if is_free:
        dq[:, 3:6] += (s2 / 12.0) * np.cross(v0[:, 3:6], v[:, 3:6])
        dw = dq[:, 3:6]
        th2 = np.sum(dw * dw, axis=1, keepdims=True)
        small = th2 < 1e-8
        th = np.sqrt(np.where(small, 1.0, th2))
        c = np.where(small, 1.0 - th2 / 8.0 + th2 * th2 / 384.0, np.cos(0.5 * th))
        sn = np.where(small, 0.5 - th2 / 48.0 + th2 * th2 / 3840.0, np.sin(0.5 * th) / th)
        bx, by, bz, bw = dw[:, 0] * sn[:, 0], dw[:, 1] * sn[:, 0], dw[:, 2] * sn[:, 0], c[:, 0]
        qn = q0[:, 3:7] / np.linalg.norm(q0[:, 3:7], axis=1, keepdims=True)
        ax, ay, az, aw = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
        q = np.empty_like(q0)
        q[:, :3] = q0[:, :3] + dq[:, :3]
        q[:, 3] = aw * bx + ax * bw + ay * bz - az * by
        q[:, 4] = aw * by - ax * bz + ay * bw + az * bx
        q[:, 5] = aw * bz + ax * by - ay * bx + az * bw
        q[:, 6] = aw * bw - ax * bx - ay * by - az * bz
        if q0.shape[1] > 7:
            q[:, 7:] = q0[:, 7:] + dq[:, 6:]
        return q, v, a
    return q0 + dq, v, a


def quat_err(qe, q):
    ve, we, vq, wq = ca.DM(qe[:3]), float(qe[3]), q[:3], q[3]
    return we * vq - wq * ve - ca.cross(ve, vq)


def quat_dist_sq(q, q_ref):
    """Smooth, scale- and double-cover-invariant squared orientation distance on SO(3): 4*(1 - (q.q_ref)^2/(|q|^2|q_ref|^2)) in [0, 4]."""
    qref = q_ref if isinstance(q_ref, (ca.SX, ca.MX, ca.DM)) else ca.DM(np.asarray(q_ref, float))
    return 4.0 * (1.0 - ca.dot(q, qref) ** 2 / (ca.sumsqr(q) * ca.sumsqr(qref)))


def quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], float)


def ry_quat(theta_y: float) -> np.ndarray:
    return np.array([0.0, np.sin(0.5 * theta_y), 0.0, np.cos(0.5 * theta_y)], float)


def ry_rz_quat(theta_y: float, psi_z: float) -> np.ndarray:
    cy, sy, cz, sz = np.cos(0.5 * theta_y), np.sin(0.5 * theta_y), np.cos(0.5 * psi_z), np.sin(0.5 * psi_z)
    return np.array([sy * sz, sy * cz, cy * sz, cy * cz], float)


def rz_ry_quat(psi_z: float, theta_y: float) -> np.ndarray:
    cz, sz, cy, sy = np.cos(0.5 * psi_z), np.sin(0.5 * psi_z), np.cos(0.5 * theta_y), np.sin(0.5 * theta_y)
    return np.array([-sz * sy, cz * sy, sz * cy, cz * cy], float)


def align_quat_hemi(q: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    out = q.copy()
    sl = slice(3, 7) if len(out) > 4 else slice(None)
    if (out[sl][3] < 0.0) if ref is None else (float(out[sl] @ (ref[3:7] if len(ref) > 4 else ref)) < 0.0):
        out[sl] = -out[sl]
    return out


def interp_q(tree, qa: np.ndarray, qb: np.ndarray, s: float) -> np.ndarray:
    return tree.integrate_num(qa, float(s) * tree.difference_num(qa, qb))


def fd_vel_acc(tree, Q: np.ndarray, t: np.ndarray, *, v0=None, v1=None) -> tuple[np.ndarray, np.ndarray]:
    n, h = Q.shape[1] - 1, float(t[1] - t[0])
    D = np.array([tree.difference_num(Q[:, j], Q[:, j + 1]) for j in range(n)]).T / h
    V = np.hstack([D[:, :1], 0.5 * (D[:, :-1] + D[:, 1:]), D[:, -1:]])
    if v0 is not None:
        V[:, 0] = v0
    if v1 is not None:
        V[:, -1] = v1
    return V, np.gradient(V, t, axis=1)


def cone(f, mu: float):
    c = mu / np.sqrt(2)
    return ca.vertcat(*[
        ca.vertcat(c * f[i + 2] - f[i], c * f[i + 2] + f[i], c * f[i + 2] - f[i + 1], c * f[i + 2] + f[i + 1])
        for i in range(0, f.shape[0], 3)
    ])


def friction_pyramid(f: ca.SX, mu: float, fz_min_s: float = 0.0) -> ca.SX:
    return ca.vertcat(cone(f, mu), *(f[i + 2] - float(fz_min_s) for i in range(0, f.shape[0], 3)))


def friction_cone_3d(f_vec: ca.SX, normal, t1, t2, mu: float, n_sides: int = 4) -> ca.SX:
    if n_sides < 3:
        raise ValueError(f'friction_cone_3d requires n_sides >= 3, got {n_sides}')
    if not any(isinstance(v, ca.SX) for v in (normal, t1, t2)):
        F = np.column_stack([np.asarray(normal, float), np.asarray(t1, float), np.asarray(t2, float)])
        if not np.allclose(F.T @ F, np.eye(3), atol=1e-5):
            raise ValueError('friction_cone_3d requires orthonormal (normal, t1, t2)')
    nv, t1v, t2v = (v if isinstance(v, ca.SX) else ca.DM(v) for v in (normal, t1, t2))
    fn, ft1, ft2 = ca.dot(f_vec, nv), ca.dot(f_vec, t1v), ca.dot(f_vec, t2v)
    if n_sides == 4:
        c = float(mu / np.sqrt(2.0))
        return ca.vertcat(fn, c * fn - ft1, c * fn + ft1, c * fn - ft2, c * fn + ft2)
    c_oct = float(mu * np.cos(np.pi / n_sides))
    return ca.vertcat(
        fn,
        *(c_oct * fn - (float(np.cos(a)) * ft1 + float(np.sin(a)) * ft2)
          for a in (2.0 * np.pi * k / n_sides for k in range(n_sides))),
    )


def sx_ks_min(gaps: list[ca.SX], beta: float = KS_BETA) -> ca.SX:
    if len(gaps) == 1:
        return gaps[0]
    gv = ca.vertcat(*gaps)
    gm = ca.mmin(gv)
    return gm - ca.log(ca.sum1(ca.exp(-beta * (gv - gm)))) / beta


def sx_box_dist(p: ca.SX, center: np.ndarray, half_size: np.ndarray, eps: float = 1e-12) -> ca.SX:
    q = ca.fabs(p - ca.DM(center)) - ca.DM(half_size)
    return ca.sqrt(ca.sumsqr(ca.fmax(q, 0.0)) + eps) - float(np.sqrt(eps)) + ca.fmin(ca.mmax(q), 0.0)


def np_box_dist(p: np.ndarray, center: np.ndarray, half_size: np.ndarray) -> float:
    q = np.abs(p - center) - half_size
    return float(np.linalg.norm(np.maximum(q, 0.0)) + min(float(np.max(q)), 0.0))


def sx_capsule_dist(p: ca.SX, a: np.ndarray, b: np.ndarray, radius: float, eps: float = 1e-12) -> ca.SX:
    a_dm, u = ca.DM(a), np.asarray(b, float) - np.asarray(a, float)
    uu = float(np.dot(u, u))
    if uu <= 1e-18:
        return ca.sqrt(ca.sumsqr(p - a_dm) + eps) - float(np.sqrt(eps)) - float(radius)
    u_dm = ca.DM(u)
    t = ca.fmin(1.0, ca.fmax(0.0, ca.dot(p - a_dm, u_dm) / uu))
    return ca.sqrt(ca.sumsqr(p - (a_dm + t * u_dm)) + eps) - float(np.sqrt(eps)) - float(radius)


def np_capsule_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray, radius: float) -> float:
    u = np.asarray(b, float) - np.asarray(a, float)
    uu = float(np.dot(u, u))
    if uu <= 1e-18:
        return float(np.linalg.norm(p - a) - radius)
    return float(np.linalg.norm(p - (a + float(np.clip(np.dot(p - a, u) / uu, 0.0, 1.0)) * u)) - radius)


def sx_cylinder_dist(p: ca.SX, center_xy: np.ndarray, z_lo: float, z_hi: float, radius: float, eps: float = 1e-8) -> ca.SX:
    se = float(np.sqrt(eps))
    dr = ca.sqrt((p[0] - float(center_xy[0])) ** 2 + (p[1] - float(center_xy[1])) ** 2 + eps) - se - float(radius)
    dz = ca.fabs(p[2] - 0.5 * float(z_lo + z_hi)) - 0.5 * float(z_hi - z_lo)
    return ca.sqrt(ca.fmax(dr, 0.0) ** 2 + ca.fmax(dz, 0.0) ** 2 + eps) - se + ca.fmin(ca.fmax(dr, dz), 0.0)


def np_cylinder_dist(p: np.ndarray, center_xy: np.ndarray, z_lo: float, z_hi: float, radius: float) -> float:
    dr = float(np.hypot(p[0] - center_xy[0], p[1] - center_xy[1]) - radius)
    dz = float(abs(p[2] - 0.5 * (z_lo + z_hi)) - 0.5 * (z_hi - z_lo))
    return float(np.hypot(max(dr, 0.0), max(dz, 0.0)) + min(max(dr, dz), 0.0))


def mirror_sym_cost(q, v, r, pairs: list, mid_anti: list = ()):
    np_ = max(len(pairs), 1)
    sq = sum((q[r.iq[i]] - sgn * q[r.iq[j]]) ** 2 for i, j, sgn in pairs) / np_
    sv = sum((v[r.iv[i]] - sgn * v[r.iv[j]]) ** 2 for i, j, sgn in pairs) / np_
    if mid_anti:
        nm = max(len(mid_anti), 1)
        sq += sum(q[r.iq[i]] ** 2 for i in mid_anti) / nm
        sv += sum(v[r.iv[i]] ** 2 for i in mid_anti) / nm
    return sq, sv
