"""Generic whole-body pose IK helpers built on scipy.optimize.least_squares."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from .math import align_quat_hemi


def set_joints(robot, q: np.ndarray, specs, *, sym: bool = False, clip_margin: float | None = None) -> np.ndarray:
    if sym:
        for side, sgn in (('left', +1.0), ('right', -1.0)):
            for item in specs:
                jn, val, use_sgn = (item[0], item[1], item[2]) if len(item) == 3 else (item[0], item[1], False)
                q[robot.iq[robot.names.index(f'{side}_{jn}')]] = sgn * val if use_sgn else val
    else:
        for jn, val in specs:
            q[robot.iq[robot.names.index(jn)]] = val
    if clip_margin is not None:
        q[robot.iq] = np.clip(q[robot.iq], robot.qlo + clip_margin, robot.qhi - clip_margin)
    return q


def solve_pose_ik(robot, q_seed: np.ndarray, res_fn, *, p_ref: np.ndarray | None = None, R_ref: Rot | None = None,
                  dp_lb=(-0.30, -0.30, -0.30), dp_ub=(0.30, 0.30, 0.30),
                  dr_lb=(-0.40, -0.40, -0.40), dr_ub=(0.40, 0.40, 0.40),
                  pos_box=None, rot_box=None, q_margin: float = 0.01, max_nfev: int = 300,
                  ftol: float = 1e-8, xtol: float = 1e-8, align_quat: np.ndarray | bool | None = None) -> np.ndarray:
    if pos_box is not None:
        dp_lb, dp_ub = pos_box
    if rot_box is not None:
        dr_lb, dr_ub = rot_box
    p_base = np.asarray(q_seed[:3] if p_ref is None else p_ref, float)
    R_base = Rot.from_quat(q_seed[3:7]) if R_ref is None else R_ref

    def unpack(z):
        q = q_seed.copy()
        q[:3] = p_base + z[:3]
        q[3:7] = (R_base * Rot.from_rotvec(z[3:6])).as_quat()
        q[robot.iq] = z[6:]
        return q

    lb = np.concatenate((np.asarray(dp_lb, float), np.asarray(dr_lb, float), robot.qlo + q_margin))
    ub = np.concatenate((np.asarray(dp_ub, float), np.asarray(dr_ub, float), robot.qhi - q_margin))
    sol = least_squares(
        lambda z: res_fn(unpack(z), z),
        np.clip(np.concatenate(([0.0] * 6, q_seed[robot.iq])), lb, ub),
        bounds=(lb, ub), max_nfev=max_nfev, ftol=ftol, xtol=xtol,
    )
    q_out = unpack(sol.x)
    if align_quat is True:
        return align_quat_hemi(q_out)
    if align_quat is not None and align_quat is not False:
        return align_quat_hemi(q_out, np.asarray(align_quat, float))
    return q_out
