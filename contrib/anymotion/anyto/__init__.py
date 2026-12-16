"""AnyTO: pure-Python/CasADi R^3 x SO(3) multi-body, multi-contact symbolic trajectory optimization engine."""
import os as _os

# Avoid 32-thread OpenBLAS spin-wait contention inside MUMPS frontal BLAS-3 on single-task solves;
# multi-worker batch runners set these to '1' before importing anyto.
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    _os.environ.setdefault(_v, '4')

from .audit import (
    asset_fingerprints, audit_body_step, audit_contact_quality, audit_mujoco_penetration,
    audit_visual_clearance, dense_check, export_to_packet,
    mujoco_penetration_scan, pyramid_cone_viol, q_to_mj, tree_collision_pairs,
)
from .collocation import (
    add_hs_defects, alloc_body_vars, ballistic_flight_guess, default_ipopt_opts,
    run_ipopt_nlp, sample_coupled_250hz, sample_multiphase_250hz,
)
from .dynamics import BodyInertia, FrameSpec, G, JointSpec, RigidBodyTree
from .ik import set_joints, solve_pose_ik
from .math import (
    ENV_MARGIN, INF, INT_NODES, JERK_CAP, KS_BETA, MOTOR_KNEE, RES_BOX, RING_NODES, SA, SL, SV, TAU_MARGIN, VEL_MARGIN,
    align_quat_hemi, cone, eval_hermite_batch, eval_hermite_interval, eval_quad, fd_vel_acc, friction_cone_3d, friction_pyramid,
    huber_jerk, interp_q, jerk_sq, mirror_sym_cost, np_box_dist, np_capsule_dist, np_cylinder_dist,
    poly, quad, quat_dist_sq, quat_err, quat_mul_xyzw, ry_quat, ry_rz_quat, rz_ry_quat,
    sx_box_dist, sx_capsule_dist, sx_cylinder_dist, sx_ks_min,
)
from .nlp import NLP, jit_batch, jit_fn
from .refine import default_check_pairs, geom_distance_jacobian, refine_trajectory_mj
from .robot import EndEffector, Robot, load_robot_spec, mjcf_spheres

__all__ = [
    'BodyInertia', 'ENV_MARGIN', 'EndEffector', 'FrameSpec', 'G', 'INF', 'INT_NODES', 'JERK_CAP', 'JointSpec',
    'KS_BETA', 'MOTOR_KNEE', 'NLP', 'RES_BOX', 'RING_NODES', 'RigidBodyTree', 'Robot', 'SA', 'SL', 'SV', 'TAU_MARGIN', 'VEL_MARGIN',
    'add_hs_defects', 'align_quat_hemi', 'alloc_body_vars', 'asset_fingerprints', 'audit_body_step',
    'audit_contact_quality', 'audit_mujoco_penetration', 'audit_visual_clearance',
    'ballistic_flight_guess', 'cone', 'default_check_pairs',
    'default_ipopt_opts', 'dense_check', 'eval_hermite_batch', 'eval_hermite_interval', 'eval_quad', 'export_to_packet', 'fd_vel_acc',
    'friction_cone_3d', 'friction_pyramid', 'geom_distance_jacobian', 'huber_jerk', 'interp_q', 'jerk_sq', 'mirror_sym_cost', 'mjcf_spheres',
    'mujoco_penetration_scan', 'np_box_dist', 'np_capsule_dist', 'np_cylinder_dist', 'poly', 'pyramid_cone_viol',
    'q_to_mj', 'quad', 'quat_dist_sq', 'quat_err', 'quat_mul_xyzw', 'refine_trajectory_mj', 'run_ipopt_nlp', 'ry_quat', 'ry_rz_quat', 'rz_ry_quat',
    'sample_coupled_250hz', 'sample_multiphase_250hz', 'set_joints',
    'solve_pose_ik', 'sx_box_dist', 'sx_capsule_dist', 'sx_cylinder_dist', 'sx_ks_min', 'tree_collision_pairs',
]
