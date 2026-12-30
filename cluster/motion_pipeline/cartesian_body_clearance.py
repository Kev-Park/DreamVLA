"""Clear a body obstruction without refitting an already measured grasp.

Use only after the ordinary arm-only clearance pass identifies an immutable
object/body obstruction. A constant supported XY placement is attributed by
the shared hierarchy. Preserve the physical finger trajectories exactly and
restore both active wrist world frames with arm IK. Scene, object and clock
stay fixed. This remains an unpromoted hypothesis requiring fresh native replay.
"""
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .polish_pickup_constraints import RobustPolishProblem
from .coupled_support_clearance import main


class CartesianBodyProblem(RobustPolishProblem):
    description = __doc__

    def __init__(self, *args):
        super().__init__(*args)
        self.frozen_fingers = self.seed[:, 36:].copy()
        release = self.model.clip.get('contact_release_evidence')
        self.preserve_until = release['finger_opening_interval_frames'][0] if release else len(self.seed)
        self.preserve_cartesian_hand_geometry = True
        # Old contact templates encode a previous grip hypothesis. Here the
        # measured wrist frames and complete physical fingers define the grip.
        self.contact_templates = []
        self.contact_evidence = dict(method='Preserve measured wrist frames and physical fingers; no new contact hypothesis')
        self.low[:self.preserve_until, self.fingers] = self.seed[:self.preserve_until, self.indices[self.fingers]] - 2e-9
        self.high[:self.preserve_until, self.fingers] = self.seed[:self.preserve_until, self.indices[self.fingers]] + 2e-9
        self.wrist_weight = 100.
        self.orientation_weight = 10.

    def solve(self):
        # A measured carry is already fitted. The generic initial whole-clip
        # fitting stage must never run before this preservation-only repair.
        history = []
        return self.global_refine(self.seed.copy(), history), history

    def fixed_hand_body_pair(self, a, b):
        bodies = [self.m.body(self.m.geom_bodyid[g]).name for g in (a,b)]
        def hand(n):
            return any(n.startswith(s+'_hand_') or n in [s+'_wrist_yaw_link', s+'_rubber_hand'] for s in self.model.clip['active_hands'])
        def fixed(n):
            return n == 'pelvis' or n.startswith('pelvis_') or any(k in n for k in ['hip_', 'knee_', 'ankle_'])
        return (hand(bodies[0]) and fixed(bodies[1])) or (hand(bodies[1]) and fixed(bodies[0]))

    def pair_controllable(self, a, b):
        if self.fixed_hand_body_pair(a,b):
            return False
        return super().pair_controllable(a,b)

    def initialize_trajectory(self, Q, history):
        if self.plan_guess is None:
            return super().initialize_trajectory(Q, history)
        arm = np.flatnonzero(~self.fingers)
        cols, dofs = self.indices[arm], self.dofs[arm]
        maximum_position, maximum_angle = 0., 0.
        for i in range(len(Q)):
            prior = Q[i, cols].copy()
            lower = np.maximum(self.low[i, arm], prior - .4)
            upper = np.minimum(self.high[i, arm], prior + .4)
            if i:
                width = self.velocity_limit[arm] / 30
                lower = np.maximum(lower, Q[i-1, cols] - width)
                upper = np.minimum(upper, Q[i-1, cols] + width)
            if np.any(lower >= upper):
                raise ValueError('Cartesian placement has incompatible continuity bounds')

            def value(v, jacobian=False):
                q = Q[i].copy(); q[cols] = v; q[36:] = self.frozen_fingers[i]
                self.model.pose(q, self.objects[i], self.names, collisions=False)
                rows = []
                for side in self.model.clip['active_hands']:
                    body = self.m.body(side + '_wrist_yaw_link').id
                    position, basis = self.targets[side][i]
                    if jacobian:
                        P, A = np.zeros((2, 3, self.m.nv))
                        mj.mj_jacBody(self.m, self.d, P, A, body)
                        rows.extend([100 * P[:, dofs], -10 * A[:, dofs]])
                    else:
                        rows.extend([100 * (self.d.xpos[body] - position),
                                     10 * Rotation.from_matrix(basis @ self.d.xmat[body].reshape(3,3).T).as_rotvec()])
                rows.append(.005 * np.eye(len(v)) if jacobian else .005 * (v-prior))
                return np.vstack(rows) if jacobian else np.concatenate(rows)

            fit = least_squares(value, np.clip(prior, lower+1e-9, upper-1e-9),
                                jac=lambda v: value(v, True), bounds=(lower, upper),
                                max_nfev=60, ftol=1e-10, xtol=1e-10, gtol=1e-10)
            Q[i, cols] = fit.x
            value(fit.x)
            for side in self.model.clip['active_hands']:
                body = self.m.body(side + '_wrist_yaw_link').id
                position, basis = self.targets[side][i]
                maximum_position = max(maximum_position, float(np.linalg.norm(self.d.xpos[body]-position)))
                maximum_angle = max(maximum_angle, float(Rotation.from_matrix(basis @ self.d.xmat[body].reshape(3,3).T).magnitude()))
            if i % 30 == 0:
                print('CARTESIAN_BODY_RESTORE', i, maximum_position, maximum_angle, flush=True)
        Q[:self.preserve_until, 36:] = self.frozen_fingers[:self.preserve_until]
        history.append(dict(cartesian_body_restore=True, physical_fingers_bitwise_fixed_until_frame=self.preserve_until,
                            maximum_wrist_target_error_m=maximum_position,
                            maximum_wrist_target_rotation_error_rad=maximum_angle,
                            requires_fresh_native_replay=True))
        self.plan_guess = None
        return Q

    def project_window(self, Q, *args, **kwargs):
        before = Q.copy()
        row = super().project_window(Q, *args, **kwargs)
        Q[:self.preserve_until, 36:] = self.frozen_fingers[:self.preserve_until]
        # Clearance repair must not silently sacrifice the load-bearing wrist
        # frames. Rejection stays explicit and the final audit may still fail.
        worst_position, worst_angle = 0., 0.
        for i in range(len(Q)):
            if i >= self.preserve_until or np.array_equal(before[i], Q[i]):
                continue
            self.model.pose(Q[i], self.objects[i], self.names, collisions=False)
            for side in self.model.clip['active_hands']:
                b = self.m.body(side+'_wrist_yaw_link').id
                p, B = self.targets[side][i]
                worst_position = max(worst_position, float(np.linalg.norm(self.d.xpos[b]-p)))
                worst_angle = max(worst_angle, float(Rotation.from_matrix(B @ self.d.xmat[b].reshape(3,3).T).magnitude()))
        row['cartesian_preservation'] = dict(position_error_m=worst_position, rotation_error_rad=worst_angle)
        if worst_position > .0005 or worst_angle > .005:
            Q[:] = before
            row.update(accepted=False, cartesian_preservation_rejected=True)
        return row

    def contact_pairs(self, i):
        return []

    def global_refine(self, Q, history):
        result = super().global_refine(Q, history)
        result[:self.preserve_until, 36:] = self.frozen_fingers[:self.preserve_until]
        np.testing.assert_array_equal(result[:self.preserve_until,36:], self.seed[:self.preserve_until,36:])
        return result


if __name__ == '__main__':
    main(CartesianBodyProblem)
