"""Clear a body obstruction without refitting an already measured grasp.

Use only after the ordinary arm-only clearance pass identifies an immutable
object/body obstruction. A constant supported XY placement is attributed by
the shared hierarchy. Preserve the physical finger trajectories exactly and
restore both active wrist world frames with arm IK. Scene, object and clock
stay fixed. This remains an unpromoted hypothesis requiring fresh native replay.
"""
import numpy as np
import mujoco as mj
import json
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .polish_pickup_constraints import RobustPolishProblem
from .coupled_support_clearance import main
from .reference_diagnostics import digest


def add_interpolated_wrist_intervals(problem,Q,bad,worst):
    """Select wrist interpolation failures even without a collision event."""
    maximum_position=maximum_angle=0.
    for i in range(problem.preserve_first,min(problem.preserve_until,len(Q)-1)):
        for u in [.25,.5,.75]:
            problem.dense_pose(Q,i,u)
            for side in problem.model.clip['active_hands']:
                b=problem.m.body(side+'_wrist_yaw_link').id;p,B=problem.interpolated_grasp_target(side,i,u)
                position=float(np.linalg.norm(problem.d.xpos[b]-p));angle=float(Rotation.from_matrix(B@problem.d.xmat[b].reshape(3,3).T).magnitude())
                maximum_position=max(maximum_position,position);maximum_angle=max(maximum_angle,angle)
                excess=max(position-.0001,.1*(angle-.001))
                if excess>1e-6 and problem.time_editable(i,u):
                    bad[i]=max(bad.get(i,0.),excess);problem.actionable_bad[i]=max(problem.actionable_bad.get(i,0.),excess)
                    problem.actionable_depth=max(problem.actionable_depth,excess);problem.critical_locations.add((i,u))
    problem.interpolated_grasp_tracking=dict(maximum_position_error_m=maximum_position,maximum_orientation_error_rad=maximum_angle,scope='Quarter-frame wrist/object-relative preservation; no change to independent collision or physics gates')
    return bad,worst


class CartesianBodyProblem(RobustPolishProblem):
    description = __doc__

    def __init__(self, *args):
        super().__init__(*args)
        self.frozen_fingers = self.seed[:, 36:].copy()
        release = self.model.clip.get('contact_release_evidence')
        self.preserve_first = self.model.clip['contact_interval'][0]
        # A historical proximity interval can begin after the visible lift.
        # Preserve an already working grip from observed object transport,
        # rather than letting a clearance pass alter early loaded poses.
        rest=np.median(self.objects[:min(15,len(self.objects)),:3],axis=0)
        moving=np.flatnonzero(np.linalg.norm(self.objects[:,:3]-rest,axis=1)>.008)
        if len(moving):self.preserve_first=min(self.preserve_first,int(moving[0]))
        self.preserve_until = release['finger_opening_interval_frames'][0] if release else len(self.seed)
        self.preserve_cartesian_hand_geometry = True
        self.load_bearing_fingers=np.array([any(n.startswith(s+'_') for s in self.model.clip['active_hands']) for n in self.names[29:]])
        loads={}
        if self.tracking_clearance:
            spec=self.tracking_clearance.spec;source=Path(spec['source_data'])
            assert digest(source)==spec['source_data_sha256']
            raw=json.loads((source.parent/'report.json').read_text())
            assert digest(source.parent/'report.json')==spec['source_report_sha256']
            with np.load(source) as z:
                take=(z['time']>=self.preserve_first/30)&(z['time']<self.preserve_until/30)
                take &= z['reference_object'][:,2]-z['reference_object'][0,2]>.01
                forces=np.linalg.norm(z['object_robot_force'][take],axis=-1)
            self.load_bearing_fingers[:]=False
            for side in self.model.clip['active_hands']:
                loads[side]={}
                for digit in ['thumb','index','middle']:
                    ids=[j for j,n in enumerate(raw['robot_contact_filter_bodies']) if n.startswith(side+'_hand_'+digit+'_')]
                    loads[side][digit]=float(np.median(forces[:,ids].sum(-1)))
                for digit,force in loads[side].items():
                    if force>max(.1,.1*max(loads[side].values())):
                        for j,n in enumerate(self.names[29:]):
                            if n.startswith(side+'_hand_'+digit+'_'):self.load_bearing_fingers[j]=True
            assert self.load_bearing_fingers.any(),'No measured load-bearing finger to preserve'
        # Old contact templates encode a previous grip hypothesis. Here the
        # measured wrist frames and complete physical fingers define the grip.
        self.contact_templates = []
        self.contact_evidence = dict(method='Preserve measured wrist frames and physical fingers; no new contact hypothesis')
        locked=np.array([j>=36 and self.load_bearing_fingers[j-36] for j in self.indices])
        self.locked_slice=np.ix_(np.arange(self.preserve_first,self.preserve_until),36+np.flatnonzero(self.load_bearing_fingers))
        self.low[self.preserve_first:self.preserve_until, locked] = self.seed[self.preserve_first:self.preserve_until, self.indices[locked]] - 2e-9
        self.high[self.preserve_first:self.preserve_until, locked] = self.seed[self.preserve_first:self.preserve_until, self.indices[locked]] + 2e-9
        self.preservation_evidence=dict(first_frame=self.preserve_first,last_exclusive_frame=self.preserve_until,load_bearing_joint_names=[n for n,keep in zip(self.names[29:],self.load_bearing_fingers) if keep],median_digit_load_N=loads)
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

    def pair_controllable(self, a, b, i=None, u=0.):
        # A loaded wrist is preserved only during the carry. After opening,
        # an arm/finger withdrawal can clear its hip without moving the body.
        preserving=i is None or self.preserve_first<=i+u<self.preserve_until
        if preserving and self.preserved_load_contact(a,b):
            return False
        if preserving and self.fixed_hand_body_pair(a,b):
            return False
        return super().pair_controllable(a,b,i,u)

    def preserved_load_contact(self,a,b):
        """Fixed wrist/digit versus object geometry cannot be repaired by IK.

        Keep these contacts in the independent collision audit. This only
        prevents spending clearance iterations on an invariant measured grip;
        excessive physical penetration still rejects the pickup.
        """
        bodies=[self.m.body(self.m.geom_bodyid[g]).name for g in (a,b)]
        if 'demo_object' not in bodies:return False
        body=next(n for n in bodies if n!='demo_object')
        for side in self.model.clip['active_hands']:
            if body in [side+'_wrist_yaw_link',side+'_rubber_hand']:return True
            for digit in ['thumb','index','middle']:
                prefix=side+'_hand_'+digit+'_'
                locked=[v for n,v in zip(self.names[29:],self.load_bearing_fingers) if n.startswith(prefix)]
                if body.startswith(prefix) and locked and all(locked):return True
        return False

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
        Q[self.locked_slice] = self.seed[self.locked_slice]
        history.append(dict(cartesian_body_restore=True, preservation=self.preservation_evidence,
                            maximum_wrist_target_error_m=maximum_position,
                            maximum_wrist_target_rotation_error_rad=maximum_angle,
                            requires_fresh_native_replay=True))
        stage=getattr(self,'cartesian_pass',0);self.cartesian_pass=stage+1
        file=self.output_dir/f'cartesian_placement_pass_{stage}.npz'
        np.savez(file,time=self.clock,qpos=Q,object_pose_wxyz=self.objects,joint_names=np.array(self.names))
        self.last_initialization_file=file
        history[-1].update(state=str(file),state_sha256=digest(file))
        self.plan_guess = None
        return Q

    def project_window(self, Q, *args, **kwargs):
        before = Q.copy()
        row = super().project_window(Q, *args, **kwargs)
        Q[self.locked_slice] = self.seed[self.locked_slice]
        # Clearance repair must not silently sacrifice the load-bearing wrist
        # frames. Rejection stays explicit and the final audit may still fail.
        worst_position, worst_angle, position_increase, angle_increase = 0., 0., 0., 0.
        for i in range(len(Q)):
            if not self.preserve_first<=i<self.preserve_until or np.array_equal(before[i], Q[i]):
                continue
            self.model.pose(Q[i], self.objects[i], self.names, collisions=False)
            for side in self.model.clip['active_hands']:
                b = self.m.body(side+'_wrist_yaw_link').id
                p, B = self.targets[side][i]
                error=float(np.linalg.norm(self.d.xpos[b]-p));angle=float(Rotation.from_matrix(B @ self.d.xmat[b].reshape(3,3).T).magnitude())
                worst_position=max(worst_position,error);worst_angle=max(worst_angle,angle)
                self.model.pose(before[i], self.objects[i], self.names, collisions=False)
                position_increase=max(position_increase,error-float(np.linalg.norm(self.d.xpos[b]-p)))
                angle_increase=max(angle_increase,angle-float(Rotation.from_matrix(B @ self.d.xmat[b].reshape(3,3).T).magnitude()))
                self.model.pose(Q[i], self.objects[i], self.names, collisions=False)
        row['cartesian_preservation'] = dict(position_error_m=worst_position, rotation_error_rad=worst_angle)
        if (worst_position > .0005 and position_increase > .00005) or (worst_angle > .005 and angle_increase > .0005):
            Q[:] = before
            row.update(accepted=False, cartesian_preservation_rejected=True)
        return row

    def contact_pairs(self, i):
        return []

    def interpolated_grasp_target(self,side,i,u):
        if not u:return self.targets[side][i]
        j=min(i+1,len(self.seed)-1)
        obj0=Rotation.from_quat(self.objects[i,[4,5,6,3]]).as_matrix()
        obj1=Rotation.from_quat(self.objects[j,[4,5,6,3]]).as_matrix()
        p0,B0=self.targets[side][i];p1,B1=self.targets[side][j]
        rel0=obj0.T@(self.model.R@p0+self.model.t-self.objects[i,:3]);rel1=obj1.T@(self.model.R@p1+self.model.t-self.objects[j,:3])
        A0=obj0.T@self.model.R@B0;A1=obj1.T@self.model.R@B1
        A=Rotation.from_rotvec(u*Rotation.from_matrix(A1@A0.T).as_rotvec()).as_matrix()@A0
        obj=self.objrot((i+u)/30).as_matrix();center=(1-u)*self.objects[i,:3]+u*self.objects[j,:3]
        return self.model.R.T@(center+obj@((1-u)*rel0+u*rel1)-self.model.t),self.model.R.T@obj@A

    def bad_intervals(self,Q):
        bad,worst=super().bad_intervals(Q)
        # Accurate video-frame IK does not imply accurate joint interpolation.
        # A fixed loaded grasp must remain object-relative between frames too.
        return add_interpolated_wrist_intervals(self,Q,bad,worst)

    def hard_task_rows(self,Q,first,last,jacobian=False):
        rows=[];size=(last-first)*self.k
        locations=[(i,0.) for i in range(max(first,self.preserve_first),min(last,self.preserve_until))]
        locations +=[(i,u) for i in range(max(first-1,self.preserve_first),min(last,self.preserve_until,len(Q)-1)) for u in [.25,.5,.75]]
        for i,u in locations:
            if u:self.dense_pose(Q,i,u)
            else:self.model.pose(Q[i],self.objects[i],self.names,collisions=False)
            for side in self.model.clip['active_hands']:
                body=self.m.body(side+'_wrist_yaw_link').id;p,B=self.interpolated_grasp_target(side,i,u)
                if jacobian:
                    P,A=self.spatial(body);block=np.zeros((6,size));J=np.vstack([100*P,-10*A])
                    if first<=i<last:block[:,(i-first)*self.k:(i-first+1)*self.k]+=(1-u)*J
                    if u and first<=i+1<last:block[:,(i+1-first)*self.k:(i+2-first)*self.k]+=u*J
                    rows.append(block)
                else:rows.append(np.r_[100*(self.d.xpos[body]-p),10*Rotation.from_matrix(B@self.d.xmat[body].reshape(3,3).T).as_rotvec()])
        return np.vstack(rows) if jacobian and rows else np.concatenate(rows) if rows else np.zeros((0,size)) if jacobian else np.zeros(0)

    def global_refine(self, Q, history):
        self.add_dense(Q);self.add_collisions(Q)
        # Clearing one hip can reveal a neighboring lower-body obstruction.
        # Re-scan the complete geometry and re-use the attributed minimum-shift
        # hierarchy rather than deleting that newly discovered witness.
        for attempt in range(3):
            self.bad_intervals(Q)
            if not any('demo_object' in hit['bodies'] or any('hand_' in b for b in hit['bodies']) for hit in self.immutable_contacts):break
            from .coherent_pickup_placement import refine
            Q,placement=refine(self,Q,history)
            if not placement.get('accepted'):break
            if hasattr(self,'placement_attempt'):
                previous=np.array(self.placement_attempt['translation_world_m'])
                placement['translation_world_m']=(previous+np.array(placement['translation_world_m'])).tolist()
            self.placement_attempt=placement
        result = self.refine_windows(Q.copy(),history)
        result[self.locked_slice] = self.seed[self.locked_slice]
        np.testing.assert_array_equal(result[self.locked_slice], self.seed[self.locked_slice])
        return result


if __name__ == '__main__':
    main(CartesianBodyProblem)
