"""Preserve planted support while correcting active-arm/digit contact and rates.

Geometric contact evidence is not a force certificate. Root, waist, legs and
inactive arms remain exactly equal to the preceding support candidate.
"""
import numpy as np
import mujoco as mj
from scipy.sparse import diags,kron
from scipy.spatial.transform import Rotation
from .coupled_support_clearance import Problem,main
from .repair_reference_support import wrists
from .reference_diagnostics import digest


class ContactProblem(Problem):
    compare_seed=True
    rate_metadata=dict(body_velocity_rad_s=7.2,finger_velocity_rad_s=2.6,body_acceleration_rad_s2=220.,finger_acceleration_rad_s2=80.,hard_constraints=False)
    description='Hierarchical contact-preserving refinement with fixed lower-body support; active arm/fingers first, strongly regularized passive arm/waist only when a seed collision requires them. Calibrated native frames and independent clearance/rate audits. No dynamic certificate.'

    def __init__(self,model,parent,seed,objects,names,targets):
        super().__init__(model,parent,seed,objects,names,targets)
        active_sides=model.clip['active_hands'];extra_sides=set();waist=False;evidence=[]
        escalation=model.clip.get('constraint_hierarchy_failure')
        if escalation:
            assert digest(escalation['source_report'])==escalation['source_report_sha256']
            for hit in escalation['contacts']:
                for body in hit['bodies']:
                    for side in ['left','right']:
                        if side not in active_sides and body.startswith(side+'_') and any(k in body for k in ['shoulder','elbow','wrist','hand']):extra_sides.add(side)
                    if body=='torso_link' or body.startswith('waist_'):waist=True
                evidence.append(dict(**hit,evidence='Previously unresolved constraint, including native tracking scenario'))
        for i,row in enumerate(seed):
            model.pose(row,objects[i],names)
            for hit in model.collisions():
                if 'robot' not in hit['category']:continue
                for body in hit['bodies']:
                    for side in ['left','right']:
                        if side not in active_sides and body.startswith(side+'_') and any(k in body for k in ['shoulder','elbow','wrist','hand']):extra_sides.add(side);evidence.append(dict(frame=i,body=body,pair=hit['geoms'],depth_m=hit['depth_m']))
                    if body=='torso_link' or body.startswith('waist_'):waist=True;evidence.append(dict(frame=i,body=body,pair=hit['geoms'],depth_m=hit['depth_m']))
        release=model.clip.get('contact_release_evidence',{})
        semantic_return=release.get('neutral_pose_source')=='initial_reviewed_standing_pose'
        reach_failure=model.clip.get('arm_reach_failure_evidence')
        if reach_failure:
            assert digest(reach_failure['source_report'])==reach_failure['source_report_sha256']
        inherited_waist=any(n.startswith('waist_') for n in model.clip.get('local_repair_dofs',[]))
        waist=waist or semantic_return or bool(reach_failure) or inherited_waist
        selected=[i for i,n in enumerate(names) if (any(n.startswith(s+'_') for s in set(active_sides)|extra_sides) and any(p in n for p in ['shoulder','elbow','wrist','_hand_'])) or (waist and n.startswith('waist_'))]
        passive_only=getattr(self,'passive_only_scope',set())
        if passive_only:
            selected=[i for i,n in enumerate(names) if any(n.startswith(s+'_') for s in passive_only) and any(p in n for p in ['shoulder','elbow','wrist','_hand_'])]
        self.hierarchy_evidence=dict(passive_sides=sorted(extra_sides),waist_free=waist,inherited_waist_permission=inherited_waist,arm_reach_failure_evidence=reach_failure,constraint_hierarchy_failure=escalation,source_reviewed_neutral_return=semantic_return,triggering_collisions=evidence[:30],feet_and_leg_joints_fixed=True)
        if passive_only:
            self.hierarchy_evidence.update(passive_only_scope=sorted(passive_only),waist_free=False,reason='Exact native obstructions involve only an inactive arm; retain the demonstrated active grasp and torso bitwise')
        self.indices=7+np.array(selected);self.k=len(selected)
        self.joints=np.array([self.m.joint(names[i]).id for i in selected]);self.dofs=self.m.jnt_dofadr[self.joints]
        self.low=np.tile(self.m.jnt_range[self.joints,0],(len(seed),1));self.high=np.tile(self.m.jnt_range[self.joints,1],(len(seed),1))
        # These variables represent physical poses. Native soft target clamps
        # bound the motor command channel, not contact-deflected joint positions.
        # Applying command bounds here can exclude an actually measured legal
        # loaded pose. Motor exports/replays retain their existing clamps.
        from .native_hand_bounds import physical_bounds
        native=physical_bounds(model,[names[i] for i in selected])
        self.low=np.maximum(self.low,native[:,0]);self.high=np.minimum(self.high,native[:,1])
        self.fingers=np.array(['_hand_' in names[i] for i in selected])
        self.reg=np.array([.003 if '_hand_' in names[i] else .04 if 'shoulder' in names[i] else .015 if 'elbow' in names[i] else .006 for i in selected])
        self.active_variables=np.array([any(names[i].startswith(s+'_') for s in active_sides) for i in selected])
        self.reg[~self.active_variables]=.8
        self.targets=wrists(model,seed,objects,names)
        self.anchor={};self.features={};self.temporal=[];self.derivatives=[]
        for order,amount in [(1,.02),(2,.06),(3,.12)]:
            coeff=np.diff(np.eye(order+1),n=order,axis=0)[0]
            D=kron(diags(coeff,np.arange(order+1),shape=(len(seed)-order,len(seed))),diags(np.ones(self.k)),format='csr')
            self.temporal.append((D*amount,order))
            if order<3:self.derivatives.append(D*30**order)
        self.velocity_limit=np.where(self.fingers,2.6,7.2)
        self.acceleration_limit=np.where(self.fingers,80.,220.)
        self.rate_weights=[.2,.001]
        self.posture_target=self.seed[:,self.indices].copy();self.wrist_weight=2.;self.orientation_weight=.2;self.plan_guess=None
        self.contact_templates=[]
        spec=model.clip.get('grasp_motion_targets')
        if spec:
            assert digest(spec['path'])==spec['sha256']
            with np.load(spec['path']) as z:
                np.testing.assert_array_equal(z['time'],self.clock)
                self.plan_guess=z['initial_joint_guess'][:,self.indices-7].copy()
                self.posture_target[:,self.fingers]=z['finger_physical_target'][:,np.array(selected)[self.fingers]-29]
                if 'body_posture_target' in z:self.posture_target[:,~self.fingers]=z['body_posture_target'][:,np.array(selected)[~self.fingers]]
                for side in model.clip['active_hands']:
                    p=z[side+'_position_world'];B=z[side+'_rotation_world']
                    self.targets[side]=[(model.R.T@(point-model.t),model.R.T@rotation) for point,rotation in zip(p,B)]
            self.reg[self.fingers & self.active_variables]=.06;self.wrist_weight=20.;self.orientation_weight=.8
            from .native_grasp_contacts import extract
            self.contact_templates,self.contact_evidence=extract(model,names,spec)
            self.contact_start=self.contact_evidence['grasp_frame']
            self.contact_end=model.clip['contact_interval'][1]
            if release:self.contact_end=min(self.contact_end,release['finger_opening_interval_frames'][0]-1)
            self.object_axes=Rotation.from_quat(objects[:,[4,5,6,3]]).as_matrix()
        self.grasp_lock=model.clip.get('grasp_posture_lock')
        if self.grasp_lock:
            first,last=self.grasp_lock['interval_frames'];locked=np.array([names[j-7] in self.grasp_lock['joint_names'] for j in self.indices])
            self.grasp_locked_values=seed.copy()
            if self.grasp_lock.get('from_grasp_targets'):
                self.grasp_locked_values[:,self.indices[locked]]=self.posture_target[:,locked]
                self.wrist_weight=100.;self.orientation_weight=5.
            values=self.grasp_locked_values[first:last+1,self.indices[locked]]
            tolerance=max(2e-9,float(self.grasp_lock.get('tolerance_rad',0.)));assert tolerance<=.05
            self.low[first:last+1,locked]=np.maximum(self.low[first:last+1,locked],values-tolerance)
            self.high[first:last+1,locked]=np.minimum(self.high[first:last+1,locked],values+tolerance)
            self.posture_target[first:last+1,locked]=values
            # A future loaded-grasp bound also constrains the approach. Without
            # backward propagation, causal IK can choose an otherwise legal
            # preceding pose that cannot reach that bound in one video frame.
            # This is the same velocity constraint, applied before IK rather
            # than discovering incompatible bounds partway through the solve.
            step=self.velocity_limit/30
            for i in range(len(seed)-2,-1,-1):
                self.low[i]=np.maximum(self.low[i],self.low[i+1]-step)
                self.high[i]=np.minimum(self.high[i],self.high[i+1]+step)
            for i in range(1,len(seed)):
                self.low[i]=np.maximum(self.low[i],self.low[i-1]-step)
                self.high[i]=np.minimum(self.high[i],self.high[i-1]+step)
            if np.any(self.low>=self.high):
                frame,j=np.argwhere(self.low>=self.high)[0]
                raise ValueError(f'Grasp posture and joint/rate bounds conflict at frame {frame}: {names[self.indices[j]-7]}')
            if self.grasp_lock.get('object_relative_wrist') and not self.grasp_lock.get('from_grasp_targets'):
                prior=wrists(model,seed,objects,names)
                axes=Rotation.from_quat(objects[:,[4,5,6,3]]).as_matrix()
                for side,relative in self.grasp_lock['object_relative_wrist'].items():
                    for i in range(first,last+1):
                        u=np.clip((self.clock[i]-self.clock[first])/self.grasp_lock.get('transition_duration_s',.3),0.,1.);u=u*u*u*(10+u*(-15+6*u))
                        p,B=prior[side][i];world=objects[i,:3]+axes[i]@np.array(relative['position_object']);want=model.R.T@axes[i]@np.array(relative['rotation_object'])
                        desired=model.R.T@(world-model.t)
                        rotation=Rotation.from_rotvec(u*Rotation.from_matrix(want@B.T).as_rotvec()).as_matrix()@B
                        self.targets[side][i]=((1-u)*p+u*desired,rotation)
                self.wrist_weight=100.;self.orientation_weight=5.
                if self.grasp_lock.get('evidence',{}).get('relation_basis','').startswith('Native loaded wrist'):
                    # A newly measured grip replaces the prior geometric grip
                    # hypothesis. Keeping its old point/normal templates can
                    # pull the observed, load-bearing hand back to a different
                    # rail face while the wrist target asks it to stay loaded.
                    self.contact_templates=[]
                    self.measured_loaded_grip=True
                    self.contact_evidence=dict(method='Measured loaded wrist/object relation and retained reference fingers; obsolete grasp-patch hypothesis removed',source=self.grasp_lock['evidence'])

    def restore_locked_grasp(self,Q):
        if self.grasp_lock:
            first,last=self.grasp_lock['interval_frames'];cols=[7+j for j,n in enumerate(self.names) if n in self.grasp_lock['joint_names']]
            take=np.ix_(np.arange(first,last+1),cols);target=self.grasp_locked_values[take];tolerance=float(self.grasp_lock.get('tolerance_rad',0.))
            Q[take]=np.clip(Q[take],target-tolerance,target+tolerance) if tolerance else target
        return Q

    def contact_frames(self,i):
        if not self.contact_templates or i<self.contact_start or i>self.contact_end:return
        O=self.object_axes[i]
        for c in self.contact_templates:
            body=self.m.body(c['body']).id;B=self.d.xmat[body].reshape(3,3)
            point=self.d.xpos[body]+B@np.array(c['hand_point_body']);normal=B@np.array(c['normal_body'])
            expected_normal=self.model.R.T@O@np.array(c['normal_object'])
            expected_point=self.model.R.T@(self.objects[i,:3]+O@np.array(c['object_point'])-.00025*O@np.array(c['normal_object'])-self.model.t)
            P,A=self.spatial(body,point)
            yield point,normal,expected_point,expected_normal,P,A

    def required_digits(self,side):
        return [c['digit'] for c in self.contact_templates if c['side']==side] if self.contact_templates else ['thumb','index','middle']

    def contact_pairs(self,i):
        if getattr(self,'measured_loaded_grip',False):return []
        if i not in self.features:return []
        pairs=[]
        for side in self.model.clip['active_hands']:
            for digit in self.required_digits(side):
                hit=self.model.gaps(self.model.hands[side][digit])
                # An optimizer trial outside the 30 cm nearest-surface query
                # is a large contact violation, not a missing asset. Retain
                # real geometry and let constraints reject that proposal.
                if hit['pair'] is None:hit=self.model.gaps(self.model.hands[side][digit],distance_limit=10.)
                if hit['pair'] is None:raise ValueError('Missing contact geometry even in extended nearest-surface query')
                pairs.append(tuple(self.m.geom(name).id for name in hit['pair']))
        return pairs

    def spatial(self,body,point=None):
        P,A=np.zeros((2,3,self.m.nv))
        if point is None:mj.mj_jacBody(self.m,self.d,P,A,body)
        else:mj.mj_jac(self.m,self.d,P,A,point,body)
        return P[:,self.dofs],A[:,self.dofs]

    def add_dense(self,Q):
        first,last=self.model.clip['contact_interval'];self.features={}
        if self.contact_templates:last=min(last,self.contact_end)
        for i in range(first,last+1):
            if getattr(self,'measured_loaded_grip',False):continue
            self.model.pose(Q[i],self.objects[i],self.names,collisions=False)
            pairs=[]
            for side in self.model.clip['active_hands']:
                for digit in self.required_digits(side):
                    g=self.model.gaps(self.model.hands[side][digit])
                    if g['pair'] is None:raise ValueError('No object evidence for required digit contact')
                    pairs.append(tuple(self.m.geom(name).id for name in g['pair']))
            self.features[i]=pairs
        # Add the worst subframe per pair/interval, then rescan all 240 Hz
        # samples on every outer iteration. Retain all previous cuts. This
        # avoids thousands of redundant constraints on long contact patches;
        # the independent final audit still checks every sample and pair.
        before=len(self.dense);worst={}
        for step in range((len(Q)-1)*8+1):
            i=min(step//8,len(Q)-2);u=step/8-i;self.dense_pose(Q,i,u);mj.mj_collision(self.m,self.d)
            for c in self.d.contact:
                ga,gb=int(c.geom1),int(c.geom2)
                if c.dist>=-1e-6 or 'robot' not in [self.model.kinds[ga],self.model.kinds[gb]]:continue
                key=(i,ga,gb)
                if key not in worst or c.dist<worst[key][0]:worst[key]=(float(c.dist),float(u))
        for (i,ga,gb),(_,u) in worst.items():self.pairs.add((ga,gb));self.dense.add((i,u,ga,gb))
        return len(self.dense)-before

    def gap_gradient(self,ga,gb,distance_limit=.35):
        points=np.zeros(6);gap=mj.mj_geomDistance(self.m,self.d,ga,gb,distance_limit,points)
        grad=np.zeros(self.k)
        if abs(gap)>1e-9:
            n=(points[3:]-points[:3])/gap
            if n@(self.d.geom_xpos[gb]-self.d.geom_xpos[ga])<0:n=-n
            Pa,_=self.spatial(int(self.m.geom_bodyid[ga]),points[:3]);Pb,_=self.spatial(int(self.m.geom_bodyid[gb]),points[3:]);grad=n@(Pb-Pa)
        return gap,grad

    def value(self,v,i,jacobian=False):
        self.pose(v,i);rows=[];jac=[]
        for side in self.model.clip['active_hands']:
            b=self.m.body(side+'_wrist_yaw_link').id;p,B=self.targets[side][i];P,A=self.spatial(b)
            rows.extend([self.wrist_weight*(p-self.d.xpos[b]),self.orientation_weight*Rotation.from_matrix(B@self.d.xmat[b].reshape(3,3).T).as_rotvec()]);jac.extend([-self.wrist_weight*P,-self.orientation_weight*A])
        rows.append(self.reg*(v-self.posture_target[i]));jac.append(np.diag(self.reg))
        for ga,gb in sorted(self.pairs):
            gap,grad=self.gap_gradient(ga,gb);margin=self.margin(ga,gb)
            rows.append(np.array([100*min(0.,gap-margin)]));jac.append((100*grad if gap<margin else np.zeros(self.k))[None,:])
        for ga,gb in self.contact_pairs(i):
            gap,grad=self.gap_gradient(ga,gb,distance_limit=10.)
            rows.append(np.array([65*max(0.,gap-.001)]));jac.append((65*grad if gap>.001 else np.zeros(self.k))[None,:])
        from .native_grasp_contacts import skew
        for point,normal,target,want,P,A in self.contact_frames(i):
            # A contact patch can slide tangentially along the same surface.
            # Keep its normal and closure tight without pinning a digit to one
            # tiny mesh/frustum band from the static initialization.
            W=2*np.eye(3)+18*np.outer(want,want)
            rows.extend([W@(target-point),.18*(want-normal)])
            jac.extend([-W@P,.18*skew(normal)@A])
        return np.vstack(jac) if jacobian else np.concatenate(rows)

    def initialize_trajectory(self,Q,history):
        if self.plan_guess is not None:
            from scipy.optimize import least_squares
            for i in range(getattr(self,'edit_first_frame',0),getattr(self,'edit_last_frame',len(Q)-1)+1):
                guess=self.plan_guess[i].copy();guess[self.fingers]=self.posture_target[i,self.fingers]
                lo,hi=self.low[i].copy(),self.high[i].copy()
                choices=[guess]
                if i:
                    previous=Q[i-1,self.indices]
                    # Preserve a continuous IK branch instead of independently
                    # re-solving the redundant arm at every video timestamp.
                    step=self.velocity_limit/30
                    lo=np.maximum(lo,previous-step);hi=np.minimum(hi,previous+step)
                    choices=[previous,guess]
                # A rate envelope can meet a posture bound exactly. Eliminate
                # those fixed variables; least_squares requires strictly open
                # bound intervals for every variable it receives.
                rounding=16*np.finfo(float).eps*np.maximum(1.,np.maximum(abs(lo),abs(hi)))
                if np.any(hi-lo < -rounding):
                    j=np.flatnonzero(hi-lo < -rounding)[0]
                    raise ValueError(f'IK rate/posture conflict at frame {i}, {self.names[self.indices[j]-7]}: {lo[j]} > {hi[j]}')
                fixed=hi-lo<=rounding;free=~fixed;anchor=(lo+hi)/2
                def expand(v):
                    out=anchor.copy();out[free]=v;return out
                starts=[np.clip(v[free],lo[free],hi[free]) for v in choices]
                if free.any():
                    start=min(starts,key=lambda v:np.linalg.norm(self.value(expand(v),i)))
                    fit=least_squares(lambda v:self.value(expand(v),i),start,jac=lambda v:self.value(expand(v),i,True)[:,free],bounds=(lo[free],hi[free]),max_nfev=70,ftol=1e-9,xtol=1e-9,gtol=1e-9)
                    Q[i,self.indices]=expand(fit.x)
                else:Q[i,self.indices]=anchor
                if i%30==0:print('DENSE_GRASP_INITIALIZATION',i,len(Q),flush=True)
            self.parent=Q.copy();stage=getattr(self,'initialization_calls',0);self.initialization_calls=stage+1
            file=self.output_dir/('initialization_draft.npz' if stage==0 else f'initialization_draft_{stage+1}.npz')
            np.savez(file,time=self.clock,qpos=Q,object_pose_wxyz=self.objects,joint_names=np.array(self.names))
            self.last_initialization_file=file
            history.append(dict(dense_retarget_and_native_grip_initialization=True,path=str(file),sha256=digest(file),candidate_accepted=False))
        return Q

    def global_refine(self,Q,history):
        Q=self.initialize_trajectory(Q,history)
        return super().global_refine(Q,history)


if __name__=='__main__':main(ContactProblem)
