"""Clear a carried object's body obstruction without changing acquisition.

After an attributed native acquisition, allow bounded pelvis translation and
body-joint windows while keeping feet planted and the loaded source wrist
trajectories fixed in world space. Free-space wrists remain pose priors.
Preserve every finger motor command and the original scene/object track.
Measured fingers and an attributed nearby object-error scenario guide clearance
only; neither is a new object reference or success claim.
"""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation,Slerp
from .reference_diagnostics import RegisteredModel,digest
from .repair_reference_support import wrists
from .coupled_support_clearance import Problem
from .constrained_pickup_refinement import ConstrainedPickupProblem
from .native_tracking_clearance import NativeTrackingClearance
from .stance_lock import audit


def smooth(u):
    u=np.clip(u,0.,1.);return u*u*u*(10+u*(-15+6*u))


class SupportedCarryProblem(ConstrainedPickupProblem):
    def __init__(self,model,Q,O,names,first,scenario,output,commanded):
        Problem.__init__(self,model,Q,Q.copy(),O,names,wrists(model,Q,O,names))
        self.output_dir=output;self.edit_first_frame=first;self.edit_last_frame=len(Q)-1
        self.indices=np.r_[0,1,2,np.arange(7,36)];self.k=len(self.indices)
        self.joints=np.array([self.m.joint(n).id for n in names[:29]]);self.dofs=self.m.jnt_dofadr[self.joints]
        self.low=np.c_[Q[:,:3]-[.08,.08,.06],np.tile(self.m.jnt_range[self.joints,0],(len(Q),1))]
        self.high=np.c_[Q[:,:3]+[.08,.08,.04],np.tile(self.m.jnt_range[self.joints,1],(len(Q),1))]
        self.fingers=np.zeros(self.k,dtype=bool);self.active_variables=np.ones(self.k,dtype=bool)
        self.velocity_limit=np.r_[np.full(3,.3),np.full(29,7.2)];self.tracking_clearance=NativeTrackingClearance(self,scenario) if scenario else None
        self.wrist_cache={};self.opening,self.departure=model.clip['contact_release_evidence']['finger_opening_interval_frames']
        self.commanded=commanded;self.grasp=model.clip.get('retained_native_grasp');self.anchor_time=self.grasp['anchor_time_s'] if self.grasp else None
        self.dense_grasp=None
        if model.clip.get('grasp_motion_targets'):
            spec=model.clip['grasp_motion_targets'];assert digest(spec['path'])==spec['sha256'];self.dense_grasp=dict(np.load(spec['path']))
            metadata=json.loads(Path(spec['metadata']).read_text())
            contact_start=metadata.get('wrist_arrival_frame',metadata['grasp_frame'])
        else:contact_start=self.anchor_time*30 if self.anchor_time is not None else model.clip['contact_interval'][0]
        self.grasp_constraint_interval=(float(contact_start),float(self.opening))

    def requires_grasp_frame(self,i,u=0.):
        first,last=self.grasp_constraint_interval
        return first<=i+u<last

    def spatial(self,body,point=None):return Problem.spatial(self,body,point)
    def add_dense(self,Q):return Problem.add_dense(self,Q)
    def contact_pairs(self,i):return []
    def contact_frames(self,i):return []

    def pair_controllable(self,a,b,i=None,u=0.):
        if i is not None and not self.requires_grasp_frame(i,u):
            # User-approved hierarchy: free-space wrists are pose priors,
            # not immutable contacts. Arms can clear the scene/other arm while
            # fixed physical fingers still cannot alter their own geometry.
            return ConstrainedPickupProblem.pair_controllable(self,a,b,i,u)
        bodies=[self.m.body(self.m.geom_bodyid[g]).name for g in (a,b)]
        def hand(n):return any(n.startswith(s+'_hand_') or n in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in self.model.clip['active_hands'])
        # During loaded contact this stage preserves wrists and physical digit
        # geometry. It can move a hip away from a held hand,
        # but cannot repair hand/object or hand/hand intersections. Keep those
        # in independent audits and route them to the subsequent hand window.
        if ('demo_object' in bodies and any(hand(b) for b in bodies)) or all(hand(b) for b in bodies):return False
        # Once the object is released, a hand/hip obstruction belongs to the
        # hand-editable withdrawal layer. Holding the wrist fixed and repeatedly
        # moving a planted pelvis wastes the available redundancy. The contact
        # remains in the independent audit; this body stage cannot approve it.
        released=i is not None and i+u>=self.opening
        if released and all(self.model.kinds[g]=='robot' for g in [a,b]) and any(hand(b) for b in bodies):return False
        if any(hand(b) for b in bodies) and 'room' in [self.model.kinds[a],self.model.kinds[b]]:return False
        if self.model.kinds[a]!=self.model.kinds[b] and 'robot' in [self.model.kinds[a],self.model.kinds[b]]:return True
        return super().pair_controllable(a,b,i,u)

    def source_wrists(self,i,u):
        key=(i,u)
        if key not in self.wrist_cache:
            stamp=(i+u)/30
            if self.dense_grasp is not None:
                j=min(i+1,len(self.seed)-1);targets={}
                for side in self.model.clip['active_hands']:
                    b=self.m.body(side+'_wrist_yaw_link').id;p=(1-u)*self.dense_grasp[side+'_position_world'][i]+u*self.dense_grasp[side+'_position_world'][j]
                    B0=self.dense_grasp[side+'_rotation_world'][i];B1=self.dense_grasp[side+'_rotation_world'][j];B=Rotation.from_rotvec(u*Rotation.from_matrix(B1@B0.T).as_rotvec()).as_matrix()@B0
                    targets[b]=(self.model.R.T@(p-self.model.t),self.model.R.T@B)
                self.wrist_cache[key]=targets;return targets
            if u:Problem.dense_pose(self,self.commanded,i,u)
            else:self.model.pose(self.commanded[i],self.objects[i],self.names,collisions=False)
            targets={self.m.body(s+'_wrist_yaw_link').id:(self.d.xpos[self.m.body(s+'_wrist_yaw_link').id].copy(),self.d.xmat[self.m.body(s+'_wrist_yaw_link').id].reshape(3,3).copy()) for s in self.model.clip['active_hands']}
            already_released=self.grasp and self.grasp.get('release_transport_method') and stamp>=self.opening/30
            if self.grasp and stamp>self.anchor_time and not already_released:
                obj=(1-u)*self.objects[i]+u*self.objects[min(i+1,len(self.seed)-1)];basis=self.objrot(stamp).as_matrix();release=smooth((stamp-self.opening/30)/max((self.departure-self.opening)/30,1/30))
                for side,r in self.grasp['source_wrist_relation_to_reference_object'].items():
                    observed=self.grasp.get('observed_physical_wrist_object_relation')
                    if observed:
                        from .retain_acquired_grasp import blend_grasp_relation
                        r=blend_grasp_relation(r,observed[side],smooth((stamp-self.anchor_time)/self.grasp['grasp_relation_transition_s']))
                    b=self.m.body(side+'_wrist_yaw_link').id;p,B=targets[b]
                    desired=self.model.R.T@(obj[:3]+basis@np.array(r['position_object'])-self.model.t);want=self.model.R.T@basis@np.array(r['rotation_object'])
                    targets[b]=((1-release)*desired+release*p,Rotation.from_rotvec(release*Rotation.from_matrix(B@want.T).as_rotvec()).as_matrix()@want)
            self.wrist_cache[key]=targets
        return self.wrist_cache[key]

    def hard_task_rows(self,Q,first,last,jacobian=False):
        rows=[];size=(last-first)*self.k
        locations=[(i,0.) for i in range(first,last)]+[(i,u) for i in range(max(0,first-1),min(last,len(Q)-1)) for u in [.25,.5,.75]]
        for i,u in locations:
            targets=dict(self.anchor)
            if self.requires_grasp_frame(i,u):targets.update(self.source_wrists(i,u))
            if u:self.dense_pose(Q,i,u)
            else:self.model.pose(Q[i],self.objects[i],self.names,collisions=False)
            for b,(p,B) in targets.items():
                if jacobian:
                    P,A=self.spatial(b);J=np.vstack([100*P,-10*A]);block=np.zeros((6,size))
                    if first<=i<last:block[:,(i-first)*self.k:(i-first+1)*self.k]+=(1-u)*J
                    if u and first<=i+1<last:block[:,(i+1-first)*self.k:(i+2-first)*self.k]+=u*J
                    rows.append(block)
                else:rows.append(np.r_[100*(self.d.xpos[b]-p),10*Rotation.from_matrix(B@self.d.xmat[b].reshape(3,3).T).as_rotvec()])
        return np.vstack(rows) if jacobian else np.concatenate(rows)

    def restore_supported_targets(self,Q):
        """Make endpoint support/reach feasible before local clearance windows."""
        # Propagate the same rate constraints backward before causal IK. A
        # greedy supported pose can otherwise leave no admissible next pose
        # when the root's per-frame displacement bounds narrow later on.
        low=self.low.copy();high=self.high.copy();step=self.velocity_limit/30
        for i in range(len(Q)-2,self.edit_first_frame-1,-1):
            low[i]=np.maximum(low[i],low[i+1]-step)
            high[i]=np.minimum(high[i],high[i+1]+step)
        if not (low<=high).all():
            i,j=np.argwhere(low>high)[0]
            raise ValueError(f'Original support/rate bounds are infeasible at frame {i}, coordinate {self.indices[j]}')
        maximum_position=maximum_angle=0.
        for i in range(self.edit_first_frame,len(Q)):
            targets={**self.anchor,**self.source_wrists(i,0.)};prior=Q[i,self.indices].copy()
            lo=np.maximum(low[i],Q[i-1,self.indices]-step);hi=np.minimum(high[i],Q[i-1,self.indices]+step)
            if not (lo<hi).all():
                j=int(np.flatnonzero(lo>=hi)[0])
                raise ValueError(f'No positive-width supported IK interval at frame {i}, coordinate {self.indices[j]}: {lo[j]}..{hi[j]}')
            def value(v,jac=False):
                self.pose(v,i);out=[]
                for b,(p,B) in targets.items():
                    if jac:
                        P,A=self.spatial(b);out.extend([1000*P,-100*A])
                    else:out.extend([1000*(self.d.xpos[b]-p),100*Rotation.from_matrix(B@self.d.xmat[b].reshape(3,3).T).as_rotvec()])
                weight=np.r_[np.full(3,.1),np.full(29,.01)]
                out.append(np.diag(weight) if jac else weight*(v-prior));return np.vstack(out) if jac else np.concatenate(out)
            # The exact final supported pose can leave less than 2e-9 of
            # feasible width. A fixed inward epsilon then reverses the clip
            # bounds and creates an out-of-bounds seed. SciPy accepts endpoints
            # and performs its own strictly-feasible interior adjustment.
            fit=least_squares(value,np.clip(prior,lo,hi),jac=lambda v:value(v,True),bounds=(lo,hi),max_nfev=100,ftol=1e-10,xtol=1e-10,gtol=1e-10)
            Q[i,self.indices]=fit.x;value(fit.x)
            for b,(p,B) in targets.items():
                maximum_position=max(maximum_position,float(np.linalg.norm(self.d.xpos[b]-p)));maximum_angle=max(maximum_angle,float(Rotation.from_matrix(B@self.d.xmat[b].reshape(3,3).T).magnitude()))
            if i%30==0:print('SUPPORTED_TARGET_RESTORE',i,maximum_position,maximum_angle,flush=True)
        return Q,dict(maximum_support_or_wrist_position_error_m=maximum_position,maximum_orientation_error_rad=maximum_angle,scope='Endpoint feasibility seed, not a swept collision or pickup certificate')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ['assets','probe','output']:p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--clip',required=True);p.add_argument('--case-data',required=True)
    p.add_argument('--audit',type=Path,help='Task-passing audit required for a fresh revalidation trace distinct from the original grasp initializer')
    a=p.parse_args()
    bundle=json.loads(a.assets.read_text());refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());c=next(v for v in manifest['clips'] if v['clip']==a.clip)
    evidence=c.get('retained_native_grasp');anchor=evidence['anchor_time_s'] if evidence else None
    if evidence:assert evidence['acquisition_prefix_bitwise_preserved']
    raw_report=a.probe/'report.json';raw=json.loads(raw_report.read_text());assert raw['complete'] and not raw['policy_evaluated']
    case,=[v for v in raw['cases'] if v['clip']==a.clip and v['data']==a.case_data];file=a.probe/a.case_data;assert digest(file)==case['data_sha256']
    fresh_revalidation=None
    if evidence and digest(file)==evidence['source_data_sha256']:pass
    else:
        assert case['close_to_reference_during_lift_fraction']>=.8 and case['final_object_error_m']<.05,'Only a complete nearby carry may supply a full tracking scenario'
        if evidence:
            assert a.audit is not None,'A fresh carry needs its own task audit, not the original initializer identity'
            checked=json.loads(a.audit.read_text());assert checked['complete'] and checked['task_motion_screen_passed']
            assert checked['raw_data_sha256']==digest(file) and checked['raw_report_sha256']==digest(raw_report)
            assert case['reference_sha256']==c['reference_sha256']
            fresh_revalidation=dict(audit_sha256=digest(a.audit),raw_data_sha256=digest(file),original_grasp_initializer_sha256=evidence['source_data_sha256'])
    assert case['profile']['playback_rate']==1. and case['profile']['parameters'][6:]==[0.,0.]
    model=RegisteredModel(refs,c);clock,Q,O,names=model.load()
    native_assets=Path(raw['assets_path']);assert digest(native_assets)==raw['assets_sha256'];original_refs=Path(json.loads(native_assets.read_text())['reference_dir']);original_clip=next(v for v in json.loads((original_refs/'manifest.json').read_text())['clips'] if v['clip']==a.clip)
    original_file=original_refs/original_clip['reference'];assert digest(original_file)==case['reference_sha256']
    with np.load(original_file) as z:
        np.testing.assert_array_equal(clock,z['time']);np.testing.assert_array_equal(O,z['object_pose_wxyz']);motor=z['finger_joint_positions'].copy();commanded=np.c_[z['root_pose_wxyz'],z['body_joint_positions'],motor]
    with np.load(file) as z:
        t=z['time'].copy();actual=z['object_pose_wxyz'].copy();fingers=z['qpos'][:,36:].copy();forces=np.linalg.norm(z['object_hand_force'],axis=-1)
    contact=np.ones(len(t),dtype=bool)
    for side in c['active_hands']:contact&=forces[:,[j for j,n in enumerate(raw['contact_filter_bodies']) if n.startswith(side+'_')]].sum(-1)>.1
    acquired=np.flatnonzero(contact&(actual[:,2]-actual[0,2]>.01));assert len(acquired)>3
    if anchor is None:
        valid=contact&(actual[:,2]-actual[0,2]>.01);sustained=np.flatnonzero(np.convolve(valid.astype(int),np.ones(10,dtype=int),mode='valid')==10);assert len(sustained)
        anchor=float(t[sustained[0]])
    first=int(np.ceil(anchor*30))+1;anchor_index=int(np.argmin(abs(t-anchor)));assert abs(t[anchor_index]-anchor)<1e-6 and contact[anchor_index]
    opening,departure=c['contact_release_evidence']['finger_opening_interval_frames'];blend=smooth((clock-opening/30)/max((departure-opening)/30,1/30))
    measured=np.stack([np.interp(clock,t,fingers[:,j]) for j in range(14)],-1);physical=measured.copy();held=fingers[anchor_index]
    later=clock>anchor
    if evidence:physical[later]=(1-blend[later,None])*held+blend[later,None]*measured[later]
    Q[:,36:]=physical;source=Q.copy()
    # Use only the nearby acquisition prefix, never the later dropped object.
    sample_time=np.minimum(clock,anchor) if evidence and fresh_revalidation is None else clock;position=np.stack([np.interp(sample_time,t,actual[:,j]) for j in range(3)],-1)
    actual_rotation=Slerp(t,Rotation.from_quat(actual[:,[4,5,6,3]]))(sample_time)
    reference_position=np.stack([np.interp(sample_time,clock,O[:,j]) for j in range(3)],-1)
    reference_rotation=Slerp(clock,Rotation.from_quat(O[:,[4,5,6,3]]))(sample_time)
    error=position-reference_position;delta=(actual_rotation*reference_rotation.inv()).as_rotvec()
    if evidence:error*=1-blend[:,None];delta*=1-blend[:,None]
    assert np.linalg.norm(error,axis=1).max()<.05,'Do not use a remote/dropped object as a clearance scenario'
    a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir()
    scenario=a.output/'nearby_object_scenario.npz';np.savez(scenario,time=clock,finger_error=np.zeros_like(physical),finger_names=np.array(names[29:]),object_position_error_world=error,object_rotation_error_wxyz=Rotation.from_rotvec(delta).as_quat()[:,[3,0,1,2]])
    scenario_method=('Full nearby task-passing revalidation error trace, faded during release.' if fresh_revalidation else
                     'Measured nearby acquisition prefix; last safe error held through transport and faded during release.')
    spec=dict(path=str(scenario.resolve()),sha256=digest(scenario),source_reference_sha256=c['reference_sha256'],source_data=str(file.resolve()),source_data_sha256=digest(file),source_report_sha256=digest(raw_report),object_guard_until_s=0.,object_guard_after_s=1e9,method=scenario_method+' Never a changed object reference.')
    problem=SupportedCarryProblem(model,Q,O,names,first,spec,a.output,commanded);initial,initial_report=problem.restore_supported_targets(Q.copy());np.savez(a.output/'supported_target_seed.npz',time=clock,qpos=initial,object_pose_wxyz=O,joint_names=np.array(names));print('SUPPORTED_TARGETS_RESTORED',initial_report,flush=True)
    problem.add_dense(initial);problem.add_collisions(initial);history=[dict(supported_target_restoration=initial_report)];result=problem.refine_windows(initial.copy(),history)
    np.testing.assert_array_equal(result[:first],source[:first]);np.testing.assert_array_equal(result[:,3:7],source[:,3:7]);np.testing.assert_array_equal(result[:,36:],physical)
    metrics={};cases=[]
    for label,V in [('parent',source),('candidate',result)]:
        metrics[label]=audit(model,clock,V,O,names,True);path=states/(a.clip+'_'+label+'.npz');np.savez(path,time=clock,qpos=V,object_pose_wxyz=O,joint_names=np.array(names));cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=path.name,data_sha256=digest(path),kinematic_calibration=c['kinematic_calibration'],termination=['Supported body trajectory proposal; no physical pickup claim']))
    with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
    data.update(root_pose_wxyz=result[:,:7],body_joint_positions=result[:,7:36],finger_physical_joint_positions=physical,finger_joint_positions=motor)
    new=copy.deepcopy(manifest);revision=dict(method=__doc__,source_assets_sha256=digest(a.assets),source_case_sha256=digest(file),source_original_motor_reference=str(original_file.resolve()),source_original_motor_reference_sha256=digest(original_file),safe_anchor_time_s=anchor,first_edit_frame=first,root_displacement_bounds_m=[[-.08,-.08,-.06],[.08,.08,.04]],maximum_root_displacement_m=float(np.linalg.norm(result[:,:3]-source[:,:3],axis=1).max()),scene_and_object_fixed=True,original_native_motor_commands_bitwise_preserved=True,hand_profile=case['profile'],clearance_scenario=spec,training_gate_passed=False)
    revision['fresh_revalidation']=fresh_revalidation
    revision['error_scenario_scope']='Full nearby task-passing revalidation trace' if fresh_revalidation else 'Last safe acquired error held beyond the observed prefix'
    for v in new['clips']:
        target=outrefs/v['reference']
        if v['clip']!=a.clip:target.symlink_to((refs/v['reference']).resolve());continue
        np.savez(target,**data);v.update(reference_sha256=digest(target),supported_carry_revision=revision)
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));bundle['reference_dir']=str(outrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
    report=dict(complete=True,accepted=False,executable=False,method=__doc__,finished=time.time(),supported_carry_revision=revision,history=history,unresolved_immutable_contacts=problem.immutable_contacts,clips=[dict(clip=a.clip,metrics=metrics)])
    (a.output/'report.json').write_text(json.dumps(report,indent=2));print('SUPPORTED_CARRY_CLEARANCE',a.clip,revision['maximum_root_displacement_m'],metrics['candidate']['collision_240hz']['maximum_depth_m'],flush=True)


if __name__=='__main__':main()
