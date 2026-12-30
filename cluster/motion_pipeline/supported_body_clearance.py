"""Localize an attributed body-placement correction while keeping feet planted.

A previous constant placement can clear a carry obstruction but make a floor
reach infeasible. Retain its evidenced direction only around blocking contact
times, solve planted-foot leg IK, and preserve the original wrist world frames.
No finger, scene, object or clock edits. This component still needs full audits
and native replay; it does not repair a separate acquisition/release failure.
"""
import json
from pathlib import Path
import numpy as np
import mujoco as mj
import osqp
from scipy.sparse import eye,diags,csc_matrix
from .cartesian_body_clearance import CartesianBodyProblem
from .coupled_support_clearance import main
from .stance_lock import solve as leg_ik
from .reference_diagnostics import digest


class SupportedBodyProblem(CartesianBodyProblem):
    description=__doc__

    def global_refine(self,Q,history):
        source=Q.copy();evidence=self.model.clip['supported_body_placement_seed'];file=Path(evidence['path'])
        assert digest(file)==evidence['sha256'];prior=json.loads(file.read_text());placement=prior['coherent_root_placement'];assert placement['accepted']
        with np.load(prior['initialization']['path']) as z:
            assert digest(prior['initialization']['path'])==prior['initialization']['sha256']
            for k,v in [('time',self.clock),('qpos',source),('object_pose_wxyz',self.objects),('joint_names',self.names)]:np.testing.assert_array_equal(z[k],v)
        direction=np.array(placement['translation_world_m'])[:2]
        self.bad_intervals(Q)
        witnesses=set()
        for hit in self.immutable_contacts:
            a,b=[self.m.geom(n).id for n in hit['geoms']]
            if 'demo_object' in hit['bodies'] or self.fixed_hand_body_pair(a,b):witnesses.add((hit['frame'],hit['fraction'],a,b,hit.get('error_scenario_index',0)))
        witnesses=sorted(witnesses);assert witnesses,'No attributed immutable obstruction needs a body edit'

        def gap(row,offset):
            i,u,a,b,scenario=row;j=min(i+1,len(Q)-1);stamp=(i+u)/30
            pose=(1-u)*source[i]+u*source[j];pose[:2]+=offset;pose[3:7]=self.rootrot(stamp).as_quat()[[3,0,1,2]]
            obj=(1-u)*self.objects[i]+u*self.objects[j];obj[3:]=self.objrot(stamp).as_quat()[[3,0,1,2]]
            self.model.pose(pose,obj,self.names,collisions=False)
            if scenario:previous=self.tracking_clearance.apply(i,u)
            delta=self.model.R.T@np.r_[offset,0.]
            for side in self.model.clip['active_hands']:
                geoms=np.unique(np.concatenate(list(self.model.hands[side].values())))
                self.d.geom_xpos[geoms]-=delta
            value=float(mj.mj_geomDistance(self.m,self.d,a,b,.05,None))
            if scenario:self.tracking_clearance.restore(previous)
            return value

        margin=.003
        for scale in [1.25,1.5,2.]:
            delta=direction*scale
            if abs(delta).max()>.12:continue
            if min(gap(row,delta) for row in witnesses)>=margin-1e-6:break
        else:raise ValueError('Evidenced placement direction does not clear the blocking body contacts')
        grouped={}
        for row in witnesses:grouped.setdefault(row[0],[]).append(row)
        required=np.zeros(len(Q))
        for i,rows in grouped.items():
            lo,hi=0.,1.
            for _ in range(18):
                mid=(lo+hi)/2
                if min(gap(row,mid*delta) for row in rows)>=margin:hi=mid
                else:lo=mid
            required[i]=max(required[i],hi);required[min(i+1,len(Q)-1)]=max(required[min(i+1,len(Q)-1)],hi)
        n=len(Q);needed=np.flatnonzero(required>0);allowed=np.min(abs(np.arange(n)[:,None]-needed[None,:]),axis=1)<=15
        H=eye(n,format='csc')*.1
        for order,weight in [(1,1.),(2,100.),(3,1000.)]:
            coeff=np.diff(np.eye(order+1),n=order,axis=0)[0];D=diags(coeff,np.arange(order+1),shape=(n-order,n),format='csc');H+=weight*(D.T@D)
        qp=osqp.OSQP();qp.setup(P=csc_matrix(2*H),q=np.zeros(n),A=eye(n,format='csc'),l=required,u=allowed.astype(float),eps_abs=1e-8,eps_rel=1e-8,max_iter=20000,polishing=True,verbose=False)
        solution=qp.solve();assert solution.info.status.lower() in ['solved','solved inaccurate'],solution.info.status
        alpha=np.clip(solution.x,required,allowed.astype(float));offset=np.c_[alpha[:,None]*delta,np.zeros(n)]
        shifted=source.copy();shifted[:,:3]+=offset
        self.model.pose(source[0],self.objects[0],self.names,collisions=False)
        anchors={s:(self.d.xpos[b].copy(),self.d.xmat[b].reshape(3,3).copy()) for s,b in self.model.ankles.items()}
        Q,legs,foot_targets=leg_ik(self.model,self.clock,shifted,self.objects,self.names,anchors_override=anchors)
        Q[~allowed]=source[~allowed]
        self.seed=Q.copy();self.plan_guess=Q[:,self.indices].copy();Q=self.initialize_trajectory(Q,history)
        Q[:,36:]=source[:,36:];Q[~allowed]=source[~allowed]
        np.testing.assert_array_equal(Q[:,36:],source[:,36:]);np.testing.assert_array_equal(Q[~allowed],source[~allowed])
        path=self.output_dir/'supported_body_profile.npz';np.savez(path,time=self.clock,root_offset_world=offset,required_fraction=required,applied_fraction=alpha,allowed_frames=allowed)
        details=dict(method=__doc__,source_placement_report=str(file),source_report_sha256=digest(file),profile=str(path),profile_sha256=digest(path),scene_and_object_fixed=True,fingers_bitwise_fixed=True,outside_supported_interval_bitwise_fixed=True,source_reference_sha256=self.model.clip['reference_sha256'],placement_direction_world_m=np.r_[delta,0.].tolist(),maximum_root_displacement_m=float(np.linalg.norm(offset,axis=1).max()),maximum_root_speed_m_s=float(np.linalg.norm(np.diff(offset,axis=0)*30,axis=1).max()),maximum_root_acceleration_m_s2=float(np.linalg.norm(np.diff(offset,n=2,axis=0)*900,axis=1).max()),foot_targets=foot_targets,leg_ik_history=legs,leg_joint_names=[n for n in self.names if any(k in n for k in ['hip_','knee_','ankle_'])],constraint_margin_m=margin,blocking_witnesses=[dict(frame=i,fraction=u,geoms=[self.m.geom(a).name,self.m.geom(b).name],error_scenario_index=s) for i,u,a,b,s in witnesses],training_gate_passed=False)
        self.bad_intervals(Q)
        remaining=[hit for hit in self.immutable_contacts if 'demo_object' in hit['bodies'] or any('hand_' in b for b in hit['bodies'])]
        details['remaining_immutable_body_contact_count']=len(remaining)
        details['maximum_remaining_immutable_body_depth_m']=max([0.]+[hit['depth_m'] for hit in remaining])
        details['wrist_restore']=next((row for row in reversed(history) if row.get('cartesian_body_restore')),None)
        self.body_support_revision=details;self.model.clip['body_support_revision']=details
        history.append(dict(supported_body_revision=details));print('SUPPORTED_BODY_PROFILE',details['maximum_root_displacement_m'],details['maximum_root_speed_m_s'],flush=True)
        return Q


if __name__=='__main__':main(SupportedBodyProblem)
