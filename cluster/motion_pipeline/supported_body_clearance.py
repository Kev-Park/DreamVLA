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
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .cartesian_body_clearance import CartesianBodyProblem
from .coupled_support_clearance import main
from .stance_lock import solve as leg_ik
from .reference_diagnostics import digest


class SupportedBodyProblem(CartesianBodyProblem):
    description=__doc__

    def global_refine(self,Q,history):
        source=Q.copy();evidence=self.model.clip.get('supported_body_placement_seed')
        if evidence:
            file=Path(evidence['path']);assert digest(file)==evidence['sha256'];prior=json.loads(file.read_text());placement=prior['coherent_root_placement'];assert placement['accepted']
            with np.load(prior['initialization']['path']) as z:
                assert digest(prior['initialization']['path'])==prior['initialization']['sha256']
                for k,v in [('time',self.clock),('qpos',source),('object_pose_wxyz',self.objects),('joint_names',self.names)]:np.testing.assert_array_equal(z[k],v)
            direction=np.array(placement['translation_world_m'])
        else:
            reference_failure=self.model.clip.get('supported_body_reference_failure')
            nominal=self.model.clip.get('supported_body_nominal_obstruction')
            if reference_failure:
                file=Path(reference_failure['path']);assert digest(file)==reference_failure['sha256'];prior=json.loads(file.read_text());assert prior['complete']
                with np.load(file.parent/'states'/(self.model.clip['clip']+'_candidate.npz')) as z:
                    np.testing.assert_array_equal(z['qpos'],source);np.testing.assert_array_equal(z['object_pose_wxyz'],self.objects)
                assert prior.get('unresolved_immutable_contacts'),'A nominal body edit requires an attributed failed arm-window obstruction'
                assert prior['clips'][0]['metrics']['candidate']['collision_240hz']['maximum_depth_m']>1e-6
            elif nominal:
                file=Path(nominal['path']);assert digest(file)==nominal['sha256'];prior=json.loads(file.read_text());assert prior['complete']
                restored=prior['rigid_grasp_restoration'];assert restored['fingers_bitwise_fixed'] and restored['root_bitwise_fixed']
                with np.load(file.parent/'states'/(self.model.clip['clip']+'_candidate.npz')) as z:np.testing.assert_array_equal(z['qpos'],source)
                assert prior['clips'][0]['metrics']['candidate']['collision_240hz']['maximum_depth_m']>1e-6
                # The arm-only restoration can itself be reach-limited. Query
                # the requested gripper geometry, then restore it with arm IK
                # after the supported root correction. Never preserve an
                # already compromised wrist as though it were the requested grip.
                lock=self.model.clip['grasp_posture_lock'];first,last=lock['interval_frames']
                for side,relative in lock['object_relative_wrist'].items():
                    for i in range(first,last+1):
                        u=np.clip((self.clock[i]-self.clock[first])/.3,0,1);u=u*u*u*(10+u*(-15+6*u))
                        p,B=self.targets[side][i];basis=self.objrot(self.clock[i]).as_matrix()
                        target=self.model.R.T@(self.objects[i,:3]+basis@np.array(relative['position_object'])-self.model.t)
                        want=self.model.R.T@basis@np.array(relative['rotation_object'])
                        self.targets[side][i]=((1-u)*p+u*target,Rotation.from_rotvec(u*Rotation.from_matrix(want@B.T).as_rotvec()).as_matrix()@B)
            else:
                assert self.tracking_clearance and self.tracking_clearance.object_error is not None,'A direct body edit needs an attributed measured object/body obstruction'
                file=Path(self.tracking_clearance.spec['source_data']).parent/'report.json';assert digest(file)==self.tracking_clearance.spec['source_report_sha256']
            direction=np.zeros(3)
        self.model.pose(source[0],self.objects[0],self.names,collisions=False)
        anchors={s:(self.d.xpos[b].copy(),self.d.xmat[b].reshape(3,3).copy()) for s,b in self.model.ankles.items()}
        leg_columns=np.array([7+j for j,n in enumerate(self.names) if any(k in n for k in ['hip_','knee_','ankle_'])])
        leg_joints=np.array([self.m.joint(self.names[j-7]).id for j in leg_columns]);leg_dofs=self.m.jnt_dofadr[leg_joints];leg_limits=self.m.jnt_range[leg_joints]
        self.bad_intervals(Q)
        witnesses=set()
        def support_pair(a,b):
            bodies=[self.m.body(self.m.geom_bodyid[g]).name for g in [a,b]]
            return all(n=='pelvis' or n.startswith('pelvis_') or any(k in n for k in ['hip_','knee_','ankle_']) for n in bodies)
        def required_margin(row):return .00025 if support_pair(row[2],row[3]) else .003
        for hit in self.immutable_contacts:
            a,b=[self.m.geom(n).id for n in hit['geoms']]
            if 'demo_object' in hit['bodies'] or self.fixed_hand_body_pair(a,b) or support_pair(a,b):witnesses.add((hit['frame'],hit['fraction'],a,b,hit.get('error_scenario_index',0)))
        failure=self.model.clip.get('supported_body_profile_failure')
        if failure:
            assert digest(failure['path'])==failure['sha256'];failed=json.loads(Path(failure['path']).read_text())
            with np.load(failed['initialization']['path']) as z:np.testing.assert_array_equal(z['qpos'],source)
            for hit in failed.get('unresolved_immutable_contacts',[]):
                a,b=[self.m.geom(n).id for n in hit['geoms']]
                if 'demo_object' in hit['bodies'] or self.fixed_hand_body_pair(a,b) or support_pair(a,b):witnesses.add((hit['frame'],hit['fraction'],a,b,hit.get('error_scenario_index',0)))
        witnesses=sorted(witnesses);assert witnesses,'No attributed immutable obstruction needs a body edit'
        pose_cache={};support_error_cache={}

        def gap(row,offset):
            i,u,a,b,scenario=row;j=min(i+1,len(Q)-1);stamp=(i+u)/30
            obj=(1-u)*self.objects[i]+u*self.objects[j];obj[3:]=self.objrot(stamp).as_quat()[[3,0,1,2]]
            key=(i,u,np.asarray(offset).tobytes())
            if key not in pose_cache:
                pose=(1-u)*source[i]+u*source[j];pose[:3]+=offset;pose[3:7]=self.rootrot(stamp).as_quat()[[3,0,1,2]]
                # Root shifts move knees through planted-leg IK. Ignoring that
                # motion can clear a hip while introducing a knee obstruction.
                for iteration in range(12):
                    self.model.pose(pose,obj,self.names,collisions=False);errors=[];jac=[]
                    for side,body in self.model.ankles.items():
                        p,B=anchors[side];P,A=np.zeros((2,3,self.m.nv));mj.mj_jacBody(self.m,self.d,P,A,body)
                        errors.extend([p-self.d.xpos[body],.1*Rotation.from_matrix(B@self.d.xmat[body].reshape(3,3).T).as_rotvec()]);jac.extend([P[:,leg_dofs],.1*A[:,leg_dofs]])
                    error=np.concatenate(errors)
                    if abs(error).max()<1e-8:break
                    step=np.linalg.lstsq(np.vstack(jac),error,rcond=1e-9)[0]
                    pose[leg_columns]=np.clip(pose[leg_columns]+np.clip(step,-.15,.15),leg_limits[:,0]+1e-9,leg_limits[:,1]-1e-9)
                self.model.pose(pose,obj,self.names,collisions=False)
                support_error=max(np.linalg.norm(anchors[s][0]-self.d.xpos[b]) for s,b in self.model.ankles.items())
                pose_cache[key]=pose.copy();support_error_cache[key]=float(support_error)
                if len(pose_cache)>4096:
                    pose_cache.clear();support_error_cache.clear();pose_cache[key]=pose.copy();support_error_cache[key]=float(support_error)
            pose=pose_cache[key]
            self.model.pose(pose,obj,self.names,collisions=False)
            if scenario:previous=self.tracking_clearance.apply(i,u)
            delta=self.model.R.T@offset
            for side in self.model.clip['active_hands']:
                geoms=np.unique(np.concatenate(list(self.model.hands[side].values())))
                if self.model.clip.get('supported_body_nominal_obstruction'):
                    wrist=self.m.body(side+'_wrist_yaw_link').id
                    p0,B0=self.targets[side][i];p1,B1=self.targets[side][j]
                    target=(1-u)*p0+u*p1;want=Rotation.from_rotvec(u*Rotation.from_matrix(B1@B0.T).as_rotvec()).as_matrix()@B0
                    transform=want@self.d.xmat[wrist].reshape(3,3).T
                    self.d.geom_xpos[geoms]=(self.d.geom_xpos[geoms]-self.d.xpos[wrist])@transform.T+target
                    self.d.geom_xmat[geoms]=(transform@self.d.geom_xmat[geoms].reshape(-1,3,3)).reshape(-1,9)
                else:self.d.geom_xpos[geoms]-=delta
            value=float(mj.mj_geomDistance(self.m,self.d,a,b,.05,None))
            if scenario:self.tracking_clearance.restore(previous)
            return value

        margin=.003
        def residual(v):
            rows=[]
            for row in witnesses:
                rows.extend([200*min(0.,gap(row,v)-required_margin(row)),200*max(0.,support_error_cache[(row[0],row[1],np.asarray(v).tobytes())]-1e-6)])
            return np.r_[rows,.1*v]
        def jacobian(v):
            return np.column_stack([(residual(v+np.eye(3)[j]*1e-5)-residual(v-np.eye(3)[j]*1e-5))/2e-5 for j in range(3)])
        fit=least_squares(residual,np.clip(direction*1.25,[-.119,-.119,-.019],[.119,.119,.019]),jac=jacobian,bounds=([-.12,-.12,-.02],[.12,.12,.02]),max_nfev=45,ftol=1e-9,xtol=1e-9,gtol=1e-9)
        delta=fit.x
        if min(gap(row,delta)-required_margin(row) for row in witnesses)<-1e-5:raise ValueError('Supported body-placement direction cannot clear the attributed contacts')
        required=np.zeros(len(Q))
        # The shared direction already clears every attributed witness with
        # planted-leg IK. Use that checked displacement throughout its blocking
        # interval, then smooth only its boundaries. Per-subframe bisection of
        # fractional shifts repeated the same expensive leg IK thousands of
        # times and saved only fractions of a millimeter. This conservative
        # profile still requires the independent complete support/contact audit.
        for i,*_ in witnesses:
            required[i]=1.;required[min(i+1,len(Q)-1)]=1.
        n=len(Q);needed=np.flatnonzero(required>0);allowed=np.min(abs(np.arange(n)[:,None]-needed[None,:]),axis=1)<=15
        H=eye(n,format='csc')*.1
        for order,weight in [(1,1.),(2,100.),(3,1000.)]:
            coeff=np.diff(np.eye(order+1),n=order,axis=0)[0];D=diags(coeff,np.arange(order+1),shape=(n-order,n),format='csc');H+=weight*(D.T@D)
        qp=osqp.OSQP();qp.setup(P=csc_matrix(2*H),q=np.zeros(n),A=eye(n,format='csc'),l=required,u=allowed.astype(float),eps_abs=1e-8,eps_rel=1e-8,max_iter=20000,polishing=True,verbose=False)
        solution=qp.solve();assert solution.info.status.lower() in ['solved','solved inaccurate'],solution.info.status
        alpha=np.clip(solution.x,required,allowed.astype(float));offset=alpha[:,None]*delta
        shifted=source.copy();shifted[:,:3]+=offset
        Q,legs,foot_targets=leg_ik(self.model,self.clock,shifted,self.objects,self.names,anchors_override=anchors)
        Q[~allowed]=source[~allowed]
        self.seed=Q.copy();self.plan_guess=Q[:,self.indices].copy();Q=self.initialize_trajectory(Q,history)
        Q[:,36:]=source[:,36:];Q[~allowed]=source[~allowed]
        np.testing.assert_array_equal(Q[:,36:],source[:,36:]);np.testing.assert_array_equal(Q[~allowed],source[~allowed])
        path=self.output_dir/'supported_body_profile.npz';np.savez(path,time=self.clock,root_offset_world=offset,required_fraction=required,applied_fraction=alpha,allowed_frames=allowed)
        details=dict(method=__doc__,profile_rule='Full checked displacement at all blocking frames; minimum-energy smooth boundaries, without per-frame fractional-shift minimization',source_placement_report=str(file),source_report_sha256=digest(file),profile=str(path),profile_sha256=digest(path),scene_and_object_fixed=True,fingers_bitwise_fixed=True,outside_supported_interval_bitwise_fixed=True,source_reference_sha256=self.model.clip['reference_sha256'],placement_direction_world_m=delta.tolist(),support_aware_direction_evaluations=fit.nfev,maximum_root_displacement_m=float(np.linalg.norm(offset,axis=1).max()),maximum_root_speed_m_s=float(np.linalg.norm(np.diff(offset,axis=0)*30,axis=1).max()),maximum_root_acceleration_m_s2=float(np.linalg.norm(np.diff(offset,n=2,axis=0)*900,axis=1).max()),foot_targets=foot_targets,leg_ik_history=legs,leg_joint_names=[n for n in self.names if any(k in n for k in ['hip_','knee_','ankle_'])],constraint_margin_m=margin,blocking_witnesses=[dict(frame=i,fraction=u,geoms=[self.m.geom(a).name,self.m.geom(b).name],error_scenario_index=s) for i,u,a,b,s in witnesses],training_gate_passed=False)
        self.bad_intervals(Q)
        remaining=[hit for hit in self.immutable_contacts if 'demo_object' in hit['bodies'] or any('hand_' in b for b in hit['bodies'])]
        details['remaining_immutable_body_contact_count']=len(remaining)
        details['support_pair_margin_m']=.00025
        details['maximum_remaining_immutable_body_depth_m']=max([0.]+[hit['depth_m'] for hit in remaining])
        details['wrist_restore']=next((row for row in reversed(history) if row.get('cartesian_body_restore')),None)
        self.body_support_revision=details;self.model.clip['body_support_revision']=details
        history.append(dict(supported_body_revision=details));print('SUPPORTED_BODY_PROFILE',details['maximum_root_displacement_m'],details['maximum_root_speed_m_s'],flush=True)
        return Q


if __name__=='__main__':main(SupportedBodyProblem)
