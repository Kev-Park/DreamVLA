"""Offline predictive arm projection against measured object/finger geometry.

This observes simulator state only to synthesize a reference. It cannot qualify
a pickup or change a policy. Freeze the recorded body targets, then replay them
without this feedback. Object poses, finger drives, root, legs and waist remain
outside this projector's control.
"""
from pathlib import Path
import numpy as np
import mujoco as mj
import torch
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from reference_diagnostics import RegisteredModel


def project_step(prior,low,high,A,rhs):
    """Bounded, pose-retaining numerical proposal; independent checks follow."""
    prior=np.clip(np.asarray(prior,float),low,high)
    if not len(A):return np.clip(.8*prior,low,high),True
    result=minimize(lambda x:.5*(x@x)+2.*np.sum((x-prior)**2),prior,
        jac=lambda x:x+4.*(x-prior),bounds=list(zip(low,high)),
        constraints=[dict(type='ineq',fun=lambda x:A@x-rhs,jac=lambda x:A)],
        method='SLSQP',options=dict(maxiter=24,ftol=1.e-9))
    value=np.clip(result.x,low,high)
    return value,bool(result.success and np.min(A@value-rhs)>=-1.e-6)


class CollisionFeedback:
    def __init__(self,env,robot,manifest,assets,profiles,assignment,body_names,body_ids):
        self.env,self.robot=env,robot
        self.margin=np.array([p.get('diagnostic_collision_projection_margin_m',0.) for p in profiles])
        assert ((self.margin>=0)&(self.margin<=.0025)).all()
        self.gain=torch.as_tensor(self.margin>0,device=env.device,dtype=torch.float32)
        self.lifted=torch.zeros_like(self.gain);self.previous=None;self.contact_ticks={};self.height={}
        refs=Path(assets['reference_dir']);self.entries={}
        for eid in np.flatnonzero(self.margin>0):
            c=manifest['clips'][int(assignment[eid])];model=RegisteredModel(refs,c)
            _,_,objects,names=model.load();self.height[eid]=float(np.median(objects[:min(15,len(objects)),2]));self.contact_ticks[eid]=0
            cols=np.array([j for j,n in enumerate(body_names) if any(n.startswith(s+'_') for s in c['active_hands']) and any(k in n for k in ['shoulder','elbow','wrist'])])
            joints=np.array([model.m.joint(body_names[j]).id for j in cols]);dofs=model.m.jnt_dofadr[joints]
            self.entries[eid]=(model,names,cols,dofs,model.m.jnt_range[joints].copy())
        self.body_ids=body_ids
        self.finger_ids=torch.tensor([robot.joint_names.index(n) for n in next(iter(self.entries.values()))[1][29:]],device=env.device)
        self.statistics=dict(projected_steps=0,linear_solver_failures=0,maximum_joint_correction_rad=0.,maximum_predicted_input_depth_m=0.,maximum_predicted_output_depth_m=0.,activation_time_s={})

    def target(self,state,clock,dt):
        nominal=state['dof_pos'];lengths=self.env.motion_lib._motion_lengths[self.env.motion_ids]
        later=self.env.motion_lib.get_motion_state(self.env.motion_ids,torch.minimum(clock+dt,lengths))
        base=nominal.cpu().numpy();future=later['dof_pos'].cpu().numpy()
        root=np.c_[later['root_pos'].cpu().numpy(),later['root_rot'].cpu().numpy()]
        object_state=self.env.scene['object'].data.root_state_w.cpu().numpy().copy()
        object_state[:,:3]-=self.env.scene.env_origins.cpu().numpy()
        physical=self.robot.data.joint_pos[:,self.finger_ids].cpu().numpy()
        velocity=self.robot.data.joint_vel[:,self.finger_ids].cpu().numpy()
        expected=state['object_poses'].cpu().numpy();result=base.copy()
        sensor=self.env.scene['pickup_object_contacts'];force=sensor.data.force_matrix_w.squeeze(1).norm(dim=-1).cpu().numpy()
        filters=[n.rsplit('/',1)[-1] for n in sensor.cfg.filter_prim_paths_expr]
        previous=self.previous if self.previous is not None else np.zeros_like(base)
        for eid,(model,names,cols,dofs,bounds) in self.entries.items():
            touching=all(force[eid,[j for j,n in enumerate(filters) if n.startswith(side+'_hand_') or n in [side+'_wrist_yaw_link',side+'_rubber_hand']]].sum()>.1 for side in model.clip['active_hands'])
            lifted=object_state[eid,2]-self.height[eid]>.03 and expected[eid,2]-self.height[eid]>.03
            self.contact_ticks[eid]=self.contact_ticks[eid]+1 if touching and lifted else 0
            if not self.lifted[eid] and self.contact_ticks[eid]>=max(1,int(np.ceil(.05/dt))):
                self.lifted[eid]=1.;self.statistics['activation_time_s'][str(eid)]=float(clock[eid])
            if not self.lifted[eid]:continue
            old=previous[eid,cols].astype(float)
            low=np.maximum(-.18,np.maximum(bounds[:,0]-base[eid,cols],old-2.*dt))
            high=np.minimum(.18,np.minimum(bounds[:,1]-base[eid,cols],old+2.*dt))
            if np.any(low>high):raise ValueError('No bounded arm projection interval')
            delta=np.clip(old,low,high)
            obj=object_state[eid,:7].astype(float);obj[:3]+=object_state[eid,7:10]*dt
            obj[3:]=(Rotation.from_rotvec(object_state[eid,10:13]*dt)*Rotation.from_quat(obj[[4,5,6,3]])).as_quat()[[3,0,1,2]]
            q=np.r_[root[eid],future[eid],physical[eid]+dt*np.clip(velocity[eid],-3.,3.)].astype(float)
            # A dropped/remote object is not a new target to chase.
            near=np.linalg.norm(object_state[eid,:3]-expected[eid,:3])<.05
            for iteration in range(2 if near else 0):
                q[7+cols]=future[eid,cols]+delta;model.pose(q,obj,names)
                rows=[];rhs=[];depth=0.
                for c in model.d.contact:
                    a,b=int(c.geom1),int(c.geom2);kinds=[model.kinds[a],model.kinds[b]]
                    if 'robot' not in kinds:continue
                    # Only pairs controllable by these arms enter this solve.
                    J=[]
                    for g in [a,b]:
                        P,A=np.zeros((2,3,model.m.nv));mj.mj_jac(model.m,model.d,P,A,c.pos,int(model.m.geom_bodyid[g]));J.append(P[:,dofs])
                    normal=np.array(c.frame[:3]);row=normal@(J[1]-J[0])
                    if np.linalg.norm(row)<1.e-8:continue
                    intended='object' in kinds and any(any(model.m.body(model.m.geom_bodyid[g]).name.startswith(s+'_hand_') or model.m.body(model.m.geom_bodyid[g]).name in [s+'_wrist_yaw_link',s+'_rubber_hand'] for s in model.clip['active_hands']) for g in [a,b] if model.kinds[g]=='robot')
                    margin=-self.margin[eid] if intended else .0001
                    if c.dist>=margin+.0005:continue
                    rows.append(row);rhs.append(margin-float(c.dist)+row@delta);depth=max(depth,-float(c.dist))
                self.statistics['maximum_predicted_input_depth_m']=max(self.statistics['maximum_predicted_input_depth_m'],depth)
                delta,solved=project_step(old,low,high,np.asarray(rows),np.asarray(rhs))
                if not solved:self.statistics['linear_solver_failures']+=1
                if rows:self.statistics['projected_steps']+=1
            if not near:delta=np.clip(.8*old,low,high)
            result[eid,cols]+=delta
            self.statistics['maximum_joint_correction_rad']=max(self.statistics['maximum_joint_correction_rad'],float(abs(delta).max()))
            q[7+cols]=future[eid,cols]+delta;model.pose(q,obj,names)
            self.statistics['maximum_predicted_output_depth_m']=max(self.statistics['maximum_predicted_output_depth_m'],max([0.]+[-float(c.dist) for c in model.d.contact if 'robot' in [model.kinds[int(c.geom1)],model.kinds[int(c.geom2)]] and 'object' in [model.kinds[int(c.geom1)],model.kinds[int(c.geom2)]]]))
        self.previous=result-base
        target=torch.as_tensor(result,device=nominal.device,dtype=nominal.dtype)
        speed=(later['dof_pos']-nominal)/dt+torch.as_tensor((self.previous-previous)/dt,device=nominal.device,dtype=nominal.dtype)
        return target,speed
