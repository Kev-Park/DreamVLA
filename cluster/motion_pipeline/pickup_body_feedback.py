"""Offline, bounded object-correlated arm corrections for reference synthesis.

This is an oracle in a diagnostic synthesis rollout, never a trained controller
or fixed-reference feasibility witness. Record all commanded body poses, export
them as a new reference, and independently replay without feedback before any
qualification. Object state is never prescribed or substituted into its track.
"""
from pathlib import Path
import numpy as np
import mujoco as mj
import torch
from reference_diagnostics import RegisteredModel


class BodyFeedback:
    def __init__(self,env,robot,manifest,assets,profiles,assignment,body_names,body_ids):
        import isaaclab.utils.math as math_utils
        self.math=math_utils;self.env=env;self.robot=robot;self.body_ids=body_ids
        self.gain=torch.tensor([v.get('diagnostic_body_feedback_gain',0.) for v in profiles],device=env.device)
        assert ((self.gain>=0)&(self.gain<=.95)).all()
        refs=Path(assets['reference_dir']);maximum=max(c['frames'] for c in manifest['clips'])
        self.tables={};self.previous=None
        self.lifted=torch.zeros(env.num_envs,device=env.device)
        for side in ['left','right']:
            cols=[j for j,n in enumerate(body_names) if n.startswith(side+'_') and any(k in n for k in ['shoulder','elbow','wrist'])]
            assert len(cols)==7
            Jbank=[];leverbank=[];active=[]
            for c in manifest['clips']:
                model=RegisteredModel(refs,c);clock,Q,O,names=model.load()
                body=model.m.body(side+'_wrist_yaw_link').id
                dofs=np.array([model.m.jnt_dofadr[model.m.joint(body_names[j]).id] for j in cols])
                jac=[];lever=[]
                for q,obj in zip(Q,O):
                    model.pose(q,obj,names,collisions=False);P,A=np.zeros((2,3,model.m.nv));mj.mj_jacBody(model.m,model.d,P,A,body)
                    jac.append(np.vstack([model.R@P[:,dofs],model.R@A[:,dofs]]));lever.append(model.R@model.d.xpos[body]+model.t-obj[:3])
                Jbank.append(np.pad(np.array(jac),((0,maximum-len(Q)),(0,0),(0,0)),mode='edge'))
                leverbank.append(np.pad(np.array(lever),((0,maximum-len(Q)),(0,0)),mode='edge'));active.append(side in c['active_hands'])
            self.tables[side]=(torch.tensor(Jbank,device=env.device,dtype=torch.float32),torch.tensor(leverbank,device=env.device,dtype=torch.float32),torch.tensor(cols,device=env.device),torch.tensor(active,device=env.device)[assignment])
        self.assignment=torch.tensor(assignment,device=env.device);self.maximum=maximum
        self.height=torch.tensor([float(np.median(RegisteredModel(refs,c).load()[2][:15,2])) for c in manifest['clips']],device=env.device)[self.assignment]

    def target(self,state,clock,dt):
        m=self.math;nominal=state['dof_pos'];obj=self.env.scene['object'];actual_p=obj.data.root_pos_w-self.env.scene.env_origins
        delta=actual_p-state['object_poses'][:,:3];delta*=torch.clamp(.05/torch.linalg.norm(delta,dim=-1).clamp_min(1e-8),max=1.)[:,None]
        rotation=m.axis_angle_from_quat(m.quat_mul(obj.data.root_quat_w,m.quat_conjugate(state['object_poses'][:,3:])))
        rotation*=torch.clamp(.2/torch.linalg.norm(rotation,dim=-1).clamp_min(1e-8),max=1.)[:,None]
        lifted=torch.clamp((state['object_poses'][:,2]-self.height-.03)/.05,0.,1.);lifted=lifted**3*(10+lifted*(-15+6*lifted));self.lifted=torch.maximum(self.lifted,lifted)
        gain=self.gain*self.lifted;qrot=m.quat_from_angle_axis(torch.linalg.norm(rotation*gain[:,None],dim=-1),rotation*gain[:,None]/torch.linalg.norm(rotation*gain[:,None],dim=-1).clamp_min(1e-8)[:,None])
        zero=torch.linalg.norm(rotation*gain[:,None],dim=-1)<1e-8;qrot[zero]=torch.tensor([1.,0.,0.,0.],device=qrot.device)
        index=torch.clamp(torch.floor(clock*30).long(),0,self.maximum-2);u=torch.clamp(clock*30-index,0.,1.)
        result=nominal.clone();identity=torch.eye(6,device=nominal.device)[None]
        for side,(bank,levers,cols,active) in self.tables.items():
            J=(1-u[:,None,None])*bank[self.assignment,index]+u[:,None,None]*bank[self.assignment,index+1]
            lever=(1-u[:,None])*levers[self.assignment,index]+u[:,None]*levers[self.assignment,index+1]
            error=torch.cat([gain[:,None]*delta+m.quat_apply(qrot,lever)-lever,rotation*gain[:,None]],dim=-1)
            J=J.clone();J[:,3:]*=.15;error[:,3:]*=.15
            correction=J.transpose(1,2)@torch.linalg.solve(J@J.transpose(1,2)+.025**2*identity,error[:,:,None]);correction=correction.squeeze(-1).clamp(-.18,.18)
            result[:,cols]+=correction*active[:,None]
        lower=self.robot.data.soft_joint_pos_limits[:,self.body_ids,0];upper=self.robot.data.soft_joint_pos_limits[:,self.body_ids,1]
        for _,(_,_,cols,active) in self.tables.items():
            result[:,cols]=torch.maximum(lower[:,cols],torch.minimum(upper[:,cols],result[:,cols]))
        if self.previous is not None:
            for _,(_,_,cols,active) in self.tables.items():
                value=torch.maximum(self.previous[:,cols]-7.2*dt,torch.minimum(self.previous[:,cols]+7.2*dt,result[:,cols]))
                result[:,cols]=torch.where(((gain>0)&active)[:,None],value,nominal[:,cols])
        result=torch.where((gain>0)[:,None],result,nominal)
        previous=self.previous if self.previous is not None else result
        velocity=(result-previous)/dt;self.previous=result.clone()
        return result,velocity
