"""Offline contact-depth motor-reference synthesis, never a pickup witness.

Retain body, object evidence, native actuation and policy interfaces. Use SDK
depth to trigger bounded integral corrections along measured finger clearance
gradients. The gradient is a local hypothesis, not a dynamics certificate.
Freeze the resulting motor trace and replay without feedback before promotion.
"""
from pathlib import Path
import numpy as np


def bounded_clearance_step(previous, gradient, shortage, dt):
    """Small minimum-norm motor increment; no correction for a safe contact."""
    previous=np.asarray(previous,float);gradient=np.asarray(gradient,float)
    if shortage<=0 or gradient@gradient<1e-8:return previous.copy()
    increment=.3*shortage*gradient/(gradient@gradient+1e-6)
    increment=np.clip(increment,-.6*dt,.6*dt)
    return np.clip(previous+increment,-.12,.12)


class FingerFeedback:
    def __init__(self,env,robot,manifest,assets,profiles,assignment,names,finger_ids,filters):
        from reference_diagnostics import RegisteredModel
        self.env,self.robot,self.ids=env,robot,finger_ids
        self.entries={};self.offset={};self.filters=filters
        for eid,p in enumerate(profiles):
            if not p.get('diagnostic_finger_contact_projection'):continue
            clip=manifest['clips'][int(assignment[eid])];m=RegisteredModel(Path(assets['reference_dir']),clip)
            assert names==m.load()[3]
            self.entries[eid]=(m,names,clip);self.offset[eid]=np.zeros(14)
        self.statistics=dict(steps=0,active_contacts=0,maximum_offset_rad=0.,first_intervention_time_s={},singular_contacts=0)

    def target(self,target,state,clock,separation,dt):
        result=target.clone();depths=separation.detach().cpu().numpy()
        q=np.c_[self.robot.data.root_pos_w.cpu().numpy()-self.env.scene.env_origins.cpu().numpy(),self.robot.data.root_quat_w.cpu().numpy(),
                self.robot.data.joint_pos[:,self.ids].cpu().numpy()]
        # Only the finger coordinates are read from the robot above. Reconstruct
        # the body from its measured joint state, not the prescribed target.
        objects=self.env.scene['object'].data.root_state_w.cpu().numpy().copy();objects[:,:3]-=self.env.scene.env_origins.cpu().numpy()
        for eid,(m,names,c) in self.entries.items():
            body=[self.robot.joint_names.index(n) for n in names[:29]]
            pose=np.r_[q[eid,:7],self.robot.data.joint_pos[eid,body].cpu().numpy(),q[eid,7:]].astype(float)
            obj=objects[eid,:7].astype(float);now=float(clock[eid]);offset=self.offset[eid]
            # Keep acquired compensation through release. It must not snap back
            # into an object merely because the first local interval is clear.
            release_end=c.get('contact_release_evidence',{}).get('finger_opening_interval_frames',[10**8,10**8+1])[1]/30
            if now>release_end+.5:
                offset=np.sign(offset)*np.maximum(0.,abs(offset)-.1*dt)
            for side in c['active_hands']:
                for digit in ['thumb','index','middle']:
                    prefix=side+'_hand_'+digit+'_'
                    sensed=[i for i,n in enumerate(self.filters) if n.startswith(prefix)]
                    shortage=-float(depths[eid,sensed].min())-.0015
                    if shortage<=0:continue
                    # Use the offending sensed link's geometry, rather than a
                    # different link's nearer surface within the same digit.
                    link=self.filters[min(sensed,key=lambda i:depths[eid,i])]
                    geoms=[g for g in m.hands[side][digit] if m.m.body(m.m.geom_bodyid[g]).name==link]
                    if not geoms:continue
                    columns=[i for i,n in enumerate(names[29:]) if n.startswith(prefix)]
                    gradient=[];h=1e-4
                    for j in columns:
                        gaps=[]
                        for sign in [1,-1]:
                            probe=pose.copy();probe[36+j]+=sign*h;m.pose(probe,obj,names,collisions=False)
                            gaps.append(m.gaps(geoms,distance_limit=.1)['gap_m'])
                        gradient.append((gaps[0]-gaps[1])/(2*h))
                    old=offset[columns].copy();offset[columns]=bounded_clearance_step(old,gradient,shortage,dt)
                    self.statistics['active_contacts']+=1
                    if np.linalg.norm(gradient)<1e-4:self.statistics['singular_contacts']+=1
                    if np.any(offset[columns]!=old):self.statistics['first_intervention_time_s'].setdefault(str(eid),now)
            self.offset[eid]=offset
            import torch
            result[eid]+=torch.as_tensor(offset,device=result.device,dtype=result.dtype)
            self.statistics['maximum_offset_rad']=max(self.statistics['maximum_offset_rad'],float(abs(offset).max()))
        self.statistics['steps']+=1
        return result
