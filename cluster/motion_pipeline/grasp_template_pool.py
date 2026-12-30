"""Generate object-relative DreamControl preshapes for native validation.

Reuses the existing hand-shape fitter, with native joint-frame calibration.
Templates are hypotheses, not accepted grasps or executable trajectories.
"""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
import mujoco as mj
from .grasp import Grip,turn
from .reference_diagnostics import RegisteredModel,digest
from .native_hand_bounds import planning_bounds


def generate(references,number,output):
    manifest=json.loads((references/'manifest.json').read_text());clip=manifest['clips'][number-1]
    model=RegisteredModel(references,clip);clock,Q,objects,names=model.load();index=sum(clip['contact_interval'])//2
    if clip.get('native_hand_target_limits'):
        joints=np.array([model.m.joint(n).id for n in names[29:]])
        model.m.jnt_range[joints]=planning_bounds(model,names[29:])
    model.pose(Q[index],objects[index],names);raw=model.d.qpos.copy();pos=model.d.mocap_pos[model.mocap].copy();quat=model.d.mocap_quat[model.mocap].copy()
    class Adapter:
        def __init__(self):
            self.m,self.d,self.mj=model.m,model.d,mj;self.names=[self.m.joint(j).name for j in range(self.m.njnt)]
            self.parent=raw[None];self.obj=model.object_geoms;self.active=clip['active_hands'];self.hand={s:np.concatenate(list(model.hands[s].values())).tolist() for s in self.active}
            self.track=pos[None]
        def pose(self,x,i,_):
            self.d.qpos[:]=x[i];self.d.mocap_pos[model.mocap]=pos;self.d.mocap_quat[model.mocap]=quat;mj.mj_fwdPosition(self.m,self.d)
        def arm_ids(self,side):return np.array([j for j,n in enumerate(self.names) if n and n.startswith(side+'_') and any(k in n for k in ['shoulder','elbow','wrist'])])
        def body(self,g):return self.m.body(self.m.geom_bodyid[g]).name
    adapter=Adapter();adapter.pose(adapter.parent,0,0);O=model.R@pos+model.t;B=model.R@model.d.xmat[model.obj].reshape(3,3)
    grips={s:Grip(adapter,s,0,0) for s in clip['active_hands']}
    pool=[];crate=len(clip['active_hands'])==2
    hypotheses=[(0.,0.),(-.32,.4),(.32,.4),(0.,.78),(-.62,.78),(.62,.78),(0.,1.08),(0.,-.4)] if crate else [(0.,.36),(.375,.36),(-.375,.36),(.75,.36),(-.75,.36),(0.,.75),(.375,.75),(-.375,.75)]
    for k,(angle,tilt) in enumerate(hypotheses):
        fingers=Q[index,36:].copy();frames={};diagnostics={}
        for side,g in grips.items():
            basis=g.basis(angle,1)
            if crate:basis=turn(g.inward,np.sign(g.rel@g.axis)*tilt)@basis
            else:basis=turn(basis[:,1],tilt)@basis
            location=g.center+g.axis*(0. if crate else .026)
            c,f,gaps=g.shape(basis,location)
            frames[side]=dict(position=(O+B@(location-basis@c)).tolist(),rotation=(B@basis).tolist())
            selected=[j for j,n in enumerate(names[29:]) if n.startswith(side+'_hand_')]
            source_names=[model.m.joint(j).name for j in g.fid]
            lookup=dict(zip(source_names,f))
            for j in selected:fingers[j]=lookup[names[29+j]]
            diagnostics[side]=dict(minimum_geometric_gap_m=float(gaps.min()),angle_rad=angle,tilt_rad=tilt,source='Existing isolated hand-shape optimizer, native joint frames. No force assumptions used for acceptance.')
        pool.append(dict(index=k,wrist_frames=frames,reference_fingers=fingers.tolist(),diagnostics=diagnostics))
        print('GRASP_TEMPLATE',clip['clip'],k,flush=True)
    output.mkdir(parents=True,exist_ok=False);report=dict(complete=True,accepted=False,clip=clip['clip'],source_reference=str(references/clip['reference']),source_sha256=clip['reference_sha256'],reference_manifest_sha256=digest(references/'manifest.json'),frame=index,revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),templates=pool)
    (output/'templates.json').write_text(json.dumps(report,indent=2));return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--references',type=Path,required=True);p.add_argument('--clip',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();generate(a.references,a.clip,a.output)
