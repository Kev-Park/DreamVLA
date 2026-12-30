"""Replay measured task transport as an isolated rigid wrist-pair load.

The object stays dynamic. Only the prescribed fixture root follows the relative
six-dimensional object-reference displacement; hand posture is static. This
separates grip load capacity from acquisition, arm articulation and release.
It is explicitly not a complete-task feasibility witness.
"""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation,Slerp
from reference_diagnostics import digest


def build(document,manifest,assignment,dt,preload,fixed_root,object_initial,origins):
    spec=document['grasp_transport_load'];records=[];tracks={};longest=0.
    for c in manifest['clips']:
        row=spec.get(c['clip'])
        if row is None:continue
        path=Path(row['reference']);assert digest(path)==row['reference_sha256']
        with np.load(path) as z:t=z['time'].copy();o=z['object_pose_wxyz'].copy()
        start,end=row['interval_s'];assert t[0]<=start<end<=t[-1]
        xyz=np.vstack([np.interp([start,end],t,o[:,j]) for j in range(3)]).T
        R0=Slerp(t,Rotation.from_quat(o[:,[4,5,6,3]]))([start]).as_matrix()[0]
        tracks[c['clip']]=(t,o,start,end,R0,xyz[0]);longest=max(longest,end-start)
        records.append(dict(clip=c['clip'],**row))
    duration=preload+.2+longest+.5;clock=np.arange(int(round(duration/dt))+1)*dt-preload
    n=len(assignment);N=len(clock);root=fixed_root.cpu().numpy();obj=object_initial.cpu().numpy();origin=origins.cpu().numpy()
    roots=np.broadcast_to(root,(N,*root.shape)).copy();expected=np.broadcast_to(obj,(N,*obj.shape)).copy();vel=np.zeros((N,n,6))
    for eid,motion in enumerate(assignment):
        name=manifest['clips'][int(motion)]['clip']
        if name not in tracks:continue
        t,o,start,end,R0,p0=tracks[name];sample=np.clip(clock-.2+start,start,end)
        p=np.stack([np.interp(sample,t,o[:,j]) for j in range(3)],-1)
        r=Slerp(t,Rotation.from_quat(o[:,[4,5,6,3]]))(sample);delta=Rotation.from_matrix(r.as_matrix()@R0.T)
        roots[:,eid,:3]=obj[eid,:3]+delta.apply(root[eid,:3]-obj[eid,:3])+p-p0
        roots[:,eid,3:]=(delta*Rotation.from_quat(root[eid,[4,5,6,3]])).as_quat()[:,[3,0,1,2]]
        expected[:,eid,:3]=obj[eid,:3]+p-p0
        expected[:,eid,3:]=(delta*Rotation.from_quat(obj[eid,[4,5,6,3]])).as_quat()[:,[3,0,1,2]]
        vel[:,eid,:3]=np.gradient(roots[:,eid,:3],dt,axis=0)
        vel[:-1,eid,3:]=(delta[1:]*delta[:-1].inv()).as_rotvec()/dt;vel[-1,eid,3:]=vel[-2,eid,3:]
    expected[:,:,:3]-=origin[None]
    arrays=[torch.as_tensor(a,device=fixed_root.device,dtype=fixed_root.dtype) for a in [roots,vel]]
    evidence=dict(method=__doc__,sources=records,unchanged_native_mass_gains_gravity=True,body_joints_static=True,object_freely_simulated=True,full_task_validated=False)
    return duration,*arrays,expected,evidence
