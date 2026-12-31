"""Support-aware task screening, separate from collision/visual qualification.

Height above the starting floor persists after table placement. It therefore
cannot define the interval during which both hands must carry the object.
Use the same independent geometry and native support evidence as the full audit.
"""
import json
from pathlib import Path
import numpy as np


class SupportGeometry:
    def __init__(self,model,Q,O,names):
        import mujoco as mj
        from scipy.spatial.transform import Rotation
        model.pose(Q[0],O[0],names,collisions=False);A=Rotation.from_quat(O[0,[4,5,6,3]]).as_matrix();vertices=[]
        for g in model.object_geoms:
            if model.m.geom_type[g]==mj.mjtGeom.mjGEOM_CYLINDER:
                angle=np.arange(128)*2*np.pi/128;radius,half=model.m.geom_size[g,:2]
                p=np.concatenate([np.c_[radius*np.cos(angle),radius*np.sin(angle),np.full(len(angle),z)] for z in [-half,half]])
                world=(p@model.d.geom_xmat[g].reshape(3,3).T+model.d.geom_xpos[g])@model.R.T+model.t
            else:world=model.vertices(g)
            vertices.append((world-O[0,:3])@A)
        self.local=np.concatenate(vertices)
        scene=json.loads((Path(model.scene).parent/'collision_scene_receipt.json').read_text());name=next(v['geom_name'] for v in scene['parametric_room_proxy_coverage'] if v['node']=='tabletop')
        points=model.vertices(model.m.geom(name).id);self.center=points.mean(0);_,_,V=np.linalg.svd(points-self.center,full_matrices=False);self.axes=V.T
        self.normal=self.axes[:,2].copy()
        if self.normal[2]<0:self.normal=-self.normal
        self.top=float((points@self.normal).max());xy=(points-self.center)@self.axes[:,:2];self.bounds=[xy.min(0),xy.max(0)]

    def mask(self,poses):
        from scipy.spatial.transform import Rotation
        rotations=Rotation.from_quat(poses[:,[4,5,6,3]]).as_matrix();out=np.zeros(len(poses),dtype=bool)
        for start in range(0,len(poses),100):
            end=min(len(poses),start+100);v=np.einsum('tij,nj->tni',rotations[start:end],self.local)+poses[start:end,None,:3]
            floor=v[:,:,2].min(1)<=.003;xy=(v-self.center)@self.axes[:,:2];height=v@self.normal-self.top
            within=np.all((xy>=self.bounds[0]-.002)&(xy<=self.bounds[1]+.002),axis=-1)
            out[start:end]=floor|(within&(abs(height)<=.003)).any(1)
        return out


def task_metrics(data,clip,parts,reference_support):
    from scipy.spatial.transform import Rotation
    time=data['time'];expected=data['reference_object'];actual=data['object_pose_wxyz'];lift=expected[:,2]-expected[0,2]
    carry=(lift>.01)&~reference_support
    actual_support=data['object_environment_contact_force'][:,2]>.1*clip['mass_kg']*9.81
    force=np.linalg.norm(data['object_hand_force'],axis=-1);contact=np.ones(len(time),dtype=bool)
    for side in clip['active_hands']:contact&=force[:,[i for i,n in enumerate(parts) if n.startswith(side+'_')]].sum(-1)>.1
    error=np.linalg.norm(actual[:,:3]-expected[:,:3],axis=1)
    tail=time>=max(clip['last_timestamp_s']+.3,float(time[-1])-.4);assert tail.sum()>3
    speed=np.linalg.norm(np.diff(actual[:,:3],axis=0)/np.diff(time)[:,None],axis=-1)
    rot=Rotation.from_quat(actual[:,[4,5,6,3]]);angular=(rot[:-1].inv()*rot[1:]).magnitude()/np.diff(time);edges=tail[:-1]&tail[1:]
    position_range=float(np.linalg.norm(actual[tail,:3]-actual[np.flatnonzero(tail)[0],:3],axis=-1).max())
    stable=bool(speed[edges].max()<.05 and angular[edges].max()<.25 and position_range<.01)
    endpoint=bool(actual_support[tail].mean()>.9) if reference_support[-1] else bool(contact[tail].mean()>.8)
    metrics=dict(unsupported_carry_samples=int(carry.sum()),carry_contact_fraction=float(contact[carry].mean()) if carry.any() else 0.,
        carry_near_reference_fraction=float((error[carry]<.05).mean()) if carry.any() else 0.,carry_mean_object_error_m=float(error[carry].mean()) if carry.any() else None,
        actual_unsupported_fraction_during_reference_carry=float((~actual_support[carry]).mean()) if carry.any() else 0.,
        final_position_error_m=float(error[-1]),endpoint_mechanism_satisfied=endpoint,endpoint_stable=stable)
    passed=bool(carry.any() and metrics['actual_unsupported_fraction_during_reference_carry']>=.9 and metrics['carry_contact_fraction']>=.8 and metrics['carry_near_reference_fraction']>=.8 and metrics['final_position_error_m']<.05 and endpoint and stable)
    return metrics,passed
