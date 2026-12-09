"""Localized shoulder articulation candidates; no fitting loss changes.

All changes remain parametric. Source, robot qpos, camera and object are preserved;
new geometry, image correspondence, contact and temporal audits are required.
"""
import argparse,json,os,sys,hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from demo_human_surface import load_surface

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
p.add_argument('--window',type=int,nargs=2,required=True)
p.add_argument('--plateau',type=int,nargs=2,required=True)
p.add_argument('--joint',type=int,choices=[16,17],default=16)
p.add_argument('--axis',type=int,choices=[0,1,2])
p.add_argument('--degrees',type=int,nargs='+',default=[2,5,10])
a=p.parse_args();src=a.source.resolve();out=a.destination.resolve()
if len(set(a.degrees))!=len(a.degrees) or any(not 0<abs(d)<=10 or (d<0 and a.axis is None) for d in a.degrees):
    raise ValueError('Specify unique nonzero angles up to 10 degrees; signed rotations require an explicit axis')
h=dict(np.load(src/'human_parameters.npz'));n=len(h['incam_body_pose'])
lo,hi=a.window;first,last=a.plateau
if not 0<=lo<first<=last<hi<n:raise ValueError('Invalid blend window')
frames=np.arange(lo,hi+1);gain=np.minimum(np.clip((frames-lo)/(first-lo),0,1),np.clip((hi-frames)/(hi-last),0,1));gain=gain*gain*(3-2*gain)
root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root));torch.set_num_threads(1)
from hmr4d.utils.body_model.smplx_lite import SmplxLite,SmplxLiteSmplN24
surface=load_surface(SmplxLite().eval(),src);joints=SmplxLiteSmplN24().eval()
labels=surface.lbs_weights.argmax(1).numpy();right=(labels==21)|(labels>=40)
def vertices(data):
    surface.other_default_pose=torch.tensor(data['incam_other_pose'][first:first+1])
    with torch.no_grad():return surface(**{k:torch.tensor(data['incam_'+k][first:first+1]) for k in ['body_pose','betas','global_orient','transl']}).numpy()[0]
baseline=vertices(h);meta=json.loads((src/'retarget_receipt.json').read_text());out.mkdir(parents=True,exist_ok=False);rows=[]
for degrees in a.degrees:
    d={k:v.copy() for k,v in h.items()}
    for coord in ['incam','global']:
        key=coord+'_body_pose';poses=d[key].reshape(n,21,3);original=h[key].reshape(n,21,3)
        joint=a.joint-1;pose=original[frames,joint]
        if a.axis is None:
            angle=np.linalg.norm(pose,axis=1);reduction=np.minimum(np.radians(degrees)*gain,angle)
            poses[frames,joint]=pose*(1-reduction/np.maximum(angle,1e-12))[:,None]
        else:
            delta=np.zeros_like(pose);delta[:,a.axis]=np.radians(degrees)*gain
            poses[frames,joint]=(Rotation.from_rotvec(delta)*Rotation.from_rotvec(pose)).as_rotvec()
            poses[[lo,hi],joint]=original[[lo,hi],joint]
        assert np.array_equal(poses[:,np.arange(21)!=joint],original[:,np.arange(21)!=joint])
        for start in range(0,len(frames),4):
            selected=frames[start:start+4];joints.other_default_pose=torch.tensor(d[coord+'_other_pose'][selected])
            with torch.no_grad():v=joints(**{k:torch.tensor(d[coord+'_'+k][selected],dtype=torch.float32) for k in ['body_pose','betas','global_orient','transl']}).numpy()
            d[coord+'_joints_smpl24'][selected]=v
    delta=vertices(d)-baseline;dst=out/f'relax{degrees:02d}'/'clip03';dst.mkdir(parents=True)
    for name in ['scene.xml','scene_parameters.json','object_motion.npz','retarget_receipt.json','human_surface_model.npz','human_surface_settings.json','hand_model.json','environment']:
        if (src/name).exists():(dst/name).symlink_to((src/name).resolve(),target_is_directory=(src/name).is_dir())
    np.savez(dst/'human_parameters.npz',**d);motion=dict(np.load(src/'g1_motion.npz'))
    motion['target_joints_zup']=d['incam_joints_smpl24']@np.array(meta['camera_to_robotworld_rotation']).T*meta['human_to_robot_scale']+meta['camera_position']
    np.savez(dst/'g1_motion.npz',**motion)
    row=dict(candidate_only=True,source=str(src),joint=a.joint,axis=a.axis,window=a.window,plateau=a.plateau,degrees=degrees,
        right_surface_max_change_m=float(np.linalg.norm(delta[right],axis=1).max()),measurement_frame=first,
        full_surface_max_change_m=float(np.linalg.norm(delta,axis=1).max()),robot_qpos_unchanged=True,
        all_collision_contact_image_audits_pending=True,input_sha256=hashlib.sha256((src/'human_parameters.npz').read_bytes()).hexdigest())
    (dst/'shoulder_relaxation_receipt.json').write_text(json.dumps(row,indent=2));rows.append(row);print('SHOULDER_CANDIDATE',json.dumps(row),flush=True)
(out/'shoulder_candidates.json').write_text(json.dumps(rows,indent=2))
