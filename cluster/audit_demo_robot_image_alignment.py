"""Project articulated G1 landmarks onto source detections; no pose changes."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import mujoco
import numpy as np
import torch

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
p.add_argument('--clip',type=int,required=True)
p.add_argument('--registered-view',nargs=2,type=Path,metavar=('REPLAY_RECEIPT','ASSEMBLY'),
               help='Measure the exact registered source camera used by room replay renders')
a=p.parse_args();src=a.source.resolve();root=Path.home()/'kevin'
torch.set_num_threads(1);cv2.setNumThreads(1)
mapping={5:'left_shoulder_pitch_link',6:'right_shoulder_pitch_link',7:'left_elbow_link',8:'right_elbow_link',
         9:'left_wrist_yaw_link',10:'right_wrist_yaw_link',13:'left_knee_link',14:'right_knee_link',
         15:'left_ankle_roll_link',16:'right_ankle_roll_link'}
model=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));data=mujoco.MjData(model)
ids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,name) for name in mapping.values()]
if min(ids)<0:raise ValueError('Missing mapped robot body')
q=np.load(src/'g1_motion.npz')['qpos'];h=np.load(src/'human_parameters.npz')
meta=json.loads((src/'retarget_receipt.json').read_text())
detector_path=root/f'eval_videos/demo_reconstruction/clip{a.clip:02d}/preprocess/vitpose.pt'
detector=torch.load(detector_path,map_location='cpu').numpy()[:,list(mapping)]
assert len(q)==len(detector)==len(h['K_fullimg'])
R=np.array(meta['camera_to_robotworld_rotation']);C=np.array(meta['camera_position']);scale=meta['human_to_robot_scale']
extra_inputs=[];registered=None
if a.registered_view:
    replay_path,assembly_path=a.registered_view
    replay=json.loads(replay_path.read_text());assembly=json.loads(assembly_path.read_text())
    assert replay['complete'] and not replay['motion_modified']
    assert Path(replay['source']).resolve()==src
    for path,expected in replay['input_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected,f'Replay input changed: {path}'
    transform=np.asarray(replay['rigid_transform']['rotation']);offset=np.asarray(replay['rigid_transform']['translation'])
    R=np.asarray(assembly['camera']['camera_to_world_rotation']);C=np.asarray(assembly['camera']['position'])
    K=np.asarray(assembly['camera']['intrinsics'])
    assert np.allclose(R.T@R,np.eye(3),atol=1e-7) and np.allclose(transform.T@transform,np.eye(3),atol=1e-7)
    assert K.shape==(3,3) and K[0,0]>0 and K[1,1]>0
    registered=dict(camera=assembly['camera'],rigid_transform=replay['rigid_transform'])
    extra_inputs=[replay_path,assembly_path]
pixels=[]
for f,pose in enumerate(q):
    data.qpos[:]=pose;mujoco.mj_kinematics(model,data)
    if registered:
        camera=(data.xpos[ids]@transform.T+offset-C)@R
        intrinsics=K
    else:
        camera=(data.xpos[ids]-C)@R/scale
        intrinsics=h['K_fullimg'][f]
    if (camera[:,2]<=0).any():raise ValueError('Robot landmark behind source camera')
    image=camera@intrinsics.T;pixels.append(image[:,:2]/image[:,2:])
pixels=np.array(pixels);error=np.linalg.norm(pixels-detector[...,:2],axis=-1)
valid=(detector[...,2]>=.5)&np.isfinite(detector).all(-1)
def stats(mask):
    v=error[mask]
    return dict(count=len(v),median_px=float(np.median(v)),mean_px=float(v.mean()),p95_px=float(np.percentile(v,95))) if len(v) else dict(count=0)
mean=np.array([error[f,valid[f]].mean() if valid[f].any() else np.nan for f in range(len(q))])
worst=np.argsort(np.nan_to_num(mean,nan=-1))[-4:][::-1]
selected=sorted(set(worst.tolist()+np.linspace(0,len(q)-1,6).astype(int).tolist()))
a.destination.mkdir(parents=True,exist_ok=False)
cap=cv2.VideoCapture(str(root/f'incoming/demo_vid/clip{a.clip:02d}.mov'))
assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==len(q)
for f in selected:
    cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,image=cap.read();assert ok
    for j in np.flatnonzero(valid[f]):
        observed=tuple(np.rint(detector[f,j,:2]).astype(int));predicted=tuple(np.rint(pixels[f,j]).astype(int))
        cv2.line(image,observed,predicted,(0,0,255),1);cv2.circle(image,observed,4,(255,255,0),-1);cv2.circle(image,predicted,3,(0,255,0),-1)
    cv2.putText(image,f'Frame {f}: cyan human detector; green G1 landmark',(15,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
    assert cv2.imwrite(str(a.destination/f'robot_alignment_{f:04d}.png'),image)
cap.release()
np.savez(a.destination/'dense_alignment.npz',pixels=pixels,detector=detector,error_px=error,valid=valid)
report=dict(clip=a.clip,frames=len(q),overall=stats(valid),mapping=mapping,
    per_joint={name:stats(valid&(np.arange(len(mapping))[None,:]==j)) for j,name in enumerate(mapping.values())},
    worst_frames=worst.tolist(),overlay_frames=selected,
    registered_view=registered,
    input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [src/'scene.xml',src/'g1_motion.npz',src/'human_parameters.npz',src/'retarget_receipt.json',detector_path]+extra_inputs},
    limitations=['Robot body origins approximate human anatomical landmarks; embodiment differences contribute to error.',
                'Uses registered replay source camera.' if registered else 'Uses inherited retarget camera/scale; no new scene calibration.',
                'Does not certify task semantics, contact feasibility, dynamics or collisions.'])
(a.destination/'robot_image_alignment.json').write_text(json.dumps(report,indent=2))
print('ROBOT_IMAGE_ALIGNMENT',a.clip,json.dumps(report['overall']),flush=True)
