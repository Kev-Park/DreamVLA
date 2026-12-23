"""Measure source-view deviations from the registered JOSH/Holosoma prior and contact kinematics."""
import sys
import json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation

base=Path.home()/'kevin/eval_videos'
study=base/sys.argv[1]
out=study/'landmarks'
out.mkdir(exist_ok=False)
def read(path):
    return json.loads(path.read_text())

def audit(clip):
    parent=base/'object_depth_20261222/fit2'/clip
    meta=read(parent/'report.json')
    spec=read(study/'gen1'/clip/'constraints.json')
    src=next(Path(k).parent for k in meta['input_sha256'] if k.endswith('/scene.xml'))
    rec=read(src/'collision_scene_receipt.json')
    replay=next(Path(k) for k in rec['input_sha256'] if 'replay_receipt' in k)
    transform=read(replay)['rigid_transform']
    R=np.asarray(transform['rotation'])
    t=np.asarray(transform['translation'])
    cam=read(base/'motion_room_comparison_20261221/josh'/clip/'audit.json')['camera']
    K=np.array(cam['intrinsics'],float)
    K[:2]*=np.array([305/K[0,2],240/K[1,2]])[:,None]
    V=np.asarray(cam['camera_to_world_rotation'])
    C=np.asarray(cam['position'])
    m=mj.MjModel.from_xml_path(str(src/'scene.xml'))
    d=mj.MjData(m)
    support=[m.geom(x['geom_name']).id for x in rec['parametric_room_proxy_coverage']
             if x.get('geom_name') and x['node'] in ('floor','rubber_mat')]
    feet=[m.body(s+'_ankle_roll_link').id for s in ('left','right')]
    pads=[[j for j in range(m.ngeom) if m.geom_bodyid[j]==foot and m.geom_contype[j]] for foot in feet]
    track=np.load(parent/'object_world.npz')
    obj=track['position']
    dt=np.diff(track['time'])
    moving=np.linalg.norm(np.gradient(obj,axis=0)*30,axis=1)>.05
    Q=Rotation.from_quat(track['quaternion_wxyz'][:,[1,2,3,0]]).as_matrix()
    ids=[[m.body(s+'_'+suffix+'_link').id for suffix in
          ['elbow','wrist_yaw','hand_thumb_2','hand_index_1','hand_middle_1']] for s in spec['active']]
    a,b=spec['range_inclusive']
    result=dict(reference='Raw registered JOSH/Holosoma G1 proxy. Source camera 610x480. No manual wrist ground truth.',
                support='Ankle XY step when the same foot stays within 5 mm of a support surface on consecutive frames.',
                relative_motion='Mean speed of each active finger centroid in object coordinates for consecutive moving frames. Includes separation.',
                window=[a,b],sides=spec['active'])
    def points(y,foot=False):
        points=[];ankle=[];contact=[]
        for row in y:
            d.qpos[:]=row
            d.qpos[:3]=R.T@(row[:3]-t)
            d.qpos[3:7]=Rotation.from_matrix(R.T@Rotation.from_quat(row[[4,5,6,3]]).as_matrix()).as_quat()[[3,0,1,2]]
            mj.mj_kinematics(m,d)
            points.append(d.xpos[ids]@R.T+t)
            if foot:
                mj.mj_fwdPosition(m,d)
                ankle.append((d.xpos[feet]@R.T+t)[:,:2])
                contact.append([min(mj.mj_geomDistance(m,d,j,k,1.,None) for j in p for k in support)<.005 for p in pads])
        if foot:
            same=np.asarray(contact)[1:]&np.asarray(contact)[:-1]
            steps=np.linalg.norm(np.diff(ankle,axis=0),axis=-1)[same]
            result['shared_support']=dict(samples=int(same.sum()),median_step_m=float(np.median(steps)),max_step_m=float(steps.max()))
        points=np.asarray(points)
        pix=((points-C)@V)@K.T
        assert pix[...,2].min()>0
        return points,pix[...,:2]/pix[...,2:]
    raw=np.load(base/'worldr5'/clip/'raw.npz')['qpos']
    _,p0=points(raw)
    for name in ('parent','correction','diffusion'):
        folder=parent if name=='parent' else study/name/clip
        y=np.load(folder/'refined.npz')['qpos']
        xyz,uv=points(y,name=='parent')
        err=np.linalg.norm(uv-p0,axis=-1)[a:b+1]
        fingertips=xyz[:,:,2:].mean(2)
        rel=(fingertips-obj[:,None])@Q
        speed=np.linalg.norm(np.diff(rel,axis=0),axis=2)/dt[:,None]
        result[name]=dict(mean_elbow_px=float(err[:,:,0].mean()),mean_wrist_px=float(err[:,:,1].mean()),
            mean_relative_speed_m_s=speed[moving[1:]&moving[:-1]].mean(0).tolist(),
            root_peak_step_m=float(np.linalg.norm(np.diff(y[:,:3],axis=0),axis=1).max()),
            joint_peak_step_rad=float(abs(np.diff(y[:,7:],axis=0)).max()))
    (out/(clip+'.json')).write_text(json.dumps(result,indent=2))
    print(clip,result['shared_support'],flush=True)

for i in range(1,7):
    audit(f'clip{i:02}')
print('LANDMARKS_COMPLETE')
