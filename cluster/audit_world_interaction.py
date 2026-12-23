"""Audit object distances even for mocap-static pairs omitted by native contact filtering."""
from pathlib import Path
import json,sys
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
base=Path.home()/'kevin/eval_videos'
folders=sorted((base/sys.argv[1]).glob('clip*'))
if len(sys.argv)>2:
    folders=[f for f in folders if f.name==sys.argv[2]]
    assert len(folders)==1,sys.argv[2]
for folder in folders:
    report=json.loads((folder/'report.json').read_text())
    assert report['complete']
    src=next(Path(p).parent for p in report['input_sha256'] if p.endswith('/scene.xml'))
    info=json.loads((src/'collision_scene_receipt.json').read_text())
    replay=next(Path(k) for k in info['input_sha256'] if 'replay_receipt' in k)
    rt=json.loads(replay.read_text())['rigid_transform']
    R=np.array(rt['rotation'])
    t=np.array(rt['translation'])
    m=mj.MjModel.from_xml_path(str(src/'scene.xml'))
    d=mj.MjData(m)
    room=[m.geom(a['geom_name']).id for a in info['parametric_room_proxy_coverage'] if a.get('geom_name')]
    obj=[];hands=[]
    for j in range(m.ngeom):
        if not (m.geom_contype[j] or m.geom_conaffinity[j]):continue
        body=m.body(m.geom_bodyid[j]).name
        if body=='demo_object':obj.append(j)
        if 'hand' in body or 'wrist_yaw' in body:hands.append(j)
    assert obj and hands
    track=np.load(folder/'object_world.npz')
    q=np.load(folder/'refined.npz')['qpos']
    def local(quat):
        return Rotation.from_matrix(R.T@Rotation.from_quat(quat[[1,2,3,0]]).as_matrix()).as_quat()[[3,0,1,2]]
    def minimum(ids):
        ids=np.array(ids)
        delta=d.geom_xpos[obj,None,:]-d.geom_xpos[ids]
        lower=np.linalg.norm(delta,axis=2)-m.geom_rbound[obj,None]-m.geom_rbound[ids]
        best=1.
        for k in np.argsort(lower.ravel()):
            if lower.flat[k]>best:break
            a,b=divmod(int(k),len(ids))
            best=min(best,mj.mj_geomDistance(m,d,obj[a],int(ids[b]),1.,None))
        return best
    gaps=[]
    for i,x in enumerate(q):
        d.qpos[:]=x
        d.qpos[:3]=R.T@(x[:3]-t)
        d.qpos[3:7]=local(x[3:7])
        d.mocap_pos[0]=R.T@(track['position'][i]-t)
        d.mocap_quat[0]=local(track['quaternion_wxyz'][i])
        mj.mj_fwdPosition(m,d)
        gaps.append([minimum(hands),minimum(room)])
    h,r=np.asarray(gaps).T
    moving=np.linalg.norm(np.gradient(track['position'],axis=0)*30,axis=1)>.05
    result=dict(moving_frames=int(moving.sum()),moving_without_hand_within_1cm=int(sum(moving&(h>.01))),
                median_moving_hand_gap_mm=float(np.median(h[moving])*1000) if moving.any() else None,
                room_overlap_frames_gt_1mm=int(sum(r<-.001)),worst_room_overlap_mm=float(max(0,-min(r))*1000),
                distance_m=gaps,columns=['nearest hand or wrist yaw','registered static room proxy'],
                scope='Recorded frames, 1m distance cap. Motion speed over 5cm/s. Proximity does not establish grasp.')
    (folder/'distance.json').write_text(json.dumps(result))
    print(folder.name,list(result.values())[:5],flush=True)

