"""Author per-clip crate paths from visual review, retaining each body motion."""
import argparse
import json
import shutil
from pathlib import Path
import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from fit_demo_dreamcontrol_hands import kin, write

B=Path.home()/'kevin/eval_videos'

def prepare(clip):
    original=B/f'demo_reconstruction_v12_review2/clip{clip:02d}'
    hands=B/f'demo_reconstruction_v12_dreamcontrol_continuous/clip{clip:02d}'
    destination=B/f'demo_reconstruction_v12_crate_seeds2/clip{clip:02d}'
    destination.mkdir(parents=True,exist_ok=False)
    for name in ['scene.xml','scene_parameters.json','retarget_receipt.json','human_parameters.npz','g1_motion.npz','object_motion.npz','hand_model.json']:
        shutil.copy2(hands/name,destination/name)
    (destination/'environment').symlink_to((hands/'environment').resolve(),target_is_directory=True)
    shutil.copy2(original.parent/'shared_scene.json',destination.parent/'shared_scene.json')
    scene=json.loads((destination/'scene_parameters.json').read_text())
    initial=scene['object']['initial_center']
    old=np.load(original/'g1_motion.npz');motion=dict(np.load(hands/'g1_motion.npz'));objects=dict(np.load(hands/'object_motion.npz'))
    n=len(old['qpos']);m=mujoco.MjModel.from_xml_path(str(destination/'scene.xml'));d=mujoco.MjData(m)
    q=np.tile(m.qpos0,(n,1));q[:,:7]=old['qpos'][:,:7]
    for k,name in enumerate(old['joint_names']):
        j=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,str(name));q[:,m.jnt_qposadr[j]]=old['qpos'][:,7+k]
    import xml.etree.ElementTree as E
    tree=E.parse(destination/'scene.xml');crate=next(b for b in tree.iter('body') if b.get('name')=='demo_object')
    height=scene['object']['height']
    for geom in crate.findall('geom'):
        pos=np.fromstring(geom.get('pos','0 0 0'),sep=' ');size=np.fromstring(geom.get('size'),sep=' ')
        if pos[2]>.3*height and size[2]<.02:
            pos[2]=height/2-size[2];geom.set('pos',' '.join(map(str,pos)))
    tree.write(destination/'scene.xml',encoding='unicode')
    initial=list(initial);initial[2]=height/2-.003908+.001
    if clip==5:
        frames=[0,132,148,174,216,n-1];points=[initial,initial,[-.17,.36,.26],[-.12,.36,.48],[-.03,.31,.57],[-.03,.31,.57]];approach,contact=45,110
    elif clip==6:
        frames=[0,104,120,150,192,n-1];points=[initial,initial,[-.18,.37,.27],[-.12,.37,.49],[-.03,.32,.57],[-.03,.32,.57]];approach,contact=30,85
    else:raise ValueError('Only visually reviewed crate clips5/6')
    # Start both arms outside the tabletop, then fit the observed bimanual reach.
    for names,values in [('left',[.03,.35,0,.30,0,0,0]),('right',[.1,-.35,0,.30,0,0,0])]:
        for j,value in zip(range(16,23) if names=='left' else range(30,37),values):q[:,m.jnt_qposadr[j]]=value
    positions=[]
    for pose in q:d.qpos[:]=pose;kin(m,d);positions.append(d.xpos.copy())
    motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:],body_positions=np.array(positions))
    objects['position']=PchipInterpolator(frames,points,axis=0)(np.arange(n));
    from scipy.spatial.transform import Rotation
    yaw=Rotation.from_quat(q[:,[4,5,6,3]]).as_euler('xyz')[:,2]
    object_yaw=np.full(n,yaw[0]+np.pi/2)
    objects['quaternion_wxyz']=Rotation.from_euler('z',object_yaw).as_quat()[:,[3,0,1,2]]
    np.savez(destination/'g1_motion.npz',**motion);np.savez(destination/'object_motion.npz',**objects)
    write(destination/'manual_path_edits.json',dict(clip=clip,approach_start=approach,contact_frame=contact,object_waypoint_frames=frames,object_waypoints=points,source='Visually reviewed source contact sheets; replace occlusion-corrupted object depths, retain each clip body trajectory',support_reference=str(destination),physical_grasp_validated=False,asset_edit="Upper rails meet vertical ribs to form a continuous rim; dimensions preserved"))
    print('SEED_COMPLETE',clip,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--clip',type=int,required=True);a=p.parse_args();prepare(a.clip)
