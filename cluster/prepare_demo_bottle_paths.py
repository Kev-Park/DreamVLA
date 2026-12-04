"""Author per-clip bottle paths from visual review, retaining each body motion."""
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
    destination=B/f'demo_reconstruction_v12_bottle_seeds/clip{clip:02d}'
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
    if clip==1:
        frames=[0,132,150,180,n-1];points=[initial,initial,[-.28,.11,.81],[-.137,-.006,.7955],[-.137,-.006,.7955]];approach,contact=45,90
    elif clip==2:
        frames=[0,126,148,180,n-1];points=[initial,initial,[-.30,.14,.81],[-.116,.116,.78],[-.116,.116,.78]];approach,contact=45,90
    elif clip==4:
        frames=[0,186,198,216,252,n-1];points=[initial,initial,[-.24,.36,.24],[-.17,.34,.43],[-.09,.30,.58],[-.09,.30,.58]];approach,contact=100,156
    else:raise ValueError('Only visually reviewed bottle clips 1,2,4 are supported')
    blend=np.clip((np.arange(n)-approach)/(contact-approach),0,1);blend=blend*blend*(3-2*blend)
    for j in range(37,44):
        name=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j)
        value=0 if 'thumb_0' in name else -.6283185307 if 'thumb_1' in name else -.9424777961 if 'thumb_2' in name else 1.0995574288
        q[:,m.jnt_qposadr[j]]=value*blend
    positions=[]
    for pose in q:d.qpos[:]=pose;kin(m,d);positions.append(d.xpos.copy())
    motion.update(qpos=q,root_translation=q[:,:3],root_quaternion_wxyz=q[:,3:7],joint_positions=q[:,7:],body_positions=np.array(positions))
    objects['position']=PchipInterpolator(frames,points,axis=0)(np.arange(n));objects['quaternion_wxyz'][:]=[1,0,0,0]
    np.savez(destination/'g1_motion.npz',**motion);np.savez(destination/'object_motion.npz',**objects)
    write(destination/'manual_path_edits.json',dict(clip=clip,approach_start=approach,contact_frame=contact,object_waypoint_frames=frames,object_waypoints=points,source='Visually reviewed source contact sheets; replace occlusion-corrupted object depths, retain each clip body trajectory',support_reference=str(destination),physical_grasp_validated=False))
    print('SEED_COMPLETE',clip,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--clip',type=int,required=True);a=p.parse_args();prepare(a.clip)
